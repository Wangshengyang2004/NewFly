# NewFly

This checkout package owns navigation tasks, policies, training, evaluation,
and recording. Flight, control, rewards and state features run through native
Newton/Warp. Cameras use `SensorCamera`; scene generation uses Newton meshes
and OpenUSD. PyTorch owns the actor, optional critic and optimizers.

The adapted equations and task recipe are credited in [CITATION.md](CITATION.md).

## Environment

Use a dedicated `newton` conda environment, with no external project paths.
Select its interpreter explicitly so a repository `.venv` cannot override it:

```bash
conda env create -f experiments/quadrotor/environment.yml
conda activate newton
uv pip install --python "$CONDA_PREFIX/bin/python" torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$CONDA_PREFIX/bin/python" -r experiments/quadrotor/requirements.txt
uv pip install --python "$CONDA_PREFIX/bin/python" --no-deps -e .
```

The requirements pin the official Warp 1.19 CUDA 12 compatibility wheel for
the local driver, following [NVIDIA’s installation guide](https://nvidia.github.io/warp/latest/user_guide/installation.html#installing-from-github-releases). The core
checkout's default lock may target a newer CUDA driver. The minimal experiment
installation needs USD, not general mesh conversion packages. Run from the
repository root. With an already-created environment, skip `conda env create`.

Run task and training tests with unittest's buffered output so successful runs
do not print training metrics and kernel setup messages:

```bash
uv run --no-project --python "$CONDA_PREFIX/bin/python" python -m unittest discover -b -s experiments/quadrotor/tests -t .
uv run --no-project --python "$CONDA_PREFIX/bin/python" python -m unittest discover -b -s newton/tests/quadrotor -t .
```

Policy/task tests and exact recovery tests share runtime initialization within
their own test classes. Fixtures use the actual CLI defaults; numerical tests
exercise native simulation, cameras and gradients rather than substitute engines.

## Scenes and training

Training writes TensorBoard events by default to `<output>/tensorboard`, alongside
the recoverable JSON/JSONL logs. Install `requirements.txt` to obtain TensorBoard;
`--no-tensorboard` disables event files. Compare runs locally with:

```bash
uv run --no-project --python "$CONDA_PREFIX/bin/python" tensorboard --logdir runs/quadrotor --host 127.0.0.1 --port 6006
```

Each run has `updates` and `samples` views, sharing the same scalars but using
actor updates or environment control transitions as the horizontal axis. New
training records cumulative `wall_seconds` (including validation, excluding setup),
update duration and training throughput (excluding validation). These timing
metrics describe the current run; resumed legacy logs cannot recover missing
historical wall time. Navigation validation also records clean goal fraction,
escape fraction, mean +X progress and flight length, alongside collision and
survival fractions. Reward is currently logged as an aggregate, not per component.
On resume, saved metric history replaces events beyond the restored checkpoint.

Import completed runs, or follow an already-running trainer without restarting it:

```bash
uv run --no-project --python "$CONDA_PREFIX/bin/python" python -m experiments.quadrotor.training_log runs/quadrotor/OLD_RUN
uv run --no-project --python "$CONDA_PREFIX/bin/python" python -m experiments.quadrotor.training_log --follow runs/quadrotor/LIVE_RUN
```

Use the follower only with trainers started before TensorBoard support, to avoid
two event writers for the same run. Imported events retain update/sample axes;
their TensorBoard wall timestamps describe import time, not historical training.

The CLI defaults to 64 parallel environments. Hover tasks default to a
64-control-step gradient horizon, 300 total actor updates for state hover
(including raw-state and heading variants), and 500 for visual hover. Explicit
`--num-envs`, `--horizon` and `--updates` override these defaults. With the default
batch and horizon, these budgets collect 1,228,800 and 2,048,000 environment
control transitions respectively. Each update is one actor optimization step;
SHAC also performs its configured critic optimization steps. `--updates` is a
total target when resuming, not an additional-update count. No time cutoff is
applied unless `--max-seconds` is supplied. Other tasks retain 50 default updates;
their default horizon is 150 for Q-SHAC and 24 otherwise.

For comparisons with the cited reference simulator, match task, algorithm,
network, batch, horizon, update budget, physics/control periods and evaluation
on the same hardware. Report end-to-end time and achieved policy quality along
with sample counts. Equal update counts alone do not establish equivalence.

```bash
uv run --no-project --python "$CONDA_PREFIX/bin/python" python -m experiments.quadrotor.tools.scene \
  runs/quadrotor/scenes --count 100 --seed 42

uv run --no-project --python "$CONDA_PREFIX/bin/python" python -m experiments.quadrotor train \
  --environment-config experiments/quadrotor/configs/navigation_field.json \
  --checkpoint runs/quadrotor/navigation/policy.pt \
  --output runs/quadrotor/navigation --device cuda:0 \
  --algorithm shac_q --sum-rewards --num-envs 64 --horizon 384 --discount 0.998 --updates 2200 \
  --policy-config experiments/quadrotor/configs/navigation_policy.json \
  --learning-rate 0.001 --critic-learning-rate 0.001 \
  --lr-schedule cosine --lr-final-factor 0.2 \
  --lr-half-period-samples 12000000 --checkpoint-actor
```

A configuration accepts either `scene` or `scenes`, a list of native USD paths.
Rows are assigned to scene `row % scene_count`; camera and collision queries use
that same mapping. Agents do not collide with one another. The mixed preset
uses a single included arena; the local batch study writes a configuration with
multiple training arenas and a separate held-out scene list.

The generator creates 60×60×10 m arenas: half contain 214 boxes/spheres, half
contain 81 vertical cylinders. It generates fresh native layouts, with recorded
seeds. Train/test scene splits and USD hashes belong in each run's manifest.

Run the local comparison and continue the 4,096-agent policy afterward:

```bash
uv run --no-project --python "$CONDA_PREFIX/bin/python" python -m experiments.quadrotor.tools.batch_study \
  --output runs/quadrotor/batch-study \
  --sizes 4096 1024 512 --seeds 42 43 44 \
  --comparison-updates 32 --continue-updates 1000 --record-video
```

The study generates 100 arenas, assigns 64 to training and holds out 36 for
evaluation. Each batch size uses identical scene weights, architecture and
optimizer settings. It evaluates both equal optimizer-update counts and equal
sample budgets, using 180 fixed episodes. Runs execute serially on the local
GPU. After a run stops, rerunning the command resumes saved training and skips
completed phases.
`status.json` records progress; `findings.md` and `learning-curves.png` update
after each completed evaluation. Each process has a log and a completion receipt
with wall time, exit status and sampled peak total GPU memory.
Long training repeats full-episode evaluation every 128 updates and at its
final checkpoint. `--record-video` saves single- and five-agent MP4s afterward;
it requires a working GL context and `ffmpeg`.

`--checkpoint-actor` recomputes network activations during backward. It retains
the full parallel environment batch and gradient horizon. It does not use
microbatches, reduce image size, or change the dynamics.

`--validation-config` selects independent validation scenes and reset settings;
`--validation-envs` keeps its size independent of the training batch. Validation
now runs independent complete episodes without resetting failed flights.
`--validation-steps` overrides its length independently of the gradient horizon;
the default is the episode length. Logs include collision and survival fractions;
hover profiles also record final position error, final speed, and the fraction
holding position error below 0.5 m and speed below 0.3 m/s over the final two
seconds (or the full rollout when shorter). Best hover checkpoints prioritize
hold fraction, then survival, then reward; scores from shorter or incomplete
validation protocols are excluded. Clean navigation finishes count as survival.
Held-out navigation goals still need separate scene evaluation. The mean output
layer's weight-gradient norm is recorded to expose a collapsed constant-action
policy. The default `--algorithm bptt` is actor-only truncated BPTT with Adam,
without a critic or bootstrap. `--algorithm shac` adds state-value learning and
a differentiable terminal value. Flights continue across gradient windows; only completed episodes
reset. Checkpoints include flight, motor, delay, task and random-generator state
so recovery continues the same trajectories. `--reset-each-update` selects a
reset-per-window ablation. Resume requires the saved settings to match exactly;
the trainer does not infer missing settings from historical optimizer checkpoints.
Existing native actor exports remain available for playback or `--init-checkpoint`.
Throughput is not evidence of sample efficiency or convergence.

`--stochastic` trains with reparameterized samples, while validation and playback
use deterministic actions. `--log-std-bounds -10 2` selects a learned log standard
deviation instead of the bounded standard deviation mapping. `--separate-std`
gives the sampling variance its own actor hidden network. `--discount 0.99`,
`--sum-rewards` and `--weight-decay 0.00001` expose the discounted, time-summed
hover objective. `--max-seconds 300` stops after an update, evaluates, and saves;
setup and final evaluation are outside that training budget.
`--depth-learning-rate` optionally assigns a separate Adam learning rate to the
depth encoder; the control networks retain `--learning-rate`. The optimizer
groups and their rates are saved for exact resumption.

`hover` observes the normalized target-relative state. `hover_visual` adds a
native 64×64 depth camera and requires a USD scene. Missing depth is represented
as 1 after clipping and normalizing by 10 metres. This visual task includes the
state input; it is not an image-only hover task.
Camera frames and collision events are nondifferentiable. BPTT differentiates
flight, rewards and neural networks while treating rendered pixels as fixed
inputs; it omits changes in pixels caused by perturbing a past camera pose.

Collision termination uses Newton `CollisionPipeline`: a native capsule covers
the spherical vehicle’s straight path between consecutive control positions.
Native USD scene shapes generate the contacts, including thin-wall crossings and
radius grazes. Mesh collision queries author both face windings because a hit
from either side must terminate navigation. Scene worlds exclude agent-agent
contacts. This linear sweep does not reconstruct curved substep paths or apply
physical contact response. State-only tasks use the same pipeline with native
box walls at the task bounds.

### State hover acceptance

The state hover recipe uses 64 agents, a 64-step gradient horizon, a sampled
TanhNormal actor with separate mean/std hidden networks, and 5 ms Euler physics:

```bash
uv run --no-project --python "$CONDA_PREFIX/bin/python" python -m experiments.quadrotor train \
  --environment-config experiments/quadrotor/configs/hover_state.json \
  --policy-config experiments/quadrotor/configs/hover_state_policy.json \
  --num-envs 64 --horizon 64 --device cuda:0 --stochastic --sum-rewards \
  --discount 0.99 --weight-decay 0.00001 --learning-rate 0.001 \
  --updates 300 --eval-interval 16 --validation-envs 16 --validation-steps 333 \
  --checkpoint runs/quadrotor/hover-state/policy.pt --output runs/quadrotor/hover-state
```

`--policy-config` selects network settings for a new run. Checkpoint playback and
resume load the saved architecture. Evaluate stable hovering separately from
short validation reward: continuous position error below 0.5 m and speed below
0.3 m/s over the final two seconds of a ten-second flight, without automatic resets.

### Visual hover acceptance

The visual recipe retains native 64x64 depth and uses a compact CNN with
channels 8/16/16 and a 32-feature image projection. Its state features and
control hidden layers match the state recipe. `preserve_state_initialization`
initializes the extra image fusion weights to zero while retaining a fresh,
untrained state controller's function. All parameters, including the CNN,
remain trainable; no pretrained policy is loaded.

```bash
uv run --no-project --python "$CONDA_PREFIX/bin/python" python -m experiments.quadrotor train \
  --environment-config experiments/quadrotor/configs/hover_visual.json \
  --policy-config experiments/quadrotor/configs/hover_visual_policy.json \
  --num-envs 64 --horizon 64 --device cuda:0 --seed 42 --stochastic --sum-rewards \
  --discount 0.99 --weight-decay 0.00001 --learning-rate 0.001 --checkpoint-actor \
  --updates 500 --eval-interval 16 --validation-envs 16 --validation-steps 333 \
  --checkpoint runs/quadrotor/hover-visual/policy.pt --output runs/quadrotor/hover-visual

uv run --no-project --python "$CONDA_PREFIX/bin/python" python -m experiments.quadrotor evaluate \
  --checkpoint runs/quadrotor/hover-visual/policy.pt --device cuda:0 --seed 901 \
  --num-envs 128 --steps 333 --max-episode-steps 400 --output runs/quadrotor/hover-visual/evaluation
```

`play.json` reports the hover hold count/fraction, measured hold interval,
final mean position error and final mean speed. The duration override above
permits an independent ten-second flight after training on 256-step episodes.
Add `--num-envs 4 --headless --video runs/quadrotor/hover-visual/hover.mp4` to
record native GL playback with a policy-depth inset.

### Short-horizon actor-critic

Two distinct formulations are available. `--algorithm shac_q` follows the
deterministic BPTT-derived Q-critic recipe cited in CITATION.md. `--algorithm
shac` retains the earlier differentiable state-value implementation for existing
experiments and checkpoints; it is not a reproduction of that Q-critic recipe.
Checkpoints cannot resume across these formulations.

Q-SHAC requires `--sum-rewards` and omitting `--stochastic`. Its twin Q heads
share the online actor's state/depth feature extractors; critic optimizer steps
also train those actor features. The target critic has a separate frozen copy.
It samples the next action for target Q, selecting the minimum next Q for
nonnegative mean rollout-step reward and the maximum for negative mean reward. Terminal Q contributions are
detached from the actor. Q values therefore change the logged actor objective
but not its rollout gradient; actor optimizer steps follow the differentiable
reward rollout. Critic fitting subsequently changes the shared actor features.
Formulation version 2 records these corrections; older independent-feature runs
cannot resume as version 2.
Both heads regress the reference finite-window
TD(lambda) targets over the full rollout, with optional gradient accumulation
via `--critic-microbatch-size`. Each critic optimizer step updates its target.
Defaults are actor discount 0.997, critic discount 0.99, trace 0.95, ten critic
steps, critic hidden layers 512/512, critic LR 1e-4, and target fraction 0.005.
The separate critic discount explicitly preserves the source buffer's fixed
0.99 return discount. Actor and critic use AdamW with zero weight decay unless
actor weight decay is explicitly configured. End Q is evaluated on the next
observation returned by the environment, including reset observations at time
limits, matching the source recipe. This differs from the pre-reset value
handling of the state-value implementation below.

For field navigation use `--algorithm shac_q --sum-rewards --num-envs 64
--horizon 384 --discount 0.998 --learning-rate 0.001 --critic-learning-rate 0.001
--lr-schedule cosine --lr-final-factor 0.2 --lr-half-period-samples 12000000 --policy-config
experiments/quadrotor/configs/navigation_policy.json` together with explicit
training/validation environment configurations and checkpoint/output paths.
Start from `configs/navigation_field.json`: `field-v1` uses direct 12x16 native
depth, velocity tracking, successive normalized command changes and bounded
rational obstacle costs, with collision resets. Its reward values and input
derivatives are checked against captured historical equations. Keep the
`native-v2` checkpoint contract for playback of earlier experiments. This field
recipe uses RK4 at 5 ms, rather than the historical 30 ms Euler integration;
native scenes and 64 training agents also differ from the historical 640-agent
run. A 2,200-update budget matches that run's 54,067,200 control samples, but
does not establish equal training conditions or performance. That historical
run already performed well at its first logged update; its sample count is
not a demonstrated from-scratch convergence budget. The field preset samples
speed uniformly on [0, 12] and disables state clipping. The separate `area`
sampler preserves the later recipe's uniform-squared-speed distribution;
for [0, 12] its mean is 8 rather than 6 m/s.

Learning-rate schedules use control sample count, preserving phase across batch
sizes and checkpoint resume. The historical cosine goes from 1e-3 to 2e-4 over
12M samples and back to 1e-3 over the next 12M. The same factor applies to actor
and critic rates while retaining any explicit depth-encoder rate ratio. Rates
are logged in TensorBoard. Constant scheduling remains the general default.

Warm-start training can pair `--init-checkpoint` with
`--init-critic-checkpoint`, a native `quadrotor.q-init.v1` tensor file containing
online and target Q weights. Online features must exactly match the actor to
avoid silently overwriting shared features. Optimizers start fresh. An
actor-only warm start leaves randomly initialized Q heads; their fitting can
change the actor's shared features and complicates interpreting regressions.

The supplied policy config has state features 512, actor layers 512/512 and
depth features 32/64/128 projected to 256. Do not reuse the failed state-value
run's weights or optimizer state as a reference-aligned baseline. Matching this
algorithm does not itself demonstrate navigation success or simulation parity.

`--algorithm shac` implements the state-value objective from
[Xu et al., ICLR 2022](https://arxiv.org/abs/2204.07137). Within each gradient
window the actor maximizes discounted rewards plus the discounted target value
at the end of the window. At episode time limits it bootstraps from the final
observation before automatic reset. True terminations, including collisions
and completed navigation goals, have zero continuation value. Discounts restart
when a new episode begins. `--sum-rewards` averages over agents; without it the
same actor objective is additionally divided by the window length.
The default discount is 0.99 for SHAC; the BPTT default remains 1.0.

The target critic's parameters are frozen, but its input gradients remain
enabled: the terminal value differentiates through state features and native
flight into the actor. Pixels remain fixed inputs as described above. A
separate critic fits detached on-policy TD(lambda) returns, without mixing
rewards across resets. There is no replay buffer, entropy bonus or Q ensemble.
This follows the original SHAC state-value formulation rather than copying
the Q-value variants or detached bootstrap paths in the source task recipes.

For example, start a state-hover SHAC run with a 64-control gradient window:

```bash
uv run --no-project --python "$CONDA_PREFIX/bin/python" python -m experiments.quadrotor train \
  --algorithm shac \
  --environment-config experiments/quadrotor/configs/hover_state.json \
  --policy-config experiments/quadrotor/configs/hover_state_policy.json \
  --num-envs 64 --horizon 64 --device cuda:0 --seed 42 --stochastic --sum-rewards \
  --discount 0.99 --weight-decay 0.00001 --learning-rate 0.001 \
  --critic-learning-rate 0.002 --critic-hidden 128 128 \
  --critic-iterations 16 --critic-batches 4 --trace-lambda 0.95 --target-tau 0.6 \
  --updates 300 --eval-interval 32 --validation-envs 16 --validation-steps 333 \
  --checkpoint runs/quadrotor/shac-state/policy.pt --output runs/quadrotor/shac-state
```

For state-plus-depth training, select the visual environment and policy configs
above and add `--depth-learning-rate 0.00001 --checkpoint-actor`. Critic feature
extractors start as independent copies of the actor's initial extractors; the
critic uses ELU hidden layers and an initially zero scalar value head. Every
critic parameter trains independently at `--critic-learning-rate`. Each actor
update is followed by `--critic-iterations` passes over the active transitions,
split into `--critic-batches` shuffled batches per pass. `--trace-lambda` accepts
both 0 (one-step TD) and 1 (bootstrapped finite-window returns).
Critic fitting uses deterministic cuDNN convolution reductions so checkpoint
resumption does not introduce atomic-reduction drift in the visual value network.
`--target-tau` is the fraction of online critic weights copied into the target
**once per actor update**, after all critic passes; 0.6 corresponds to retaining
0.4 of the previous target. Both actor and critic gradient norms are clipped
to 0.5. These settings are explicit experiment choices, not convergence guarantees.

For memory-limited visual runs, `--critic-buffer-device cpu` stores detached
critic observations in host memory. `--critic-microbatch-size 4096` accumulates
critic gradients in chunks, with clipping and Adam applied once per logical
critic batch. Actor batching, the gradient horizon, FP32 images and optimizer
step counts are unchanged; CPU transfers add overhead. These options are saved
in the training settings and must match on resume.

For a serial local 100-versus-4096 visual comparison, use
`python -m experiments.quadrotor.tools.compare_shac_batches --output RUN_DIR
--initial-checkpoint INITIAL_ACTOR.pt`. Supply a common **untrained** actor
with the visual policy architecture. Each run has a 300-second training-loop
budget and completes its current update before stopping. Setup, validation and
saves are recorded separately from update timings. The study writes raw actor
and critic losses against time, updates and samples, plus independent
128-flight hover acceptance. Equal time does not imply equal optimizer updates.

`train.json` records the algorithm and value-learning settings. Logs include
`critic_loss`, `critic_gradient_norm`, `critic_target_mean` and
`actor_bootstrap_mean`. Full training checkpoints include both critics and the
critic optimizer; actor exports keep the existing playback format. Resume with
`--resume --algorithm shac` and the same training settings; do not supply
`--policy-config` when resuming. Current BPTT checkpoints use the same recovery
contract; incomplete historical optimizer checkpoints are not migrated.

### Training performance diagnostics

Use the run's resolved configuration and a native checkpoint to measure the same
actor, flight, reward, backward and Adam update path:

```bash
uv run --no-project --python "$CONDA_PREFIX/bin/python" python -m experiments.quadrotor.tools.profile_training \
  --environment-config runs/quadrotor/batch-study/training-config.json \
  --checkpoint runs/quadrotor/batch-study/n4096-seed42/policy-32.pt \
  --output runs/quadrotor/profile --sizes 1024 4096 --horizon 64 \
  --components --save-state
```

Each repeat restores the same actor, optimizer and reset seed. Baseline timings
synchronize only at the update boundaries; optional component timings add
synchronization and contain nested scopes, so they must not be summed.
`--save-state` retains final physical states, rewards, clipped gradients, actor
weights and reset RNG for numerical comparisons after performance changes.
Camera view counts are recorded separately from camera calls: a partial reset
renders only changed rows, preserving their original scene assignments and
previous observations retained for backward. Ordinary steps render the full
batch. Navigation cameras use Newton's native `TILED` traversal, keeping nearby
rays from one view together instead of interleaving independent scene geometry.
All views remain in one batched render kernel. Startup, scene loading and
result-file writes are outside the timings.

## Evaluation and recovery

```bash
uv run --no-project --python "$CONDA_PREFIX/bin/python" python -m experiments.quadrotor evaluate \
  --checkpoint runs/quadrotor/batch-study/n4096-seed42/policy.best.pt \
  --environment-config runs/quadrotor/batch-study/evaluation-config.json \
  --output runs/quadrotor/batch-study/evaluation --device cuda:0 \
  --num-envs 180 --steps 768 --baseline-starts
```

`evaluate` runs one episode per row. `--baseline-starts` forms five lateral
starts per scene when the row count is five times the scene count. Results
separate forward goals, collision-free goals, collision, escape and timeout.

For the cited real-world navigation evaluation protocol, replace
`--num-envs 180 --steps 768 --baseline-starts` with `--navigation-benchmark`.
This selects five starts per native scene, x=2.2 m, z=1.8 m, lateral positions
from -25 to 25 m with seeded ±2 m jitter, a +X target velocity of 9 m/s,
512 controls, and XY exit bounds [0, 58] × [-30, 30]. The native tiled camera
renders 480×640 depth and applies max pooling by 10, the inverse-depth
transform, and max pooling by 4 to obtain 12×16 policy input. Physics and
controller settings remain those of the checkpoint. Scenes remain native USD;
this protocol does not assert identical layouts to the cited reference.
The result reports collision-free finishes separately from clean forward goals
and timeouts without a goal. The original collision-free metric includes
timeouts and therefore must not be interpreted as a goal completion rate.
Starts use a local CPU generator; the seed does not reproduce the reference's
full random-number stream. Native zero-depth misses map to the 20 m far plane.
Add `--benchmark-camera training` to retain the checkpoint's native camera
instead of the default high-resolution pooled camera, with all benchmark
starts, target speeds and termination settings unchanged. For `field-v1`
this renders depth directly at 12×16, matching training.

For a video, select one scene with `--scene` and add
`--viewer gl --headless --video runs/quadrotor/navigation/play.mp4`.
The overhead viewer cuts away the generated ceiling; policy cameras and
collision queries retain it.

GL and USD playback attach the included native USD drone display meshes,
cycling four material variants. They add no mass or collisions and do not
enter the policy camera world. Asset provenance and conversion instructions
are in the [asset README](../../newton/examples/assets/quadrotor/mini_quadrotor/README.md).
`--visual-asset` accepts an alternative native USD display asset with the same
units, axes and arm-length metadata. Training without a viewer does not load
display assets. For a single-drone inspection video, add `--num-envs 1
--headless --video RUN_DIR/closeup.mp4 --closeup --hide-trajectories`.
Independent agents share display coordinates, so multiple hovering agents can
overlap in the viewer even though they do not collide in simulation.

`--init-checkpoint` starts a new run from native actor weights. `--resume` restores
Adam and RNG state from the same output, with matching settings and an increased
`--updates`. Checkpoints are published atomically; JSONL logs are flushed every
update. `manifest.json` records resolved settings, source and asset hashes and
runtime versions. Outputs belong under ignored `runs/quadrotor/`.

## Code and numerical contract

| Module | Responsibility |
| --- | --- |
| `newton.quadrotor`, `newton.solvers`, `newton.controllers` | Vehicle properties, native state, controller, physics, gradient adapter |
| `config.py`, `defaults.py` | Serializable settings and explicit state limits |
| `environment.py` | Flight state, episode lifecycle and selective reset |
| `scene.py` | Native USD worlds, depth camera and closest-point queries |
| `collision.py` | Native capsule contacts through Newton CollisionPipeline |
| `tasks/` | Hover/navigation features, rewards and recurrent task memory |
| `policy.py`, `checkpoint.py` | Actors and native tensor checkpoints |
| `train.py` | Truncated BPTT, optimizer and recovery |
| `shac.py` | Differentiable value bootstrap, TD(lambda), critic and target updates |
| `evaluate.py`, `recording.py` | Episode metrics, trajectories and video |
| `visuals.py` | Massless native USD drone display meshes and material variants |
| `tools/` | Procedural scenes, experiment studies and numerical diagnostics |

For BPTT or Q-SHAC, `--optimizer muon` applies PyTorch's native Muon to
two-dimensional weights and AdamW to convolution kernels and biases. Muon uses
`adjust_lr_fn="match_rms_adamw"`, momentum 0.95 and five Newton–Schulz iterations;
both partitions use the requested learning rate and weight decay. Q-SHAC uses
this selection for both actor and critic, retaining their independent optimizer
states for shared features. Checkpoints save both partitions for exact optimizer
recovery. The default `--optimizer adam` preserves the existing training recipe.

The navigation presets use a 30 ms control period with six 5 ms physics substeps
and held-force RK4. This is not fully coupled fourth-order integration:
translational acceleration and applied torque are held within each substep.
Wind is kinematic position drift. Physical contact response is not implemented;
mesh distance supplies collision penalties; native pipeline contacts determine
collision termination.

`native-v2` updates task memory once per step and makes observation/reward getters
read-only. A different numerical contract must be versioned rather than silently applied
to a saved policy.

```bash
uv run --no-project --python "$CONDA_PREFIX/bin/python" python -m unittest discover -s newton/tests/quadrotor -t .
uv run --no-project --python "$CONDA_PREFIX/bin/python" python -m unittest discover -s experiments/quadrotor/tests -t .
```

Additional experimental analytic-policy options are `--algorithm abpt` and
`--algorithm sapo`; both require `--stochastic --sum-rewards` and a
`tanh_normal` policy. ABPT averages the N-step return with the initial Q and
samples complete visited states to initialize each gradient window. Its CPU
history retains 4,096 control instants per scene, including motors, delay,
wind and recurrent task memory. `--abpt-state-capacity 0` disables history;
`--abpt-zero-weight 0` selects only its N-step objective. These are ablations,
not the complete amended objective.

SAPO uses two independent soft value networks without delayed targets, the
ensemble mean for actor bootstraps, its minimum for TD(lambda) fitting, and
normalized squashed-policy entropy with adaptive temperature. All learning
state, including temperature and visited-state sampling, is checkpointed.
The native actor/CNN is retained; see [CITATION.md](CITATION.md) for the exact
scope of these paper adaptations.

`--algorithm shac_q_grad --sum-rewards` is a separate deterministic diagnostic:
it changes only the historical Q-SHAC bootstrap's gradient attachment. It
retains the historical Q reduction, sampled target actions, discounts and
timeout handling. It must not be labeled ABPT.

Run matched serial navigation studies with
`python -m experiments.quadrotor.tools.compare_analytic_algorithms --help`.
Use identical native training/validation/benchmark configurations, fixed
64-environment, 384-step windows and a frozen source checkout. Compare sample
efficiency, wall time, success, collisions and jerk; raw actor losses have
different definitions across methods and are not directly rankable.
