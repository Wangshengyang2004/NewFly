Add experimental native quadrotor flight, control and differentiable rollouts.
The checkout's quadrotor experiment package provides native USD navigation scenes,
independent camera worlds, policy training, recoverable checkpoints and episode
video evaluation. Cameras use native tiled traversal, partial resets render only
the affected views, and a training profiler checks update timing and numerical
equivalence. Training retains flights across gradient windows and saves their
complete state for recovery. Native CollisionPipeline capsule contacts detect
thin obstacles between control samples. State and state-plus-depth hover tasks
share the native sensing and collision infrastructure. Training validation spans
complete episodes, retains failed agents, and records collision, survival and
hover metrics independently of the gradient horizon. Best hover checkpoints
prioritize hold and survival before reward. State/depth hover recipes provide
matching native room bounds, trainable state-preserving visual initialization
and optional separate encoder learning rates. Playback accepts episode-duration
overrides and reports hover hold metrics. An optional SHAC trainer adds
differentiable target-state values, reset-aware TD(lambda) critic regression
and resumable critic, target and optimizer state. Adapted equations are attributed to
VisFly under its MIT license.
Optional host-side critic observations and accumulated critic gradients bound
visual SHAC memory while preserving logical optimizer batches. Playback loads
native USD drone meshes with four material variants and offers single-agent
close-up recording; separate asset notices accompany the converted display model.
The experiment CLI defaults to 64 environments; hover defaults use 64-control
gradient windows and 300 state-hover or 500 visual-hover actor updates.
Add a separate deterministic Q-SHAC mode matching the cited navigation recipe,
with twin Q heads, stopped end values, full-rollout critic regression and
target updates after every critic step. Keep state-value checkpoints separate.
