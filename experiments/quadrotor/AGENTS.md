# Drone experiment working preferences

- Keep the proven hover path readable. Resolve CLI defaults once; retain input
  and checkpoint contract checks, but avoid repeated checks of internally
  generated tensors and implicit migration of incomplete historical settings.
- Keep unit tests focused on real behavior. Reuse runtime setup and existing
  flight/gradient/recovery coverage instead of adding duplicate training runs
  or mocking the functionality being tested.
- User preference (2026-11-09): use **64 parallel environments** by default
  when running drone task training and experiments. Pass `--num-envs 64`
  explicitly. Use another count when the user requests it or explicitly
  requests a batch-size comparison.
- Independent evaluation may retain its specified flight count (for example,
  128 acceptance flights); do not change an established evaluation protocol
  merely to match the training batch.
- User preference (2026-11-09): default visual hover training to **500 total
  actor updates**, and state hover training to **300 total actor updates**,
  with **64 environments and a 64-control-step gradient horizon**. These are
  update budgets, not physics-step counts or additional updates after resume.
  Explicit experimental overrides remain supported. Do not apply a five-minute
  cutoff to these fixed-update runs unless the user requests a time budget.
- Future comparisons with the cited reference simulator must match task,
  algorithm, network, environment count, gradient horizon, update budget,
  dynamics timing and evaluation protocol on the same hardware. Report sample
  counts, end-to-end wall time and policy quality separately; matching only
  update counts does not establish equal training conditions or a speedup.
- Navigation reproduction uses `--algorithm shac_q`, deterministic actor
  rollouts (`--sum-rewards`, no `--stochastic`), a 384-control horizon, and
  `configs/navigation_policy.json`. This follows the cited BPTT-derived twin-Q
  recipe. The older `--algorithm shac` is the state-value formulation and must
  not be described as a reproduction of that recipe. Keep their checkpoints
  and experiment results separate. Training still uses 64 environments.
- Field navigation training uses `configs/navigation_field.json`, actor
  discount 0.998 and `task_version=field-v1`: direct 12x16 native depth,
  bounded rational obstacle costs, command-change cost and collision resets.
  Sample target speed uniformly on [0, 12], with no state clipping. The
  historical optimizer uses actor and critic LR 1e-3, cosine final factor 0.2,
  and a 12M-sample half period (24M full period). Its reference was already
  performing well at the first logged update; do not present that sample budget
  as demonstrated convergence from scratch. Warm-start checks should initialize
  online and target Q weights as well as actor weights, because critic fitting
  changes the actor's shared features.
  The 150-step `native-v2` recipe is a separate historical experiment; preserve
  its explicit checkpoint contract for playback, not as the current baseline.
- The Q-critic recipe shares online actor state/depth features with its critic;
  critic fitting also updates those actor features. The target critic owns a
  frozen copy and evaluates sampled next actions. Deterministic actor rollout
  actions do not imply deterministic next actions in the target calculation.
- User preference (2026-11-17): use the original `--algorithm shac_q` for
  ongoing navigation training. The ABPT, SAPO, and attached Q gradient studies
  are finished or stopped. Keep their results for reference.
