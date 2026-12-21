# Quadrotor experiment acceptance

The active workflow is standalone Newton: native USD generation and import,
`SensorCamera` depth, native flight dynamics, Warp observation/task kernels,
and Torch training. The field navigation reward uses explicit Torch autograd
equations checked against frozen historical values and derivatives. Attribution
is in [CITATION.md](../CITATION.md).

Required evidence:

- Frozen physics, feature and reward values/gradients remain within their
  established tolerances after organizational changes.
- Independent native camera worlds and collision meshes never leak geometry
  across environments; analytical plane tests check both paths.
- Partial reset and frozen terminal rows preserve all unrelated state and task
  memory. Repeated getters do not mutate memory in the training contract.
- Actor activation recomputation agrees with ordinary gradients and optimizer
  updates. Gradient windows preserve ongoing flights. Resume restores actor,
  Adam, flight, motor, delay, task, sensor observations, RNG and settings.
- Native `CollisionPipeline` capsule contacts detect thin walls and radius
  grazes between control samples, without mixing scenes or reporting clean
  goals after a collision. Both CPU and CUDA exercise this path.
- Scene generation, training and evaluation require only the dedicated Newton
  environment and local USD assets. No source-project package or paths are used.
- Batch comparisons use the same actor initialization, physics, horizon, scene
  split, validation set and optimizer. Report samples, updates and wall time
  separately, along with full-episode collision-free goals, collisions, escapes,
  progress and timeout. Short reward improvement alone is not task success.

Run artifacts and reports are kept under `runs/quadrotor/`. Previous source
comparisons and migration code were preserved in a local archive before cleanup;
they are historical evidence rather than runtime requirements.
