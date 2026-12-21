.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

Quadrotor flight
===============

.. experimental::

   The quadrotor model, controller, solver and optional gradient adapter are
   experimental. They support independent free flight, without contact response.

:class:`newton.quadrotor.Quadrotor` registers physical parameters and flight memory
on a native :class:`newton.ModelBuilder`. The vehicle is a free rigid body with
zero center-of-mass offset. :class:`newton.solvers.SolverQuadrotor` advances the
body pose and velocity together with motor speeds and command history.
:class:`newton.controllers.ControllerQuadrotor` implements thrust, body-rate,
velocity and position control.

The flight and task equations are adapted from
`VisFly <https://github.com/SJTU-ViSYS-team/VisFly>`_ under the MIT license. See
``newton/licenses/VisFly-LICENSE.txt`` and
``experiments/quadrotor/CITATION.md`` for attribution and the paper citation.

Coordinates and parameters
--------------------------

World coordinates are right-handed, Z-up, in meters. Body +X is forward, body +Y
is left, and rotor thrust points along body +Z. Native poses use xyzw quaternions;
body velocities use Newton's world-frame COM twist. The optional tensor adapter
uses a documented 13-component state: position, wxyz quaternion, world linear
velocity, and body angular velocity. Conversion occurs at that adapter boundary.

``Quadrotor.Config`` contains mass, inertia, thrust map, motor time constant,
drag coefficients, arm geometry and controller gains. ``Config.from_json(path)``
reads those native field names; unknown keys fail. The tensor adapter accepts
float32 tensors on the model's device. Torch is imported only when requested.

Scheduling and integration
--------------------------

A solver step advances one control period. Command delay is an integer number of
control periods. The controller computes a desired rotor thrust once per control
period; motor response and flight integration advance at ``physics_dt``. The
control period must be an integer multiple of the physics step.

``euler`` uses explicit Euler. ``rk4`` evaluates orientation and angular-velocity
stages with held applied torque; translational acceleration is held within each
substep. It is not fully coupled fourth-order integration. Smaller substeps
reduce force-holding error. The navigation experiments explicitly use a 30 ms
control period and six 5 ms RK4 substeps. Numerical comparison against a finer
step is distinct from validation against a real vehicle.

Wind is a world-frame position drift in m/s. It does not enter air-relative drag.
Static mesh distance queries supply collision penalties. Task termination uses
native ``CollisionPipeline`` contacts with capsules covering the straight path
between control positions. The query model authors both mesh face windings and
excludes agent-agent contacts. This solver does not resolve contact forces. ``SolverFeatherstone`` is not involved.

Rollouts and tasks
-----------------

Native identification profiles are provided in
``newton/examples/assets/quadrotor/sysid``. Load their runtime JSON files with
``Quadrotor.Config.from_json()`` or the experiment CLI's ``--drone-config``.
Adjacent identification records preserve unused controller declarations and
identify missing source values; they are not runtime configs. See that folder's
README for units, action normalization and the difference between the unmodified
state profile and the navigation training recipe.

``Quadrotor.rollout`` records an open-loop native Warp rollout.
``Quadrotor.rollout_torch`` connects it to Torch autograd.
``Quadrotor.step_torch`` advances a complete recurrent flight state for closed-loop
learning. Native state and control buffers are distinct to preserve gradients.
The adapters support first derivatives; they do not support higher-order
Torch derivatives through the Warp tape.

Navigation, policies and learning live in the checkout package
``experiments.quadrotor`` rather than the core Newton wheel. Its modules own:

* Explicit environment settings and state reset distributions.
* Native USD scene worlds, camera observations and closest-point queries.
* Differentiable task features, rewards and recurrent memory.
* Truncated BPTT and the two explicit SHAC formulations, native checkpoints and optimizer/RNG recovery.
* Episode evaluation, trajectories and video recording.

The procedural mixed-scene generator uses Newton meshes and OpenUSD directly.
Batched agents select independent native camera and collision worlds. There is no
external simulator or mesh conversion dependency in the navigation workflow.

Use the dedicated ``newton`` conda environment described in
``experiments/quadrotor/README.md``. For the core flight example::

   uv run --no-project --python "$CONDA_PREFIX/bin/python" python -m newton.examples basic_quadrotor

For native navigation training::

   uv run --no-project --python "$CONDA_PREFIX/bin/python" python -m experiments.quadrotor train \
       --environment-config experiments/quadrotor/configs/mixed_navigation.json \
       --checkpoint runs/quadrotor/navigation/policy.pt \
       --output runs/quadrotor/navigation --device cuda:0 \
       --algorithm shac_q --sum-rewards --num-envs 64 --horizon 150 \
       --policy-config experiments/quadrotor/configs/navigation_policy.json \
       --learning-rate 0.0001 --updates 1000 --checkpoint-actor

Validation
----------

Flight tests live in ``newton/tests/quadrotor``. Task, sensing, lifecycle,
checkpoint and training tests live in ``experiments/quadrotor/tests``. Frozen
fixtures require no source-project runtime. Analytical camera tests verify depth
and isolation between scene worlds. Training tests compare uninterrupted and
resumed updates and check activation recomputation against ordinary training.

Performance reports must distinguish controls per second, samples per update,
optimizer updates, and elapsed training time. Reward over a short BPTT horizon
cannot establish episode-level avoidance quality; evaluate collision-free goal
completion, collision, escape and timeout on independent scenes.
