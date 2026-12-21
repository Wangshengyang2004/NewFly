# Quadrotor flight regression tests

Tests cover frozen trajectories, controllers, delayed commands, motor response,
Euler and held-force RK4, winds, native rollout gradients, and the optional Torch
adapter. Native configuration JSON uses `Quadrotor.Config` field names directly.

The frozen numerical fixtures are adapted from VisFly (MIT); see
`newton/licenses/VisFly-LICENSE.txt` and `experiments/quadrotor/CITATION.md` for
attribution. Fixtures are self-contained; their source capture tools are archived
outside the active checkout code. Tests do not import an external simulator or
load external policies.

Run in the dedicated Newton environment:

```bash
uv run --no-project --python "$CONDA_PREFIX/bin/python" python -m unittest discover -s newton/tests/quadrotor -t .
```

Task, scene, camera, training-memory and checkpoint tests live in
`experiments/quadrotor/tests/`. RK4 here holds acceleration and applied torque
within each substep; the tests do not establish physical contact fidelity or
fourth-order convergence of the fully coupled vehicle.
