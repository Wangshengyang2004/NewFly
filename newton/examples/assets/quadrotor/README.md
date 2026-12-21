# Native quadrotor USD assets

All assets are static, meter-scale and Z-up. Newton imports them with
`ModelBuilder.add_usd()`. Collision surfaces carry `CollisionAPI`; visuals use
`UsdPreviewSurface`.

The [identification profiles](sysid/README.md) provide six native
`Quadrotor.Config` JSON files for identified vehicle parameters. These parameter
files load through `Quadrotor.Config.from_json()`, independently of USD scenes.

`mixed.usda` is a procedural boxes-and-spheres arena. Generate new independent
layouts or a 100-scene mixed/forest dataset with:

```bash
uv run --no-project --python "$CONDA_PREFIX/bin/python" python -m experiments.quadrotor.tools.scene /tmp/mixed.usda --kind mixed
uv run --no-project --python "$CONDA_PREFIX/bin/python" python -m experiments.quadrotor.tools.scene /tmp/scenes --count 100 --seed 42
```

Generation uses `newton.Mesh` primitives and OpenUSD; it reads no source-format
assets. USD references share geometry among obstacles. The stage's default prim
selects the visible world and excludes unplaced prototype definitions.

`forest_reference.usda`, `room.usda`, `tree.usda`, and `room_000.png` are frozen
numerical-test assets adapted from VisFly (MIT). Attribution is in
`newton/licenses/VisFly-LICENSE.txt` and `experiments/quadrotor/CITATION.md`.
They are native USD and retain original triangle surfaces for regression tests.
New training uses the procedural dataset.
