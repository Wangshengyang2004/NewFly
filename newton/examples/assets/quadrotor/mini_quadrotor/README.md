# Quadrotor display asset

`asset.usdc` is a self-contained native OpenUSD display model with 29 mesh
parts, normals and USD Preview Surface materials. The `color` variant set
contains `red`, `green`, `blue` and `orange`. It has no texture dependencies,
rigid-body schemas or collision shapes. Propellers are static display meshes.

The stage uses metres and Z up. Body axes are +X forward, +Y left, +Z up;
the origin is the mean rotor-hub position. The mean distance from that origin
to a rotor hub is 0.075 m, recorded as `quadrotor:armLength`. Playback scales
this visual asset to the configured arm length. This appearance does not
define the vehicle's mass, inertia, motor locations or contact geometry.

## Attribution and license

Adapted from the DJI Mavic display models distributed in the VisFly
`visfly-beta/agents` dataset. Please cite
[VisFly](https://github.com/SJTU-ViSYS-team/VisFly) and its
[paper](https://arxiv.org/abs/2407.14783).

The source dataset contains conflicting license metadata: its README labels
the dataset MIT, while its `LICENSE.txt` contains CC BY-NC 4.0 and a Facebook
copyright notice. The latter is preserved verbatim in
[ASSET_LICENSE.txt](ASSET_LICENSE.txt); conversion does not relicense these
meshes under Newton's source-code license. This local research asset requires
license/provenance clarification before upstream redistribution. The source
project's separate MIT code license does not resolve this asset discrepancy.

## Reproduction

Conversion is an offline authoring step using Blender and OpenUSD. Point the
tool at the red GLB with its green, blue and orange siblings in the same
directory:

```bash
uv run --no-project --python "$CONDA_PREFIX/bin/python" python \
  -m experiments.quadrotor.tools.convert_drone_visual \
  --source /path/to/agents/DJI_Mavic_red.glb \
  --output newton/examples/assets/quadrotor/mini_quadrotor/asset.usdc \
  --arm-length 0.075 --blender /usr/local/bin/blender
```

`asset.conversion.json` records source SHA-256 hashes, the Blender version,
the baked frame transformation and transformed rotor hubs. Runtime loads
only USD through Newton's `ModelBuilder.add_usd`; it requires neither Blender
nor GLB readers nor the source dataset.
