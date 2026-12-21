# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Author navigation arenas using Newton meshes and OpenUSD.

The mixed-obstacle task recipe is adapted from VisFly (MIT):
https://github.com/SJTU-ViSYS-team/VisFly. Layouts are generated independently.
"""

import argparse
import math
from pathlib import Path

import numpy as np

from newton import Axis, Mesh


def generate(output: Path, *, seed: int = 42, density: float = 0.03, kind: str = "forest"):
    """Write a meter-scale Z-up arena without external assets or format bridges.

    Mixed arenas combine boxes and spheres between a 60 by 60 m floor and a
    ceiling at 10 m. Forest arenas contain vertical cylinders. Obstacles leave
    a 4 m launch margin at the four sides. The seed identifies a native layout,
    not an imported scene. Triangle surfaces serve both depth and collision.
    """
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    if not math.isfinite(density) or density < 0:
        raise ValueError("density must be finite and nonnegative")
    if output.suffix.lower() not in (".usd", ".usda", ".usdc"):
        raise ValueError("output must be a USD stage")
    if kind not in ("mixed", "forest"):
        raise ValueError("kind must be mixed or forest")
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(output))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    def mesh(path, geometry, color):
        surface = UsdGeom.Mesh.Define(stage, path)
        surface.CreatePointsAttr(geometry.vertices.tolist())
        surface.CreateFaceVertexCountsAttr([3] * (geometry.indices.size // 3))
        surface.CreateFaceVertexIndicesAttr(geometry.indices.tolist())
        surface.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        surface.CreateDoubleSidedAttr(True)
        surface.CreateDisplayColorAttr([color])
        if geometry.normals is not None:
            surface.CreateNormalsAttr(geometry.normals.tolist())
            surface.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        UsdPhysics.CollisionAPI.Apply(surface.GetPrim())
        material = UsdShade.Material.Define(stage, path + "/Material")
        shader = UsdShade.Shader.Define(stage, path + "/Material/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.65)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(surface.GetPrim()).Bind(material)
        return surface

    plane = Mesh.create_plane(60, 60, compute_inertia=False)
    for name, height in (("Floor", 0), ("Ceiling", 10)):
        surface = mesh(f"/World/{name}", plane, (0.65, 0.68, 0.72))
        surface.AddTranslateOp().Set(Gf.Vec3d(30, 0, height))

    if kind == "mixed":
        templates = [
            (Mesh.create_box(0.5, 0.5, 2, compute_inertia=False), 2.0, (0.13, 0.32, 0.45)),
            (Mesh.create_box(0.25, 0.25, 2, compute_inertia=False), 2.0, (0.13, 0.32, 0.45)),
            *[
                (
                    Mesh.create_sphere(r, num_latitudes=8, num_longitudes=16, compute_inertia=False),
                    r,
                    (0.12, 0.42, 0.82),
                )
                for r in (0.5, 1.0, 2.0)
            ],
        ]
    else:
        templates = [(Mesh.create_cylinder(0.25, 5, up_axis=Axis.Z, compute_inertia=False), 5.0, (0.34, 0.16, 0.06))]
    # Prototypes live outside the default prim and enter the scene only by reference.
    for index, (geometry, _, color) in enumerate(templates):
        mesh(f"/Prototypes/Shape_{index}", geometry, color)
    count = int(52 * 52 * density)
    rng = np.random.default_rng(seed)
    positions = np.empty((count, 3))
    for axis, lower in ((0, 4), (1, -26)):
        positions[:, axis] = lower + (rng.permutation(count) + rng.random(count)) * (52 / max(count, 1))
    types = rng.integers(len(templates), size=count)
    for index, template in enumerate(types):
        horizontal_extent = np.abs(templates[template][0].vertices[:, :2]).max(axis=0)
        lower = np.array([4.0, -26.0])
        positions[index, :2] = (
            lower + horizontal_extent + (positions[index, :2] - lower) / 52 * (52 - 2 * horizontal_extent)
        )
        extent = templates[template][1]
        positions[index, 2] = rng.uniform(extent, 10 - extent) if kind == "mixed" else extent
        prim = stage.DefinePrim(f"/World/Obstacle_{index:04d}")
        prim.GetReferences().AddInternalReference(f"/Prototypes/Shape_{template}")
        UsdGeom.Xformable(prim).AddTranslateOp().Set(Gf.Vec3d(*positions[index]))
        prim.SetInstanceable(True)
    stage.GetRootLayer().customLayerData = {
        "generator": "newton.quadrotor.mixed.v1",
        "seed": seed,
        "density": density,
        "obstacleCount": count,
        "kind": kind,
    }
    stage.GetRootLayer().Save()


def main():
    """Generate one native arena or a reproducible mixed-obstacle dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--density", type=float, help="Override the obstacle density in every generated scene")
    parser.add_argument("--kind", choices=("mixed", "forest"), help="Override the obstacle type in every scene")
    parser.add_argument("--count", type=int, default=1)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    if args.count == 1:
        generate(
            args.output,
            seed=args.seed,
            density=0.03 if args.density is None else args.density,
            kind=args.kind or "mixed",
        )
    else:
        for index in range(args.count):
            kind = args.kind or ("mixed" if index < args.count // 2 else "forest")
            generate(
                args.output / f"scene_{index:03d}.usda",
                seed=args.seed + index,
                density=args.density if args.density is not None else (214 if kind == "mixed" else 81) / 2704,
                kind=kind,
            )
    print(args.output.resolve())


if __name__ == "__main__":
    main()
