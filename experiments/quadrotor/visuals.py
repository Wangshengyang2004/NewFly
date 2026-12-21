# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Attach native USD display meshes without altering flight or sensor geometry."""

from pathlib import Path

import warp as wp

from newton import Mesh, ModelBuilder, ShapeFlags


class DroneVisuals:
    """Load native USD material variants once and attach massless body shapes."""

    def __init__(self, path=None):
        from pxr import Usd, UsdGeom

        self.path = (
            Path(path)
            if path
            else (Path(__file__).resolve().parents[2] / "newton/examples/assets/quadrotor/mini_quadrotor/asset.usdc")
        )
        if self.path.suffix.lower() not in (".usd", ".usda", ".usdc"):
            raise ValueError("Drone display assets must be native USD")
        self.variants = []
        for color in ("red", "green", "blue", "orange"):
            stage = Usd.Stage.Open(str(self.path))
            if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z or UsdGeom.GetStageMetersPerUnit(stage) != 1.0:
                raise ValueError("Drone USD must use metre units and Z up")
            root = stage.GetDefaultPrim()
            arm_length = root.GetCustomDataByKey("quadrotor:armLength")
            if not arm_length or arm_length <= 0:
                raise ValueError("Drone USD must declare a positive quadrotor:armLength")
            self.arm_length = arm_length
            stage.SetEditTarget(stage.GetSessionLayer())
            variant = root.GetVariantSet("color")
            if variant and color in variant.GetVariantNames():
                variant.SetVariantSelection(color)
            source = ModelBuilder()
            source.add_usd(stage, root_path=str(root.GetPath()), skip_mesh_approximation=True)
            if source.body_count or source.particle_count:
                raise ValueError("Drone display assets must contain visual meshes only")
            if not source.shape_count or any(not isinstance(mesh, Mesh) for mesh in source.shape_source):
                raise ValueError("Drone display assets must contain native mesh shapes")
            self.variants.append(source)

    def add_to_body(self, builder, body, *, arm_length, index):
        """Attach material-preserving meshes at the configured physical arm scale."""
        source = self.variants[index % len(self.variants)]
        scale = arm_length / self.arm_length
        cfg = ModelBuilder.ShapeConfig(density=0, has_shape_collision=False, has_particle_collision=False)
        for shape, mesh in enumerate(source.shape_source):
            if not source.shape_flags[shape] & ShapeFlags.VISIBLE:
                continue
            transform = source.shape_transform[shape]
            transform = wp.transform(transform.p * scale, transform.q)
            builder.add_shape_mesh(
                body,
                mesh=mesh,
                xform=transform,
                scale=tuple(value * scale for value in source.shape_scale[shape]),
                cfg=cfg,
                color=source.shape_color[shape],
                opacity=source.shape_opacity[shape],
                label=f"quadrotor_{index}/{source.shape_label[shape].rsplit('/', 1)[-1]}",
            )
