# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Static navigation scenes loaded through Newton's native USD importer."""

import math
from pathlib import Path

import numpy as np
import warp as wp

from newton import Mesh, ModelBuilder, ShapeFlags
from newton.sensors import SensorCamera


class Scene:
    """Retain native static USD shapes and their exact collision triangles."""

    def __init__(self, path):
        from pxr import Usd

        self.path = Path(path).resolve()
        if self.path.suffix.lower() not in (".usd", ".usda", ".usdc"):
            raise ValueError("Navigation scenes must be USD assets (.usd, .usda or .usdc)")
        self.builder = ModelBuilder()
        stage = Usd.Stage.Open(str(self.path))
        root = stage.GetDefaultPrim()
        self.builder.add_usd(stage, root_path=str(root.GetPath()) if root else "/", skip_mesh_approximation=True)
        if self.builder.body_count or self.builder.particle_count:
            raise ValueError("Navigation scenes must be static, without simulated bodies or particles")
        vertices, indices = [], []
        count = 0
        for index, source in enumerate(self.builder.shape_source):
            if not self.builder.shape_flags[index] & ShapeFlags.COLLIDE_SHAPES:
                continue
            if not isinstance(source, Mesh):
                raise ValueError("Navigation collision shapes must be triangle meshes authored in USD")
            transform = self.builder.shape_transform[index]
            rotation = np.asarray(wp.quat_to_matrix(transform.q)).reshape(3, 3)
            points = np.asarray(source.vertices) * np.asarray(self.builder.shape_scale[index])
            points = points @ rotation.T + np.asarray(transform.p)
            vertices.append(points.astype(np.float32))
            indices.append(np.asarray(source.indices, dtype=np.int32).reshape(-1) + count)
            count += len(points)
        if not vertices:
            raise ValueError("Navigation USD must contain static triangle meshes with CollisionAPI")
        self.vertices = np.concatenate(vertices)
        self.indices = np.concatenate(indices)
        self.bounds = np.stack((self.vertices.min(axis=0), self.vertices.max(axis=0)))

    def add_to_builder(self, builder):
        """Add imported Newton shapes with their authored visual materials."""
        builder.add_builder(self.builder)


@wp.kernel
def camera_poses(state: wp.array2d[float], output: wp.array[wp.transform]):
    i = wp.tid()
    # Camera +X points body -Y, +Y points body +Z and -Z points body +X.
    rotation = wp.quat_from_matrix(wp.mat33(0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0))
    pose = wp.transform(
        wp.vec3(state[i, 0], state[i, 1], state[i, 2]),
        wp.normalize(wp.quat(state[i, 4], state[i, 5], state[i, 6], state[i, 3])),
    )
    output[i] = pose * wp.transform(wp.vec3(0.1, 0.0, 0.0), rotation)


@wp.kernel
def closest_points(meshes: wp.array[wp.uint64], samples: int, positions: wp.array2d[float], output: wp.array[wp.vec3]):
    i = wp.tid()
    mesh = meshes[(i // samples) % meshes.shape[0]]
    point = wp.vec3(positions[i, 0], positions[i, 1], positions[i, 2])
    query = wp.mesh_query_point_no_sign(mesh, point, 1000.0)
    if query.result:
        output[i] = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
    else:
        output[i] = point + wp.vec3(1000.0, 0.0, 0.0)


class SceneSensors:
    """Native static scene sensing, independent of task rewards and episode memory."""

    def __init__(self, scene, count, *, device, high_resolution, resolution=None):
        # Independent vehicles must not see viewer avatars or each other.
        builder = ModelBuilder()
        scenes = [scene] if isinstance(scene, Scene) else scene
        for geometry in scenes:
            builder.begin_world()
            geometry.add_to_builder(builder)
            builder.end_world()
        self.model = builder.finalize(device=device)
        self.camera_state = self.model.state()
        self.sensor = SensorCamera(self.model)
        # Nearby rays from one view share geometry instead of interleaving independent worlds.
        self.sensor.default_render_config = SensorCamera.RenderConfig(render_order=SensorCamera.RenderOrder.TILED)
        self.height, self.width = (480, 640) if high_resolution else (48, 64)
        if resolution is not None:
            self.height, self.width = resolution
        vfov = 2 * math.atan(self.height / self.width)  # 90 degree horizontal FOV.
        self.rays = self.sensor.compute_camera_rays_pinhole(
            self.width, self.height, camera_fov=vfov, device=self.model.device
        )
        self.transforms = wp.empty(count, dtype=wp.transform, device=self.model.device)
        self.depth = self.sensor.allocate_image_depth_forward(count, self.width, self.height)
        self.worlds = wp.array(np.arange(count) % len(scenes), dtype=int, device=self.model.device)
        self.meshes = [
            wp.Mesh(
                wp.array(geometry.vertices, dtype=wp.vec3, device=self.model.device),
                wp.array(geometry.indices, dtype=int, device=self.model.device),
            )
            for geometry in scenes
        ]
        self.mesh_ids = wp.array([mesh.id for mesh in self.meshes], dtype=wp.uint64, device=self.model.device)
        self.scenes = scenes
        self.collisions = None
        self.count = count

    def swept_collisions(self, previous, current, radius):
        """Check a sphere swept along the line between consecutive control positions.

        Newton CollisionPipeline generates capsule contacts for crossings and grazes. The path
        is linear between supplied positions; this does not resolve contacts or
        reconstruct the curved trajectory within a physics substep.
        """
        if previous.shape != (self.count, 3) or current.shape != (self.count, 3):
            raise ValueError("Swept collision positions must have shape [num_envs, 3]")
        if self.collisions is None:
            from .collision import SceneCollisions  # noqa: PLC0415

            self.collisions = SceneCollisions(self.scenes, self.count, radius=radius, device=self.model.device)
        return self.collisions.detect(previous, current, radius)

    def collision_points(self, positions):
        """Query closest static collision geometry for supplied world positions."""
        if positions.shape[0] != self.count or positions.shape[-1] != 3:
            raise ValueError("Collision positions must have shape [num_envs, ..., 3]")
        points = wp.empty(positions.numel() // 3, dtype=wp.vec3, device=self.model.device)
        wp.launch(
            closest_points,
            points.size,
            inputs=[
                self.mesh_ids,
                positions.numel() // (3 * self.count),
                wp.from_torch(positions.detach().reshape(-1, 3).contiguous()),
            ],
            outputs=[points],
            device=self.model.device,
        )
        return wp.to_torch(points, requires_grad=False).reshape(positions.shape)

    def depth_image(self, state, *, indices=None):
        """Render selected rows in their original worlds; full-batch output reuses sensor storage."""
        count = self.count if indices is None else indices.numel()
        transforms, depth, worlds = self.transforms, self.depth, self.worlds
        if indices is not None:
            state = state.index_select(0, indices)
            transforms = wp.empty(count, dtype=wp.transform, device=self.model.device)
            depth = self.sensor.allocate_image_depth_forward(count, self.width, self.height)
            selected_worlds = wp.to_torch(self.worlds, requires_grad=False).index_select(0, indices)
            worlds = wp.from_torch(selected_worlds)
        wp.launch(
            camera_poses,
            count,
            inputs=[wp.from_torch(state.detach().contiguous())],
            outputs=[transforms],
            device=self.model.device,
        )
        self.sensor.update(self.camera_state, transforms, self.rays, forward_depth_image=depth, world_indices=worlds)
        return wp.to_torch(depth, requires_grad=False).unsqueeze(1)
