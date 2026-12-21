# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Native capsule contacts for a spherical vehicle's linear swept volume."""

import numpy as np
import warp as wp

from newton import CollisionPipeline, Mesh, ModelBuilder
from newton.math import quat_between_vectors_robust


@wp.kernel(enable_backward=False)
def update_sweeps(
    previous: wp.array2d[float],
    current: wp.array2d[float],
    radius: float,
    bodies: wp.array[int],
    shapes: wp.array[int],
    poses: wp.array[wp.transform],
    scales: wp.array[wp.vec3],
    collision_radii: wp.array[float],
):
    i = wp.tid()
    start = wp.vec3(previous[i, 0], previous[i, 1], previous[i, 2])
    end = wp.vec3(current[i, 0], current[i, 1], current[i, 2])
    rotation = wp.quat_identity()
    half_height = float(0.0)
    center = wp.vec3(0.0, 0.0, -10000.0)
    if wp.isfinite(start) and wp.isfinite(end):
        center = (start + end) * 0.5
        half_height = wp.length(end - start) * 0.5
        if half_height > 1.0e-7:
            rotation = quat_between_vectors_robust(wp.vec3(0.0, 0.0, 1.0), wp.normalize(end - start))
    poses[bodies[i]] = wp.transform(center, rotation)
    scales[shapes[i]] = wp.vec3(radius, half_height, 0.0)
    collision_radii[shapes[i]] = radius + half_height


@wp.kernel(enable_backward=False)
def collect_contacts(
    count: wp.array[int],
    shape0: wp.array[int],
    shape1: wp.array[int],
    environments: wp.array[int],
    output: wp.array[int],
):
    i = wp.tid()
    if i < count[0]:
        for side in range(2):
            shape = shape0[i]
            if side == 1:
                shape = shape1[i]
            if shape >= 0:
                environment = environments[shape]
                if environment >= 0:
                    wp.atomic_max(output, environment, 1)


class SceneCollisions:
    """Share static scene worlds while explicitly excluding agent-agent contacts.

    Each vehicle's straight-line swept sphere is a native capsule. Newton owns
    broad phase, narrow phase and contact generation. Contacts terminate flight;
    this class does not apply a physical contact response.
    """

    def __init__(self, scenes, count, *, radius, device):
        builder = ModelBuilder()
        bodies, shapes = [0] * count, [0] * count
        pairs = []
        for world, scene in enumerate(scenes):
            builder.begin_world()
            first = builder.shape_count
            if isinstance(scene, ModelBuilder):
                builder.add_builder(scene)
            else:
                scene.add_to_builder(builder)
            static = range(first, builder.shape_count)
            for shape in static:
                source = builder.shape_source[shape]
                if isinstance(source, Mesh):
                    # A navigation hit is an intersection from either side.
                    # Newton culls back faces, so author both face windings in
                    # the query model, including zero-thickness USD walls.
                    triangles = np.asarray(source.indices).reshape(-1, 3)
                    indices = np.concatenate((triangles, triangles[:, ::-1])).reshape(-1)
                    builder.shape_source[shape] = Mesh(source.vertices, indices, compute_inertia=False)
            for i in range(world, count, len(scenes)):
                bodies[i] = builder.add_body()
                shapes[i] = builder.add_shape_capsule(
                    bodies[i],
                    radius=radius,
                    half_height=0.0,
                    cfg=builder.ShapeConfig(density=0.0, is_visible=False, gap=0.0),
                )
                pairs.extend((shape, shapes[i]) for shape in static)
            builder.end_world()
        builder.shape_gap = [0.0] * builder.shape_count
        self.model = builder.finalize(device=device)
        self.state = self.model.state()
        self.bodies = wp.array(bodies, dtype=int, device=device)
        self.shapes = wp.array(shapes, dtype=int, device=device)
        environments = [-1] * self.model.shape_count
        for i, shape in enumerate(shapes):
            environments[shape] = i
        self.environments = wp.array(environments, dtype=int, device=device)
        self.pipeline = CollisionPipeline(
            self.model,
            broad_phase="explicit",
            shape_pairs_filtered=wp.array(pairs, dtype=wp.vec2i, device=device),
            rigid_contact_max=max(256, count * 32),
            max_triangle_pairs=max(4096, count * 128),
            requires_grad=False,
        )
        self.contacts = self.pipeline.contacts()
        self.output = wp.zeros(count, dtype=int, device=device)
        self.count = count

    @classmethod
    def from_bounds(cls, bounds, count, *, radius, device):
        """Build native box walls just outside the task's axis-aligned bounds."""
        low, high = np.asarray(bounds, dtype=np.float32)
        center, half = (low + high) * 0.5, (high - low) * 0.5
        room = ModelBuilder()
        for axis in range(3):
            for side in range(2):
                position, extent = center.copy(), half.copy()
                position[axis] = low[axis] - 0.05 if side == 0 else high[axis] + 0.05
                extent[axis] = 0.05
                room.add_shape_box(
                    -1,
                    xform=wp.transform(position, wp.quat_identity()),
                    hx=float(extent[0]),
                    hy=float(extent[1]),
                    hz=float(extent[2]),
                    cfg=room.ShapeConfig(density=0.0, is_visible=False, gap=0.0),
                )
        return cls([room], count, radius=radius, device=device)

    def detect(self, previous, current, radius):
        """Return collision flags from native contacts with the swept capsules."""
        wp.launch(
            update_sweeps,
            self.count,
            inputs=[
                wp.from_torch(previous.detach().contiguous()),
                wp.from_torch(current.detach().contiguous()),
                radius,
                self.bodies,
                self.shapes,
            ],
            outputs=[self.state.body_q, self.model.shape_scale, self.model.shape_collision_radius],
            device=self.model.device,
        )
        self.pipeline.collide(self.state, self.contacts)
        self.output.zero_()
        wp.launch(
            collect_contacts,
            self.contacts.rigid_contact_max,
            inputs=[
                self.contacts.rigid_contact_count,
                self.contacts.rigid_contact_shape0,
                self.contacts.rigid_contact_shape1,
                self.environments,
            ],
            outputs=[self.output],
            device=self.model.device,
        )
        return wp.to_torch(self.output, requires_grad=False).bool()
