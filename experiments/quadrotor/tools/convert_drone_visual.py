# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Prepare a four-color mini-quadrotor USD asset offline with Blender.

Only this preparation command reads GLB files. Playback imports the resulting
USD directly through Newton. Source attribution and license notices accompany
the converted asset; see CITATION.md.
"""

import argparse
import hashlib
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path


def export_geometry(args):
    """Run inside Blender, baking source geometry into the Newton body frame."""
    import bpy  # noqa: PLC0415
    from mathutils import Matrix, Vector  # noqa: PLC0415

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.import_scene.gltf(filepath=str(args.source))
    hubs = [
        bpy.data.objects[name].matrix_world.translation.copy()
        for name in (
            "Front Left Rotation parent",
            "Front Right rotation parent",
            "Rear Left rotation parent",
            "Rear Right rotation parent",
        )
    ]
    center = sum(hubs, Vector()) / 4
    forward = (hubs[0] + hubs[1] - hubs[2] - hubs[3]).normalized()
    left = hubs[0] + hubs[2] - hubs[1] - hubs[3]
    left = (left - forward * left.dot(forward)).normalized()
    up = forward.cross(left).normalized()
    if up.z < 0:
        raise ValueError("Source rotor frame is inverted")
    basis = Matrix((forward, left, up))
    radius = sum((basis @ (hub - center)).xy.length for hub in hubs) / 4
    scale = args.arm_length / radius
    transform = Matrix.Scale(scale, 4) @ basis.to_4x4() @ Matrix.Translation(-center)
    meshes = [obj for obj in bpy.data.objects if obj.type == "MESH"]
    transforms = {obj.name: transform @ obj.matrix_world for obj in meshes}
    for obj in meshes:
        obj.parent = None
        obj.data.transform(transforms[obj.name])
        obj.matrix_world = Matrix.Identity(4)
    for obj in list(bpy.data.objects):
        if obj.type != "MESH":
            bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.wm.usd_export(
        filepath=str(args.output),
        selected_objects_only=True,
        export_animation=False,
        export_cameras=False,
        export_lights=False,
        export_normals=True,
        export_materials=True,
        generate_preview_surface=True,
        generate_materialx_network=False,
        root_prim_path="/Quadrotor",
        convert_orientation=False,
        meters_per_unit=1.0,
        triangulate_meshes=True,
    )
    args.output.with_suffix(".conversion.json").write_text(
        json.dumps(
            {
                "blender_version": bpy.app.version_string,
                "arm_length_m": args.arm_length,
                "source_rotor_center": list(center),
                "source_rotor_radius": radius,
                "source_to_body": [list(row) for row in transform],
                "rotor_centers_body_m": [list(transform @ hub) for hub in hubs],
                "mesh_count": len(meshes),
            },
            indent=2,
        )
        + "\n"
    )


def glb_document(path):
    """Read material metadata for source attribution and exact color variants."""
    blob = path.read_bytes()
    length, kind = struct.unpack_from("<II", blob, 12)
    if kind != 0x4E4F534A:
        raise ValueError("Expected a glTF JSON chunk")
    return json.loads(blob[20 : 20 + length])


def main():
    """Convert geometry once and author native USD material color variants."""
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Red source GLB; sibling color variants must exist")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm-length", type=float, default=0.075)
    parser.add_argument("--blender", default="blender")
    parser.add_argument("--blender-export", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.source, args.output = args.source.resolve(), args.output.resolve()
    if args.blender_export:
        export_geometry(args)
        return
    if args.output.exists():
        parser.error("Output exists; choose a new asset path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            args.blender,
            "--background",
            "--factory-startup",
            "--python",
            str(Path(__file__).resolve()),
            "--",
            "--source",
            str(args.source),
            "--output",
            str(args.output),
            "--arm-length",
            str(args.arm_length),
            "--blender-export",
        ],
        check=True,
    )

    from pxr import Gf, Usd, UsdGeom, UsdShade

    stage = Usd.Stage.Open(str(args.output))
    root = stage.GetPrimAtPath("/Quadrotor")
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root.SetCustomDataByKey("quadrotor:armLength", args.arm_length)
    root.SetCustomDataByKey("quadrotor:forwardAxis", "+X")
    root.SetCustomDataByKey("quadrotor:leftAxis", "+Y")
    root.SetDocumentation("Visual mesh adapted from VisFly; source notices are in README.md and ASSET_LICENSE.txt.")
    tint_shaders = []
    for prim in stage.Traverse():
        shader = UsdShade.Shader(prim)
        if shader and shader.GetIdAttr().Get() == "UsdPreviewSurface":
            color = shader.GetInput("diffuseColor").Get()
            if color is not None and color[0] > 0.3 and color[0] > 3 * color[1]:
                tint_shaders.append(shader)
    if len(tint_shaders) != 4:
        raise ValueError(f"Expected four colored guards, found {len(tint_shaders)}")
    variants = root.GetVariantSets().AddVariantSet("color")
    sources = {}
    for color in ("red", "green", "blue", "orange"):
        path = args.source.with_name(args.source.name.replace("_red.glb", f"_{color}.glb"))
        document = glb_document(path)
        material = next(item for item in document["materials"] if item["name"] == "Material.001")
        rgb = material["pbrMetallicRoughness"]["baseColorFactor"][:3]
        sources[color] = {
            "filename": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "guard_rgb": rgb,
        }
        variants.AddVariant(color)
        variants.SetVariantSelection(color)
        with variants.GetVariantEditContext():
            for shader in tint_shaders:
                shader.GetInput("diffuseColor").Set(Gf.Vec3f(*rgb))
    variants.SetVariantSelection("red")
    stage.GetRootLayer().Save()
    metadata_path = args.output.with_suffix(".conversion.json")
    metadata = json.loads(metadata_path.read_text())
    metadata.update(sources=sources, body_axes={"forward": "+X", "left": "+Y", "up": "+Z"})
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    shutil.copyfile(args.source.parent.parent / "LICENSE.txt", args.output.parent / "ASSET_LICENSE.txt")
    print(f"Converted {metadata['mesh_count']} meshes into native USD: {args.output}")


if __name__ == "__main__":
    main()
