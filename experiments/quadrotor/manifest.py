# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Record code, asset, checkpoint, and runtime identity for experiment artifacts."""

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import warp as wp


def sha256(path):
    """Hash a file without retaining its contents in memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(path, configuration, *, checkpoint=None, device="cpu", resume=False):
    """Save run identity, including local code that is not committed yet."""
    import torch

    root = Path(__file__).resolve().parents[2]
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
    ).stdout.strip()
    source = {}
    for directory in (root / "newton/_src/quadrotor", root / "experiments/quadrotor"):
        for file in sorted(directory.rglob("*.py")):
            source[str(file.relative_to(root))] = sha256(file)
    source["newton/quadrotor.py"] = sha256(root / "newton/quadrotor.py")
    diff = subprocess.run(
        ["git", "diff", "HEAD", "--", "newton", "pyproject.toml", "uv.lock"], cwd=root, capture_output=True, check=True
    ).stdout
    assets = {}
    scenes = configuration.get("scenes") or ([configuration["scene"]] if configuration.get("scene") else [])
    if scenes:
        from pxr import UsdUtils

        for scene in scenes:
            layers, files, unresolved = UsdUtils.ComputeAllDependencies(scene)
            if unresolved:
                raise ValueError(f"Unresolved USD asset dependencies: {list(unresolved)}")
            for file in sorted({layer.realPath for layer in layers} | set(files)):
                if file not in assets:
                    assets[file] = sha256(file)
    payload = {
        "revision": revision,
        "tracked_diff_sha256": hashlib.sha256(diff).hexdigest(),
        "source_sha256": source,
        "assets_sha256": assets,
        "configuration": configuration,
        "checkpoint": {"path": str(Path(checkpoint).resolve()), "sha256": sha256(checkpoint)} if checkpoint else None,
        "runtime": {
            "python": platform.python_version(),
            "executable": sys.executable,
            "prefix": sys.prefix,
            "warp": wp.__version__,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "device": str(device),
        },
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if resume:
        path = path.with_name("resume-manifest.json")
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)
