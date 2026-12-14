#!/usr/bin/env python3
"""Copy the satellite calibration and ordered meshes from the ground YAML."""

import argparse
import shutil
from pathlib import Path

import yaml


def prepare(config_file: Path, output: Path) -> None:
    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    params = config["foundationpose_stereo_tracker_multi_node"]["ros__parameters"]
    meshes = [Path(path) for path in params["tracked_mesh_paths"]]
    calibration = Path(params["caminfo_path"])
    if not meshes:
        raise ValueError("tracked_mesh_paths must contain at least one mesh")
    if not calibration.is_file():
        raise FileNotFoundError(calibration)
    if output.exists():
        raise FileExistsError(f"asset output already exists: {output}")
    (output / "meshes").mkdir(parents=True)
    shutil.copy2(calibration, output / "calibration.txt")
    relative_meshes = []
    for index, mesh in enumerate(meshes):
        if not mesh.is_file():
            raise FileNotFoundError(mesh)
        destination = output / "meshes" / str(index)
        shutil.copytree(mesh.parent, destination, symlinks=False)
        if not (destination / mesh.name).is_file():
            raise RuntimeError(f"failed to copy mesh: {mesh}")
        relative_meshes.append(f"meshes/{index}/{mesh.name}")
    (output / "mesh_manifest.txt").write_text("\n".join(relative_meshes) + "\n", encoding="utf-8")
    print(f"Prepared calibration and {len(meshes)} ordered meshes from {config_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    prepare(arguments.config.resolve(), arguments.output.resolve())
