"""Validate the Sample and inspect a frame on a local CPU."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .reader import ShardedDataset


def draw_frame(data, frame, rows, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    pitch = json.loads((data.root / "metadata/pitch.json").read_text(encoding="utf-8"))
    length, width = pitch["dimensions_m"]
    roots = data.poses["root_final_world"].oindex[rows]
    passing = data.quality.passes_quality_filter.to_numpy()[rows]
    ball = pd.read_parquet(data.root / "source_annotations/ball_3d.parquet",
                           filters=[("file_name", "==", frame), ("variant", "==", "ball3d_triangulated")])
    ball = ball.dropna(subset=["x_m", "y_m"])

    figure, axis = plt.subplots(figsize=(11, 7), layout="constrained")
    axis.set_facecolor("#edf3ee")
    axis.add_patch(Rectangle((-length / 2, -width / 2), length, width, fill=False, color="#52685c"))
    axis.plot([0, 0], [-width / 2, width / 2], color="#52685c")
    axis.add_patch(Circle((0, 0), 9.15, fill=False, color="#52685c"))
    axis.scatter(roots[passing, 0], roots[passing, 1], color="#125d89", label="Filtre qualité passé")
    axis.scatter(roots[~passing, 0], roots[~passing, 1], facecolors="none", edgecolors="#a74913",
                 label="Autres observations")
    if not ball.empty:
        axis.scatter(ball.x_m, ball.y_m, marker="*", s=125, color="#713260", label="Ballon triangulé")
    axis.set(xlabel="X monde (m)", ylabel="Y monde (m)", title=f"Ekstraklasa-3D · {data.manifest['half_id']} · image {frame}",
             xlim=(-length / 2 - 5, length / 2 + 5), ylim=(-width / 2 - 5, width / 2 + 5), aspect="equal")
    axis.legend(loc="upper right")
    figure.savefig(output, dpi=145)
    plt.close(figure)


def reconstruct(data, frame, rows, asset, output):
    import torch

    from .mhr_runtime import Meshes

    torch.set_num_threads(2)
    valid = data.quality.mesh_valid.to_numpy(dtype=bool)[rows]
    rows = rows[valid][:3]
    if not len(rows):
        raise ValueError(f"No usable MHR parameters on frame {frame}")
    meshes = Meshes(data, asset)
    _, world, _ = meshes.place_frame(frame, rows, meshes.relative(rows), "final")
    if not np.isfinite(world).all():
        raise ValueError("Reconstructed vertices contain non-finite values")
    with output.open("wb") as stream:
        np.savez_compressed(stream, vertices_world=world, faces=meshes.faces, file_name=frame,
                            detection_id=data.observations.detection_id.to_numpy()[rows],
                            match_id=data.manifest["match_id"], half_id=data.manifest["half_id"])
    print(f"{len(rows)} meshes en coordonnées monde · {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poses-root", type=Path, default=Path("poses"))
    parser.add_argument("--mesh-root", type=Path, help="optional companion download directory")
    parser.add_argument("--poses-only", action="store_true", help="read the poses without loading MHR")
    parser.add_argument("--frame", type=int, help="source frame to inspect")
    parser.add_argument("--plot", type=Path, help="save an overhead view as PNG")
    parser.add_argument("--mhr-asset", type=Path, help="matching Meta mhr_model.pt file for CPU reconstruction")
    parser.add_argument("--mesh-output", type=Path, default=Path("meshes.npz"))
    args = parser.parse_args()
    if args.poses_only and args.mhr_asset is not None:
        parser.error("--mhr-asset requires the Mesh parameters component")

    mesh_root = args.mesh_root
    companion = args.poses_root.parent / "mesh_parameters"
    if mesh_root is None and companion.is_dir():
        mesh_root = companion
    sample = ShardedDataset(args.poses_root, load_meshes=not args.poses_only, mesh_root=mesh_root)
    sample.validate(checksums=True, require_meshes=not args.poses_only)
    summary = sample.manifest
    print(f"Intégrité vérifiée · {summary['frames']} images, {summary['observations']} observations, "
          f"{len(sample.shards)} partitions")
    frame = sample.starts[len(sample.shards) // 2] if args.frame is None else args.frame
    data = sample.for_frame(frame)
    rows = data.index(frame=frame)
    joints = data.poses["joints_final_world"].oindex[rows]
    print(f"Image {frame} · BODY25 monde {joints.shape} · MHR {'disponible' if data.meshes is not None else 'absent'}")
    if args.plot is not None:
        draw_frame(data, frame, rows, args.plot)
        print(f"Aperçu terrain · {args.plot}")
    if args.mhr_asset is not None:
        reconstruct(data, frame, rows, args.mhr_asset, args.mesh_output)


if __name__ == "__main__":
    main()
