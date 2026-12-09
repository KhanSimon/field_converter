"""Reconstruct selected Zarr meshes and verify their metric placement."""

import argparse
import json
import resource
import time

import numpy as np
import torch

from .common import DEFAULT_CONFIG, load_config, quantiles, read_npz, sam_directory, write_json, write_npz
from .dataset import Dataset
from .gather import target_directory
from .mhr_runtime import Meshes, camera_record
from .place import project_camera

STAGES = ("sam_native", "ground", "field_converter", "final")


def validate_meshes(cfg, dataset, meshes, smoke):
    t0 = time.perf_counter()
    reports = []
    mhr_max = roundtrip_max = relative_max = ragged_max = root_max = 0.
    vertex_error_sum = 0.
    vertex_n = 0
    count = 0
    directory = sam_directory(cfg)
    # A consistent sample of edges checks that the transform preserves metric
    # lengths even if the vertex model origin differs from the hip midpoint.
    edges = meshes.faces[::95, :2]
    for clip in cfg["clips"]:
        for frame in clip["audit"]:
            rows = dataset.index(frame=frame)
            rows = rows[dataset.quality.mesh_valid.to_numpy()[rows]]
            if not len(rows):
                continue
            raw = read_npz(directory / f"{frame:06d}.npz")
            source_ids = dataset.observations.detection_id.to_numpy()[rows]
            original_rows = np.searchsorted(raw["detection_id"], source_ids)
            np.testing.assert_array_equal(raw["detection_id"][original_rows], source_ids)
            original = raw["mhr_audit_vertices"][original_rows]
            rel = meshes.relative(rows)
            raw_error = np.linalg.norm(rel.astype(np.float64)-original, axis=-1)
            mhr_max = max(mhr_max, float(raw_error.max()))
            vertex_error_sum += float(raw_error.sum())
            vertex_n += raw_error.size
            offset = dataset.poses["sam_origin_to_hips_camera"].oindex[rows]
            native, _, K = meshes.place_frame(frame, rows, rel, "sam_native")
            native_total = original + raw["pred_cam_t"][original_rows, None, :]
            ragged_max = max(ragged_max, float(np.linalg.norm(native-native_total, axis=-1).max()))
            joints_rel = dataset.poses["joints_3d_relative"].oindex[rows]
            root_offset_here = np.linalg.norm(offset, axis=-1)
            source_lengths = np.linalg.norm(rel[:,edges[:,0]] - rel[:,edges[:,1]], axis=-1)
            below = {}
            for name in STAGES:
                camera, world, _ = meshes.place_frame(frame, rows, rel, name)
                joint_camera = dataset.poses[f"joints_{name}_camera"].oindex[rows]
                good = np.isfinite(camera).all(axis=(1,2))
                if not good.any():
                    continue
                _, R, t = camera_record(dataset.cameras.loc[frame])
                back = world[good] @ R.T + t
                roundtrip_max = max(roundtrip_max, float(np.linalg.norm(back-camera[good], axis=-1).max()))
                world_lengths = np.linalg.norm(world[good][:,edges[:,0]] - world[good][:,edges[:,1]], axis=-1)
                relative_max = max(relative_max, float(np.abs(world_lengths-source_lengths[good]).max()))
                root = dataset.poses[f"root_{name}_camera"].oindex[rows]
                delta = (offset + (camera[:, 0] - rel[:, 0]))[good] - root[good]
                root_max = max(root_max, float(np.linalg.norm(delta, axis=-1).max()))
                np.testing.assert_allclose(joint_camera[good] - root[good,None], joints_rel[good], atol=2e-5, rtol=0)
                np.testing.assert_allclose(project_camera(back, K), project_camera(camera[good], K), atol=1e-5, rtol=0)
                below[name] = int((world[good,:,2].min(axis=1) < -.15).sum())
            reports.append({"frame": frame, "clip": clip["name"], "rows": len(rows),
                            "hips_offset_from_origin_m": quantiles(root_offset_here), "meshes_below_pitch": below})
            count += len(rows)
    passed = count >= 100 and max(mhr_max, relative_max, ragged_max, root_max) < 2e-5 and roundtrip_max < 1e-10
    check = {
        "passed": passed, "observations": count, "max_mhr_error_m": mhr_max,
        "mean_mhr_error_m": vertex_error_sum / max(1, vertex_n), "max_camera_world_roundtrip_m": roundtrip_max,
        "max_edge_length_change_m": relative_max, "max_native_vertex_placement_error_m": ragged_max,
        "max_root_translation_error_m": root_max, "per_frame": reports,
        "elapsed_seconds": time.perf_counter()-t0, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    write_json(cfg["output"] / "metrics" / ("mesh_export_smoke.json" if smoke else "mesh_export_pilot.json"), check)
    if not passed:
        raise RuntimeError(f"Mesh export checks failed: {check}")
    print(json.dumps({key: value for key, value in check.items() if key != "per_frame"}), flush=True)


def save_frame(dataset, meshes, frame, path):
    rows = dataset.index(frame=frame)
    rows = rows[dataset.quality.mesh_valid.to_numpy()[rows]]
    rel = meshes.relative(rows)
    arrays = {}
    for stage in STAGES:
        cam, world, _ = meshes.place_frame(frame, rows, rel, stage)
        arrays[f"vertices_{stage}_camera"] = cam
        arrays[f"vertices_{stage}_world"] = world
    write_npz(path, **arrays, vertices_sam_relative=rel, faces=meshes.faces,
              file_name=np.int64(frame), detection_id=dataset.observations.detection_id.to_numpy()[rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--frame", type=int)
    parser.add_argument("--export-frame")
    args = parser.parse_args()
    cfg = load_config(args.config)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    dataset = Dataset(target_directory(cfg, args.smoke))
    meshes = Meshes(dataset, cfg["sam_model"] / "assets/mhr_model.pt")
    if args.frame is None:
        validate_meshes(cfg, dataset, meshes, args.smoke)
    else:
        if not args.export_frame:
            parser.error("--frame requires --export-frame")
        save_frame(dataset, meshes, args.frame, args.export_frame)
