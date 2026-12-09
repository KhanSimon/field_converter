"""Export Ekstraklasa-3D Parquet/Zarr partitions."""

import argparse
import ast
import hashlib
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import zarr
from numcodecs import Blosc

from .common import DEFAULT_CONFIG, KEY, load_config, quantiles, read_npz, sam_directory, sha256, write_json
from .gather import read_ball, target_directory, working_directory, world_definition, write_table
from .reader import BUNDLE, Dataset, key_digest, validate
from .video import packet_timestamps

MHR_FIELDS = BUNDLE + ("pred_pose_raw", "global_rot", "body_pose_params", "hand_pose_params",
                       "scale_params", "pred_joint_coords", "pred_global_rots")
BODY25_NAMES = (
    "nose","neck","right_shoulder","right_elbow","right_wrist","left_shoulder",
    "left_elbow","left_wrist","mid_hip","right_hip","right_knee","right_ankle",
    "left_hip","left_knee","left_ankle","right_eye","left_eye","right_ear",
    "left_ear","left_big_toe","left_small_toe","left_heel","right_big_toe","right_small_toe","right_heel",
)


def write_zarr(path, arrays, digest):
    root = zarr.open_group(str(path), mode="w")
    root.attrs["observation_key_sha256"] = digest
    for name, array in arrays.items():
        root.create_dataset(name, data=array, chunks=(min(len(array), 256), *array.shape[1:]),
                            compressor=Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE))
    zarr.consolidate_metadata(str(path))


def compose_quality(rows, raw, placed, selected, report):
    quality = rows[["obs_index", *KEY, "suspected_id_switch", "suspected_duplicate", "suspected_false_detection",
                    "tracklet_boundary", "historical_association_split"]].copy()
    quality["source_detection_available"] = True
    quality["sam_status"] = raw["status"][selected]
    for key in ("sam_inference_success", "pose_valid", "mesh_parameters_valid"):
        quality[key] = raw[key][selected]
    quality["camera_valid"] = True  # assigned only after the scene-wide calibration audit
    quality["mesh_valid"] = quality.mesh_parameters_valid & quality.pose_valid & bool(report["passed"])
    for key in ("geometric_initialization_valid", "field_converter_prediction_valid", "prediction_final_valid",
                "full_temporal_context", "tcn_prediction_valid", "below_pitch_joint", "positive_depth_final",
                "refinement_method", "rts_changes_root"):
        quality[key] = placed[key][selected]
    for key in ("sam_native", "ground", "field_converter", "final"):
        quality[f"reprojection_{key}_px"] = placed[f"joints_{key}_reproj_px"][selected]
    quality["root_final_speed_mps"] = placed["root_final_speed_mps"][selected]
    quality["rapid_root_displacement"] = quality.root_final_speed_mps > 20
    quality["passes_quality_filter"] = (
        quality.mesh_valid & quality.prediction_final_valid & quality.camera_valid & quality.full_temporal_context
        & ~quality.suspected_id_switch & ~quality.suspected_duplicate & ~quality.suspected_false_detection
        & ~quality.below_pitch_joint & (quality.reprojection_final_px <= 15)
    )
    return quality


def export(cfg, smoke):
    t0 = time.perf_counter()
    working = working_directory(cfg, smoke)
    target = target_directory(cfg, smoke)
    if (target / "manifest.json").is_file():
        validate(target, checksums=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    root = cfg["output"]
    params = cfg.get("mhr_audit") or json.loads((root / "metrics/mhr_roundtrip.json").read_text())
    fc_report = json.loads((working / "field_converter.json").read_text())
    raw, placed = [read_npz(working / name) for name in ("joined.npz", "placed.npz")]
    if not all(np.array_equal(raw[key], placed[key]) for key in KEY):
        raise ValueError("Placement results do not align with the raw observations")
    tracked = pd.read_parquet(working / "tracklets.parquet")
    if not all(np.array_equal(raw[key], tracked[key]) for key in KEY):
        raise ValueError("Tracking rows do not align with the stored tensors")
    selected = np.flatnonzero(raw["central"])
    rows = tracked.iloc[selected].reset_index(drop=True).copy()
    rows["obs_index"] = np.arange(len(rows), dtype=np.int64)
    rows["match_id"], rows["half_id"] = cfg["match_id"], cfg["half_id"]
    digest = key_digest(rows.file_name, rows.detection_id)
    quality = compose_quality(rows, raw, placed, selected, params)
    pts = packet_timestamps(cfg)
    ids = np.unique(rows.file_name)
    camera_rows = np.searchsorted(raw["camera_frames"], ids)
    frame_table = pd.DataFrame({
        "file_name": ids, "pts_ms": pts[ids], "timestamp_seconds": pts[ids]/1000,
        "width": cfg["width"], "height": cfg["height"],
        "clip": rows.groupby("file_name", sort=True)["clip"].first().to_numpy(),
        "video": cfg["video_name"], "camera_index": np.arange(len(ids)),
    })
    cameras = {"file_name": ids}
    for key in ("K", "R", "t", "k", "R_source", "t_source_m"):
        cameras[key] = raw[key][camera_rows].reshape(len(ids), -1).tolist()
    centre, Q = world_definition()
    hom = pd.read_csv(cfg.get("homography_path", cfg["source"] / "hom_smooth.csv")).set_index("frame_index")
    H = hom.loc[ids, [f"h{i}" for i in range(9)]].to_numpy().reshape(-1, 3, 3)
    inverse_size = np.diag([cfg["calibration_size"][0]/cfg["width"], cfg["calibration_size"][1]/cfg["height"], 1])
    metric_plane = np.array([[.1,0.,-centre[0]],[0.,-.1,centre[1]],[0.,0.,1.]])
    cameras["homography_image_to_world_ground"] = (metric_plane @ H @ inverse_size).reshape(len(ids),9).tolist()
    b2d, b3d = read_ball(cfg, ids)
    arrays = {key: value[selected] for key, value in placed.items()
              if key.startswith(("root_", "joints_", "sam_origin_to_hips", "valid_joint_mask"))}
    for key in ("bbox", "focal_length", "pred_keypoints_2d", "pred_keypoints_3d", "pred_cam_t",
                "affine_trans", "bbox_center", "bbox_scale", "img_size"):
        arrays[key] = raw[key][selected]
    arrays.update(obs_index=rows.obs_index.to_numpy(), file_name=rows.file_name.to_numpy(),
                  detection_id=rows.detection_id.to_numpy())
    mhr_arrays = {key: raw[key][selected] for key in (*MHR_FIELDS,)}
    mhr_arrays.update(obs_index=arrays["obs_index"], file_name=arrays["file_name"], detection_id=arrays["detection_id"])
    tracklet_index = pd.read_parquet(cfg.get("tracklet_index_path", cfg["tracking"] / "tracklet_index.parquet"))
    tracklet_index = tracklet_index[tracklet_index.tracklet_id.isin(rows.tracklet_id)].copy()
    events = pd.read_parquet(working / "review_events.parquet")
    metadata_file = cfg["fifa_repo"] / "sam_3d_body/sam_3d_body/metadata/mhr70.py"
    module = ast.parse(metadata_file.read_text())
    mhr_names = next(ast.literal_eval(node.value) for node in module.body if isinstance(node, ast.Assign)
                     and any(isinstance(name, ast.Name) and name.id == "mhr_names" for name in node.targets))
    if len(mhr_names) != 70:
        raise ValueError("Unexpected MHR joint metadata")

    manifest = {
        "schema_version": 1, "match_id": cfg["match_id"], "half_id": cfg["half_id"],
        "scope": cfg.get("dataset_scope", "nine_original_frames" if smoke else "three_central_clips"),
        "human_annotations": "automatic_pseudo_annotations", "fps": cfg["fps"], "frames": len(ids),
        "observations": len(rows), "observation_key": ["match_id", "half_id", *KEY],
        "observation_key_sha256": digest, "chunks_observations": 256, "sam_signature": sam_directory(cfg).name,
        "mhr_asset_sha256": params["asset_sha256"], "mhr_topology_sha256": params["face_sha256"],
        "field_converter": fc_report["selected_method"],
        "source_detection_sha256": json.loads((root / "metrics/data_inventory.json").read_text())["annotations_sha256"],
        "source_video_sha256": json.loads((root / "configs/sam_files.json").read_text())["video"]["sha256"],
    }
    if "chunk_index" in cfg:
        manifest.update(chunk_index=cfg["chunk_index"], first_frame=int(ids[0]), stop_frame=int(ids[-1])+1,
                        first_observation=cfg["first_observation"], field_converter_checkpoints=fc_report["checkpoint_hashes"])
    source_metadata = {
        "source_rotation": Q.tolist(), "source_center_m": centre.tolist(), "dimensions_m": [105,68],
        "source_definition": "Ball3D calibration coordinate system, Z down; origin near the pitch template corner.",
        "world_definition": "Approximately pitch centred, +X towards the goal at greater source x, near touchline at negative Y, Z up.",
        "calibration_to_world": "X_world = diag(1,-1,-1) @ (X_calibration_m - centre_source_m)",
        "ball_to_world": "[x_dm/10 - 57.58, 39.08 - y_dm/10, z_up_dm/10]",
        "centre_origin": "Initial stationary Ball3D ball observation, checked on manual pitch mark references.",
        "ball_timing": "The original frame labels are preserved. The triangulated ball can exhibit a local one-frame discrepancy relative to the broadcast; see the pilot timing audit.",
    }
    valid_exports = {
        "frames": len(ids), "source_detections": len(rows), "tracklets": int(rows.loc[rows.tracklet_id >= 0, "tracklet_id"].nunique()),
        "sam_status": quality.sam_status.value_counts().to_dict(),
        "methods": quality.refinement_method.value_counts().to_dict(),
        "ball_triangulated_rows": int(b3d.variant.eq("ball3d_triangulated").sum()),
        "max_people": int(rows.groupby("file_name").size().max()),
        "frames_above_22": int((rows.groupby("file_name").size()>22).sum()),
    }
    for key in ("sam_inference_success", "pose_valid", "mesh_valid", "geometric_initialization_valid",
                "field_converter_prediction_valid", "prediction_final_valid", "full_temporal_context",
                "tcn_prediction_valid", "below_pitch_joint", "passes_quality_filter",
                "suspected_id_switch", "suspected_duplicate", "suspected_false_detection", "historical_association_split",
                "rapid_root_displacement"):
        valid_exports[key] = int(quality[key].sum())
    valid_exports["final_coverage"] = valid_exports["prediction_final_valid"] / len(rows)
    valid_exports["sam_failure"] = len(rows)-valid_exports["sam_inference_success"]
    valid_exports["final_failure"] = len(rows)-valid_exports["prediction_final_valid"]
    valid_exports["fallback_from_tcn"] = int(quality.refinement_method.isin(("mlp","mlp_rts","ground_only")).sum())
    valid_exports["reprojection_final_px"] = quantiles(quality.reprojection_final_px)
    with TemporaryDirectory(prefix="ek3d_export_", dir=root) as temporary:
        building = Path(temporary) / "dataset"
        building.mkdir()
        for name, table in (
            ("frames", frame_table), ("cameras/broadcast", pd.DataFrame(cameras)), ("source_annotations/ball_2d", b2d),
            ("source_annotations/ball_3d", b3d), ("players/observations", rows),
            ("players/tracklet_index", tracklet_index), ("players/quality", quality),
            ("players/review_events", events),
        ):
            write_table(building / f"{name}.parquet", table)
        write_zarr(building / "players/poses.zarr", arrays, digest)
        write_zarr(building / "meshes/mhr_parameters.zarr", mhr_arrays, digest)
        faces = read_npz(sam_directory(cfg) / "topology.npz")["faces"]
        if hashlib.sha256(faces.astype("<i8").tobytes()).hexdigest() != params["face_sha256"]:
            raise ValueError("Cache topology differs from the verified MHR reconstruction")
        np.save(building / "meshes/faces.npy", faces)
        write_json(building / "metadata/pitch.json", source_metadata)
        write_json(building / "metadata/joint_schema.json", {
            "BODY25": list(BODY25_NAMES), "MHR70": mhr_names,
            "source": "SAM release MHR70 metadata", "pelvis": "mean of BODY25 joints 9 and 12",
            "coords": "pixel XY or metres; relative BODY25 uses camera axes",
        })
        write_json(building / "metadata/camera_schema.json", {
            "K": "row-major 3x3; full image 1920x1080 pixels",
            "R": "row-major 3x3; proper rotation from exported world to SAM/OpenCV camera",
            "t": "camera translation in metres; X_camera = R @ X_world + t",
            "R_source": "rotation for Ball3D calibration axes; xyz_ball has positive height and requires sign flip",
            "t_source_m": "raw Ball3D camera translation divided by ten",
            "k": "five zero coefficients for source pinhole model; distortion uncalibrated",
            "homography_image_to_world_ground": "row-major 3x3; map full-resolution homogeneous pixel to exported plane coordinates, in metres; divide by the third component",
        })
        write_json(building / "metadata/annotation_schema.json", {
            "quality_mask": "finite pose and validated MHR parameters, positive depth, full TCN support, no residual association, duplicate or false-detection alert, no joint below -0.15m, self-reprojection <=15px",
            "mesh": "mhr_model_params is the 204-component MHR input after scale & hand decoding. Pass it together with shape_params and expr_params to the signed TorchScript asset.",
            "mask_semantics": "Finiteness and audit heuristics. The model exposes no per-joint confidence and tracklet IDs are automatic.",
            "poses": {key: {"shape": list(val.shape[1:]), "dtype": str(val.dtype)} for key, val in arrays.items()},
            "phase": "All exported rows are real central 25Hz observations. Interpolated features are transient.",
        })
        write_json(building / "metadata/match.json", {"match_id": cfg["match_id"], "half_id": cfg["half_id"],
                                                     "broadcast": True, "clips": cfg["clips"]})
        half = "première" if cfg["half_id"] == "half_1" else "deuxième"
        (building / "README.md").write_text(
            "# Ekstraklasa-3D · export local\n\n"
            f"Legia Warszawa – Piast Gliwice, {half} mi-temps. Les poses et meshes humains "
            "sont des pseudo-annotations. Les tracklets automatiques sont auxiliaires.\n\n"
            "La paire de colonnes file_name et detection_id indexe les observations du match "
            "et de la mi-temps inscrits au manifeste. Les tableaux Parquet et tenseurs Zarr "
            "sont liés par obs_index. Le masque passes_quality_filter dans players/quality.parquet "
            "sélectionne les observations sans recopier les tenseurs.\n\n"
            "Les champs monde utilisent des mètres et une hauteur positive. Le ballon conserve "
            "les index Ball3D avec l'incertitude locale de synchronisation indiquée dans l'audit. "
            "Les paramètres MHR requièrent l'asset TorchScript de l'empreinte du manifeste.\n\n"
            "Utiliser le lecteur Dataset et les commandes de reconstruction du module "
            "experiments.ekstraklasa_3d. La vidéo et les visuels sont conservés comme artefacts "
            "internes. [Source Ball3D](https://github.com/lukaszgrad/ball3d/blob/main/DATA.md) · "
            "[SAM 3D Body](https://github.com/facebookresearch/sam-3d-body)\n"
        )
        write_json(building / "statistics.json", valid_exports)
        manifest["files"] = {str(f.relative_to(building)): sha256(f) for f in sorted(building.rglob("*")) if f.is_file()}
        write_json(building / "manifest.json", manifest)
        validate(building, checksums=False)
        if target.is_dir():
            target.rmdir()  # BeeGFS rename requires an absent destination. Only remove an empty placeholder.
        building.replace(target)
    write_json(working / "export.json", {"seconds": time.perf_counter()-t0, "bytes": sum(
        path.stat().st_size for path in target.rglob("*") if path.is_file()), "statistics": valid_exports})
    print(json.dumps(valid_exports), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--frame", type=int)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.validate or args.frame is not None:
        data = validate(target_directory(cfg, args.smoke), checksums=args.validate)
        if args.frame is not None:
            rows = data.index(frame=args.frame)
            print(data.observations.iloc[rows][["obs_index", *KEY, "tracklet_id"]].to_string(index=False))
        else:
            print(f"{len(data.frames)} frames, {len(data.observations)} observations, checksums verified.")
    else:
        export(cfg, args.smoke)
