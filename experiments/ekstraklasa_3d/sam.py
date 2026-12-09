"""Persist body-mode SAM predictions by original video frame and detection ID."""

import argparse
import hashlib
import json
import os
import resource
import signal
import sys
import time
from types import MethodType

import cv2
import numpy as np
import torch

from .common import DEFAULT_CONFIG, claim_cache_entry, clip_bounds, load_config, read_npz, write_json, write_npz
from .video import frames, packet_timestamps

BUNDLE_FIELDS = ("shape_params", "mhr_model_params", "expr_params")
CROP_FIELDS = ("affine_trans", "bbox_center", "bbox_scale", "img_size")
# The original vertices are retained only for an independent MHR audit.
VERTEX_REF = "mhr_audit_vertices"


def ray_condition_on_device(model, batch):
    """Same crop-to-ray calculation as the installed head, with device-local grids."""
    _, _, _, height, width = batch["img"].shape
    device = batch["img"].device
    grid = torch.stack(
        torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="xy"),
        dim=2,
    )[None, None]
    scale = batch["affine_trans"][:, :, None, None, [0, 1], [0, 1]]
    origin = batch["affine_trans"][:, :, None, None, [0, 1], [2, 2]]
    rays = grid / scale - origin / scale
    rays = rays - batch["cam_int"][:, None, None, None, [0, 1], [2, 2]]
    rays = rays / batch["cam_int"][:, None, None, None, [0, 1], [0, 1]]
    return rays.permute(0, 1, 4, 2, 3).to(batch["img"].dtype)


class Estimator:
    def __init__(self, cfg, device):
        sys.path.insert(0, str(cfg["fifa_repo"]))
        from sam_3d_body.sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body
        from sam_3d_body.sam_3d_body.models.heads.mhr_head import MOMENTUM_ENABLED
        from sam_3d_body.sam_3d_body import sam_3d_body_estimator as estimator_module

        if MOMENTUM_ENABLED:
            raise RuntimeError("The historical environment uses the checkpoint's TorchScript MHR asset")
        model, model_cfg = load_sam_3d_body(
            checkpoint_path=str(cfg["sam_model"] / "model.ckpt"),
            mhr_path=str(cfg["sam_model"] / "assets/mhr_model.pt"),
            device=device,
        )
        if device == "cpu":
            # The historical backend hard-codes CUDA in these two call sites.
            move_batch = estimator_module.recursive_to
            estimator_module.recursive_to = lambda data, target: move_batch(data, "cpu" if target == "cuda" else target)
            model.get_ray_condition = MethodType(ray_condition_on_device, model)
        self.estimator = SAM3DBodyEstimator(model, model_cfg)
        self.faces = self.estimator.faces
        self.crop_records = []
        self.crop_seconds = 0.0
        self.forward_seconds = 0.0
        original_transform = self.estimator.transform
        original_inference = model.run_inference

        def record_crop(data):
            start = time.perf_counter()
            result = original_transform(data)
            self.crop_records.append({key: np.asarray(result[key]).copy() for key in CROP_FIELDS})
            self.crop_seconds += time.perf_counter() - start
            return result

        def time_forward(*args, **kwargs):
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            result = original_inference(*args, **kwargs)
            if device == "cuda":
                torch.cuda.synchronize()
            self.forward_seconds += time.perf_counter() - start
            return result

        self.estimator.transform = record_crop
        model.run_inference = time_forward

    def predict(self, rgb, boxes, K):
        self.crop_records.clear()
        preds = self.estimator.process_one_image(
            rgb, bboxes=boxes.copy(), cam_int=torch.as_tensor(K, dtype=torch.float32).reshape(1, 3, 3),
            inference_type="body",
        )
        if len(preds) != len(boxes) or len(self.crop_records) != len(boxes):
            raise RuntimeError("SAM returned a different number of rows than the supplied boxes")
        for prediction, box, crop in zip(preds, boxes, self.crop_records):
            if not np.allclose(prediction["bbox"], box, rtol=0, atol=1e-4):
                raise ValueError("SAM returned a bounding box in a different order")
            prediction.update(crop)
        return preds


def signature(cfg, device):
    files = json.loads((cfg["output"] / "configs/sam_files.json").read_text())
    spec = {name: item["sha256"] for name, item in files.items()}
    spec.update({
        "torch": torch.__version__, "opencv": cv2.__version__, "max_batch": cfg["max_batch"],
        "device": device,
        "mode": "body", "crop": "original_frame_as_rgb", "sam_camera": "Ball3D K at video size",
    })
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    return digest, spec


def predict_frame(estimator, rgb, bbox, K, max_batch, audit):
    actual = np.isfinite(bbox).all(axis=1) & (bbox[:, 2:] > bbox[:, :2]).all(axis=1)
    rows = np.flatnonzero(actual)
    result = {
        "status": np.full(len(bbox), "invalid_bbox", dtype="U32"),
        "sam_inference_success": actual.copy(),
        "pose_valid": np.zeros(len(bbox), bool),
        "mesh_parameters_valid": np.zeros(len(bbox), bool),
        "sam_K": K.astype(np.float32),
    }
    batch_sizes = []
    for group in np.array_split(rows, np.arange(max_batch, len(rows), max_batch)):
        if not len(group):
            continue
        batch_sizes.append(len(group))
        preds = estimator.predict(rgb, bbox[group], K)
        for row, pred in zip(group, preds):
            for key, value in pred.items():
                if value is None or (key == "pred_vertices" and not audit):
                    continue
                value = np.asarray(value)
                if value.dtype.kind not in "fiub":
                    raise TypeError(f"Unexpected SAM dtype for {key}: {value.dtype}")
                field = VERTEX_REF if key == "pred_vertices" else key
                if field not in result:
                    result[field] = np.full((len(bbox), *value.shape),
                                            np.nan if value.dtype.kind == "f" else 0, dtype=value.dtype)
                result[field][row] = value
            result["pose_valid"][row] = (
                np.isfinite(pred["pred_keypoints_3d"]).all() and np.isfinite(pred["pred_keypoints_2d"]).all()
            )
            result["mesh_parameters_valid"][row] = all(np.isfinite(pred[key]).all() for key in BUNDLE_FIELDS)
            result["status"][row] = "ok" if result["pose_valid"][row] else "nonfinite_pose"
    return result, batch_sizes


def walk(cfg, audit_only, clip_name=None, device="cuda"):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("SAM 3D Body requires the allocated CUDA device")
    start = time.perf_counter()
    cv2.setNumThreads(1)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")) if device == "cpu" else 1)
    torch.set_num_interop_threads(1)
    pts = packet_timestamps(cfg)
    inputs = read_npz(cfg["output"] / "predictions/sam_inputs.npz")
    digest, spec = signature(cfg, device)
    output = cfg["output"] / "predictions/sam_raw" / digest
    output.mkdir(parents=True, exist_ok=True)
    job = os.environ.get("SLURM_JOB_ID", "local")
    write_json(output / "provenance.json", {
        "signature": digest, "spec": spec, "match_id": cfg["match_id"], "half_id": cfg["half_id"],
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None, "torch_cuda": torch.version.cuda,
        "torchscript_mhr": True, "python": sys.version.split()[0],
        "note": "The input K and ordered source boxes are checked on every cache hit.",
    })
    estimator = Estimator(cfg, device)
    write_npz(output / "topology.npz", faces=estimator.faces)
    t_loaded = time.perf_counter()
    timings = []
    skipped = 0
    decode_seconds = 0.0
    for clip in cfg["clips"]:
        if clip_name and clip_name != clip["name"]:
            continue
        chosen = set(clip["audit"]) if audit_only else set(range(*clip_bounds(cfg, clip)))
        for span in ([(f, f + 1) for f in sorted(chosen)] if audit_only else [clip_bounds(cfg, clip)]):
            before_decode = time.perf_counter()
            for f, pts_ms, bgr in frames(cfg, *span, pts):
                decode_seconds += time.perf_counter() - before_decode
                path = output / f"{f:06d}.npz"
                lo, hi = np.searchsorted(inputs["file_name"], [f, f + 1])
                ids = inputs["detection_id"][lo:hi]
                bbox = inputs["bbox_source"][lo:hi]
                pos = int(np.searchsorted(inputs["camera_frames"], f))
                K = inputs["K"][pos]
                with claim_cache_entry(path) as needs_inference:
                    audit = f in clip["audit"]
                    if not needs_inference:
                        old = read_npz(path)
                        if (not np.array_equal(old["detection_id"], ids)
                                or not np.array_equal(old["bbox_source"], bbox, equal_nan=True)
                                or not np.array_equal(old["sam_K"], K.astype(np.float32))
                                or int(old["pts_ms"]) != pts_ms):
                            raise ValueError(f"{path}: cached source observations disagree with the inputs")
                        if audit and old["sam_inference_success"].any() and VERTEX_REF not in old:
                            raise ValueError(f"{path}: cached observations lack the original audit vertices")
                        skipped += 1
                    else:
                        t0 = time.perf_counter()
                        crop_before, gpu_before = estimator.crop_seconds, estimator.forward_seconds
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        data, batches = predict_frame(estimator, rgb, bbox, K, cfg["max_batch"], audit)
                        t1 = time.perf_counter()
                        write_npz(path, **data, file_name=np.int64(f), pts_ms=np.int64(pts_ms),
                                  detection_id=ids, bbox_source=bbox)
                        timings.append({
                            "frame": f, "observations": len(ids), "batches": batches,
                            "total_sam_seconds": t1 - t0, "crop_seconds": estimator.crop_seconds - crop_before,
                            "forward_seconds": estimator.forward_seconds - gpu_before,
                            "write_seconds": time.perf_counter() - t1, "bytes": path.stat().st_size,
                        })
                if f % 25 == 0 or audit_only:
                    print(f"{clip['name']} frame {f}: {len(ids)} detections, {len(timings)} new frames", flush=True)
                before_decode = time.perf_counter()
    write_json(cfg["output"] / f"metrics/sam_{job}_{'audit' if audit_only else 'full'}.json", {
        "signature": digest, "clip": clip_name, "cached_frames_read": skipped,
        "elapsed_seconds": time.perf_counter() - start, "model_load_seconds": t_loaded - start,
        "decode_seconds": decode_seconds,
        "peak_vram_bytes": torch.cuda.max_memory_reserved() if device == "cuda" else None,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "frames": timings,
    })
    if audit_only:
        write_json(cfg["output"] / "configs/sam_cache.json", {"signature": digest})


if __name__ == "__main__":
    def on_terminate(signum, _):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, on_terminate)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--clip")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    walk(load_config(args.config), args.audit_only, args.clip, args.device)
