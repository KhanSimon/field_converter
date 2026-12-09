"""Shared SAM cache contract and measured frame inference for L40S jobs."""

import contextlib
import hashlib
import importlib.metadata
import io
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .campaign_config import packet_path
from .campaign_recovery import claim, retry_io, write_packet
from .common import ROOT, read_npz, sha256, write_json, write_npz
from .provenance import signatures
from .sam import Estimator, VERTEX_REF, predict_frame


def setup_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the pilot Python environment")
    device = torch.cuda.get_device_properties(0)
    if "L40S" not in device.name:
        raise RuntimeError(f"This run requires an allocated L40S; queried {device.name}")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    return device


def inference_spec(cfg, cap):
    manifest = json.loads((cfg["output"] / "configs/sam_files.json").read_text())
    for name in ("sam.py", "video.py"):
        current = sha256(ROOT / "experiments/ekstraklasa_3d" / name)
        if current != manifest[name]["sha256"]:
            raise ValueError(f"Code differs from the frozen SAM input manifest: {name}")
    props = torch.cuda.get_device_properties(0)
    return {
        "schema_version": 2, "match_id": cfg["match_id"], "half_id": cfg["half_id"],
        "assets": {name: v["sha256"] for name, v in manifest.items()},
        "gpu_model": props.name, "gpu_compute_capability": [props.major, props.minor],
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, timeout=10,
        ).splitlines()[0].strip(),
        "torch": torch.__version__, "torchvision": importlib.metadata.version("torchvision"),
        "opencv": cv2.__version__, "torch_cuda": torch.version.cuda, "python": sys.version.split()[0],
        "max_batch": cap, "mode": "body", "crop": "original_frame_as_rgb",
        "image_size": [cfg["width"], cfg["height"]], "sam_camera": "Ball3D K at video size",
        "flash_sdp": torch.backends.cuda.flash_sdp_enabled(),
        "mem_efficient_sdp": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "cublas_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def verify_assets(cfg):
    frozen = json.loads((cfg["output"] / "configs/sam_files.json").read_text())
    verified = signatures(cfg)
    if {key: item["sha256"] for key, item in verified.items()} != {
        key: item["sha256"] for key, item in frozen.items()
    }:
        raise ValueError("The original SAM input or model differs from its frozen fingerprint")


def audited_spec(cfg, cap, prepared):
    """Keep homogeneous production packets separate from historical benchmark packets."""
    spec = inference_spec(cfg, cap)
    spec.update(schema_version=3, precision_policy="checkpoint_bfloat16_mixed",
                inference_seed=cfg["seed"], autocast=False,
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                input_sha256=prepared["prepared_sha256"]["predictions/sam_inputs.npz"],
                pts_sha256=prepared["prepared_sha256"]["metrics/video_packet_pts.csv"],
                inference_driver_sha256=sha256(Path(__file__)))
    return spec


def open_cache(cfg, spec, faces=None):
    signature = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    directory = cfg["output"] / "predictions/sam_raw" / signature
    directory.mkdir(parents=True, exist_ok=True)
    prov = directory / "provenance.json"
    if prov.exists():
        if json.loads(prov.read_text())["spec"] != spec:
            raise ValueError(f"Cache provenance has changed: {directory}")
    else:
        write_json(prov, {"signature": signature, "spec": spec})
    if faces is not None:
        topology = directory / "topology.npz"
        if topology.is_file():
            np.testing.assert_array_equal(read_npz(topology)["faces"], faces)
        else:
            write_npz(topology, faces=faces)
    return directory


def frame_inputs(inputs, frame):
    lo, hi = np.searchsorted(inputs["file_name"], [frame, frame + 1])
    pos = np.searchsorted(inputs["camera_frames"], frame)
    if pos == len(inputs["camera_frames"]) or inputs["camera_frames"][pos] != frame:
        raise ValueError(f"No staged camera for frame {frame}")
    return inputs["detection_id"][lo:hi], inputs["bbox_source"][lo:hi], inputs["K"][pos]


def verify_packet(path, frame, timestamp, inputs, *, audit=False):
    ids, bbox, K = frame_inputs(inputs, frame)
    with np.load(path, allow_pickle=False) as p:
        if (int(p["file_name"]) != frame or int(p["pts_ms"]) != timestamp
                or not np.array_equal(p["detection_id"], ids)
                or not np.array_equal(p["bbox_source"], bbox, equal_nan=True)
                or not np.array_equal(p["sam_K"], K.astype(np.float32))):
            raise ValueError(f"Cache packet differs from the frozen frame inputs: {path}")
        status = p["status"]
        if len(status) != len(ids):
            raise ValueError(f"Cache packet row count differs: {path}")
        if audit and VERTEX_REF not in p and p["sam_inference_success"].any():
            raise ValueError(f"Missing audit vertices: {path}")
        return status


def prepare_estimator(cfg, *, profile=False):
    start = time.perf_counter()
    estimator = Estimator(cfg, "cuda")
    if profile:
        # Keep the pilot forward path intact and add timing events on its CUDA stream.
        run = estimator.estimator.model.run_inference
        estimator.cuda_event_seconds = 0.0

        def timed(*args, **kwargs):
            begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            begin.record()
            value = run(*args, **kwargs)
            end.record()
            end.synchronize()
            estimator.cuda_event_seconds += begin.elapsed_time(end)/1000
            return value

        estimator.estimator.model.run_inference = timed
    return estimator, time.perf_counter()-start


def infer_frame(cfg, estimator, directory, inputs, frame, timestamp, bgr, cap, *, audit=False):
    path = packet_path(cfg, directory, frame)
    ids, bbox, K = frame_inputs(inputs, frame)
    clock = time.perf_counter()
    with claim(path) as needs_compute:
        if not needs_compute:
            retry_io(verify_packet, path, frame, timestamp, inputs, audit=audit)
            return None
        claimed = time.perf_counter()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        crop, forward = estimator.crop_seconds, estimator.forward_seconds
        device_before = getattr(estimator, "cuda_event_seconds", None)
        with contextlib.redirect_stdout(io.StringIO()):
            data, groups = predict_frame(estimator, rgb, bbox, K, cap, audit)
        done = time.perf_counter()
        write_packet(path, **data, file_name=np.int64(frame), pts_ms=np.int64(timestamp),
                     detection_id=ids, bbox_source=bbox)
        return {
            "frame": int(frame), "observations": len(ids), "success": int(data["pose_valid"].sum()),
            "batches": groups, "lease_seconds": claimed-clock, "sam_seconds": done-claimed,
            "crop_seconds": estimator.crop_seconds-crop, "forward_wall_seconds": estimator.forward_seconds-forward,
            "cuda_event_seconds": estimator.cuda_event_seconds-device_before if device_before is not None else None,
            "write_seconds": time.perf_counter()-done, "bytes": retry_io(path.stat).st_size,
        }


def memory():
    return {
        "reserved_vram_bytes": torch.cuda.max_memory_reserved(),
        "allocated_vram_bytes": torch.cuda.max_memory_allocated() if hasattr(torch.cuda, "max_memory_allocated") else None,
        "rss_peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
