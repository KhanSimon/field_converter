"""Run one independent L40S numeric comparison in an isolated process."""

import argparse
import gc
import json
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch

from .benchmark_l40s import reconstruct_audit
from .campaign_config import DEFAULT_CAMPAIGN, load_campaign, load_prepared, packet_path
from .common import clip_bounds, read_npz, write_json
from .sam_campaign import audited_spec, infer_frame, open_cache, prepare_estimator, setup_cuda, verify_assets
from .video import frames, packet_timestamps


def tensor_dtypes(value):
    if torch.is_tensor(value):
        return {str(value.dtype)}
    if isinstance(value, dict):
        value = value.values()
    elif not isinstance(value, (tuple, list)):
        return set()
    return set().union(*(tensor_dtypes(item) for item in value))


def full_precision_context(cfg, enabled):
    if not enabled:
        return nullcontext()
    import sys

    sys.path.insert(0, str(cfg["fifa_repo"]))
    from sam_3d_body.sam_3d_body import build_models

    model_class = build_models.SAM3DBody

    def initialize(model_cfg):
        # Disable the constructor's BF16 conversion before checkpoint loading.
        model_cfg.defrost()
        model_cfg.TRAIN.USE_FP16 = False
        model_cfg.freeze()
        return model_class(model_cfg)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return patch.object(build_models, "SAM3DBody", initialize)


def run(cfg, plan_path, label):
    setup_cuda()
    torch.manual_seed(cfg["seed"])
    plan = json.loads(plan_path.read_text())
    directory = plan_path.parent / label
    directory.mkdir(exist_ok=True)
    fp32 = label == "l40s_fp32"
    cap = 6 if label == "l40s_batch6" else 12
    prepared = load_prepared(cfg)
    if label == "l40s_a":
        verify_assets(cfg)
    inputs = read_npz(cfg["output"]/"predictions/sam_inputs.npz")
    pts = packet_timestamps(cfg)
    with full_precision_context(cfg, fp32):
        estimator, load_seconds = prepare_estimator(cfg)
    spec = audited_spec(cfg, cap, prepared)
    if fp32:
        spec["precision_policy"] = "fp32_tf32_disabled"
    model = estimator.estimator.model
    dtype_set = str(model.backbone_dtype)
    if dtype_set != ("torch.float32" if fp32 else "torch.bfloat16"):
        raise ValueError(f"{label}: unexpected backbone dtype {dtype_set}")
    precision = {
        "backbone_dtype": dtype_set,
        "checkpoint_use_fp16": bool(model.cfg.TRAIN.USE_FP16),
        "checkpoint_fp16_type": model.cfg.TRAIN.get("FP16_TYPE", None),
        "backbone_parameters": dict(Counter(str(p.dtype) for p in model.backbone.parameters())),
        "head_parameters": dict(Counter(str(p.dtype) for p in model.head_pose.parameters())),
        "native_bf16_available": torch.cuda.is_bf16_supported(including_emulation=False),
        "observed": {},
        "attention_modules": sorted({m.__class__.__name__ for m in model.backbone.modules()
                                     if "attention" in m.__class__.__name__.lower()}),
    }

    def observe(name):
        def hook(_, xy, result):
            precision["observed"][name] = {
                "inputs": sorted(tensor_dtypes(xy)), "outputs": sorted(tensor_dtypes(result)),
                "cuda_autocast": torch.is_autocast_enabled("cuda"),
            }
        return hook

    handles = [module.register_forward_hook(observe(name))
               for name, module in (("backbone", model.backbone), ("head_pose", model.head_pose))]
    cache_cfg = dict(cfg, output=directory)
    cache = open_cache(cache_cfg, spec, estimator.faces)
    audits = set(plan["mesh_frames"]) if label == "l40s_a" else set()
    timings = []
    dense = None
    start = time.perf_counter()
    try:
        for clip in plan["clips"]:
            for frame, ms, image in frames(cfg, *clip_bounds(cfg, clip), pts):
                result = infer_frame(cfg, estimator, cache, inputs, frame, ms, image, cap, audit=frame in audits)
                if result is not None:
                    timings.append(result)
                if handles and timings:
                    for handle in handles:
                        handle.remove()
                    handles.clear()
        if label == "l40s_a" and plan["dense_probe_frame"] not in {row["frame"] for row in timings}:
            frame = plan["dense_probe_frame"]
            f, ms, image = next(frames(cfg, frame, frame+1, pts))
            infer_frame(cfg, estimator, cache, inputs, f, ms, image, cap)
            packet = read_npz(packet_path(cfg, cache, frame))
            dense = {"frame": frame, "source_observations": len(packet["detection_id"]),
                     "valid_poses": int(packet["pose_valid"].sum())}
    except (RuntimeError, ValueError, ImportError) as error:
        if not fp32:
            raise
        write_json(directory/"receipt.json", {"supported": False, "diagnostic": str(error), "precision": precision})
        return
    duration = time.perf_counter()-start
    del estimator, model
    gc.collect()
    torch.cuda.empty_cache()
    mhr = reconstruct_audit(cfg, cache, sorted(audits)) if audits else None
    write_json(directory/"receipt.json", {
        "supported": True, "cache": str(cache), "spec": spec, "precision": precision, "load_seconds": load_seconds,
        "seconds": duration, "frames_measured": len(timings), "observations_measured": sum(x["success"] for x in timings),
        "observations_wall_s": sum(x["success"] for x in timings)/duration, "mhr_roundtrip": mhr,
        "dense_probe": dense,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--variant", choices=("l40s_a", "l40s_b", "l40s_batch6", "l40s_fp32"), required=True)
    args = parser.parse_args()
    run(load_campaign(args.config), args.plan, args.variant)
