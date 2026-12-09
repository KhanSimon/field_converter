"""Resume exact-configuration SAM frame packets across L40S allocations."""

import argparse
import json
import os
import signal
import time
from pathlib import Path

import torch

from .campaign_config import DEFAULT_CAMPAIGN, chunk_receipt, chunks, completed_chunk, load_campaign, load_deployment, load_prepared, packet_path, valid_cache_chunk
from .campaign_recovery import exists, retry_io
from .common import ROOT, read_npz, sha256, write_json
from .sam_campaign import audited_spec, infer_frame, inference_spec, memory, open_cache, prepare_estimator, setup_cuda, verify_assets, verify_packet
from .video import frames, packet_timestamps


def check_inputs(cfg, deployment_path=None):
    root = cfg["output"]
    prepared = retry_io(load_prepared, cfg)
    selected = retry_io(load_deployment, cfg, deployment_path)
    paths = ("predictions/sam_inputs.npz", "configs/sam_files.json", "metrics/video_packet_pts.csv")
    for filename in paths:
        if retry_io(sha256, root/filename) != prepared["prepared_sha256"][filename]:
            raise ValueError(f"Prepared inference input changed: {filename}")
    spec = selected["spec"]
    if spec.get("schema_version") == 3:
        frozen = json.loads((root/paths[1]).read_text())
        expected = {
            "inference_seed": cfg["seed"], "image_size": [cfg["width"], cfg["height"]],
            "input_sha256": prepared["prepared_sha256"][paths[0]], "pts_sha256": prepared["prepared_sha256"][paths[2]],
            "inference_driver_sha256": sha256(ROOT/"experiments/ekstraklasa_3d/sam_campaign.py"),
            "assets": {key: item["sha256"] for key, item in frozen.items()},
            "gpu_model": "NVIDIA L40S", "max_batch": 12, "precision_policy": "checkpoint_bfloat16_mixed",
        }
        if any(spec[key] != value for key, value in expected.items()):
            raise ValueError("Frozen software, source inputs or numerical settings differ from the audited deployment")
    return prepared, selected


def run(cfg):
    requested_stop = False

    def request_stop(*_):
        nonlocal requested_stop
        requested_stop = True

    for signum in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, request_stop)
    launch = time.perf_counter()
    root = cfg["output"]
    prepared, selected = check_inputs(cfg)
    cap = selected["cap"]
    inputs = retry_io(read_npz, root/"predictions/sam_inputs.npz")
    pts = retry_io(packet_timestamps, cfg)
    setup_cuda()
    retry_io(verify_assets, cfg)
    if selected["spec"].get("schema_version") == 3:
        torch.manual_seed(cfg["seed"])
        spec = retry_io(audited_spec, cfg, cap, prepared)
    else:
        spec = retry_io(inference_spec, cfg, cap)
    if spec != selected["spec"]:
        raise ValueError("This allocation differs from the benchmark-validated SAM configuration")
    cache = retry_io(open_cache, cfg, spec)
    if cache.name != selected["signature"]:
        raise ValueError("Deployment cache signature mismatch")

    info = {"slurm_job": os.environ.get("SLURM_JOB_ID", "local"),
            "slurm_restart": int(os.environ.get("SLURM_RESTART_COUNT", "0")),
            "signature": cache.name, "batch_cap": cap, "completed_chunks": 0, "chunks_reused": 0,
            "frames_computed": 0, "observations_computed": 0, "valid_poses_computed": 0,
            "committed_frames_reused": 0, "model_loading_seconds": 0.0, "state": "running"}
    report = root / "metrics" / f"sam_{info['slurm_job']}_{info['slurm_restart']}.json"

    def checkpoint():
        retry_io(write_json, report, {**info, **memory(), "elapsed_seconds": time.perf_counter()-launch})

    estimator = None
    try:
        for index, (begin, end) in enumerate(chunks(cfg)):
            if requested_stop:
                break
            entry = chunk_receipt(prepared, cache.name, index, begin, end)
            if valid_cache_chunk(cfg, cache, index, begin, end, entry):
                info["completed_chunks"] += 1
                info["chunks_reused"] += 1
                continue
            first = begin
            for frame in range(begin, end):
                path = packet_path(cfg, cache, frame)
                if requested_stop or not exists(path):
                    break
                retry_io(verify_packet, path, frame, int(pts[frame]), inputs)
                first += 1
                info["committed_frames_reused"] += 1
            if requested_stop:
                break
            if first < end:
                if estimator is None:
                    estimator, info["model_loading_seconds"] = prepare_estimator(cfg)
                    retry_io(open_cache, cfg, spec, estimator.faces)
                for frame, timestamp, bgr in frames(cfg, first, end, pts):
                    if requested_stop:
                        break
                    result = infer_frame(cfg, estimator, cache, inputs, frame, timestamp, bgr, cap)
                    if result is None:
                        info["committed_frames_reused"] += 1
                    else:
                        info["frames_computed"] += 1
                        info["observations_computed"] += result["observations"]
                        info["valid_poses_computed"] += result["success"]
                    first = frame + 1
            if first == end:
                retry_io(write_json, completed_chunk(cache, index), entry)
                info["completed_chunks"] += 1
                checkpoint()
                print(f"Committed SAM chunk {index}: frames {begin}–{end-1}", flush=True)
        done = info["completed_chunks"] == len(chunks(cfg))
        info["state"] = "completed" if done else "interrupted"
    except Exception as error:
        info.update(state="failed", diagnostic=f"{type(error).__name__}: {error}")
        try:
            checkpoint()
        except Exception as log_error:
            print(f"Could not persist the last progress report: {log_error}", flush=True)
        raise
    checkpoint()
    return 0 if done else 75


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument("--check-deployment", type=Path)
    args = parser.parse_args()
    cfg = load_campaign(args.config)
    if args.check_deployment:
        _, selected = check_inputs(cfg, args.check_deployment)
        print(f"CPU deployment validation passed: {selected['signature']}", flush=True)
    else:
        raise SystemExit(run(cfg))
