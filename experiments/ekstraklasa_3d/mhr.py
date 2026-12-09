"""Load compact MHR parameters and reconstruct original SAM vertices without SAM."""

import argparse
import hashlib
import json
import resource
import time

import numpy as np
import torch

from .common import DEFAULT_CONFIG, load_config, read_npz, sam_directory, write_json
from .mhr_runtime import FACES, FIELDS, TOLERANCE_M, VERTICES, Reconstructor


def verify(cfg, device):
    start = time.perf_counter()
    torch.set_num_threads(1)
    directory = sam_directory(cfg)
    faces = read_npz(directory / "topology.npz")["faces"]
    if faces.shape != (FACES, 3) or faces.min() < 0 or faces.max() >= VERTICES:
        raise ValueError("Unexpected MHR topology")
    model = Reconstructor(cfg["sam_model"] / "assets/mhr_model.pt", device)
    errors = []
    per_frame = []
    reconstruction_seconds = 0.
    load_seconds = time.perf_counter() - start
    for clip in cfg["clips"]:
        for frame in clip["audit"]:
            data = read_npz(directory / f"{frame:06d}.npz")
            valid = data["mesh_parameters_valid"] & np.isfinite(data["mhr_audit_vertices"]).all(axis=(1, 2))
            if not valid.any():
                continue
            t0 = time.perf_counter()
            reconstructed = model({key: data[key][valid] for key in FIELDS})
            reconstruction_seconds += time.perf_counter() - t0
            reference = data["mhr_audit_vertices"][valid]
            if reconstructed.shape != reference.shape or reconstructed.shape[1:] != (VERTICES, 3):
                raise ValueError("Reconstructed vertices do not match the saved layout")
            delta = np.linalg.norm(reconstructed.astype(np.float64) - reference, axis=-1)
            errors.append(delta)
            per_frame.append({"clip": clip["name"], "file_name": frame,
                              "detection_id": data["detection_id"][valid].tolist(),
                              "max_error_m": float(delta.max())})
    if not errors:
        raise ValueError("No MHR reference vertices were found")
    error = np.concatenate(errors)
    passed = len(error) >= 100 and np.isfinite(error).all() and error.max() <= TOLERANCE_M
    report = {
        "passed": bool(passed), "observations": len(error), "vertices_per_mesh": VERTICES,
        "triangles": FACES, "face_sha256": hashlib.sha256(faces.astype("<i8").tobytes()).hexdigest(),
        "mean_per_vertex_error_m": float(error.mean()), "max_per_vertex_error_m": float(error.max()),
        "p95_per_vertex_error_m": float(np.quantile(error, .95)), "tolerance_m": TOLERANCE_M,
        "precision": str(reference.dtype), "mhr_device": device, "coordinates": "SAM relative (x, -y, -z) in metres",
        "parameters": list(FIELDS), "asset": str(cfg["sam_model"] / "assets/mhr_model.pt"),
        "asset_sha256": json.loads((cfg["output"] / "configs/sam_files.json").read_text())["mhr_asset"]["sha256"],
        "model_load_seconds": load_seconds, "reconstruction_seconds": reconstruction_seconds,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "per_frame": per_frame,
    }
    write_json(cfg["output"] / "metrics/mhr_roundtrip.json", report)
    print(json.dumps({key: val for key, val in report.items() if key != "per_frame"}), flush=True)
    if not passed:
        raise RuntimeError("The saved MHR parameters did not pass the pilot round trip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    verify(load_config(args.config), args.device)
