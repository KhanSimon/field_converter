"""Compare 25/50 Hz inference on the historical FIFA validation splits only."""

import argparse
import os
import resource
import time

import numpy as np
import torch

from experiments.root_refinement.common import DATA, TIMELINES, ab_path, cam_to_world, load_npz, mlp_path
from field_converter.training.features import build_frame_features, feature_schema

from .common import DEFAULT_CONFIG, load_config, quantiles, read_npz, sha256, write_json, write_npz
from .refining import (
    FOLDS, HALF, POSE_2D, POSE_3D, Q_GRID, denormalize, full_support, models_for,
    predict_centres, resampled_features, rts,
)


def historical_grid(archive, sequence, name_key, xyz_key, shape):
    sid = list(archive[name_key]).index(sequence)
    keep = archive["seq_id"] == sid
    p, f = archive["person_idx"][keep], archive["frame_idx"][keep]
    out = np.full((*shape, 3), np.nan, dtype=np.float64)
    if np.unique(np.ravel_multi_index((p, f), shape)).size != len(p):
        raise ValueError(f"{sequence}: historical prediction keys contain duplicates")
    out[p, f] = archive[xyz_key][keep]
    return out


def metrics(pred, gt, dt):
    error = np.linalg.norm(pred - gt, axis=-1)
    if not np.isfinite(error).all():
        raise ValueError("Compared methods must share a finite reference population")
    return {"n": len(error), "mean_cm": float(error.mean() * 100),
            **{name + "_cm": val * 100 for name, val in quantiles(error).items()},
            "grid_hz": int(round(1 / dt))}


def run_fold(cfg, fold):
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))
    torch.set_num_interop_threads(1)
    start = time.perf_counter()
    seed = cfg["seed"]
    networks, schema, stats, files = models_for(fold, seed, mlp=False)
    A = load_npz(ab_path(fold, "A", seed, "valid"),
                 ("sequences", "seq_id", "person_idx", "frame_idx", "pred_world", "gt_world"))
    D = load_npz(mlp_path(fold, seed, "valid"),
                 ("seq_names", "seq_id", "person_idx", "frame_idx", "root_pred_m"))
    directory = DATA / fold
    needed = {field.key for field in feature_schema(schema)} | {"valid_mask", "valid_joints", POSE_2D, POSE_3D,
             "boxes_xyxy", "image_size", "K", "R", "t", "k"}
    summaries = []
    output = cfg["output"] / "predictions/fifa_validation" / fold
    for sequence in A["sequences"]:
        print(f"{fold} {sequence}", flush=True)
        path = output / f"{sequence}.npz"
        if path.exists():
            data = read_npz(path)
            summaries.append({"sequence": sequence, "n": len(data["person_idx"]), "native_25_valid": int(data["native_25_valid"])})
            continue
        native50 = load_npz(directory / f"features_normalized/valid/{sequence}.npz", needed)
        init50 = np.load(directory / f"root_init_cam_normalized/valid/{sequence}.npy")
        timeline = load_npz(TIMELINES / f"{sequence}.npz", ("timestamps_s", "reset_mask"))
        times50, resets50 = timeline["timestamps_s"], timeline["reset_mask"].astype(bool)
        if not np.allclose(np.diff(times50), .02, rtol=0, atol=1e-6):
            raise ValueError(f"{sequence}: expected the historical 50 Hz presentation timeline")
        a50 = historical_grid(A, sequence, "sequences", "pred_world", init50.shape[:2])
        gt50 = historical_grid(A, sequence, "sequences", "gt_world", init50.shape[:2])
        d50 = historical_grid(D, sequence, "seq_names", "root_pred_m", init50.shape[:2])
        # Training and archived A use the historical GT in-image and bbox
        # filters. For matched validation all candidate windows obey them.
        valid_old = np.isfinite(a50).all(axis=-1) & np.isfinite(init50).all(axis=-1)
        valid25 = valid_old[:, ::2]
        native25 = {
            field.key: (native50[field.key][:, ::2] if field.per_person else native50[field.key][::2])
            for field in feature_schema(schema)
        }
        native25["valid_joints"] = native50["valid_joints"][:, ::2]
        native25["valid_mask"] = valid25
        resets25 = resets50[::2].copy()
        resets25[1:] |= resets50[1:2*len(resets25)-2:2]
        K, R, t, k = [native50[key][::2].astype(np.float64) for key in ("K", "R", "t", "k")]
        physical = {
            "K": K, "R": R, "t": t, "k": k, "box": native50["boxes_xyxy"][:, ::2],
            POSE_3D: native50[POSE_3D][:, ::2] * stats.std_sam3d_rel + stats.mean_sam3d_rel,
            POSE_2D: native50[POSE_2D][:, ::2] * native50["image_size"],
        }
        x25 = build_frame_features(native25, schema, valid_mask=valid25)
        b_ok = full_support(valid25, resets25)
        x50, dense_valid, dense_resets = resampled_features(
            physical, native25, valid25, resets25, schema, files["stats"], native50["image_size"],
        )
        c_ok = full_support(dense_valid, dense_resets)[:, ::2]
        reference_ok = full_support(valid_old, resets50)[:, ::2]
        d_world = cam_to_world(d50[:, ::2], R[None], t[None])
        d_world[~valid25] = np.nan
        common = b_ok & c_ok & reference_ok & np.isfinite(d_world).all(axis=-1)
        pc, fc = np.nonzero(c_ok)
        c_norm = predict_centres(networks["tcn"], x50, init50, pc, 2 * fc, radius=HALF)
        c_world = np.full_like(d_world, np.nan)
        c_world[pc, fc] = cam_to_world(denormalize(c_norm, stats), R[fc], t[fc])
        p, f = np.nonzero(common)
        b_norm = predict_centres(networks["tcn"], x25, init50[:, ::2], p, f, radius=HALF)
        b_world = cam_to_world(denormalize(b_norm, stats), R[f], t[f])
        result = {
            "person_idx": p, "frame_50hz": f * 2, "native_25_valid": np.int64(valid25.sum()),
            "ground": cam_to_world(denormalize(init50[p, f*2], stats), R[f], t[f]),
            "gt": gt50[p, f * 2], "A": a50[p, f * 2], "B": b_world,
            "C": c_world[p, f], "D": d_world[p, f],
            "E": np.stack([rts(d_world, resets25, q)[p, f] for q in Q_GRID]),
            "F": np.stack([rts(c_world, resets25, q)[p, f] for q in Q_GRID]),
        }
        write_npz(path, **result)
        summaries.append({"sequence": sequence, "n": len(p), "native_25_valid": int(valid25.sum())})
    write_json(cfg["output"] / f"metrics/fifa_{fold}.json", {
        "fold": fold, "seed": seed, "split": "valid", "sequences": summaries,
        "duration_seconds": time.perf_counter() - start, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "files": {key: {"path": str(path), "sha256": sha256(path)} for key, path in files.items()},
        "historical_predictions": {str(path): sha256(path) for path in
                                   (ab_path(fold, "A", seed, "valid"), mlp_path(fold, seed, "valid"))},
    })


def aggregate(cfg):
    fold_data = {}
    for fold in FOLDS:
        paths = sorted((cfg["output"] / "predictions/fifa_validation" / fold).glob("*.npz"))
        if not paths or not (cfg["output"] / f"metrics/fifa_{fold}.json").exists():
            raise FileNotFoundError(f"Incomplete FIFA fold: {fold}")
        records = [read_npz(path) for path in paths]
        fold_data[fold] = {
            key: np.concatenate([r[key] for r in records], axis=1 if key in ("E", "F") else 0)
            for key in ("gt", "ground", "A", "B", "C", "D", "E", "F")
        }
    scores, choices = {}, {}
    for method in ("ground", "A", "B", "C", "D", "E", "F"):
        if method in ("E", "F"):
            grid = []
            for index, q in enumerate(Q_GRID):
                values = {fold: metrics(d[method][index], d["gt"], .04) for fold, d in fold_data.items()}
                grid.append({"q": q, "mean_cm": float(np.mean([v["mean_cm"] for v in values.values()])), "folds": values})
            choice = min(grid, key=lambda row: row["mean_cm"])
            choices[method] = {"q": choice["q"], "r": .01, "support_radius_s": .8, "grid": grid}
            scores[method] = choice["folds"]
        else:
            scores[method] = {fold: metrics(d[method], d["gt"], .04) for fold, d in fold_data.items()}
    macro = {method: float(np.mean([s["mean_cm"] for s in by_fold.values()])) for method, by_fold in scores.items()}
    best = min(("B", "C", "D", "E", "F"), key=macro.get)
    deploy_fold = min(FOLDS, key=lambda fold: scores[best][fold]["mean_cm"])
    report = {"split": "historical FIFA validation only", "phase_50hz": 0, "scores": scores,
              "validation_macro_cm": macro, "rts_selection": choices,
              "deployment": {"method": best, "fold": deploy_fold, "seed": cfg["seed"],
                             "rts": choices[best]["q"] if best in choices else None,
                             "fallback": min(("D", "E"), key=macro.get),
                             "fallback_q": choices["E"]["q"]},
              "selection": "Minimize validation mean of fold means on common centres; deploy the same variant from the fold with the lowest validation error."}
    write_json(cfg["output"] / "metrics/temporal_adaptation.json", report)
    print(report["validation_macro_cm"], report["deployment"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--fold", choices=FOLDS)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.fold:
        run_fold(cfg, args.fold)
    else:
        aggregate(cfg)
