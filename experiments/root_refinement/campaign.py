"""Per-fold validation selection, then locked evaluation on historical keys."""
from __future__ import annotations

import json
import time

import numpy as np

from .common import DATA, FOLDS, MLP, OUT, ROOT, SEEDS, ab_path, load_npz, mlp_path, row_lookup, sha256, write_csv, write_json, write_npz
from .data import load_labels, load_observations
from .metrics import evaluate_sequence, summarize
from .optimize import run_sequence
from .selection import filtered, freeze_selection, require_frozen, select_validation

# The first five deterministic entries and the raw learned models form the
# principal table. All full-trajectory alternatives remain explicitly separate.
DETERMINISTIC = {
    "G0": ("G0", "identity"), "D1": ("G0", "gaussian"), "D2": ("G0", "rts_local"),
    "D3": ("D3", "identity"), "D4": ("D3", "gaussian"), "D6": ("D3", "rts_local"),
    "D1_offline": ("G0", "gaussian_full"), "D2_offline": ("G0", "rts_full"), "D2_causal": ("G0", "kalman"),
    "D4_offline": ("D3", "gaussian_full"), "D6_offline": ("D3", "rts_full"),
    "D5_SMARTpost": ("D3", "smart_mad_gaussian"), "D3_before_fallback": ("D3_raw", "identity"),
    "C0": ("C0", "identity"), "C1": ("C0", "gaussian"), "C2": ("C0", "rts_local"), "C3": ("C3", "identity")}
LEARNED = {"": "identity", "_Gaussian": "gaussian", "_RTS": "rts_local", "_RTSoffline": "rts_full"}


def build_root_cache(fold, split, workers):
    if split == "test":
        require_frozen(fold)
    path = OUT / "predictions" / fold / f"{split}_source_roots.npz"
    keys = load_npz(OUT / "evaluation_keys" / f"{fold}_{split}.npz")
    if path.exists():
        a = load_npz(path)
        assert a["config_sha256"].item() == sha256(ROOT / "configs/root_refinement/controlled_50hz.json")
        assert a["methods_sha256"].item() == sha256(ROOT / "experiments/root_refinement/methods.py")
        assert a["smart_secondary_sha256"].item() == sha256(ROOT / "experiments/root_refinement/smart_reference.py")
        return a, keys
    blocks, profiles, audits = [], [], []
    for sid, name in enumerate(keys["sequences"]):
        sequence = str(name)
        start = time.perf_counter()
        obs = load_observations(fold, split, sequence)
        loading = time.perf_counter()-start
        optimized = run_sequence(obs, fold, split, workers=workers)
        from .smart_reference import run_sequence as run_smart_sequence
        smart = run_smart_sequence(obs, fold, split)
        person, frame = np.nonzero(obs.valid)
        blocks.append({"seq_id": np.full(len(person), sid, np.int32), "person_idx": person.astype(np.int32),
                       "frame_idx": frame.astype(np.int32), "timestamps_s": obs.timestamps[frame],
                       "reset_mask": obs.resets[frame], "G0": obs.root_world[person, frame],
                       "D3": optimized["root_world"][person, frame], "D3_raw": optimized["raw_root_world"][person, frame],
                       "C0": smart["C0"][person, frame], "C3": smart["C3"][person, frame], "smart_fallback": smart["fallback"][person, frame],
                       **{k: optimized[k][person, frame] for k in ("fallback", "nit", "nfev", "converged", "loss_before", "loss_after", "reason")}})
        fields = ("sam3d_orientation_sign", "sam3d_convention_fixed", "sam3d_orientation_mpjpe_keep", "sam3d_orientation_mpjpe_flip")
        provenance = load_npz(DATA / fold / "features_normalized" / split / f"{sequence}.npz", fields)
        audits.append({"fold": fold, "split": split, "sequence": sequence,
                       **{k: v.item() for k, v in provenance.items()},
                       "sam_hip_center_max_m": float(np.max(np.abs(obs.relative_cam[obs.valid][:, [9, 12]].mean(1)))),
                       "native_fps": float(1/np.median(np.diff(obs.timestamps))),
                       "source_observations": len(person), "resets": int(obs.resets.sum())})
        profiles.append({"fold": fold, "split": split, "sequence": sequence, "loading_seconds": loading,
                         "optimization_wall_seconds": float(optimized["seconds"]), "workers": int(optimized["workers"]),
                         "n_optimized": int(optimized["n_observations"]), "fallback_count": int(optimized["fallback"][person, frame].sum()),
                         "converged_count": int(optimized["converged"][person, frame].sum())})
        profiles[-1].update(smart_first_seconds=float(smart["first_seconds"]), smart_total_seconds=float(smart["total_seconds"]),
                            smart_fallback_count=int(smart["fallback"][person, frame].sum()))
    a = {key: np.concatenate([block[key] for block in blocks]) for key in blocks[0]}
    a["evaluation_indices"] = row_lookup(a["seq_id"], a["person_idx"], a["frame_idx"], keys["seq_id"], keys["person_idx"], keys["frame_idx"])
    a["config_sha256"] = np.array(sha256(ROOT / "configs/root_refinement/controlled_50hz.json"))
    a["methods_sha256"] = np.array(sha256(ROOT / "experiments/root_refinement/methods.py"))
    a["smart_secondary_sha256"] = np.array(sha256(ROOT / "experiments/root_refinement/smart_reference.py"))
    write_npz(path, **a)
    write_csv(OUT / "metrics" / f"{fold}_{split}_profiles.csv", profiles)
    write_csv(OUT / "metrics" / f"{fold}_{split}_input_audit.csv", audits)
    return a, keys


def learned_roots(fold, split, method, seed, keys):
    path = mlp_path(fold, seed, split) if method == "L1" else ab_path(fold, method, seed, split)
    a = load_npz(path)
    names = a["seq_names"] if method == "L1" else a["sequences"]
    remap = np.array([list(keys["sequences"]).index(str(name)) for name in names])
    s = remap[a["seq_id"]]
    idx = row_lookup(s, a["person_idx"], a["frame_idx"], keys["seq_id"], keys["person_idx"], keys["frame_idx"])
    root = a["root_world_pred_m" if method == "L1" else "pred_world"][idx].astype(np.float64)
    gt = a["root_world_gt_m" if method == "L1" else "gt_world"][idx].astype(np.float64)
    np.testing.assert_allclose(gt, keys["gt_world"], atol=1e-5, rtol=0)
    assert np.isfinite(root).all()
    if method == "L1":
        for sid, name in enumerate(keys["sequences"]):
            take = np.flatnonzero(keys["seq_id"] == sid)
            original = np.load(DATA / fold / "root_init_cam_normalized" / split / f"{name}.npy", mmap_mode="r")
            np.testing.assert_array_equal(a["root_init_norm"][idx[take]], original[keys["person_idx"][take], keys["frame_idx"][take]])
        run = f"{fold}_final_mlp_mlp_physical_s{seed}"
        state = json.loads((MLP / "states" / f"{run}.json").read_text())
        assert state["status"] == "complete"
        assert state["normalization_stats_sha256"] == sha256(DATA / fold / "features_normalized/normalization_stats.npz")
        checkpoint = MLP / "checkpoints" / run / "best.pt"
        provenance = {"method": "L1", "fold": fold, "split": split, "seed": seed, "checkpoint": str(checkpoint),
                      "checkpoint_sha256": sha256(checkpoint), "predictions": str(path), "predictions_sha256": sha256(path),
                      "maximum_gt_coordinate_difference_m": float(np.max(np.abs(gt-keys["gt_world"]))),
                      "root_initialization_bit_identical": True, "raw": True, "parameters": state["parameters"],
                      "input_dim": state["input_dim"], "recipe": "MLP physical loss, 45 epochs/patience10; differs from A/B recipe"}
        write_json(OUT / "reports" / f"{fold}_{split}_L1_s{seed}_provenance.json", provenance)
    return root


def learned_context(source, keys):
    idx = source["evaluation_indices"]
    return {**{k: keys[k] for k in ("seq_id", "person_idx", "frame_idx")},
            "timestamps_s": source["timestamps_s"][idx], "reset_mask": source["reset_mask"][idx]}


def choose(fold, source, keys, config):
    choices, tables = {}, {}
    evaluation = source["evaluation_indices"]
    for variant, (base, family) in DETERMINISTIC.items():
        choices[variant], tables[variant] = select_validation(source, source[base], keys["gt_world"], evaluation, family, config, split="valid")
        print(f"selected {fold}/{variant}: {choices[variant]}", flush=True)
    context = learned_context(source, keys)
    for method in ("L1", "B", "A"):
        for seed in SEEDS:
            roots = learned_roots(fold, "valid", method, seed, keys)
            for suffix, family in LEARNED.items():
                name = f"{method}{suffix}_s{seed}"
                choices[name], tables[name] = select_validation(context, roots, keys["gt_world"], np.arange(len(roots)), family, config, split="valid")
                print(f"selected {fold}/{name}: {choices[name]}", flush=True)
    return freeze_selection(fold, choices, tables, config)


def materialize_test(fold, source, keys, frozen):
    require_frozen(fold)
    all_roots, runtime = {}, []
    evaluation = source["evaluation_indices"]
    for variant, (base, _) in DETERMINISTIC.items():
        start = time.perf_counter()
        root = filtered(source, source[base], frozen["choices"][variant])[evaluation]
        all_roots[variant] = root
        runtime.append({"fold": fold, "variant": variant, "postprocessing_seconds": time.perf_counter()-start,
                        "n": len(root), "raw_inference_cost": "measured separately in sequence profiles"})
    context = learned_context(source, keys)
    for method in ("L1", "B", "A"):
        for seed in SEEDS:
            roots = learned_roots(fold, "test", method, seed, keys)
            for suffix in LEARNED:
                name = f"{method}{suffix}_s{seed}"
                start = time.perf_counter()
                all_roots[name] = filtered(context, roots, frozen["choices"][name])
                runtime.append({"fold": fold, "variant": name, "postprocessing_seconds": time.perf_counter()-start,
                                "n": len(roots), "raw_inference_cost": "NA: reused historical predictions"})
    write_csv(OUT / "metrics" / f"{fold}_runtime.csv", runtime)
    for variant, root in all_roots.items():
        write_npz(OUT / "predictions" / fold / "test_harmonized" / f"{variant}.npz",
                  root_world=root, valid_mask=np.isfinite(root).all(-1), key_sha256=keys["key_sha256"],
                  seq_id=keys["seq_id"].astype(np.int32), person_idx=keys["person_idx"].astype(np.int32), frame_idx=keys["frame_idx"].astype(np.int32),
                  selection_sha256=np.array(sha256(OUT / "validation" / f"{fold}_selected.json")))
    return all_roots


def evaluate(fold, source, keys, all_roots):
    total_stats = {variant: None for variant in all_roots}
    total_arrays = {variant: {} for variant in all_roots}
    sequence_rows, timing = [], []
    selection_hash = sha256(OUT / "validation" / f"{fold}_selected.json")
    eval_source = source["evaluation_indices"]
    for sid, name in enumerate(keys["sequences"]):
        sequence = str(name)
        rows = np.flatnonzero(keys["seq_id"] == sid)
        person, frame = keys["person_idx"][rows], keys["frame_idx"][rows]
        obs = load_observations(fold, "test", sequence)
        labels = load_labels(fold, "test", sequence)
        local_values = []
        for variant, roots in all_roots.items():
            start = time.perf_counter()
            cache_path = OUT / "metrics/observations" / fold / variant / f"{sequence}.npz"
            stat_path = cache_path.with_suffix(".json")
            if cache_path.exists() and stat_path.exists():
                saved = json.loads(stat_path.read_text())
                assert saved["selection_sha256"] == selection_hash
                assert saved["metrics_sha256"] == sha256(ROOT / "experiments/root_refinement/metrics.py")
                stats, arrays = saved["statistics"], load_npz(cache_path)
            else:
                stats, arrays = evaluate_sequence(obs, labels, person, frame, roots[rows], keys["gt_world"][rows])
                write_npz(cache_path, **arrays)
                write_json(stat_path, {"statistics": stats, "selection_sha256": selection_hash,
                                      "metrics_sha256": sha256(ROOT / "experiments/root_refinement/metrics.py")})
            seq_metrics = summarize(stats, arrays)
            local_values.append(seq_metrics["local_mpjpe_cm"])
            fallback_field = "smart_fallback" if variant.startswith("C") else "fallback"
            sequence_rows.append({"fold": fold, "variant": variant, "sequence": sequence, **seq_metrics,
                                  "fallback_fraction": float(source[fallback_field][eval_source[rows]].mean()) if variant.startswith(("D3", "D4", "D5", "D6", "C")) else 0.})
            if total_stats[variant] is None:
                total_stats[variant] = stats.copy()
            else:
                for key, value in stats.items():
                    if key == "local_invariance_max_m":
                        total_stats[variant][key] = max(total_stats[variant][key], value)
                    else:
                        total_stats[variant][key] += value
            for key, value in arrays.items():
                total_arrays[variant].setdefault(key, []).append(value)
            timing.append({"fold": fold, "variant": variant, "sequence": sequence, "evaluation_seconds": time.perf_counter()-start})
        assert np.ptp(local_values) < 1e-7, (sequence, "Local MPJPE varied", np.ptp(local_values))
        print(f"evaluated {fold}/{sequence}: {len(all_roots)} variants, local spread {np.ptp(local_values):.3g} cm", flush=True)
    results = []
    for variant in all_roots:
        arrays = {key: np.concatenate(value) for key, value in total_arrays[variant].items()}
        row = {"fold": fold, "variant": variant, **summarize(total_stats[variant], arrays)}
        fallback_field = "smart_fallback" if variant.startswith("C") else "fallback"
        row["fallback_fraction"] = float(source[fallback_field][eval_source].mean()) if variant.startswith(("D3", "D4", "D5", "D6", "C")) else 0.
        row["optimizer_converged_fraction"] = float(source["converged"][eval_source].mean()) if variant.startswith(("D3", "D4", "D5", "D6")) else None
        row["optimizer_mean_iterations"] = float(source["nit"][eval_source].mean()) if variant.startswith(("D3", "D4", "D5", "D6")) else None
        results.append(row)
        write_npz(OUT / "metrics/observations" / fold / f"{variant}.npz", **arrays)
    write_csv(OUT / "metrics" / f"{fold}_sequence_metrics.csv", sequence_rows)
    write_csv(OUT / "metrics" / f"{fold}_evaluation_runtime.csv", timing)
    write_json(OUT / "metrics" / f"{fold}_results.json", results)
    write_csv(OUT / "metrics" / f"{fold}_results.csv", results)
    print(f"fold complete: {fold}", flush=True)


def run_fold(fold, workers=4):
    pilot = json.loads((OUT / "validation/pilot.json").read_text())
    assert pilot["status"] == "passed", "Critical pilot gate failed"
    assert pilot["config_sha256"] == sha256(ROOT / "configs/root_refinement/controlled_50hz.json")
    assert pilot["methods_sha256"] == sha256(ROOT / "experiments/root_refinement/methods.py")
    assert pilot["smart_secondary_sha256"] == sha256(ROOT / "experiments/root_refinement/smart_reference.py")
    config = json.loads((ROOT / "configs/root_refinement/controlled_50hz.json").read_text())
    selected_path = OUT / "validation" / f"{fold}_selected.json"
    if selected_path.exists():
        selected = require_frozen(fold)
    else:
        valid_source, valid_keys = build_root_cache(fold, "valid", workers)
        selected = choose(fold, valid_source, valid_keys, config)
        del valid_source, valid_keys
    test_source, test_keys = build_root_cache(fold, "test", workers)
    predictions = materialize_test(fold, test_source, test_keys, selected)
    evaluate(fold, test_source, test_keys, predictions)
