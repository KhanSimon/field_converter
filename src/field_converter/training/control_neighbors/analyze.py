"""Aggregate the A/B neighbor-observation control (numpy only, CPU).

Usage:
    PYTHONPATH=src python -m field_converter.training.control_neighbors.analyze \
        --configs docs/control_neighbors_2026-11-03/livraison_controle_voisins_2026-11-03/configs --out outputs/control_neighbors_2026-11-03/report

Per run: raw test world root error (identity) and test error after the filter
selected on that run's internal validation (smoothing.py, frozen before test).
Pairs: delta = A - B for the same (fold, seed); negative = A better.
Reported: per pair, per match (seed mean/SD), macro (equal-weight matches),
between-seed SD of match-averaged values and between-match SD of seed-averaged
values (kept separate), per-sequence paired deltas, parameters, budgets and
validation trajectories. Descriptive only; n = 3 matches x 3 seeds.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from field_converter.training.control_neighbors.smoothing import filter_name, select_filter, smooth_predictions


def _load_preds(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def _per_sequence(pred: Dict[str, np.ndarray], world: np.ndarray) -> Dict[str, float]:
    err = np.linalg.norm(world - pred["gt_world"], axis=-1)
    seqs = pred["sequences"]
    out = {}
    for s in np.unique(pred["seq_id"]):
        e = err[(pred["seq_id"] == s) & np.isfinite(err)]
        if e.size:
            out[str(seqs[int(s)])] = float(e.mean())
    return out


def _mean(e: np.ndarray) -> float:
    e = e[np.isfinite(e)]
    return float(e.mean()) if e.size else float("nan")


def analyze_run(run: Dict[str, Any]) -> Dict[str, Any]:
    pred_dir, rep_dir = Path(run["predictions_dir"]), Path(run["eval_reports_dir"])
    valid = _load_preds(pred_dir / "valid_center_predictions.npz")
    test = _load_preds(pred_dir / "test_center_predictions.npz")
    spec, table = select_filter(valid)
    test_sm = smooth_predictions(spec, test["seq_id"], test["person_idx"], test["frame_idx"], test["pred_world"])
    state = json.loads((rep_dir / "state.json").read_text(encoding="utf-8"))
    traj = []
    with (rep_dir / "train_log.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            traj.append({"epoch": int(row["epoch"]), "valid_world_root_error_mean_m": float(row["valid_world_root_error_mean_m"]),
                         "train_loss_root": float(row["train_loss_root"]), "epoch_seconds": float(row["epoch_seconds"])})
    return {
        **{k: run[k] for k in ("run_name", "condition", "fold", "seed", "test_match")},
        "test_raw_m": _mean(test["err_world"]),
        "test_smoothed_m": _mean(np.linalg.norm(test_sm - test["gt_world"], axis=-1)),
        "valid_raw_m": _mean(valid["err_world"]),
        "selected_filter": filter_name(spec),
        "filter_table": table,
        "test_frames": int(np.isfinite(test["err_world"]).sum()),
        "per_sequence_raw_m": _per_sequence(test, test["pred_world"]),
        "per_sequence_smoothed_m": _per_sequence(test, test_sm),
        "full_support_only": bool(state.get("full_support_only", False)),
        "population_scope": state.get("population_scope", "UNRECORDED (pre-inventory run)"),
        "inventory": state.get("inventory", {}),
        "parameters": state["parameters"],
        "epochs_done": state["epochs_done"],
        "best_epoch": state["best_epoch"],
        "stop_reason": state["stop_reason"],
        "train_seconds": state["train_seconds"],
        "eval_seconds": state["eval_seconds"],
        "validation_trajectory": traj,
        "_test_keys": (test["seq_id"], test["person_idx"], test["frame_idx"]),
    }


def _sd(x: List[float]) -> float:
    return float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")


def aggregate(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    by = {(r["fold"], r["seed"], r["condition"]): r for r in runs}
    folds = sorted({r["fold"] for r in runs})
    seeds = sorted({r["seed"] for r in runs})
    pairs = []
    for fo in folds:
        for se in seeds:
            a, b = by.get((fo, se, "neighbors")), by.get((fo, se, "center_repeat"))
            if a is None or b is None:
                continue
            # Same evaluated frames in A and B is a protocol invariant: check it.
            same = all(np.array_equal(x, y) for x, y in zip(a["_test_keys"], b["_test_keys"]))
            seq_rows = []
            for s in sorted(set(a["per_sequence_raw_m"]) & set(b["per_sequence_raw_m"])):
                seq_rows.append({"sequence": s,
                                 "delta_raw_m": a["per_sequence_raw_m"][s] - b["per_sequence_raw_m"][s],
                                 "delta_smoothed_m": a["per_sequence_smoothed_m"][s] - b["per_sequence_smoothed_m"][s]})
            pairs.append({"fold": fo, "test_match": a["test_match"], "seed": se, "same_evaluated_frames": bool(same),
                          "A_raw_m": a["test_raw_m"], "B_raw_m": b["test_raw_m"],
                          "A_smoothed_m": a["test_smoothed_m"], "B_smoothed_m": b["test_smoothed_m"],
                          "delta_raw_m": a["test_raw_m"] - b["test_raw_m"],
                          "delta_smoothed_m": a["test_smoothed_m"] - b["test_smoothed_m"],
                          "A_filter": a["selected_filter"], "B_filter": b["selected_filter"],
                          "per_sequence": seq_rows,
                          "sequences_A_better_raw": sum(r["delta_raw_m"] < 0 for r in seq_rows),
                          "sequences_A_better_smoothed": sum(r["delta_smoothed_m"] < 0 for r in seq_rows),
                          "num_sequences": len(seq_rows)})

    summary: Dict[str, Any] = {}
    for kind in ("raw", "smoothed"):
        key = f"delta_{kind}_m"
        per_match = {}
        for fo in folds:
            d = [p[key] for p in pairs if p["fold"] == fo]
            av = [p[f"A_{kind}_m"] for p in pairs if p["fold"] == fo]
            bv = [p[f"B_{kind}_m"] for p in pairs if p["fold"] == fo]
            if d:
                per_match[fo] = {"n_seeds": len(d), "A_mean_m": float(np.mean(av)), "B_mean_m": float(np.mean(bv)),
                                 "delta_mean_m": float(np.mean(d)), "delta_between_seed_sd_m": _sd(d),
                                 "A_between_seed_sd_m": _sd(av), "B_between_seed_sd_m": _sd(bv)}
        per_seed = {}
        for se in seeds:
            d = [p[key] for p in pairs if p["seed"] == se]
            if len(d) == len(folds):
                per_seed[str(se)] = {"delta_match_macro_m": float(np.mean(d))}
        match_means = [v["delta_mean_m"] for v in per_match.values()]
        summary[kind] = {
            "per_match": per_match,
            "per_seed_match_macro": per_seed,
            "macro_delta_m": float(np.mean(match_means)) if match_means else float("nan"),
            "macro_A_m": float(np.mean([v["A_mean_m"] for v in per_match.values()])) if per_match else float("nan"),
            "macro_B_m": float(np.mean([v["B_mean_m"] for v in per_match.values()])) if per_match else float("nan"),
            "between_match_sd_of_seed_mean_delta_m": _sd(match_means),
            "between_seed_sd_of_match_macro_delta_m": _sd([v["delta_match_macro_m"] for v in per_seed.values()]),
            "pairs_A_better": sum(p[key] < 0 for p in pairs),
            "num_pairs": len(pairs),
        }
    scopes = sorted({r["population_scope"] for r in runs})
    if len({r["full_support_only"] for r in runs}) > 1:
        raise SystemExit(f"Runs mix population scopes (full_support_only true/false): {scopes}")
    # Retained/excluded inventory per fold+split; must be identical for every run of a fold
    # (condition- and seed-independent by construction) -> checked, mismatches reported.
    inventory: Dict[str, Any] = {}
    mismatches = []
    for r in runs:
        for split, inv in r["inventory"].items():
            key = f"{r['fold']}/{split}"
            if key not in inventory:
                inventory[key] = inv
            elif inv != inventory[key]:
                mismatches.append({"fold_split": key, "run": r["run_name"]})
    return {"aggregation_rule": "seed mean per match, then equal-weight mean of matches (macro); delta = A - B",
            "population_scope": scopes[0] if len(scopes) == 1 else scopes,
            "inventory_by_fold_split": inventory, "inventory_mismatches": mismatches,
            "pairs": pairs, "summary": summary}


def write_markdown(rep: Dict[str, Any], runs: List[Dict[str, Any]], path: Path) -> None:
    cm = lambda v: f"{100 * v:.2f}"  # noqa: E731
    L = ["# Neighbor-observation control — report (auto-generated)", "",
         f"Aggregation: {rep['aggregation_rule']}. Units: cm. Negative delta = A (neighbors) better.", "",
         f"**Population scope: {rep['population_scope']}.** Every number below (train, selection, valid, test) "
         "is restricted to this population; conclusions do not extend to excluded centres "
         "(sequence edges, centres with an invalid frame in their window).", "",
         "## Retained / excluded centres by fold and split", "",
         "| fold/split | valid centres | retained | retained % | excl. edge | excl. invalid neighbour |", "|---|---|---|---|---|---|"]
    for key, inv in sorted(rep["inventory_by_fold_split"].items()):
        frac = inv.get("retained_frac")
        L.append(f"| {key} | {inv.get('valid_centres')} | {inv.get('retained_before_stride')} | "
                 f"{'' if frac is None else f'{100 * frac:.1f}'} | {inv.get('excluded_edge')} | {inv.get('excluded_invalid_neighbour')} |")
    if rep["inventory_mismatches"]:
        L += ["", f"WARNING: inventory differs across runs of the same fold/split: {rep['inventory_mismatches']}"]
    L += ["", "## Paired results (test)", "",
         "| fold | seed | A raw | B raw | Δ raw | A smooth | B smooth | Δ smooth | filters A/B | seq A better raw/smooth | same frames |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in rep["pairs"]:
        L.append(f"| {p['fold']} | {p['seed']} | {cm(p['A_raw_m'])} | {cm(p['B_raw_m'])} | {cm(p['delta_raw_m'])} | "
                 f"{cm(p['A_smoothed_m'])} | {cm(p['B_smoothed_m'])} | {cm(p['delta_smoothed_m'])} | "
                 f"{p['A_filter']} / {p['B_filter']} | {p['sequences_A_better_raw']}/{p['sequences_A_better_smoothed']} of {p['num_sequences']} | {p['same_evaluated_frames']} |")
    for kind in ("raw", "smoothed"):
        s = rep["summary"][kind]
        L += ["", f"## Summary ({kind})", "",
              f"Macro A {cm(s['macro_A_m'])}, B {cm(s['macro_B_m'])}, Δ {cm(s['macro_delta_m'])}; "
              f"A better in {s['pairs_A_better']}/{s['num_pairs']} pairs; "
              f"between-match SD of seed-mean Δ {cm(s['between_match_sd_of_seed_mean_delta_m'])}; "
              f"between-seed SD of match-macro Δ {cm(s['between_seed_sd_of_match_macro_delta_m'])}.", "",
              "| fold | A mean | B mean | Δ mean | Δ seed SD | A seed SD | B seed SD |", "|---|---|---|---|---|---|---|"]
        for fo, v in s["per_match"].items():
            L.append(f"| {fo} | {cm(v['A_mean_m'])} | {cm(v['B_mean_m'])} | {cm(v['delta_mean_m'])} | "
                     f"{cm(v['delta_between_seed_sd_m'])} | {cm(v['A_between_seed_sd_m'])} | {cm(v['B_between_seed_sd_m'])} |")
    L += ["", "## Parameters and budgets", "", "| run | params | epochs | best epoch | stop | train h | eval h |", "|---|---|---|---|---|---|---|"]
    for r in runs:
        L.append(f"| {r['run_name']} | {r['parameters']} | {r['epochs_done']} | {r['best_epoch']} | {r['stop_reason']} | "
                 f"{r['train_seconds'] / 3600:.2f} | {r['eval_seconds'] / 3600:.2f} |")
    L += ["", "Validation trajectories: see validation_trajectories.csv.", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def lot_from_configs(config_dir: Path) -> Dict[str, Any]:
    """Build the run list from control configs (output paths resolved by the TCN loader)."""
    from field_converter.training.control_neighbors.config import load_control_config

    runs = []
    for p in sorted(Path(config_dir).glob("*.yaml")):
        cfg = load_control_config(p)
        runs.append({"run_name": cfg.run.run_name, "condition": cfg.control.condition, "fold": cfg.control.fold,
                     "seed": cfg.run.seed, "test_match": cfg.control.fold.upper(),
                     "eval_reports_dir": str(cfg.run.eval_reports_dir), "predictions_dir": str(cfg.run.predictions_dir)})
    if not runs:
        raise SystemExit(f"No control configs found in {config_dir}")
    return {"runs": runs}


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggregate the neighbor-observation control")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--lot", type=Path, help="lot.json with a 'runs' list")
    src.add_argument("--configs", type=Path, help="directory of control configs (e.g. livraison_controle_voisins_2026-11-03/configs/)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-missing", action="store_true", help="skip runs whose outputs are absent")
    args = ap.parse_args()
    if args.lot is not None:
        lot = json.loads(args.lot.read_text(encoding="utf-8"))
    else:
        lot = lot_from_configs(args.configs)
    runs, missing = [], []
    for run in lot["runs"]:
        if not (Path(run["eval_reports_dir"]) / "state.json").exists():
            missing.append(run["run_name"])
            continue
        runs.append(analyze_run(run))
    if missing and not args.allow_missing:
        raise SystemExit(f"Missing run outputs: {missing}")
    rep = aggregate(runs)
    rep["missing_runs"] = missing
    args.out.mkdir(parents=True, exist_ok=True)
    clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in runs]
    (args.out / "report.json").write_text(json.dumps({"runs": clean, **rep}, indent=2), encoding="utf-8")
    with (args.out / "validation_trajectories.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run_name", "condition", "fold", "seed", "epoch", "valid_world_root_error_mean_m", "train_loss_root", "epoch_seconds"])
        for r in clean:
            for t in r["validation_trajectory"]:
                w.writerow([r["run_name"], r["condition"], r["fold"], r["seed"], t["epoch"],
                            t["valid_world_root_error_mean_m"], t["train_loss_root"], t["epoch_seconds"]])
    write_markdown(rep, clean, args.out / "report.md")
    print(f"Wrote {args.out / 'report.md'} ({len(runs)} runs, missing={missing})")


if __name__ == "__main__":
    main()
