from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from field_converter.ablation.common import write_json_atomic
from field_converter.comparison.artifacts import completion_is_current
from field_converter.evaluation.trajectory_cache import TrajectoryCache
from .config import PHASES, load_manifest, output_dir
from .plan import FINAL_MODELS, generate_plan

METRICS = ("world_root_error_mean_m", "root_velocity_error_mean_m_s", "root_acceleration_error_mean_m_s2", "MPJPE_local_m")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        if keys:
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)


def aggregate(manifest_path: Path) -> dict[str, Any]:
    _, manifest = load_manifest(manifest_path)
    plan = generate_plan(manifest_path)
    output = output_dir(manifest)
    summary = output / "summary"
    summary.mkdir(exist_ok=True)
    rows, statuses, pilots, clips = [], [], [], []
    complete: dict[str, set[tuple[str, int]]] = defaultdict(set)
    for phase in PHASES:
        for run in plan["runs"][phase]:
            path = output / "states" / f"{run['run_id']}.json"
            state = json.loads(path.read_text()) if path.exists() else {"status": "missing"}
            if path.exists() and state["plan_hash"] != plan["plan_hash"]:
                raise ValueError("Cannot combine results from different frozen plans")
            current = completion_is_current(state)
            statuses.append({**run, "status": state["status"] if current or state["status"] != "complete" else "missing_artifacts",
                "gpu_hours": state.get("gpu_hours", 0.0), "training_seconds": state.get("training_seconds_total", 0.0),
                "parameters": state.get("parameters"), "best_epoch": state.get("train_summary", {}).get("best_epoch"),
                "last_epoch": state.get("train_summary", {}).get("last_epoch"), "stop_reason": state.get("train_summary", {}).get("stop_reason"),
                "error": state.get("error", "")})
            if not current:
                continue
            if phase != "final":
                pilots.append({**run, "valid_world_root_error_m": state["valid_world_root_error_m"],
                    "parameters": state["parameters"], "position_loss": state["config"]["loss"]["position"],
                    "input_frames": state["config"]["context"]["frames"], "configuration": json.dumps(state["config"], sort_keys=True)})
                continue
            complete[run["fold"]].add((run["variant_id"], run["seed"]))
            measured = json.loads((output / "eval_reports" / run["run_id"] / "metrics.json").read_text())
            for split, variants in measured["splits"].items():
                local = variants["identity"]["MPJPE_local_m"]
                for variant, values in variants.items():
                    if not np.isclose(values["MPJPE_local_m"], local, atol=1e-10, rtol=1e-10, equal_nan=True):
                        raise ValueError("Translation-only filtering changed Local MPJPE")
                    rows.append({**run, "split": split, "filter_variant": variant,
                        "filter_family": values["filter"]["family"], "pipeline_causal": values["pipeline_causal"],
                        "parameters": state["parameters"], "population_sha256": state.get("test_population_sha256") if split == "test" else "",
                        **{key: value for key, value in values.items() if isinstance(value, (int, float))}})
            cache = TrajectoryCache.load(output / "predictions" / run["run_id"] / "test_cache.npz")
            arrays = cache.arrays
            error_world = arrays["root_world_pred_m"] - arrays["root_world_gt_m"]
            error_camera = np.einsum("nw,ncw->nc", error_world, arrays["R"])
            for sid, name in enumerate(arrays["seq_names"]):
                keep = arrays["seq_id"] == sid
                if keep.any():
                    clips.append({**run, "sequence": str(name), "n_frames": int(keep.sum()),
                                  "root_raw_cm": float(np.linalg.norm(error_world[keep], axis=-1).mean() * 100),
                                  "signed_depth_bias_cm": float(error_camera[keep, 2].mean() * 100)})
    required = {(model_id, seed) for model_id, _ in FINAL_MODELS for seed in plan["final_seeds"]}
    complete_folds = [fold for fold in plan["folds"] if required <= complete[fold]]
    test = [row for row in rows if row["split"] == "test" and row["fold"] in complete_folds]
    for fold in complete_folds:
        populations = {row["population_sha256"] for row in test if row["fold"] == fold}
        if len(populations) != 1:
            raise ValueError("Models have different evaluation populations")
    grouped = defaultdict(list)
    for row in test:
        grouped[row["fold"], row["variant_id"], row["filter_variant"]].append(row)
    fold_rows = []
    for (fold, model_id, filter_variant), group in grouped.items():
        item = {"fold": fold, "model": model_id, "filter": filter_variant, "n_seeds": len(group)}
        for metric in METRICS:
            values = np.asarray([row[metric] for row in group], float)
            item[metric] = float(values.mean())
            item[metric + "_seed_sd"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        fold_rows.append(item)
    grouped_macro = defaultdict(list)
    for row in fold_rows:
        grouped_macro[row["model"], row["filter"]].append(row)
    macro = []
    for (model_id, filter_variant), group in grouped_macro.items():
        item = {"model": model_id, "filter": filter_variant, "n_matches": len(group), "n_seeds_per_match": len(plan["final_seeds"])}
        for metric in METRICS:
            values = np.asarray([row[metric] for row in group], float)
            item[metric] = float(values.mean())
            item[metric + "_match_sd"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        macro.append(item)
    references = {(row["fold"], row["seed"]): row for row in test
                  if row["variant_id"] == "mlp_reference" and row["filter_variant"] == "selected_filter"}
    paired = []
    for row in test:
        reference = references[row["fold"], row["seed"]]
        paired.append({"fold": row["fold"], "seed": row["seed"], "model": row["variant_id"], "filter": row["filter_variant"],
                       **{metric + "_difference_vs_smoothed_mlp": row[metric] - reference[metric] for metric in METRICS}})
    for filename, values in (("all_metrics.csv", rows), ("run_status.csv", statuses), ("pilot_validation.csv", pilots),
                             ("fold_seed_summary.csv", fold_rows), ("match_macro_summary.csv", macro),
                             ("paired_vs_smoothed_mlp.csv", paired), ("test_per_sequence.csv", clips)):
        write_csv(summary / filename, values)
    audit = {"complete": len(complete_folds) == len(plan["folds"]), "complete_folds": complete_folds,
             "expected_folds": len(plan["folds"]), "phase_counts": plan["phase_counts"],
             "gpu_hours_recorded": sum(row["gpu_hours"] for row in statuses),
             "training_cap_gpu_hours": plan["training_cap_gpu_hours"],
             "slurm_allocation_bound_gpu_hours": plan["slurm_allocation_bound_gpu_hours"]}
    write_json_atomic(summary / "audit.json", audit)
    lines = [f"# Campagne {plan['campaign_name']}", "", f"Folds entièrement appariés : {len(complete_folds)}/{len(plan['folds'])}.",
             "Les recettes sont choisies sur validation ; les pilotes ne lisent aucun test.",
             "La moyenne macro donne le même poids à chaque match après moyenne des seeds. Les écarts types entre seeds et entre matchs sont séparés.",
             "Le MLP lissé est la référence des différences appariées. Le filtrage conserve la pose relative.",
             "Contexte modèle et support du filtre sont distincts. TCN et Transformer ainsi que Gaussian/SG/RTS utilisent le futur.", "",
             "| Modèle | Filtre | Root, cm | Vitesse, m/s | Accélération, m/s² | Matchs |",
             "|---|---|---:|---:|---:|---:|"]
    for row in sorted(macro, key=lambda row: (row["model"], row["filter"])):
        if row["filter"] in {"identity", "selected_filter"}:
            lines.append(f"| {row['model']} | {row['filter']} | {100 * row[METRICS[0]]:.2f} | {row[METRICS[1]]:.3f} | {row[METRICS[2]]:.3f} | {row['n_matches']} |")
    (summary / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if macro:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plotted = [row for row in macro if row["filter"] in {"identity", "selected_filter"}]
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
        for axis, metric, label, scale in zip(axes, METRICS[:3], ("Root (cm)", "Vitesse (m/s)", "Accélération (m/s²)"), (100, 1, 1)):
            axis.bar(range(len(plotted)), [row[metric] * scale for row in plotted],
                     yerr=[row[metric + "_match_sd"] * scale for row in plotted], capsize=3)
            axis.set_xticks(range(len(plotted)), [row["model"] + "\n" + row["filter"] for row in plotted], rotation=65, ha="right")
            axis.set_ylabel(label)
            axis.grid(axis="y", alpha=0.25)
        fig.savefig(summary / "comparison.png", dpi=200)
        fig.savefig(summary / "comparison.pdf")
        plt.close(fig)
    return audit
