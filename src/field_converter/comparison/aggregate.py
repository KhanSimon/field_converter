from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from field_converter.ablation.common import campaign_output_dir, load_manifest, write_json_atomic
from field_converter.comparison.plan import ARCHITECTURES, generate_plan
from field_converter.comparison.artifacts import completion_is_current

METRICS = ("world_root_error_mean_m", "MPJPE_world_m", "MPJPE_local_m",
           "root_velocity_error_mean_m_s", "root_acceleration_error_mean_m_s2")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        if fields:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def aggregate(manifest_path: Path) -> dict[str, Any]:
    _, manifest = load_manifest(manifest_path)
    plan = generate_plan(manifest_path)
    output = campaign_output_dir(manifest)
    summary = output / "summary"
    summary.mkdir(exist_ok=True)
    statuses, rows = [], []
    complete = defaultdict(set)
    gpu_hours = 0.0
    for phase in ("search", "final"):
        for run in plan[f"{phase}_runs"]:
            path = output / "states" / f"{run['run_id']}.json"
            state = json.loads(path.read_text()) if path.exists() else {"status": "missing"}
            if path.exists() and state["plan_hash"] != plan["plan_hash"]:
                raise ValueError("Cannot aggregate runs from different frozen plans")
            if state["status"] == "complete" and not completion_is_current(state):
                state["status"] = "missing_artifacts"
            gpu_hours += float(state.get("gpu_hours", 0.0))
            statuses.append({"phase": phase, "run_id": run["run_id"], "status": state["status"],
                             "gpu_hours": state.get("gpu_hours", 0), "parameters": state.get("parameters"),
                             "last_epoch": state.get("train_summary", {}).get("last_epoch"),
                             "stop_reason": state.get("train_summary", {}).get("stop_reason"), "error": state.get("error", "")})
            if phase != "final" or state["status"] != "complete":
                continue
            metrics_path = output / "eval_reports" / run["run_id"] / "metrics.json"
            measured = json.loads(metrics_path.read_text())
            complete[run["fold"]].add((run["architecture"], run["seed"]))
            for split, variants in measured["splits"].items():
                raw_local = variants["identity"]["MPJPE_local_m"]
                for variant, values in variants.items():
                    if not np.isclose(values["MPJPE_local_m"], raw_local, atol=1e-10, rtol=1e-10, equal_nan=True):
                        raise AssertionError("Local MPJPE changed in a translation-only ablation")
                    rows.append({"run_id": run["run_id"], "architecture": run["architecture"], "fold": run["fold"],
                                 "seed": run["seed"], "split": split, "variant": variant,
                                 "filter_family": values["filter"]["family"],
                                 "filter_causal": values["filter"]["causal"], "pipeline_causal": values["pipeline_causal"],
                                 "filter_context": values["filter"]["context"], "parameters": state["parameters"],
                                 "test_match": plan["folds"][run["fold"]]["test_match"],
                                 "population_sha256": state["test_population_sha256"] if split == "test" else "",
                                 **{key: value for key, value in values.items() if isinstance(value, (int, float))}})
    required = {(arch, seed) for arch in ARCHITECTURES for seed in plan["final_seeds"]}
    complete_folds = [fold for fold in plan["folds"] if required <= complete[fold]]
    test_rows = [row for row in rows if row["split"] == "test" and row["fold"] in complete_folds]
    for fold in complete_folds:
        fingerprints = {row["population_sha256"] for row in test_rows if row["fold"] == fold}
        if len(fingerprints) != 1:
            raise AssertionError("Models/seeds have different test populations")
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in test_rows:
        groups[(row["architecture"], row["variant"], row["fold"])].append(row)
    fold_summary = []
    for (arch, variant, fold), values in groups.items():
        item = {"architecture": arch, "variant": variant, "fold": fold, "n_seeds": len(values)}
        for metric in METRICS:
            numbers = [v[metric] for v in values]
            item[metric] = float(np.mean(numbers))
            item[metric + "_seed_sd"] = float(np.std(numbers, ddof=1)) if len(numbers) > 1 else 0.0
        fold_summary.append(item)
    macro_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in fold_summary:
        macro_groups[(item["architecture"], item["variant"])].append(item)
    macro = []
    for (arch, variant), values in macro_groups.items():
        item = {"architecture": arch, "variant": variant, "n_matches": len(values), "n_seeds_per_match": len(plan["final_seeds"])}
        for metric in METRICS:
            numbers = [v[metric] for v in values]
            item[metric + "_mean"] = float(np.mean(numbers))
            item[metric + "_match_sd"] = float(np.std(numbers, ddof=1)) if len(numbers) > 1 else 0.0
        macro.append(item)
    reference = {(row["fold"], row["seed"]): row for row in test_rows if row["architecture"] == "mlp" and row["variant"] == "identity"}
    paired = []
    for row in test_rows:
        raw = reference[(row["fold"], row["seed"])]
        paired.append({"fold": row["fold"], "seed": row["seed"], "architecture": row["architecture"], "variant": row["variant"],
                       "root_difference_vs_raw_mlp_m": row["world_root_error_mean_m"] - raw["world_root_error_mean_m"],
                       "velocity_difference_vs_raw_mlp_m_s": row["root_velocity_error_mean_m_s"] - raw["root_velocity_error_mean_m_s"]})
    write_csv(summary / "all_metrics.csv", rows)
    write_csv(summary / "run_status.csv", statuses)
    write_csv(summary / "fold_seed_summary.csv", fold_summary)
    write_csv(summary / "match_macro_summary.csv", macro)
    write_csv(summary / "paired_vs_raw_mlp.csv", paired)
    info = {"complete_folds": complete_folds, "expected_folds": len(plan["folds"]),
            "gpu_hours_recorded": gpu_hours, "training_cap_gpu_hours": plan["training_cap_gpu_hours"],
            "slurm_allocation_bound_gpu_hours": plan["slurm_allocation_bound_gpu_hours"],
            "complete": len(complete_folds) == len(plan["folds"]), "statuses": statuses}
    write_json_atomic(summary / "audit.json", info)
    text = [f"# Comparison {plan['campaign_name']}", "", f"Complete matched folds: {len(complete_folds)}/{len(plan['folds'])}.",
            f"Recorded GPU hours (including task evaluation/filtering): {gpu_hours:.2f}.",
            "Means first average the paired seeds within each match, then weight test matches equally. SD is across matches; seed SD is reported separately.",
            "Only folds with every architecture and paired seed complete enter the comparison table.", "",
            "All roots are in world metres. Velocity/acceleration errors use real dt (m/s and m/s²), adjacent observed frames only.",
            "Identity and Kalman are causal postprocessors; TCN/Transformer, symmetric Gaussian, SG and RTS use future inputs. RTS is a whole-segment offline reference. These results do not establish real-time performance.",
            "Time-budget terminations, including partial last epochs, are explicit in run_status.csv. Four trials are a limited architecture-specific search, not evidence of global optimality.", "",
            "| Architecture | Variant | Root world (m), mean ± match SD | Local MPJPE (m) | Matches |",
            "|---|---|---:|---:|---:|"]
    for row in macro:
        text.append(f"| {row['architecture']} | {row['variant']} | {row['world_root_error_mean_m_mean']:.4f} ± {row['world_root_error_mean_m_match_sd']:.4f} | {row['MPJPE_local_m_mean']:.4f} | {row['n_matches']} |")
    (summary / "summary.md").write_text("\n".join(text) + "\n")
    if macro:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plotted = [row for row in macro if row["architecture"] == "mlp" or row["variant"] in {"identity", "selected_filter"}]
        figure, axes = plt.subplots(1, 3, figsize=(14, 5), constrained_layout=True)
        for axis, metric, label in zip(axes, (METRICS[0], METRICS[3], METRICS[4]), ("Root world error (m)", "Velocity error (m/s)", "Acceleration error (m/s²)")):
            axis.bar(np.arange(len(plotted)), [row[metric + "_mean"] for row in plotted],
                     yerr=[row[metric + "_match_sd"] for row in plotted], capsize=3)
            axis.set_xticks(np.arange(len(plotted)), [f"{row['architecture']}\n{row['variant']}" for row in plotted], rotation=65, ha="right")
            axis.set_ylabel(label)
            axis.grid(axis="y", alpha=.25)
        figure.savefig(summary / "comparison.png", dpi=300)
        figure.savefig(summary / "comparison.pdf")
        plt.close(figure)
    return info
