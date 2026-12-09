"""Publication artifacts generated exclusively from completed campaign results."""
from __future__ import annotations

import csv
import json
import math
import platform
import shutil
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

from .common import DATA, FOLDS, OUT, ROOT, SEEDS, load_npz, sha256, write_csv, write_json

MAIN = ("G0", "D1", "D2", "D3", "D4", "L1", "B", "A")
LABELS = {"G0": "Ground only", "D1": "Ground + Gaussian", "D2": "Ground + Kalman/RTS (41)",
          "D3": "Ground + L-BFGS (SMART-inspired)", "D4": "Ground + L-BFGS + Gaussian",
          "D6": "Ground + L-BFGS + RTS (41)", "L1": "Ground + MLP", "B": "TCN without temporal context (B)",
          "A": "TCN with temporal context (A)", "D1_offline": "Ground + Gaussian (natural support)",
          "D2_offline": "Ground + RTS (offline)", "D2_causal": "Ground + Kalman (causal)",
          "D4_offline": "L-BFGS + Gaussian (natural support)", "D6_offline": "L-BFGS + RTS (offline)",
          "D5_SMARTpost": "L-BFGS + MAD/Gaussian root adaptation", "D3_before_fallback": "L-BFGS before fallback",
          "C0": "Code-inspired bounded centroid", "C1": "Code-inspired centroid + Gaussian",
          "C2": "Code-inspired centroid + RTS (41)", "C3": "Code-inspired centroid / SMART temporal / centroid"}
COLORS = {"G0": "#777777", "D1": "#56B4E9", "D2": "#0072B2", "D3": "#E69F00", "D4": "#D55E00", "L1": "#009E73", "B": "#CC79A7", "A": "#111111"}
METRICS = ("root_cm", "world_mpjpe_cm", "local_mpjpe_cm", "reprojection_gt_px", "reprojection_sam_px", "mpjve_m_s", "mpjae_m_s2",
           "root_velocity_m_s", "root_acceleration_m_s2", "coverage", "horizontal_cm", "vertical_cm", "camera_x_cm", "camera_y_cm", "camera_z_cm")


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def label(method):
    if method in LABELS:
        return LABELS[method]
    base = method.split("_")[0]
    suffix = method[len(base):]
    return f"{base} + " + {"_Gaussian": "Gaussian", "_RTS": "RTS (41)", "_RTSoffline": "RTS (offline)"}.get(suffix, suffix)


def method_name(variant):
    return variant.rsplit("_s", 1)[0] if "_s" in variant and variant.rsplit("_s", 1)[1].isdigit() else variant


def collect():
    rows = []
    for fold in FOLDS:
        p = OUT / "metrics" / f"{fold}_results.json"
        if not p.exists():
            raise RuntimeError(f"Incomplete campaign: {fold}")
        rows += json.loads(p.read_text())
    methods = list(dict.fromkeys(method_name(r["variant"]) for r in rows))
    grouped, macro = {}, {}
    for method in methods:
        grouped[method] = {}
        for fold in FOLDS:
            selected = [r for r in rows if r["fold"] == fold and method_name(r["variant"]) == method]
            assert len(selected) in (1, 3), (method, fold)
            item = {metric: float(np.mean([r[metric] for r in selected])) if all(r[metric] is not None for r in selected) else None for metric in METRICS}
            item["root_sd_cm"] = float(np.std([r["root_cm"] for r in selected], ddof=1)) if len(selected) == 3 else None
            item["n_seeds"] = len(selected) if len(selected) == 3 else None
            item["n_expected"] = selected[0]["n_expected"]
            item["fallback_fraction"] = float(np.mean([r["fallback_fraction"] for r in selected]))
            grouped[method][fold] = item
        macro[method] = {metric: float(np.mean([grouped[method][fold][metric] for fold in FOLDS]))
                         if all(grouped[method][fold][metric] is not None for fold in FOLDS) else None for metric in METRICS}
        if grouped[method][FOLDS[0]]["n_seeds"] == 3:
            seed_means = [np.mean([next(r["root_cm"] for r in rows if r["fold"] == fold and r["variant"] == f"{method}_s{seed}") for fold in FOLDS]) for seed in SEEDS]
            macro[method]["root_sd_cm"] = float(np.std(seed_means, ddof=1))
        else:
            macro[method]["root_sd_cm"] = None
    return rows, grouped, macro


def table(methods, grouped, macro, stem, title):
    numeric, md = [], [f"# {title}", "", "Root Error (cm), ↓. Native 50 Hz, stride 1, common historical A/B observations.", "",
                       "| Method | ENG–FRA | FRA–MOR | ARG–CRO | Mean |", "|---|---:|---:|---:|---:|"]
    best = [min(grouped[m][fold]["root_cm"] for m in methods) for fold in FOLDS]+[min(macro[m]["root_cm"] for m in methods)]
    tex_rows = []
    for method in methods:
        if tuple(methods) == MAIN and method in {"G0", "D1", "L1"}:
            section = {"G0": "Geometric initialization", "D1": "Deterministic refinement", "L1": "Learned residual refinement"}[method]
            md.append("| **"+section+"** | | | | |")
            tex_rows.append("\\multicolumn{5}{l}{\\textbf{"+section+"}} \\\\")
        values, tex_values, row = [], [], {"method": method, "label": label(method)}
        for j, fold in enumerate(FOLDS):
            value, sd = grouped[method][fold]["root_cm"], grouped[method][fold]["root_sd_cm"]
            row[fold+"_mean_cm"], row[fold+"_seed_sd_cm"] = value, sd
            cell = f"{value:.2f}" + (f" ± {sd:.2f}" if sd is not None else "")
            latex = f"{value:.2f}" + (f"\\pm {sd:.2f}" if sd is not None else "")
            winner = abs(value-best[j]) < 1e-10
            values.append(f"**{cell}**" if winner else cell)
            tex_values.append("$\\mathbf{"+latex+"}$" if winner else "$"+latex+"$")
        value = macro[method]["root_cm"]
        row["match_macro_mean_cm"], row["macro_between_seed_sd_cm"] = value, macro[method]["root_sd_cm"]
        values.append(f"**{value:.2f}**" if abs(value-best[-1]) < 1e-10 else f"{value:.2f}")
        tex_values.append("$\\mathbf{"+f"{value:.2f}"+"}$" if abs(value-best[-1]) < 1e-10 else f"{value:.2f}")
        numeric.append(row)
        md.append("| "+label(method)+" | "+" | ".join(values)+" |")
        short = {"D2": "Ground + RTS (41)", "D3": "Ground + L-BFGS", "B": "TCN w/o context (B)", "A": "TCN w/ context (A)"}.get(method, label(method))
        tex_rows.append(short.replace("&", "\\&")+" & "+" & ".join(tex_values)+" \\\\")
    caption = ("Common SAM relative poses, source 2D observations, calibration and geometric initialization; translation-only refinement. "
               "Three folds with disjoint train/validation/test matches within each fold, and three learned seeds (sample SD); the mean weights matches equally. "
               "New filter parameters are selected only on each fold's validation split. Native 50 Hz, stride 1. "
               "Gaussian/RTS (41) and TCN A are noncausal; their context and the wider offline variants are detailed separately. "
               "L-BFGS is inspired by the SMART paper, with independent translation solves; it is not a full SMART reproduction. "
               "MLP uses a different historical training recipe. Bold denotes the minimum among displayed rows. "
               "Inherited TCN hyperparameters were previously selected using clips from FRA–MOR and ARG–CRO.")
    md += ["", caption, "", "The three-seed SD of the match-macro mean is provided numerically in the CSV; it is not a between-match confidence interval."]
    write_csv(OUT / "tables" / f"{stem}.csv", numeric)
    (OUT / "tables" / f"{stem}.md").write_text("\n".join(md)+"\n")
    tex = ["% Requires \\usepackage{booktabs}; compatible with IEEEtran.", "\\begin{table}[t]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
           f"\\caption{{{title}. Root error (cm), $\\downarrow$.}}", "\\label{tab:"+stem+"}", "\\begin{tabular}{lrrrr}", "\\toprule",
           "Method & ENG--FRA & FRA--MOR & ARG--CRO & Mean \\\\", "\\midrule", *tex_rows, "\\bottomrule", "\\end{tabular}",
           "\\parbox{\\columnwidth}{\\vspace{2pt}\\tiny "+caption.replace("&", "\\&")+"}", "\\end{table}"]
    (OUT / "tables" / f"{stem}.tex").write_text("\n".join(tex)+"\n")
    return numeric


def load_errors(fold, method, field="root_error_m"):
    seeds = SEEDS if method.split("_")[0] in {"A", "B", "L1"} else (None,)
    values = []
    for seed in seeds:
        variant = f"{method}_s{seed}" if seed is not None else method
        values.append(load_npz(OUT / "metrics/observations" / fold / f"{variant}.npz", (field,))[field])
    # Average errors across seeds, not errors of an unrequested ensemble.
    return np.mean(values, axis=0)


def supplementary(rows, grouped, macro):
    all_numeric = [{"method": m, "label": label(m), **values} for m, values in macro.items()]
    write_csv(OUT / "tables/all_methods_macro_metrics.csv", all_numeric)
    write_csv(OUT / "tables/per_seed_and_match.csv", rows)
    sequences, validation, coverage, context, fallback, runtimes = [], [], [], [], [], []
    for fold in FOLDS:
        sequences += read_csv(OUT / "metrics" / f"{fold}_sequence_metrics.csv")
        validation += read_csv(OUT / "validation" / f"{fold}_scores.csv")
        runtimes += read_csv(OUT / "metrics" / f"{fold}_runtime.csv")
        for r in [r for r in rows if r["fold"] == fold]:
            coverage.append({k: r[k] for k in ("fold", "variant", "n_expected", "n_valid", "coverage")})
            fallback.append({k: r[k] for k in ("fold", "variant", "fallback_fraction", "optimizer_converged_fraction", "optimizer_mean_iterations")})
        choices = json.loads((OUT / "validation" / f"{fold}_selected.json").read_text())["choices"]
        for variant, spec in choices.items():
            base = method_name(variant)
            family = spec["family"]
            if base.startswith("A"):
                source = "41 for raw A; up to 81 for local postfilter; full predicted segment for offline RTS"
            elif base.startswith(("B", "L1")):
                source = "1 raw; up to 41 local; full predicted segment for offline RTS"
            elif base in {"C3", "D5_SMARTpost"} or family in {"rts_full", "smart_mad_gaussian"}:
                source = "whole contiguous source trajectory (offline)"
            elif family == "gaussian":
                source = str(1+2*min(math.ceil(3*spec["sigma_frames"]), spec["radius"]))+" source frames maximum"
            elif family == "rts_local":
                source = "41 source frames maximum"
            elif family == "kalman":
                source = "all past observations since segment start (causal)"
            else:
                source = "1 source frame"
            context.append({"fold": fold, "variant": variant, "spec": json.dumps(spec, sort_keys=True), "source_context": source,
                            "causal": family in {"identity", "kalman"} and not base.startswith("A") and base != "C3"})
    write_csv(OUT / "tables/per_sequence.csv", sequences)
    write_csv(OUT / "tables/validation_scores.csv", validation)
    write_csv(OUT / "tables/coverage.csv", coverage)
    write_csv(OUT / "tables/fallbacks.csv", fallback)
    write_csv(OUT / "tables/temporal_context_and_selected_parameters.csv", context)
    write_csv(OUT / "tables/runtime_postprocessing.csv", runtimes)
    projection_coverage = []
    for fold in FOLDS:
        for variant in (r["variant"] for r in rows if r["fold"] == fold):
            stats = [json.loads(p.read_text())["statistics"] for p in (OUT / "metrics/observations" / fold / variant).glob("*.json")]
            n = sum(r["n_joints"] for r in stats)
            gt = sum(r["n_reprojection_gt"] for r in stats)
            sam = sum(r["n_reprojection_sam"] for r in stats)
            projection_coverage.append({"fold": fold, "variant": variant, "valid_gt_joints": n, "reprojected_gt_joints": gt,
                                        "reprojection_gt_joint_coverage": gt/n if n else None, "reprojected_sam_joints": sam})
    write_csv(OUT / "tables/reprojection_coverage.csv", projection_coverage)
    local = [macro[m]["local_mpjpe_cm"] for m in macro]
    assert np.ptp(local) < 1e-7
    assert all(r["coverage"] == 1 for r in rows if r["variant"] != "D3_before_fallback")
    cost_rows, _ = costs(list(macro), runtimes)
    cost_macro = {m: float(np.mean([r["module_total_seconds"]/r["source_observations"]*1000 for r in cost_rows if r["method"] == m])) for m in MAIN}
    md = ["# Complementary metrics", "", "Equal match weights; learned methods averaged over seeds. Reprojection below uses GT 2D, never supplied to inference. CPU module cost excludes SAM and I/O; learned forward is a warm validation-batch estimate, deterministic modules are measured. See compute_cost.csv for scope.", "",
          "| Method | Root cm ↓ | World cm ↓ | Local cm ↓ | Reproj px ↓ | MPJVE m/s ↓ | MPJAE m/s² ↓ | Coverage ↑ | CPU ms/obs ↓ |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in MAIN:
        v = macro[m]
        md.append(f"| {label(m)} | {v['root_cm']:.2f} | {v['world_mpjpe_cm']:.2f} | {v['local_mpjpe_cm']:.3f} | {v['reprojection_gt_px']:.3f} | {v['mpjve_m_s']:.3f} | {v['mpjae_m_s2']:.3f} | {v['coverage']*100:.1f}% | {cost_macro[m]:.4f} |")
    (OUT / "tables/complementary_metrics.md").write_text("\n".join(md)+"\n")
    write_csv(OUT / "tables/complementary_metrics.csv", [{"method": m, **macro[m], "cpu_ms_per_observation": cost_macro[m]} for m in MAIN])
    return sequences, runtimes


def gain_tables(grouped, macro):
    gains = []
    sequence_rows = read_csv(OUT / "tables/per_sequence.csv")
    for m in macro:
        nseq, nobs, improved, match_wins = 0, 0, 0, 0
        for fold in FOLDS:
            baseline, error = load_errors(fold, "G0"), load_errors(fold, m)
            keys = load_npz(OUT / "evaluation_keys" / f"{fold}_test.npz")
            improved += int((error < baseline).sum()); nobs += len(error)
            match_wins += int(error.mean() < baseline.mean())
            for sid in np.unique(keys["seq_id"]):
                selected = keys["seq_id"] == sid
                nseq += int(error[selected].mean() < baseline[selected].mean())
        gains.append({"method": m, "baseline": "G0", "absolute_gain_cm": macro["G0"]["root_cm"]-macro[m]["root_cm"],
                      "relative_gain_pct": 100*(macro["G0"]["root_cm"]-macro[m]["root_cm"])/macro["G0"]["root_cm"],
                      "matches_improved": match_wins, "sequences_improved": nseq, "total_sequences": 35,
                      "observations_improved": improved, "n_observations": nobs, "observation_fraction_improved": improved/nobs,
                      "seed_rule": "mean per-observation error across seeds, not an ensemble prediction"})
    write_csv(OUT / "tables/gains_vs_ground.csv", gains)
    return gains


def pairwise_and_bias(methods, macro):
    from .methods import contiguous_groups
    by_fold, keys_by_fold = {}, {}
    for fold in FOLDS:
        by_fold[fold] = {m: load_errors(fold, m) for m in methods}
        keys_by_fold[fold] = load_npz(OUT / "evaluation_keys" / f"{fold}_test.npz")
    rows = []
    for baseline in ("A", "B"):
        for method in methods:
            improved, total, sequences, matches = 0, 0, 0, 0
            for fold in FOLDS:
                reference, error = by_fold[fold][baseline], by_fold[fold][method]
                sid = keys_by_fold[fold]["seq_id"]
                improved += int((error < reference).sum()); total += len(error)
                matches += int(error.mean() < reference.mean())
                sequences += sum(int(error[sid == s].mean() < reference[sid == s].mean()) for s in np.unique(sid))
            rows.append({"method": method, "baseline": baseline, "absolute_gain_cm": macro[baseline]["root_cm"]-macro[method]["root_cm"],
                         "relative_gain_pct_ratio_of_macro_means": 100*(macro[baseline]["root_cm"]-macro[method]["root_cm"])/macro[baseline]["root_cm"],
                         "matches_improved": matches, "sequences_improved": sequences, "observation_fraction_improved": improved/total,
                         "rule": "per-observation seed-mean errors; historical paired percent reduction is separately reported"})
    write_csv(OUT / "tables/pairwise_gains_vs_A_B.csv", rows)
    track_rows, fold_summary = [], []
    for fold in FOLDS:
        keys = keys_by_fold[fold]
        source = load_npz(OUT / "predictions" / fold / "test_source_roots.npz", ("evaluation_indices", "timestamps_s", "reset_mask"))
        idx = source["evaluation_indices"]
        groups = contiguous_groups(keys["seq_id"], keys["person_idx"], keys["frame_idx"], source["timestamps_s"][idx],
                                   source["reset_mask"][idx], np.ones(len(idx), bool))
        for method in methods:
            seeds = SEEDS if method.split("_")[0] in {"A", "B", "L1"} else (None,)
            bias_seed, variance_seed, mse_seed = [], [], []
            for seed in seeds:
                variant = f"{method}_s{seed}" if seed is not None else method
                delta = load_npz(OUT / "metrics/observations" / fold / f"{variant}.npz", ("delta_world_m",))["delta_world_m"]
                bias_sum, variance_sum, mse_sum, count = 0., 0., 0., 0
                for segment, g in enumerate(groups):
                    mean = delta[g].mean(0)
                    bias2 = float(mean@mean)
                    variance = float(np.mean(np.sum((delta[g]-mean)**2, axis=-1)))
                    mse = float(np.mean(np.sum(delta[g]**2, axis=-1)))
                    assert abs(mse-bias2-variance) < 1e-8*max(1., mse)
                    bias_sum += len(g)*bias2; variance_sum += len(g)*variance; mse_sum += len(g)*mse; count += len(g)
                    track_rows.append({"fold": fold, "method": method, "seed": seed, "segment": segment,
                                       "sequence": str(keys["sequences"][keys["seq_id"][g[0]]]), "person": int(keys["person_idx"][g[0]]), "n": len(g),
                                       "bias_norm_cm": math.sqrt(bias2)*100, "centered_error_rms_cm": math.sqrt(variance)*100,
                                       "root_rmse_cm": math.sqrt(mse)*100})
                bias_seed.append(bias_sum/count); variance_seed.append(variance_sum/count); mse_seed.append(mse_sum/count)
            fold_summary.append({"fold": fold, "method": method, "bias_squared_m2": float(np.mean(bias_seed)),
                                 "centered_error_squared_m2": float(np.mean(variance_seed)), "mse_m2": float(np.mean(mse_seed))})
    summary = []
    for m in methods:
        selection = [r for r in fold_summary if r["method"] == m]
        summary.append({"method": m, "segment_bias_rms_cm": math.sqrt(np.mean([r["bias_squared_m2"] for r in selection]))*100,
                        "within_segment_centered_error_rms_cm": math.sqrt(np.mean([r["centered_error_squared_m2"] for r in selection]))*100,
                        "root_rmse_cm": math.sqrt(np.mean([r["mse_m2"] for r in selection]))*100,
                        "definition": "observation-weighted within match, then equal seeds/matches; contiguous segments; exact squared-error decomposition, descriptive"})
    write_csv(OUT / "tables/segment_bias_variance.csv", track_rows)
    write_csv(OUT / "tables/bias_variance_macro.csv", summary)
    return summary


def strata(methods):
    rows = []
    definitions = {"initial_error_cm": ([0, 10, 25, 50, 100, 200, np.inf], None),
                   "camera_depth_m": ([0, 25, 40, 60, 80, 120, np.inf], "gt_depth_m"),
                   "bbox_height_px": ([0, 20, 40, 60, 100, 200, np.inf], "bbox_height_px"),
                   "gt_speed_m_s": ([0, 1, 3, 5, 7, 10, np.inf], "gt_speed_m_s"),
                   "pelvis_height_m": ([-np.inf, .6, .8, 1., 1.2, 1.5, np.inf], "gt_pelvis_height_m"),
                   "gt_acceleration_m_s2": ([0, 1, 3, 6, 12, 25, np.inf], "gt_acceleration_m_s2"),
                   "gt_turn_angle_deg": ([0, 5, 15, 30, 60, 90, np.inf], "gt_turn_angle_deg")}
    for fold in FOLDS:
        errors_by_method = {m: load_errors(fold, m) for m in methods}
        keys = load_npz(OUT / "evaluation_keys" / f"{fold}_test.npz")
        ctx = load_npz(OUT / "predictions" / fold / "test_source_roots.npz", ("evaluation_indices", "timestamps_s", "reset_mask"))
        idx = ctx["evaluation_indices"]
        order = np.lexsort((keys["frame_idx"], keys["person_idx"], keys["seq_id"]))
        f, p, s = (keys[k][order] for k in ("frame_idx", "person_idx", "seq_id"))
        ts = ctx["timestamps_s"][idx][order]
        reset = ctx["reset_mask"][idx][order]
        adjacency = (np.diff(f) == 1) & (np.diff(p) == 0) & (np.diff(s) == 0) & ~reset[1:]
        adjacency &= (np.diff(ts) > 0) & (np.diff(ts) < .03000001)
        dt = np.where(adjacency, np.diff(ts), 1.)
        velocity = np.diff(keys["gt_world"][order], axis=0)/dt[:, None]
        triples = adjacency[1:] & adjacency[:-1]
        acc = np.linalg.norm(np.diff(velocity, axis=0)/np.where(triples, (dt[1:]+dt[:-1])/2, 1.)[:, None], axis=-1)
        acceleration = np.full(len(order), np.nan); acceleration[order[2:][triples]] = acc[triples]
        speed = np.linalg.norm(velocity[:, :2], axis=-1)
        turning = triples & (speed[1:] >= .5) & (speed[:-1] >= .5)
        cosine = np.sum(velocity[1:, :2]*velocity[:-1, :2], axis=-1)/np.maximum(speed[1:]*speed[:-1], 1e-12)
        angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        turns = np.full(len(order), np.nan); turns[order[2:][turning]] = angle[turning]
        derived = {"gt_acceleration_m_s2": acceleration, "gt_turn_angle_deg": turns}
        for name, (edges, field) in definitions.items():
            source = derived[field] if field in derived else load_errors(fold, "G0", field) if field else load_errors(fold, "G0")*100
            for i, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
                selected = (source >= low) & (source < high) & np.isfinite(source)
                for method in methods:
                    error = errors_by_method[method]
                    if selected.any():
                        rows.append({"fold": fold, "stratum": name, "bin": i, "low": low, "high": high, "method": method,
                                     "n": int(selected.sum()), "root_cm": float(error[selected].mean()*100)})
    write_csv(OUT / "tables/stratified_results.csv", rows)
    return rows


def historical_airborne(methods):
    """Reuse keyed historical GT-derived proxy; never pass it to inference."""
    path = ROOT / "outputs/airborne_root_analysis/frame_metrics.npz"
    a = load_npz(path, ("sequence_names", "sequence_idx", "person_idx", "frame_idx", "is_airborne"))
    def encoded(s, p, f):
        assert np.max(f) < 1000000 and np.max(p) < 1000
        return (np.asarray(s, np.int64)*1000+np.asarray(p, np.int64))*1000000+f
    source = encoded(a["sequence_idx"], a["person_idx"], a["frame_idx"])
    order = np.argsort(source)
    assert np.unique(source).size == len(source)
    sorted_keys = source[order]
    rows, counts = [], []
    for fold in FOLDS:
        keys = load_npz(OUT / "evaluation_keys" / f"{fold}_test.npz")
        remap = np.array([list(a["sequence_names"]).index(str(name)) for name in keys["sequences"]])
        target = encoded(remap[keys["seq_id"]], keys["person_idx"], keys["frame_idx"])
        found = np.searchsorted(sorted_keys, target)
        present = found < len(source)
        safe = np.minimum(found, len(source)-1)
        present &= sorted_keys[safe] == target
        airborne = a["is_airborne"][order[safe]] & present
        counts.append({"fold": fold, "expected": len(target), "labelled": int(present.sum()), "airborne": int(airborne.sum()),
                       "label_coverage": float(present.mean()), "source": str(path), "historical_analysis_fps_setting": 25,
                       "native_benchmark_fps": 50, "interpretation": "historical GT-derived airborne proxy; original temporal settings not corrected"})
        for method in methods:
            errors = load_errors(fold, method)
            for name, mask in (("airborne_proxy", airborne), ("ground_proxy", present & ~airborne)):
                if mask.any():
                    rows.append({"fold": fold, "method": method, "subset": name, "n": int(mask.sum()), "root_cm": float(errors[mask].mean()*100)})
    write_csv(OUT / "tables/historical_airborne_proxy.csv", rows)
    write_csv(OUT / "tables/historical_airborne_label_coverage.csv", counts)
    return rows, counts


def costs(methods, runtimes):
    timing_path = OUT / "tables/learned_cpu_microbenchmark.csv"
    if not timing_path.exists():
        raise RuntimeError("Complete the learned CPU microbenchmark before final reporting")
    learned_timings = read_csv(timing_path)
    profiles = []
    for fold in FOLDS:
        profiles += read_csv(OUT / "metrics" / f"{fold}_test_profiles.csv")
    rows = []
    for fold in FOLDS:
        p = [r for r in profiles if r["fold"] == fold]
        seconds = sum(float(r["optimization_wall_seconds"]) for r in p)
        codefirst = sum(float(r["smart_first_seconds"]) for r in p)
        codetotal = sum(float(r["smart_total_seconds"]) for r in p)
        count = sum(int(r["n_optimized"]) for r in p)
        for method in methods:
            learned = method.split("_")[0] in {"A", "B", "L1"}
            selected = [r for r in runtimes if r["fold"] == fold and method_name(r["variant"]) == method]
            post = float(np.mean([float(r["postprocessing_seconds"]) for r in selected]))
            base = seconds if method.startswith(("D3", "D4", "D5", "D6")) else codetotal if method == "C3" else codefirst if method.startswith("C") else 0.
            observations = count
            if learned:
                timing = next(r for r in learned_timings if r["fold"] == fold and r["method"] == method.split("_")[0])
                observations = int(selected[0]["n"])
                base = float(timing["cpu_ms_per_observation"])*observations/1000
            rows.append({"fold": fold, "method": method, "optimizer_wall_seconds_1cpu": None if learned else base,
                         "postprocessing_seconds": post, "module_total_seconds": base+post,
                         "source_observations": observations, "optimizer_observations_per_second": observations/base if base else None,
                         "raw_learned_runtime": "extrapolated from warm validation forward microbenchmark, seed1235" if learned else "not applicable",
                         "measurement_kind": "extrapolated warm learned forward plus measured filter" if learned else "measured deterministic optimization and filter",
                         "hardware": "highfreq1, 1 CPU/job", "SAM3DBody_included": False})
    write_csv(OUT / "tables/compute_cost.csv", rows)
    all_profiles = []
    for fold in FOLDS:
        for split in ("valid", "test"):
            all_profiles += read_csv(OUT / "metrics" / f"{fold}_{split}_profiles.csv")
    write_csv(OUT / "tables/sequence_runtime.csv", all_profiles)
    return rows, all_profiles


def figures(grouped, macro, best_det, stratified, air, cost_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "pdf.fonttype": 42,
                         "svg.fonttype": "none", "figure.dpi": 150})
    directory = OUT / "figures"
    directory.mkdir(exist_ok=True)
    def save(fig, name):
        fig.savefig(directory / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(directory / f"{name}.svg", bbox_inches="tight")
        fig.savefig(directory / f"{name}.png", dpi=140, bbox_inches="tight")
        plt.close(fig)
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 3.2), sharey=True)
    for j, ax in enumerate(axes):
        for i, method in enumerate(MAIN):
            value = grouped[method][FOLDS[j]]["root_cm"] if j < 3 else macro[method]["root_cm"]
            sd = grouped[method][FOLDS[j]]["root_sd_cm"] if j < 3 else macro[method]["root_sd_cm"]
            ax.errorbar(value, i, xerr=sd, color=COLORS[method], fmt="o", markersize=4, capsize=2)
        ax.set_xscale("log"); ax.set_xticks([10, 20, 50, 100, 200, 500]); ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.grid(axis="x", alpha=.2); ax.set_title(FOLDS[j].upper().replace("_", "–") if j < 3 else "Equal-match mean")
        ax.set_xlabel("Root error (cm)")
        ax.tick_params(axis="x", rotation=50)
    axes[0].set_yticks(range(len(MAIN)), ["G0", "Gaussian", "RTS (41)", "L-BFGS", "L-BFGS + G", "MLP", "TCN B", "TCN A"])
    axes[0].invert_yaxis()
    fig.tight_layout(); save(fig, "root_comparison")
    methods = list(dict.fromkeys((*MAIN, best_det, "C3", "D2_offline")))
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.1))
    markers = dict(zip(methods, ("s", "^", "D", "v", ">", "P", "X", "o", "*", "+")))
    secondary_colors = {"C3": "#882255", "D2_offline": "#332288"}
    for ax, metric, title in zip(axes, ("reprojection_sam_px", "reprojection_gt_px"), ("SAM 2D (optimization observations)", "GT 2D (evaluation only)")):
        for m in methods:
            ax.scatter(macro[m]["world_mpjpe_cm"], macro[m][metric], color=COLORS.get(m, secondary_colors.get(m, "#8844aa")),
                       marker=markers[m], s=28, label=m)
            if m in {"D3", "D4"}:
                ax.annotate(m, (macro[m]["world_mpjpe_cm"], macro[m][metric]), xytext=(5, 3), textcoords="offset points", fontsize=6)
        ax.set_xscale("log"); ax.set_xlim(10, 420); ax.set_xticks([10, 20, 50, 100, 200, 400]); ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.set_xlabel("World MPJPE (cm)"); ax.set_ylabel("Reprojection error (px)"); ax.set_title(title); ax.grid(alpha=.2)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", bbox_to_anchor=(.5, -.01), ncol=5, fontsize=6)
    fig.tight_layout(rect=(0, .13, 1, 1)); save(fig, "metric_accuracy_vs_reprojection")
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    xs = np.geomspace(.1, 1000, 400)
    for m in methods:
        curves = []
        for fold in FOLDS:
            seeds = SEEDS if m.split("_")[0] in {"A", "B", "L1"} else (None,)
            for seed in seeds:
                variant = f"{m}_s{seed}" if seed is not None else m
                err = load_npz(OUT / "metrics/observations" / fold / f"{variant}.npz", ("root_error_m",))["root_error_m"]*100
                err = np.sort(err[np.isfinite(err)])
                curves.append(np.searchsorted(err, xs, side="right")/len(err))
        ax.plot(xs, np.mean(curves, axis=0), label=m, color=COLORS.get(m), linewidth=1)
    ax.set_xscale("log"); ax.set_xlim(1, 1000); ax.set_ylim(0, 1); ax.grid(alpha=.2)
    ax.set_xlabel("Root error (cm)"); ax.set_ylabel("Cumulative fraction (equal matches)")
    ax.legend(ncol=2, fontsize=5.5); fig.tight_layout(); save(fig, "root_error_distributions")
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    for m in methods:
        values, centers = [], []
        for i in range(6):
            selected = [r for r in stratified if r["method"] == m and r["stratum"] == "initial_error_cm" and r["bin"] == i]
            if selected:
                values.append(np.mean([r["root_cm"] for r in selected])); centers.append(i)
        ax.plot(centers, values, marker="o", label=m, color=COLORS.get(m), linewidth=1, markersize=3)
    ax.set_xticks(range(6), ["0–10", "10–25", "25–50", "50–100", "100–200", "≥200"], rotation=40)
    ax.set_xlabel("Initialization error bin (cm)"); ax.set_ylabel("Root error (cm)"); ax.set_yscale("log"); ax.grid(alpha=.2)
    ax.legend(ncol=2, fontsize=5.5); fig.tight_layout(); save(fig, "error_by_initialization")
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    for m in methods:
        subset = [r for r in cost_rows if r["method"] == m and r["module_total_seconds"] is not None]
        if subset:
            sec = np.mean([r["module_total_seconds"]/r["source_observations"] for r in subset])*1000
            sec = max(sec, 1e-5)
            ax.scatter(sec, macro[m]["root_cm"], color=COLORS.get(m), s=25)
            ax.annotate(m, (sec, macro[m]["root_cm"]), xytext=(3, 3), textcoords="offset points", fontsize=6)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(alpha=.2)
    ax.set_xlabel("CPU module cost per source observation (ms)"); ax.set_ylabel("Root error (cm)")
    ax.set_title("Measured deterministic cost / warm learned forward estimate", fontsize=7)
    fig.tight_layout(); save(fig, "accuracy_vs_cpu_cost")
    if air:
        fig, ax = plt.subplots(figsize=(3.5, 2.7))
        for m in methods:
            values = [np.mean([r["root_cm"] for r in air if r["method"] == m and r["subset"] == subset]) for subset in ("ground_proxy", "airborne_proxy")]
            ax.plot([0, 1], values, marker="o", label=m, color=COLORS.get(m), linewidth=1, markersize=3)
        ax.set_xticks([0, 1], ["Ground proxy", "Airborne proxy"]); ax.set_ylabel("Root error (cm)"); ax.set_yscale("log"); ax.grid(alpha=.2)
        ax.legend(ncol=2, fontsize=5.5); ax.set_title("Historical GT-derived labels (temporal settings: 25 Hz)", fontsize=7)
        fig.tight_layout(); save(fig, "airborne_proxy_comparison")
    trajectories(best_det, save)


def trajectories(best_det, save):
    import matplotlib.pyplot as plt
    candidates = []
    seq_metrics = read_csv(OUT / "tables/per_sequence.csv")
    for fold in FOLDS:
        ground = [r for r in seq_metrics if r["fold"] == fold and r["variant"] == "G0"]
        for r in ground:
            d3 = next(v for v in seq_metrics if v["fold"] == fold and v["sequence"] == r["sequence"] and v["variant"] == "D3")
            candidates.append((float(d3["root_cm"])-float(r["root_cm"]), fold, r["sequence"]))
    candidates.sort()
    chosen = [candidates[int(round(q*(len(candidates)-1)))] for q in (.1, .5, .9)]
    records = []
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.5))
    for ax, (effect, fold, sequence), quantile in zip(axes, chosen, (.1, .5, .9)):
        keys = load_npz(OUT / "evaluation_keys" / f"{fold}_test.npz")
        sid = list(keys["sequences"]).index(sequence)
        seq_rows = np.flatnonzero(keys["seq_id"] == sid)
        people, counts = np.unique(keys["person_idx"][seq_rows], return_counts=True)
        person = int(people[np.argmax(counts)])
        idx = seq_rows[keys["person_idx"][seq_rows] == person]
        idx = idx[np.argsort(keys["frame_idx"][idx])]
        runs = np.split(idx, np.flatnonzero(np.diff(keys["frame_idx"][idx]) != 1)+1)
        longest = max(runs, key=len)
        middle = len(longest)//2
        idx = longest[max(0, middle-100):min(len(longest), middle+101)]
        gt = keys["gt_world"][idx]
        ax.plot(gt[:, 0], gt[:, 1], label="GT", color="black", linewidth=1.6)
        for m in dict.fromkeys(("G0", "D3", best_det, "L1", "B", "A")):
            variant = f"{m}_s1235" if m in {"L1", "B", "A"} else m
            roots = load_npz(OUT / "predictions" / fold / "test_harmonized" / f"{variant}.npz", ("root_world",))["root_world"][idx]
            ax.plot(roots[:, 0], roots[:, 1], label=m, color=COLORS.get(m), linewidth=.8, alpha=.85)
        ax.set_title(f"{sequence}\nD3−G0 rank q={quantile:g}", fontsize=7)
        ax.set_xlabel("World x (m)"); ax.set_ylabel("World y (m)"); ax.grid(alpha=.2); ax.set_aspect("equal", adjustable="datalim")
        records.append({"quantile": quantile, "sequence": sequence, "fold": fold, "person": person,
                        "first_frame": int(keys["frame_idx"][idx[0]]), "last_frame": int(keys["frame_idx"][idx[-1]]),
                        "sequence_D3_minus_G0_cm": effect, "selection": "10/50/90% ranks of per-sequence D3-G0 effect; longest identity/run; central <=201 frames; seed1235 fixed"})
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, -.11), ncol=7, fontsize=6)
    fig.tight_layout(); save(fig, "reproducible_qualitative_trajectories")
    write_csv(OUT / "tables/qualitative_selection.csv", records)


def write_reports(grouped, macro, best_det, gain_rows, profiles, air_counts, bias_rows):
    now = datetime.now(ZoneInfo("Europe/Paris")).isoformat(timespec="seconds")
    historical = json.loads((OUT / "reports/historical_ab_audit.json").read_text())
    pilot = json.loads((OUT / "validation/pilot.json").read_text())
    c = lambda method: macro[method]["root_cm"]
    best_b = min(("B_Gaussian", "B_RTS"), key=c)
    best_a = min(("A", "A_Gaussian", "A_RTS"), key=c)
    best_mlp = min(("L1", "L1_Gaussian", "L1_RTS"), key=c)
    b_match_wins = sum(grouped["B_RTS"][fold]["root_cm"] < grouped["A"][fold]["root_cm"] for fold in FOLDS)
    b_interpretation = ("Le RTS conventionnel appliqué à B compense ici l'écart à A brut en moyenne inter-match."
                        if c("B_RTS") <= c("A") else "Le RTS conventionnel réduit ici l'écart entre B et A brut sans le combler en moyenne inter-match.")
    smoothed_relation = ("A conserve une erreur plus faible que B lorsque les deux reçoivent leur RTS sélectionné sur validation."
                         if c("A_RTS") < c("B_RTS") else "B atteint une erreur au plus égale à A lorsque les deux reçoivent leur RTS sélectionné sur validation.")
    b_english = ("Conventional RTS smoothing of B matches or exceeds raw A in the match-macro mean"
                 if c("B_RTS") <= c("A") else "Conventional RTS smoothing reduces but does not close the match-macro gap from B to raw A")
    absolute = c(best_det)-c("A")
    relative = 100*absolute/c(best_det)
    relation = "inférieure" if absolute > 0 else "supérieure" if absolute < 0 else "égale"
    cpu_hours = sum((float(r["optimization_wall_seconds"])*int(r["workers"])+float(r["smart_total_seconds"]))/3600 for r in profiles)
    timing_rows = read_csv(OUT / "tables/learned_cpu_microbenchmark.csv")
    timing_ms = {m: float(np.mean([float(r["cpu_ms_per_observation"]) for r in timing_rows if r["method"] == m])) for m in ("L1", "B", "A")}
    main_table = (OUT / "tables/controlled_comparison.md").read_text()
    gains_best = next(r for r in gain_rows if r["method"] == best_det)
    bias = {r["method"]: r for r in bias_rows}
    inputs = []
    for fold in FOLDS:
        for split in ("valid", "test"):
            inputs += read_csv(OUT / "metrics" / f"{fold}_{split}_input_audit.csv")
    sign_counts = {}
    for r in inputs:
        sign_counts[r["sam3d_orientation_sign"]] = sign_counts.get(r["sam3d_orientation_sign"], 0)+1
    formula = json.loads((OUT / "reports/initialization_formula_probe.json").read_text())
    data_report = f"""# Audit des données et des entrées

65 clips validation/test ; trois folds ; timestamps vidéo décodés réutilisés, fréquence native 50 Hz vérifiée. Les clés des neuf paires sont exactement identiques entre A/B et entre seeds. Test : 847 728 clés sur 35 séquences. Aucun changement de population pour les méthodes principales. Les comptages et empreintes sont dans `evaluation_keys/` et `tables/population_by_sequence.csv`.

G0 relit directement `data/temporal_campaign/temporal_improvements_v1/<fold>/root_init_cam_normalized/<split>/<sequence>.npy`, puis applique les statistiques du même fold. Les neuf exports MLP contiennent un `root_init_norm` identique bit à bit à ces fichiers, en valid comme en test. Leur GT monde diffère de celle du contrôle uniquement dans la tolérance de conversion de 10⁻⁵ m vérifiée lors de la jointure ; l'évaluation nouvelle utilise toujours la GT exacte A/B. Les détails et empreintes sont dans `reports/*L1*provenance.json`.

La formule géométrique est `ground_hit_cam - (lowest_SAM_joint_cam - SAM_midhip_cam)`, racine BODY-25 = moyenne des hanches 9 et 12, extrinsèques `Xcam = R Xworld + t`, monde inverse `(Xcam-t) @ R`. Sur le clip pilote {formula['sequence']}, la reconstruction à partir de l'intersection au sol sauvegardée et de la pose SAM dénormalisée présente un écart médian de {formula['median_difference_m']:.3g} m et maximal de {formula['maximum_difference_m']:.3g} m, compatible avec les quantifications float32. Ce sondage géométrique n'est pas présenté comme un recalcul indépendant de toutes les intersections.

Les poses, 2D et bbox sont les sources SAM/propres du contrôle historique ; K,R,t,k sont conservés. Les 3D SAM sont dénormalisées articulation par articulation ; les 2D SAM sont multipliées par la taille image. La loss L-BFGS ne reçoit aucune articulation GT. Le projecteur conserve k1/k2 et les mêmes conventions que l'évaluateur historique. Les orientations sont héritées de la préparation historique : distribution des signes sur les 65 clips = {sign_counts}. Cette préparation consultait la pose relative GT pour vérifier le signe ; tous ces clips gardent ici +1, identique à un choix global constant. Il serait incorrect de déclarer rétrospectivement cette étape indépendante de toute annotation. Aucun signe n'est choisi ou changé dans la nouvelle inférence.

Les réseaux historiques utilisent 370 features par frame : pose SAM relative, 2D image/boîte, terrain projeté, bbox, caméra, intersection au sol et validité des articulations. Les méthodes déterministes n'exploitent pas toutes ces représentations. Les masques de visibilité/validité et la sélection de population sont ceux des données historiques annotées ; l'étude ne valide pas leur estimation automatique en déploiement. La comparaison contrôle les observations sources, la calibration, les poses relatives et l'initialisation, mais ne rend ni les représentations exploitées ni la supervision antérieure identiques.

MLP : campagne `mlp_physical_3match_3seed_20261028_v2`, neuf checkpoints complets, 1 955 843 paramètres, une frame, loss physique, 45 époques maximum/patience10. A/B : 1 278 275 paramètres, loss normalisée centrale seule, maximum60/patience10. Aucun entraînement nouveau. MLP brut : pas de fusion temporelle avec une entrée d'une frame. A/B : sortie centrale, aucune moyenne de fenêtres ou lissage implicite.

G30 n'est pas substitué à la population native. La recherche ciblée de manifestes directement réutilisables n'a pas fourni un ensemble de clés G30 correspondant à ces exports ; aucune conversion nouvelle n'est introduite pour ce complément facultatif.
"""
    (OUT / "data_audit.md").write_text(data_report)
    report = f"""# Controlled Comparison of Root Refinement Strategies

Rapport scientifique final — français. Généré le {now}. Données natives 50 Hz ; stride 1 ; contrôle A/B de novembre ; aucun nouvel entraînement.

## Objectif et motivation

Étudier si le raffinement résiduel temporel appris améliore la localisation métrique au-delà de l'optimisation géométrique et du filtrage déterministe, en fixant poses relatives, observations sources, calibration et initialisation. La proximité de la stratégie de placement de [SMART](https://arxiv.org/html/2605.31551v1) motive les alternatives de reprojection. Notre étude ne compare pas les systèmes complets, les poids, la caméra RAFT ou les poses SMPLest-X de SMART. Le [code audité](https://github.com/Sarthi316/SMART/blob/main/code/main.py) diffère de l'article ; les deux inspirations sont identifiées séparément dans `smart_implementation_audit.md`.

## Audit historique et protocole

Les 18 runs finaux, dont les deux relances, sont réutilisés ; les deux provisoires tronqués sont exclus. Les neuf paires et leurs GT sont égales élément par élément, également entre seeds. Le gain A/B historique est reproduit à **{historical['paired_reduction_pct']:.6f} %**, moyenne des réductions relatives appariées, avec poids égal aux matchs. Les chiffres 11,07 et 13,12 cm ne sont pas un rapport de moyennes utilisé comme substitut au gain apparié.

Trois folds : BRA–KOR/ENG–FRA, MOR–POR/FRA–MOR et ARG–FRA/ARG–CRO en validation/test. Trois seeds 1235,2027,31415. Évaluation de 847 728 centres à support complet, 335 611/170 336/341 781 sur 15/6/14 clips. Les paramètres nouveaux sont choisis uniquement sur la validation du fold ; les fichiers de sélection horodatés et empreintés sont écrits avant traitement test. Les grilles ne sont pas adaptées aux résultats test. Le score de match est pondéré par ses observations ; la moyenne principale donne un tiers à chaque match.

L'audit du 10 novembre reste applicable : FRA–MOR et ARG–CRO avaient participé à la sélection historique de la recette TCN. Les poids de chaque fold n'utilisent pas son test, mais ces matchs ne sont pas vierges de tout développement. Les trois seeds mesurent la variabilité de l'entraînement ; elles ne sont pas trois nouveaux matchs. Aucun test de significativité fondé sur l'indépendance des observations joueur-frame n'est effectué.

## Méthodes et hyperparamètres

G0 est le root-init effectivement ajouté au résidu A/B. Gaussian agit en monde sur les seules translations, sigmas 0/0,5/1/2/3/5/8/10 frames, demi-support au plus20. RTS local utilise un état position/vitesse, q de 0,001 à1000 m²/s³, R=0,01 m² et une fenêtre indépendante au plus41. Identité incluse parmi les candidats. Les paramètres sont choisis séparément par fold et, pour les filtres appris, par checkpoint. Les scores et choix intégraux figurent dans `tables/validation_scores.csv` et `tables/temporal_context_and_selected_parameters.csv`.

D3, inspiré du papier, optimise un centroïde vers la bbox puis les joints SAM projetés vers SAM 2D, au plus50 itérations internes par étape, gradient analytique, seules translations variables, profondeur caméra strictement positive. Les solveurs et leurs line searches sont indépendants. D4 sélectionne son propre Gaussian après D3. Le fallback dépend de la validité numérique et de la reprojection SAM, jamais du GT ; les itérés avant fallback et la convergence sont archivés.

C0/C1/C2/C3 sont des compléments inspirés du **code** SMART : cible centroïde SAM 2D et déplacements monde bornés à ±3 m en x/y et ±0,2 m en z ; C1 et C2 ajoutent les filtres locaux ; C3 réalise centroïde → nettoyage du torse MAD/interpolation/Gaussian → centroïde. Les poses relatives sont gelées, y compris dans C3. Ces solveurs indépendants à bornes continues diffèrent du batch global PyTorch et du clamp entre appels externes du code original. Leur ajout, décidé après le pilote primaire et avant tout test nouveau, est documenté et figé dans un second JSON ; aucun paramètre n'est recherché sur test. Les poids SMART ne sont jamais chargés.

MLP est la version physique finale v2, brute, aux recettes et capacités différentes du TCN. B et A sont exactement les conditions historiques. Les filtres appliqués aux réseaux utilisent leurs mêmes centres disponibles ; A + filtre local peut exploiter jusqu'à81 frames sources, B/MLP + filtre local jusqu'à41. Les RTS à trajectoire complète et Gaussian à support naturel sont rapportés séparément. L'identité, les resets, séquences et chaque frame manquante rompent le filtrage.

## Résultats principaux

{main_table.split(chr(10), 2)[2]}

## Analyses des questions scientifiques

**Q1 — Lissage conventionnel.** G0 : {c('G0'):.2f} cm ; Gaussian local : {c('D1'):.2f} cm ; RTS local : {c('D2'):.2f} cm ; RTS offline : {c('D2_offline'):.2f} cm ; A brut : {c('A'):.2f} cm. La décomposition exacte de l'erreur quadratique par segment contigu donne un biais de segment RMS de {bias['G0']['segment_bias_rms_cm']:.2f}/{bias['D1']['segment_bias_rms_cm']:.2f}/{bias['D2']['segment_bias_rms_cm']:.2f} cm pour G0/Gaussian/RTS, et une erreur centrée RMS de {bias['G0']['within_segment_centered_error_rms_cm']:.2f}/{bias['D1']['within_segment_centered_error_rms_cm']:.2f}/{bias['D2']['within_segment_centered_error_rms_cm']:.2f} cm. Ces composantes descriptives précisent ce qui relève du débruitage autour d'un décalage persistant ; un biais moyen par segment n'identifie pas une cause physique. Cette décomposition n'est jamais appliquée aux prédictions ni utilisée comme alignement pour les scores Root ou World MPJPE. Les erreurs de dérivées sont comparées aux dérivées GT ; le filtrage peut aussi atténuer le mouvement réel. Une amélioration d'une dérivée ne démontre pas à elle seule une correction des biais de placement.

**Q2 — Reprojection et précision métrique.** D3 : {c('D3'):.2f} cm contre G0 {c('G0'):.2f} cm. La reprojection vers SAM passe de {macro['G0']['reprojection_sam_px']:.4f} à {macro['D3']['reprojection_sam_px']:.4f} px ; World MPJPE passe de {macro['G0']['world_mpjpe_cm']:.2f} à {macro['D3']['world_mpjpe_cm']:.2f} cm. La figure dédiée rapporte séparément la reprojection GT, indépendante de la cible d'optimisation. Une incohérence d'échelle ou de correspondances 2D/3D peut être compensée par la profondeur sans améliorer le placement métrique ; nos chiffres décrivent l'effet, sans identifier une cause unique.

**Q3 — Alternative déterministe complète.** D4 : {c('D4'):.2f} cm ; C3 : {c('C3'):.2f} cm. La meilleure moyenne déterministe observée parmi les variantes rapportées est **{label(best_det)} : {c(best_det):.2f} cm**, retenue ici descriptivement après comparaison des méthodes (ce choix ne modifie aucun paramètre test). A brut a une erreur {relation} de {abs(absolute):.2f} cm, soit une réduction signée de {relative:.2f} % par rapport à cette alternative. MLP brut : {c('L1'):.2f} cm. Le tableau des gains décrit les observations, matchs et séquences concernés ; l'alternative {best_det} améliore G0 sur {gains_best['matches_improved']}/3 matchs et {gains_best['sequences_improved']}/35 séquences.

**Q4 — Contexte appris.** Les neuf paires A/B sont reproduites sur la population initiale ; gain relatif apparié {historical['paired_reduction_pct']:.2f} %. Cet effet concerne le TCN étudié et ses réglages hérités, et ne démontre ni une dynamique physique apprise ni l'optimalité d'une architecture mono-frame.

**Q5 — Lisser B.** B brut : {c('B'):.2f} cm ; B + Gaussian : {c('B_Gaussian'):.2f} cm ; B + RTS local : {c('B_RTS'):.2f} cm ; A brut : {c('A'):.2f} cm. La meilleure de ces deux variantes locales de B, {best_b}, diffère de A brut de {c(best_b)-c('A'):+.2f} cm. {b_interpretation} B+RTS a une erreur inférieure à A brut sur {b_match_wins}/3 moyennes de match. Cela montre pourquoi le seul gain brut A/B n'établit pas une supériorité au-delà du débruitage conventionnel. Les voisinages du postfiltre sont tronqués aux limites des centres historiques disponibles ; aucun modèle n'est réévalué en dehors de ces centres pour les tableaux. Les nombres ne rendent pas les méthodes équivalentes et n'identifient pas un mécanisme interne du réseau.

**Q6 — Complémentarité.** A brut/Gaussian/RTS local : {c('A'):.2f}/{c('A_Gaussian'):.2f}/{c('A_RTS'):.2f} cm. MLP brut/Gaussian/RTS local : {c('L1'):.2f}/{c('L1_Gaussian'):.2f}/{c('L1_RTS'):.2f} cm. Les paramètres sont choisis sur validation indépendamment des valeurs test. La meilleure moyenne locale de A est {c(best_a):.2f} cm ({best_a}) ; celle du MLP est {c(best_mlp):.2f} cm ({best_mlp}). {smoothed_relation} A+RTS peut toutefois utiliser jusqu'à81 frames sources, contre41 pour B+RTS ; cette expérience de complémentarité n'isole donc pas un contexte source de taille identique. Les recettes MLP/TCN empêchent aussi d'interpréter toutes ces différences comme une isolation du seul débruitage.

**Q7 — Conditions.** `stratified_results.csv` donne des bins fixes d'erreur d'initialisation, de profondeur caméra, de hauteur apparente, de vitesse GT, de hauteur du bassin, d'accélération GT et de changement d'orientation de la vitesse horizontale. Les dérivées utilisent uniquement des frames adjacentes sans reset ; l'angle n'est défini que si les deux vitesses horizontales sont au moins0,5 m/s. La GT pseudo-annotée peut être bruitée : ces bins sont descriptifs, sans preuve de mouvement physique appris. Les labels de phases aériennes historiques sont joints par clés exactes, avec couverture explicite. Leur ancien script utilisait un paramètre25 Hz pour les opérations temporelles : ils sont donc présentés comme un proxy exploratoire hérité, sans durées corrigées ni nouvelle annotation. Ils ne deviennent pas un protocole principal50 Hz silencieusement. Les exemples qualitatifs sont choisis aux rangs10/50/90 % de l'effet D3−G0 par séquence, puis sur l'identité et le segment les plus longs, au centre de ce segment ; seed1235 fixée. Ce sont des exemples sélectionnés selon une règle publiée, pas des preuves de fréquence ou de significativité.

## Coût et validation

18 tests unitaires critiques passent avant campagne, y compris translation synthétique exacte, gradient, identités/séquences/gaps/NaN, profondeur/fallback, support41, équivalence Kalman historique et RTS indépendant, protection validation/test et dérivées GT. Le pilote médian {pilot['sequence']} comporte {pilot['n_evaluated']} centres, couverture100 %, fallback {100*pilot['fallback_fraction']:.3f} %, différence maximale référence/rapide {pilot['maximum_fast_reference_difference_m']:.3g} m. Le pilote primaire conservait un coût projeté de 0,51 CPU-heure ; avec les alternatives du code, {pilot['projected_cpu_hours']:.2f} CPU-heure.

Les phases d'optimisation et de sauvegarde sur validation et test totalisent environ **{cpu_hours:.3f} heures murales cumulées à un CPU** selon les chronométrages par séquence. Cela inclut les écritures des chunks de reprise de L-BFGS, mais exclut le chargement des sources, la compilation initiale, la sélection des filtres et l'évaluation ; ce n'est pas le `TotalCPU` exact Slurm. Aucun GPU n'est requis. Les coûts source et post-traitement sont dans `compute_cost.csv` ; les phases I/O/prétraitement font l'objet d'un profil distinct, exact numériquement et susceptible de cache chaud. Le pic mémoire et le CPU effectif Slurm sont archivés quand disponibles. Un microbenchmark distinct recharge les checkpoints existants de seed1235 dans chaque fold et mesure le forward CPU float32 avec ajout du résidu : MLP {timing_ms['L1']:.4f} ms/observation, B {timing_ms['B']:.4f} et A {timing_ms['A']:.4f}, moyennes des folds. Il utilise un batch réel de64 centres du clip médian de validation, répété après warmup, un thread et cinq répétitions de chronométrage ; aucune GT de position n'est chargée pour ses entrées. Les sorties sont comparées aux archives, avec tolérance2×10⁻⁵ en coordonnées normalisées. Les chiffres de débit ne sont pas le temps mesuré d'une nouvelle inférence test complète ni un benchmark GPU. Le graphique coût/précision distingue donc les coûts déterministes réellement mesurés et l'extrapolation indicative de ce forward chaud, avec coût de filtre mesuré. Les tableaux scientifiques continuent à utiliser les prédictions historiques ; SAM 3D Body est exclu de tous ces coûts.

## Reproductibilité et limites

Les exports, masques, clés, checkpoints référencés et empreintes, grilles et sélections sont conservés. Les snapshots de code et dépendances sont dans `source/benchmark_snapshot/` et `reports/`. Les chunks indépendants sont atomiques et réutilisables ; une divergence de code/config bloque leur adoption. Les artefacts historiques ne sont pas écrasés et aucun push n'est effectué.

Le Local MPJPE est identique à précision numérique sur la population commune pour toutes les variantes, vérifié à partir des articulations reconstruites ; il vaut environ {macro['G0']['local_mpjpe_cm']:.3f} cm en moyenne inter-match. Aucune pose relative n'est optimisée ou filtrée. Les modèles appris disposent d'une supervision préalable et de représentations supplémentaires ; leur avantage éventuel n'isole pas le seul choix d'optimiseur. Trois matchs ne justifient pas une significativité généralisée. Les caméras/bbox/masques propres sont hérités du contrôle, non une démonstration de robustesse à leur estimation. Les réglages TCN exposés historiquement, le proxy aérien hérité, les contextes offline plus larges et les différences exactes avec SMART doivent accompagner toute utilisation des résultats.

Les points d'implémentation et observations scientifiques sont détaillés dans `data_audit.md`, `historical_ab_audit.md`, `smart_implementation_audit.md` et `experiment_plan.md`. Aucun G30 nouveau n'est mélangé au résultat natif. Aucun résultat de système SMART complet n'est revendiqué.

## Conclusions soutenues

Le raffinement appris corrige ici une part du décalage métrique que les filtres appliqués à Ground ne suppriment pas : MLP brut {c('L1'):.2f} cm et A brut {c('A'):.2f} cm, contre {c(best_det):.2f} cm pour la meilleure alternative déterministe observée. Le biais de segment RMS reste proche de {bias['D2']['segment_bias_rms_cm']:.2f} cm après RTS sur Ground, malgré une diminution de sa composante centrée. Cette comparaison inclut toutefois un accès préalable différent à la supervision ; elle n'isole pas le seul optimiseur.

L'accès aux voisins dans le TCN conserve son gain brut apparié de {historical['paired_reduction_pct']:.2f} %. {b_interpretation} Il serait donc injustifié d'utiliser cette seule ablation brute pour affirmer que le contexte temporel appris dépasse le débruitage conventionnel : B+RTS atteint {c('B_RTS'):.2f} cm, et MLP+RTS {c('L1_RTS'):.2f} cm, contre A brut {c('A'):.2f} cm. A+RTS fournit {c('A_RTS'):.2f} cm et reste complémentaire au filtrage dans ces données, avec un support source potentiellement plus large (jusqu'à 81 frames). Ces résultats distinguent l'intérêt du résidu supervisé, l'effet des voisins dans l'architecture étudiée et l'effet d'un postfiltre.

La dissociation entre reprojection et précision métrique est directement mesurée ; une loss d'image mieux optimisée ne garantit pas une meilleure localisation. L'étude ne démontre ni une dynamique physique interne du TCN, ni une comparaison complète avec SMART, ni une indépendance de développement non satisfaite historiquement.
"""
    for before, after in (("jusqu'à81", "jusqu'à 81"), ("contre41", "contre 41"), ("au moins0,5", "au moins 0,5"),
                          ("paramètre25 Hz", "paramètre 25 Hz"), ("principal50 Hz", "principal à 50 Hz"),
                          ("rangs10/50/90", "rangs 10/50/90"), ("seed1235", "seed 1235"), ("de64", "de 64"),
                          ("support41", "support de 41 frames"), ("couverture100 %", "couverture 100 %"), ("à1000", "à 1000")):
        report = report.replace(before, after)
    (OUT / "final_report.md").write_text(report)
    summary = f"""# Synthèse pour le manuscrit IEEE TCSVT

Question : le raffinement temporel appris apporte-t-il une meilleure localisation métrique que des alternatives géométriques et temporelles classiques, à poses relatives et initialisation fixées ? Population native : 35 clips, 847 728 observations à50 Hz, stride1, exactement les centres full-support du contrôle A/B ; trois folds et trois seeds, moyenne à poids égal des matchs. Les nouvelles grilles sont figées puis sélectionnées exclusivement sur validation.

Root Error moyen : Ground {c('G0'):.2f} cm ; Gaussian {c('D1'):.2f} ; RTS local {c('D2'):.2f} ; L-BFGS inspiré du papier {c('D3'):.2f} ; L-BFGS+Gaussian {c('D4'):.2f} ; MLP brut {c('L1'):.2f} ; TCN B brut {c('B'):.2f} ; TCN A brut {c('A'):.2f}. Meilleure alternative déterministe rapportée : {label(best_det)}, {c(best_det):.2f} cm. Variantes inspirées du code SMART rapportées séparément, sans poids ni pose relative SMART.

L'ablation A/B est reproduite : réduction relative appariée {historical['paired_reduction_pct']:.2f} %, neuf paires sur neuf. B+Gaussian/RTS local : {c('B_Gaussian'):.2f}/{c('B_RTS'):.2f} cm ; A+Gaussian/RTS local : {c('A_Gaussian'):.2f}/{c('A_RTS'):.2f} cm. {b_interpretation} {smoothed_relation} Le Local MPJPE reste identique entre méthodes de translation ({macro['G0']['local_mpjpe_cm']:.3f} cm). La reprojection SAM de D3 est {macro['D3']['reprojection_sam_px']:.4f} px, contre {macro['G0']['reprojection_sam_px']:.4f} px pour Ground ; sa précision métrique doit être rapportée simultanément.

18 tests critiques et un pilote validation passent ; phases optimisation/checkpoints ≈{cpu_hours:.2f} heures cumulées à un CPU sur validation+test, hors filtres, évaluation et chargement des sources. Aucune nouvelle inférence SAM ni aucun entraînement. Les prédictions apprises sont réutilisées ; un microbenchmark de forward CPU sur validation donne MLP/B/A : {timing_ms['L1']:.3f}/{timing_ms['B']:.3f}/{timing_ms['A']:.3f} ms/observation en batch64 chaud, hors SAM. Les livrables centraux sont `tables/controlled_comparison.tex`, sa version compacte, les tableaux de lissage et offline, et les figures PDF.

Limites à écrire : trois matchs ; dépendance de la recette TCN à une recherche historiquement exposée à FRA–MOR et ARG–CRO ; supervision et capacités différentes du MLP/TCN ; pas de reproduction complète de SMART ; filtres offline plus larges et A+filtre jusqu'à81 frames sources ; proxy aérien historique réglé à25 Hz ; caméras/bbox/validités propres au contrôle. Aucun argument de dynamique physique apprise ou de significativité joueur-frame n'est soutenu.
"""
    (OUT / "reports/manuscript_one_page_fr.md").write_text(summary)
    english = f"""To assess whether metric localization gains can be reproduced by conventional refinement, we extended our neighbor-observation control with translation-only Gaussian smoothing, constant-velocity Kalman/RTS smoothing, and SMART-inspired reprojection optimization. All strategies retain the same SAM relative poses, source observations, calibration, geometric initialization, and 847,728 historical full-support test centers from 35 clips at 50 Hz (stride 1). Filter parameters were selected exclusively on the corresponding validation fold. Learned results summarize three seeds, and the reported mean weights the three matches equally. The optimization inspired by the SMART paper and the additional variants inspired by its public code are distinguished explicitly; no SMART weights or relative-pose refiner are used.

Ground initialization, Gaussian smoothing, local RTS, and the paper-inspired L-BFGS variant yield mean root errors of {c('G0'):.2f}, {c('D1'):.2f}, {c('D2'):.2f}, and {c('D3'):.2f} cm, respectively. The best deterministic alternative evaluated here reaches {c(best_det):.2f} cm ({label(best_det)}), while the raw MLP, repeated-center TCN (B), and temporal TCN (A) obtain {c('L1'):.2f}, {c('B'):.2f}, and {c('A'):.2f} cm. The original paired A/B reduction is reproduced at {historical['paired_reduction_pct']:.2f}%; applying Gaussian/local RTS to B gives {c('B_Gaussian'):.2f}/{c('B_RTS'):.2f} cm, and applying them to A gives {c('A_Gaussian'):.2f}/{c('A_RTS'):.2f} cm. {b_english}; postfiltering A uses up to 81 source frames, versus 41 for postfiltering B. L-BFGS changes SAM reprojection error from {macro['G0']['reprojection_sam_px']:.4f} to {macro['D3']['reprojection_sam_px']:.4f} pixels, highlighting the need to evaluate metric accuracy separately from image consistency. These observations do not establish learned physical dynamics or a full-system comparison with SMART. The inherited TCN recipe had previously been selected using clips from FRA–MOR and ARG–CRO, and learned methods additionally benefit from training supervision.
"""
    (OUT / "reports/section_IV_C_en.md").write_text(english)
    context = f"""# État final — comparaison contrôlée des raffinements de racine

Terminé le {now}. Aucun nouvel entraînement, aucune inférence SAM, aucun push ; artefacts historiques conservés.

- 18 runs A/B audités ; 847 728 observations test ; clés/GT identiques entre A/B et seeds ; gain apparié reproduit {historical['paired_reduction_pct']:.6f} %.
- Grilles principales figées avant validation ; complément inspiré du code SMART figé après le pilote primaire et avant test. Choix par validation verrouillés avant traitement test de chaque fold.
- 18 tests critiques et pilote passent. Optimisation primaire et alternatives du code exécutées sur CPU ; filtres locaux, offline et sorties apprises brutes/lissées évalués sur les mêmes clés.
- Ground {c('G0'):.2f} cm ; meilleur déterministe {best_det} {c(best_det):.2f} cm ; MLP {c('L1'):.2f} ; B {c('B'):.2f} ; A {c('A'):.2f}. B+Gaussian/RTS {c('B_Gaussian'):.2f}/{c('B_RTS'):.2f} ; A+Gaussian/RTS {c('A_Gaussian'):.2f}/{c('A_RTS'):.2f} cm.
- Livrables : tableau principal Markdown/CSV/LaTeX et version compacte ; tableaux complémentaires ; figures vectorielles ; rapport français ; synthèse manuscrit ; deux paragraphes anglais ; empreintes, configs, prédictions, clés et masques.
- Limites : exposition historique de deux matchs aux réglages TCN ; différences de supervision/recettes ; variantes SMART-inspired seulement ; contextes plus larges des variantes offline et de A lissé ; proxy aérien hérité de réglages25 Hz ; coût appris issu d'un microbenchmark CPU chaud de validation, pas d'une inférence test complète/GPU ; pas de compilation LaTeX disponible dans l'environnement.

Prochaine étape scientifique : intégrer les tableaux et les limites au manuscrit, puis décider séparément si une confirmation à hyperparamètres historiquement indépendants est nécessaire. Tout nouvel entraînement requiert un accord. Réexécution des traitements interrompus : scripts et empreintes dans `scripts/root_refinement/` et `source/benchmark_snapshot/`.
"""
    (OUT / "context.md").write_text(context)


def population_tables(rows):
    from .common import cam_to_world, fingerprint, mlp_path
    from .data import load_labels, load_observations
    maxima, intersections = [], []
    for fold in FOLDS:
        source = load_npz(OUT / "predictions" / fold / "test_source_roots.npz")
        keys = load_npz(OUT / "evaluation_keys" / f"{fold}_test.npz")
        gt = np.full_like(source["G0"], np.nan)
        for sid, name in enumerate(keys["sequences"]):
            take = np.flatnonzero(source["seq_id"] == sid)
            p, frame = source["person_idx"][take], source["frame_idx"][take]
            obs = load_observations(fold, "test", str(name))
            labels = load_labels(fold, "test", str(name))
            gt[take] = cam_to_world(labels["root_cam"][p, frame], obs.R[frame], obs.t[frame])
        for method in ("G0", "D3", "C0", "C3"):
            root = source[method]
            valid = np.isfinite(root).all(-1) & np.isfinite(gt).all(-1)
            maxima.append({"fold": fold, "method": method, "source_predictions": len(root), "maximal_finite_gt_roots": int(valid.sum()),
                           "root_cm": float(np.linalg.norm(root[valid]-gt[valid], axis=-1).mean()*100),
                           "scope": "all finite source observations, not the historical filtered centres; descriptive only",
                           "key_sha256": fingerprint(keys["sequences"], source["seq_id"][valid], source["person_idx"][valid], source["frame_idx"][valid])})
        for method in ("L1", "B", "A"):
            for seed in SEEDS:
                if method == "L1":
                    a = load_npz(mlp_path(fold, seed, "test"), ("root_world_pred_m", "root_world_gt_m", "seq_id"))
                    predicted, truth = a["root_world_pred_m"], a["root_world_gt_m"]
                else:
                    from .common import ab_path
                    a = load_npz(ab_path(fold, method, seed, "test"), ("pred_world", "gt_world"))
                    predicted, truth = a["pred_world"], a["gt_world"]
                valid = np.isfinite(predicted).all(-1) & np.isfinite(truth).all(-1)
                maxima.append({"fold": fold, "method": f"{method}_s{seed}", "source_predictions": len(predicted),
                               "maximal_finite_gt_roots": int(valid.sum()), "root_cm": float(np.linalg.norm(predicted[valid]-truth[valid], axis=-1).mean()*100),
                               "scope": "original saved export; different method-specific population; not the harmonized table"})
        intersection = np.ones(len(keys["seq_id"]), bool)
        for row in [r for r in rows if r["fold"] == fold and method_name(r["variant"]) in MAIN]:
            p = load_npz(OUT / "predictions" / fold / "test_harmonized" / f"{row['variant']}.npz", ("valid_mask", "key_sha256", "seq_id", "person_idx", "frame_idx"))
            assert p["key_sha256"].item() == keys["key_sha256"].item()
            for field in ("seq_id", "person_idx", "frame_idx"):
                np.testing.assert_array_equal(p[field], keys[field])
            intersection &= p["valid_mask"]
        assert intersection.all(), "Main population unexpectedly changed"
        from .common import write_npz
        write_npz(OUT / "evaluation_keys" / f"{fold}_common_intersection.npz", common_mask=intersection,
                  **{field: keys[field] for field in ("sequences", "seq_id", "person_idx", "frame_idx", "key_sha256")})
        intersections.append({"fold": fold, "historical": len(intersection), "common_intersection": int(intersection.sum()),
                              "coverage": float(intersection.mean()), "key_sha256": keys["key_sha256"].item()})
    write_csv(OUT / "tables/maximal_populations_root_only.csv", maxima)
    write_csv(OUT / "tables/common_intersection.csv", intersections)


def run():
    OUT.mkdir(exist_ok=True)
    (OUT / "tables").mkdir(exist_ok=True)
    rows, grouped, macro = collect()
    historical = json.loads((OUT / "reports/historical_ab_audit.json").read_text())
    for pair in [p for p in historical["pairs"] if p["split"] == "test"]:
        for method in ("A", "B"):
            result = next(r for r in rows if r["fold"] == pair["fold"] and r["variant"] == f"{method}_s{pair['seed']}")
            assert abs(result["root_cm"]-pair[f"{method}_cm"]) < 1e-10
    table(MAIN, grouped, macro, "controlled_comparison", "Controlled Comparison of Root Refinement Strategies")
    table(tuple(f"{method}{suffix}" for method in ("L1", "B", "A") for suffix in ("", "_Gaussian", "_RTS")),
          grouped, macro, "learned_smoothing", "Deterministic Smoothing of Learned Root Predictions")
    offline_methods = ("G0", "D1_offline", "D2_offline", "D2_causal", "D6", "D4_offline", "D6_offline", "D5_SMARTpost",
                       "C0", "C1", "C2", "C3", "L1_RTSoffline", "B_RTSoffline", "A_RTSoffline", "A")
    table(offline_methods, grouped, macro, "secondary_refinements", "Secondary Context and Code-Inspired Alternatives")
    sequences, runtimes = supplementary(rows, grouped, macro)
    gain_rows = gain_tables(grouped, macro)
    deterministic = [m for m in macro if m.split("_")[0] not in {"L1", "A", "B"} and m != "D3_before_fallback"]
    best_det = min(deterministic, key=lambda m: macro[m]["root_cm"])
    displayed = list(dict.fromkeys((*MAIN, best_det, "C3", "D2_offline")))
    bias_rows = pairwise_and_bias(displayed, macro)
    stratified = strata(displayed)
    air, air_counts = historical_airborne(displayed)
    cost_rows, profiles = costs(list(macro), runtimes)
    from .profiling import run as profile_data
    profile_data()
    population_tables(rows)
    figures(grouped, macro, best_det, stratified, air, cost_rows)
    write_reports(grouped, macro, best_det, gain_rows, profiles, air_counts, bias_rows)
    # Compact IEEE option: same values and grouped rows, shorter explanatory note.
    text = (OUT / "tables/controlled_comparison.tex").read_text()
    a, b = text.index("\\parbox"), text.index("\\end{table}")
    note = ("\\parbox{\\columnwidth}{\\vspace{2pt}\\tiny Shared initialization/poses, 50 Hz, stride 1. "
            "Learned: three seeds (sample SD). Mean: equal match weights. Filters selected on validation; "
            "local Gaussian/RTS and A are noncausal. L-BFGS is SMART-inspired; see protocol for code differences and inherited tuning exposure.}\n")
    (OUT / "tables/controlled_comparison_compact.tex").write_text(text[:a]+note+text[b:])
    # Refresh the final source snapshot without touching any historical artifact.
    versions = {}
    for directory, pattern in ((ROOT / "experiments/root_refinement", "*.py"), (ROOT / "configs/root_refinement", "*.json"), (ROOT / "scripts/root_refinement", "*")):
        for path in directory.glob(pattern):
            if path.is_file():
                rel = path.relative_to(ROOT)
                dst = OUT / "source/benchmark_snapshot" / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dst)
                versions[str(rel)] = sha256(path)
    p = ROOT / "tests/test_root_refinement_benchmark.py"
    dst = OUT / "source/benchmark_snapshot/tests" / p.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, dst)
    versions[str(p.relative_to(ROOT))] = sha256(p)
    dependencies = {}
    for path in list((ROOT / "src/field_converter").rglob("*.py"))+list((ROOT / "experiments/temporal_campaign").glob("*.py")):
        rel = path.relative_to(ROOT)
        dependencies[str(rel)] = sha256(path)
        dst = OUT / "source/benchmark_snapshot" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)
    import scipy, numba, matplotlib
    write_json(OUT / "reports/final_code_versions.json", {"git_head": "55607d764481cb18b1f6d3f95a1855bf6eec53fb", "files": versions,
               "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "numba": numba.__version__,
               "matplotlib": matplotlib.__version__, "host": platform.node(), "prior_dirty_workspace_preserved": True,
               "existing_source_snapshot_sha256": dependencies})
    write_json(OUT / "reports/completion.json", {"status": "complete", "methods": len(macro), "fold_seed_variant_results": len(rows),
               "n_test_keys": 847728, "population_unchanged": True, "historical_paired_reduction_pct": historical["paired_reduction_pct"],
               "main_root_cm": {m: macro[m]["root_cm"] for m in MAIN}, "best_deterministic": best_det,
               "best_deterministic_root_cm": macro[best_det]["root_cm"], "new_training": False,
               "figures_pdf": sorted(p.name for p in (OUT / "figures").glob("*.pdf"))})
    print(json.dumps({"status": "complete", "main": {m: macro[m]["root_cm"] for m in MAIN}, "best_deterministic": best_det}, indent=2), flush=True)


if __name__ == "__main__":
    run()
