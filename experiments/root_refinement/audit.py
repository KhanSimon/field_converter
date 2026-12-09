"""Recompute the nine historical pairs and freeze their exact evaluation keys."""
from __future__ import annotations

import copy
import json

import numpy as np
import yaml

from .common import AB, DATA, FOLDS, MLP, OUT, ROOT, SEEDS, ab_path, fingerprint, load_npz, sha256, write_csv, write_json, write_npz


def run():
    rows, populations, sources = [], [], []
    expected = {"eng_fra": 335611, "fra_mor": 170336, "arg_cro": 341781}
    for fold in FOLDS:
        configs = {}
        for split in ("valid", "test"):
            ref = load_npz(ab_path(fold, "A", SEEDS[0], split))
            keys = np.stack([ref[k] for k in ("seq_id", "person_idx", "frame_idx")], -1)
            if len(np.unique(keys, axis=0)) != len(keys):
                raise AssertionError("Duplicate A/B reference keys")
            if split == "test":
                assert len(keys) == expected[fold]
            digest = fingerprint(ref["sequences"], ref["seq_id"], ref["person_idx"], ref["frame_idx"])
            write_npz(OUT / "evaluation_keys" / f"{fold}_{split}.npz", **{
                k: ref[k] for k in ("sequences", "seq_id", "person_idx", "frame_idx", "gt_world")},
                key_sha256=np.array(digest), valid_mask=np.isfinite(ref["gt_world"]).all(-1))
            for sid, name in enumerate(ref["sequences"]):
                populations.append({"fold": fold, "split": split, "sequence": str(name),
                                    "n": int((ref["seq_id"] == sid).sum()), "population_sha256": digest})
            for seed in SEEDS:
                scores = {}
                for condition in ("A", "B"):
                    path = ab_path(fold, condition, seed, split)
                    pred = load_npz(path)
                    for key in ("sequences", "seq_id", "person_idx", "frame_idx", "gt_world"):
                        assert np.array_equal(ref[key], pred[key]), (fold, seed, condition, split, key)
                    assert np.isfinite(pred["pred_world"]).all()
                    error = np.linalg.norm(pred["pred_world"] - pred["gt_world"], axis=-1)
                    np.testing.assert_allclose(error, pred["err_world"], atol=1e-12, rtol=1e-12)
                    scores[condition] = float(error.mean())
                    run_name = f"control_{condition}_tcn_{fold}_s{seed}"
                    report = AB / "eval_reports" / run_name
                    state = json.loads((report / "state.json").read_text())
                    assert state["stop_reason"] == "early_stopping"
                    assert state["epochs_cap"] == 60 and state["early_stopping_patience"] == 10
                    assert state["full_support_only"] and len(error) == state["inventory"][split]["retained_after_stride"]
                    if split == "test":
                        cfg = yaml.safe_load((report / "config_used.yaml").read_text())
                        normalized = copy.deepcopy(cfg)
                        normalized.pop("run_name")
                        normalized["control"].pop("condition")
                        configs[condition, seed] = normalized
                        checkpoint = AB / "checkpoints" / run_name / "best.pt"
                        assert checkpoint.exists(), checkpoint
                        stats = DATA / fold / "features_normalized/normalization_stats.npz"
                        splits = stats.parent / "split.json"
                        assert sha256(stats) == state["normalization_stats_sha256"]
                        assert sha256(splits) == state["split_json_sha256"]
                        sources.append({"method": condition, "fold": fold, "seed": seed,
                            "run_name": run_name, "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
                            "config": str(report / "config_used.yaml"), "config_file_sha256": sha256(report / "config_used.yaml"),
                            "state": str(report / "state.json"), "stats_sha256": sha256(stats), "split_sha256": sha256(splits),
                            "epochs": state["epochs_done"], "best_epoch": state["best_epoch"], "stop_reason": state["stop_reason"],
                            "test_predictions_sha256": sha256(path)})
                rows.append({"fold": fold, "split": split, "seed": seed, "n": len(keys),
                             "A_cm": scores["A"] * 100, "B_cm": scores["B"] * 100,
                             "paired_reduction_pct": 100 * (scores["B"] - scores["A"]) / scores["B"],
                             "key_sha256": digest})
                print(f"audit {fold}/{split}/{seed}: A={scores['A']*100:.6f}, B={scores['B']*100:.6f}", flush=True)
        for seed in SEEDS:
            assert configs["A", seed] == configs["B", seed], (fold, seed, "config mismatch")
    test = [r for r in rows if r["split"] == "test"]
    macro = float(np.mean([r["paired_reduction_pct"] for r in test]))
    assert abs(macro - 15.41) < .01, macro
    assert all(r["A_cm"] < r["B_cm"] for r in test)
    summary = {"status": "passed", "paired_reduction_pct": macro, "n_test": sum(expected.values()),
               "same_keys_and_gt_across_all_six_runs_per_fold": True, "finite_predictions": True,
               "excluded": "*__PROVISOIRE_time_budget_tronque_2026-11-05",
               "n_independent_matches": 3, "seeds_are_not_independent_matches": True,
               "historical_hyperparameter_exposure": "FRA_MOR and ARG_CRO (audit 2026-11-10)",
               "pairs": rows, "sources": sources}
    write_json(OUT / "reports/historical_ab_audit.json", summary)
    write_csv(OUT / "tables/historical_ab_pairs.csv", rows)
    write_csv(OUT / "tables/population_by_sequence.csv", populations)
    write_csv(OUT / "tables/learned_provenance.csv", sources)
    lines = ["# Audit A/B recalculé", "", f"18 runs finaux ; {sum(expected.values()):,} observations test uniques ; 9 paires.",
             f"Réduction relative appariée : **{macro:.6f} %**, moyenne des seeds puis moyenne à poids égal des trois matchs.",
             "Identifiants et GT identiques entre A/B et entre les trois seeds, en valid comme en test ; prédictions finies.",
             "Fichiers des clés et empreintes dans `evaluation_keys/`, comptages par séquence et résultats par paire dans `tables/`.",
             "", "| Match | A (cm) | B (cm) | Gain apparié (%) |", "|---|---:|---:|---:|"]
    for fold in FOLDS:
        subset = [r for r in test if r["fold"] == fold]
        a, b = [r["A_cm"] for r in subset], [r["B_cm"] for r in subset]
        lines.append(f"| {fold} | {np.mean(a):.2f} ± {np.std(a,ddof=1):.2f} | {np.mean(b):.2f} ± {np.std(b,ddof=1):.2f} | {np.mean([r['paired_reduction_pct'] for r in subset]):.2f} |")
    lines += ["", "Les deux runs provisoires sont exclus. Les réglages historiques ont été exposés à FRA–MOR et ARG–CRO lors de leur sélection antérieure. La comparaison appariée reste informative ; elle ne constitue pas une confirmation sur trois matchs vierges de tout développement."]
    (OUT / "historical_ab_audit.md").write_text("\n".join(lines) + "\n")
    return summary
