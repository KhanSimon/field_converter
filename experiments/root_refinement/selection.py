"""Validation-only selection with a frozen artifact required before test use."""
from __future__ import annotations

import json
import time

import numpy as np

from .common import OUT, ROOT, sha256, write_csv, write_json
from .methods import smooth_rows


def candidates(family, config):
    if family == "identity":
        return [{"family": "identity"}]
    if family == "smart_mad_gaussian":
        return [{"family": "smart_mad_gaussian"}]
    if family in {"gaussian", "gaussian_full"}:
        return [{"family": "gaussian", "sigma_frames": s, "radius": 20 if family == "gaussian" else 10000}
                for s in config["gaussian_sigma_frames"]]
    return [{"family": "identity"}] + [{"family": family, "q": q, "r": config["rts_r_m2"]}
                                       for q in config["rts_q_m2_s3"]]


def filtered(source, root, spec):
    return smooth_rows(root, source["seq_id"], source["person_idx"], source["frame_idx"],
                       source["timestamps_s"], source["reset_mask"], spec)


def select_validation(source, root, gt, evaluation_indices, family, config, *, split):
    if split != "valid":
        raise ValueError("Hyperparameters may only be selected on validation")
    table, best, best_score = [], None, float("inf")
    for spec in candidates(family, config):
        start = time.perf_counter()
        prediction = filtered(source, root, spec)[evaluation_indices]
        if not np.isfinite(prediction).all():
            raise ValueError("Filter lost expected validation observations")
        score = float(np.linalg.norm(prediction-gt, axis=-1).mean())
        table.append({"spec": spec, "root_cm": score*100, "seconds": time.perf_counter()-start})
        if score < best_score-1e-12:
            best, best_score = spec, score
    assert best is not None
    return best, table


def freeze_selection(fold, choices, tables, config, *, split="valid"):
    if split != "valid":
        raise ValueError("Cannot freeze a test-selected configuration")
    payload = {"fold": fold, "selection_split": "valid", "config_sha256": sha256(ROOT / "configs/root_refinement/controlled_50hz.json"),
               "methods_sha256": sha256(ROOT / "experiments/root_refinement/methods.py"),
               "selection_sha256": sha256(ROOT / "experiments/root_refinement/selection.py"),
               "smart_secondary_sha256": sha256(ROOT / "experiments/root_refinement/smart_reference.py"),
               "smart_secondary_config_sha256": sha256(ROOT / "configs/root_refinement/smart_code_secondary.json"),
               "choices": choices, "scores": tables, "rule": config["selection"]}
    destination = OUT / "validation" / f"{fold}_selected.json"
    if destination.exists():
        old = json.loads(destination.read_text())
        for key in ("fold", "selection_split", "config_sha256", "methods_sha256", "selection_sha256", "smart_secondary_sha256", "smart_secondary_config_sha256", "choices"):
            assert old[key] == payload[key], f"Frozen selection changed: {key}"
        return old
    write_json(destination, payload)
    rows = []
    for variant, values in tables.items():
        for i, value in enumerate(values):
            rows.append({"fold": fold, "variant": variant, "candidate": i, "validation_root_cm": value["root_cm"],
                         "seconds": value["seconds"], "spec": json.dumps(value["spec"], sort_keys=True),
                         "selected": value["spec"] == choices[variant]})
    write_csv(OUT / "validation" / f"{fold}_scores.csv", rows)
    return payload


def require_frozen(fold):
    payload = json.loads((OUT / "validation" / f"{fold}_selected.json").read_text())
    assert payload["selection_split"] == "valid"
    assert payload["config_sha256"] == sha256(ROOT / "configs/root_refinement/controlled_50hz.json")
    assert payload["methods_sha256"] == sha256(ROOT / "experiments/root_refinement/methods.py")
    assert payload["selection_sha256"] == sha256(ROOT / "experiments/root_refinement/selection.py")
    assert payload["smart_secondary_sha256"] == sha256(ROOT / "experiments/root_refinement/smart_reference.py")
    assert payload["smart_secondary_config_sha256"] == sha256(ROOT / "configs/root_refinement/smart_code_secondary.json")
    return payload
