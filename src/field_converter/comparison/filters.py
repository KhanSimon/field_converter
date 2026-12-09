from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from field_converter.ablation.common import write_json_atomic
from field_converter.comparison.prepare import file_hash
from field_converter.evaluation.trajectory_cache import TrajectoryCache
from field_converter.postprocessing import SmoothingConfig


def filter_candidates(settings: dict[str, Any]) -> list[SmoothingConfig]:
    rng = np.random.default_rng(int(settings["seed"]))
    common = {"support_s": float(settings["support_s"]), "window_s": min(.4, float(settings["support_s"])),
              "max_gap_s": float(settings["max_gap_s"])}
    candidates = [SmoothingConfig(**common)]
    def logarithmic(key: str) -> float:
        low, high = settings["ranges"][key]
        if not 0 < low <= high:
            raise ValueError(f"Smoothing search range {key} must be positive")
        return float(np.exp(rng.uniform(np.log(low), np.log(high))))
    for _ in range(int(settings["trials_per_family"])):
        candidates.append(SmoothingConfig(family="gaussian", **common, sigma_s=logarithmic("sigma_s")))
        window = logarithmic("window_s")
        if window > common["support_s"] + 1e-12:
            raise ValueError("SG search duration exceeds the bounded physical context")
        sg = {**common, "window_s": window}
        candidates.append(SmoothingConfig(family="savgol", **sg, polyorder=int(rng.choice(settings["polyorders"]))))
        parameters = {key: logarithmic(key) for key in ("process_noise", "measurement_var", "initial_velocity_var")}
        for family in ("kalman", "rts"):
            candidates.append(SmoothingConfig(family=family, **common, **parameters))
    return candidates


def fit_filters(validation_cache_path: Path, settings: dict[str, Any], output_path: Path) -> dict[str, Any]:
    if validation_cache_path.name != "valid_cache.npz":
        raise ValueError("Filter tuning accepts the validation cache only")
    cache = TrajectoryCache.load(validation_cache_path)
    if str(cache.arrays["split_name"].item()) != "valid":
        raise ValueError("Filter cache provenance must declare the validation split")
    trace, best = [], {}
    for candidate in filter_candidates(settings):
        score = cache.root_score(cache.filtered(candidate))
        row = {"filter": candidate.to_dict(), "world_root_error_mean_m": score}
        trace.append(row)
        if candidate.family not in best or score < best[candidate.family]["world_root_error_mean_m"]:
            best[candidate.family] = row
    # RTS sees the entire segment; report it separately from the main choice.
    main = min((row for family, row in best.items() if family != "rts"), key=lambda row: row["world_root_error_mean_m"])
    result = {"source_split": "valid", "source_cache": str(validation_cache_path),
              "source_cache_sha256": file_hash(validation_cache_path), "search_seed": settings["seed"],
              "selection_metric": "world_root_error_mean_m", "search": settings,
              "selected_filter": main["filter"], "selected_valid_error_m": main["world_root_error_mean_m"],
              "families": best, "trials": trace,
              "rts_note": "whole-segment offline reference, excluded from main filter-family selection"}
    write_json_atomic(output_path, result)  # frozen before opening any test cache
    return result
