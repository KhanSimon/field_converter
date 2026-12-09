from __future__ import annotations

import csv
import json
import resource
import time

import numpy as np

from .common import DATA, FOLDS, OUT, ROOT, cam_to_world, load_npz, sha256, write_csv, write_json
from .data import load_labels, load_observations
from .methods import refine_one, smooth_segment
from .optimize import run_sequence


def run(workers=4):
    config = json.loads((ROOT / "configs/root_refinement/controlled_50hz.json").read_text())
    assert json.loads((OUT / "reports/historical_ab_audit.json").read_text())["status"] == "passed"
    with (OUT / "tables/population_by_sequence.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["fold"] == "eng_fra" and r["split"] == "valid"]
    rows.sort(key=lambda r: (int(r["n"]), r["sequence"]))
    sequence = rows[len(rows)//2]["sequence"]
    t0 = time.perf_counter()
    obs = load_observations("eng_fra", "valid", sequence)
    loading = time.perf_counter()-t0
    keys = load_npz(OUT / "evaluation_keys/eng_fra_valid.npz")
    sid = list(keys["sequences"]).index(sequence)
    take = keys["seq_id"] == sid
    p, f = keys["person_idx"][take], keys["frame_idx"][take]
    assert obs.valid[p, f].all()
    labels = load_labels("eng_fra", "valid", sequence)
    gt = cam_to_world(labels["root_cam"][p, f], obs.R[f], obs.t[f])
    np.testing.assert_allclose(gt, keys["gt_world"][take], atol=1e-10, rtol=0)
    examples = np.linspace(0, len(p)-1, config["pilot"]["reference_samples"], dtype=int)
    equivalence, timing = [], []
    for i in examples:
        args = (obs.relative_cam[p[i], f[i]], obs.points_2d[p[i], f[i]], obs.boxes[p[i], f[i]],
                obs.root_cam[p[i], f[i]], obs.K[f[i]], obs.k[f[i]])
        before = time.perf_counter()
        reference, _ = refine_one(*args, fast=False)
        fast, _ = refine_one(*args, fast=True)
        timing.append(time.perf_counter()-before)
        equivalence.append(float(np.linalg.norm(reference-fast)))
    assert max(equivalence) <= config["pilot"]["equivalence_tolerance_m"], max(equivalence)
    optimized = run_sequence(obs, "eng_fra", "valid", workers=workers)
    from .smart_reference import run_sequence as run_smart_sequence
    smart = run_smart_sequence(obs, "eng_fra", "valid")
    selected = optimized["root_world"][p, f]
    assert np.isfinite(selected).all()
    fallback = float(optimized["fallback"][p, f].mean())
    assert fallback < config["pilot"]["maximum_fallback_fraction"], fallback
    # Exact on-disk input, not a historically reported Ground aggregate.
    norm = np.load(DATA / "eng_fra/root_init_cam_normalized/valid" / f"{sequence}.npy")
    stats = load_npz(DATA / "eng_fra/features_normalized/normalization_stats.npz")
    np.testing.assert_array_equal(obs.root_cam, norm.astype(np.float64)*stats["std_root"]+stats["mean_root"])
    upper_bound_observations = 0
    for fold in FOLDS:
        for split in ("valid", "test"):
            for path in (DATA / fold / "root_init_cam_normalized" / split).glob("*.npy"):
                a = np.load(path, mmap_mode="r")
                upper_bound_observations += int(np.isfinite(a).all(-1).sum())
    serial_seconds = float(optimized["seconds"])*workers/max(1, int(optimized["n_observations"]))
    smart_seconds_per_observation = float(smart["total_seconds"])/max(1, int(optimized["n_observations"]))
    estimated_cpu_hours = (serial_seconds+smart_seconds_per_observation)*upper_bound_observations/3600
    assert estimated_cpu_hours < config["pilot"]["maximum_projected_cpu_hours"], estimated_cpu_hours
    scores = [{"method": "G0", "root_cm": float(np.linalg.norm(obs.root_world[p, f]-gt, axis=-1).mean()*100)},
              {"method": "D3", "root_cm": float(np.linalg.norm(selected-gt, axis=-1).mean()*100)},
              *[{"method": method, "root_cm": float(np.linalg.norm(smart[method][p, f]-gt, axis=-1).mean()*100)} for method in ("C0", "C3")]]
    facts = {"status": "passed", "fold": "eng_fra", "split": "valid", "sequence": sequence,
             "selection": config["pilot"]["clip_selection"], "n_evaluated": len(p),
             "n_optimized": int(optimized["n_observations"]), "reference_samples": len(examples),
             "maximum_fast_reference_difference_m": max(equivalence), "coverage": 1., "fallback_fraction": fallback,
             "converged_fraction": float(optimized["converged"][p, f].mean()),
             "loading_seconds": loading, "optimization_wall_seconds": float(optimized["seconds"]),
             "workers": workers, "upper_bound_campaign_observations": upper_bound_observations,
             "projected_cpu_hours": estimated_cpu_hours, "projected_4cpu_wall_hours": estimated_cpu_hours/4,
             "peak_parent_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
             "score_table": scores, "config_sha256": sha256(ROOT / "configs/root_refinement/controlled_50hz.json"),
             "methods_sha256": sha256(ROOT / "experiments/root_refinement/methods.py")}
    facts["smart_secondary_seconds"] = float(smart["total_seconds"])
    facts["smart_secondary_sha256"] = sha256(ROOT / "experiments/root_refinement/smart_reference.py")
    write_json(OUT / "validation/pilot.json", facts)
    write_csv(OUT / "validation/pilot_scores.csv", scores)
    print(json.dumps(facts, indent=2), flush=True)
    return facts
