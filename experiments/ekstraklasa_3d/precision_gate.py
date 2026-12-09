"""Run the numerical precheck and publish deployment only on a pass."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .campaign_config import DEFAULT_CAMPAIGN, inference_signature, load_campaign, load_prepared
from .common import KEY, sam_directory, sha256, write_atomic, write_json
from .precision_audit import compare, placement


VARIANTS = ("l40s_a", "l40s_b", "l40s_batch6", "l40s_fp32")


def plan_for(cfg, statistics, observations):
    central = observations[observations.central]
    focus = central[(central.joint_max_final_m > .10) | central.contact_changed]
    clips = []
    for label, rows in focus.groupby("clip", sort=False):
        begin, end = int(rows.file_name.min())-1, int(rows.file_name.max())+2
        clips.append({"name": label, "start": begin, "stop": end, "audit": []})
    if not clips or len(focus) > 40 or sum(c["stop"]-c["start"] for c in clips) > 55:
        raise ValueError("The outlier set is too dispersed for the targeted precheck")
    for top in (rows[0] for rows in statistics["extremes"].values()):
        if not any(c["name"] == top["clip"] and c["start"] <= top["file_name"] < c["stop"] for c in clips):
            raise ValueError("Precheck windows omit a historical maximum")
    source_frames = [f for c in clips for f in range(c["start"], c["stop"])]
    return {"clips": clips, "extreme_and_contact_keys": focus[KEY].to_numpy().tolist(),
            "mesh_frames": [source_frames[i] for i in np.linspace(0, len(source_frames)-1, 8, dtype=int)],
            "dense_probe_frame": 56598}


def evaluate(report, historical, comparison, repeats, repeated_rows, primary, secondary, remaining_hours):
    """Apply reproducibility and scope limits without using P4 as labels."""
    roots = repeats["totals"]["final"]["root_observations"]
    joints = repeats["totals"]["final"]["observations_with_joint"]
    ordinary = historical["totals"]["final"]["observations_with_joint"]
    mhr = primary["mhr_roundtrip"]
    current = comparison["totals"]["final"]["observations_with_joint"]
    criteria = {
        "identical_configuration_for_independent_repeats": primary["spec"] == secondary["spec"],
        "observed_precision_for_independent_repeats": (
            primary["precision"] == secondary["precision"]
            and primary["precision"]["backbone_dtype"] == "torch.bfloat16"
            and all(not x["cuda_autocast"] for x in primary["precision"]["observed"].values())
            and "backbone" in primary["precision"]["observed"]
        ),
        "repeated_placement_within_one_mm": roots["max"] <= .001 and joints["max"] <= .001,
        "repeated_raw_sam": (
            repeated_rows["sam_keypoint_max_px"].max() <= .01
            and repeated_rows["native_translation_delta_m"].max() <= .001
            and repeated_rows["sam_relative_joint_max_m"].max() <= .001),
        "repeated_contacts_support_and_methods": not any(
            repeats[key] for key in ("contact_switches", "validity_changes", "support_changes", "method_changes")),
        "rare_historical_tail_in_unenriched_sample": (
            ordinary["fraction_gt_10cm"] <= .01 and ordinary["fraction_gt_30cm"] <= .005),
        "no_new_broad_disagreement_in_targeted_sample": current["p95"] <= .025,
        "validity_preserved_in_targeted_sample": comparison["validity_changes"] == 0,
        "largest_source_frame_smoke": primary["dense_probe"]["valid_poses"] == primary["dense_probe"]["source_observations"] == 28,
        "mhr_reconstruction": mhr["passed"],
        "steady_projection_fits_remaining_wall_time": report["estimate"]["gpu_hours_guarded"] < remaining_hours,
    }
    report["criteria"] = {name: bool(passed) for name, passed in criteria.items()}


def markdown(directory, report):
    lines = ["# Précontrôle L40S de Half 2", "",
             f"Job Slurm {report['slurm_job']}. État **{report['state']}**.", ""]
    if "diagnostic" in report:
        lines += [report["diagnostic"], ""]
    if "estimate" in report:
        score = report["estimate"]
        lines += [f"Lot 12 avec backbone BF16. Projection à {score['obs_s_for_projection']:.2f} obs/s, "
                  f"soit {score['gpu_hours_guarded']:.2f} h GPU avec 20 % de réserve.", ""]
    for check, ok in report.get("criteria", {}).items():
        lines.append(f"- `{check}` {'validé' if ok else 'échoué'}")
    lines += ["", "[Rapport numérique](result.json)", ""]
    write_atomic(directory/"rapport.md", lambda p: p.write_text("\n".join(lines), encoding="utf-8"))


def publish_deployment(path, directory, report, primary, *, audit_job):
    criteria = report["criteria"]
    if len(criteria) != 11 or not all(criteria.values()) or not primary["mhr_roundtrip"]["passed"]:
        raise ValueError("A numerical or resource requirement of the precheck failed")
    spec = primary["spec"]
    signature = inference_signature(spec)
    report.update(state="passed", production_signature=signature)
    report["estimate"].update(validated_configuration=True, within_five_days=True)
    write_json(directory/"result.json", report)
    markdown(directory, report)
    write_json(path, {"signature": signature, "spec": spec, "cap": spec["max_batch"], "estimate": report["estimate"],
                      "mhr_roundtrip": primary["mhr_roundtrip"], "precheck_job": audit_job,
                      "precheck_report": str(directory/"result.json")})
    return signature


def run(cfg, config_path):
    started = time.monotonic()
    out = cfg["output"]
    job = os.environ.get("SLURM_JOB_ID", "local")
    if job == "local":
        raise ValueError("The production precheck requires a Slurm L40S allocation")
    attempt = int(os.environ.get("SLURM_RESTART_COUNT", "0"))
    directory = out/"audit_precision"/f"job_{job}_{attempt}"
    directory.mkdir(parents=True, exist_ok=True)
    report = {"slurm_job": job, "state": "running", "variants": {}, "comparisons": {}}
    try:
        prepared = load_prepared(cfg)
        path = out/"configs/deployment_l40s.json"
        if path.is_file() and attempt:
            previous = json.loads(path.read_text())
            if previous.get("precheck_job") != job or not previous["estimate"]["validated_configuration"]:
                raise ValueError("Requeued allocation has a conflicting deployment")
            return 0
        if path.is_file():
            raise ValueError("A deployment already exists. Resume it using the production script without the precheck flag.")
        history = out/"audit_precision/historique"
        statistics = json.loads((history/"statistics.json").read_text())
        observations = pd.read_parquet(history/"observations_with_context.parquet")
        plan = plan_for(cfg, statistics, observations)
        plan_file = directory/"plan.json"
        write_json(plan_file, plan)
        report["historical_audit_sha256"] = sha256(history/"statistics.json")
        for variant in VARIANTS:
            local = directory/variant
            local.mkdir(exist_ok=True)
            with (local/"execution.log").open("w", encoding="utf-8") as log:
                status = subprocess.run(
                    [str(cfg["sam_gpu_python"]), "-m", "experiments.ekstraklasa_3d.precision_forward",
                     "--config", str(config_path), "--plan", str(plan_file), "--variant", variant],
                    stdout=log, stderr=subprocess.STDOUT, check=False,
                )
            if status.returncode and variant != "l40s_fp32":
                raise RuntimeError(f"{variant} exited with {status.returncode}. See {local/'execution.log'}")
            entry = local/"receipt.json"
            report["variants"][variant] = json.loads(entry.read_text()) if entry.is_file() else {
                "supported": False, "diagnostic": f"Exit {status.returncode}. See execution.log",
            }
            write_json(directory/"result.json", report)
            print(f"Precheck {variant}: {report['variants'][variant]['supported']}", flush=True)
        clips = plan["clips"]
        results = report["variants"]
        primary, secondary = (results[name] for name in VARIANTS[:2])
        mhr = primary["mhr_roundtrip"]
        if not mhr["passed"]:
            raise ValueError("The L40S MHR parameter reconstruction failed")
        with TemporaryDirectory(prefix="ek3d_precision_gate_") as temporary:
            temporary = Path(temporary)
            a = placement(cfg, clips, Path(primary["cache"]), temporary/"l40s_a", mhr=mhr)
            options = {"p4": {"cache": str(sam_directory(cfg["pilot"])), "supported": True}, **results}
            for name in ("p4", *VARIANTS[1:]):
                variant = options[name]
                if not variant["supported"]:
                    continue
                b = placement(cfg, clips, Path(variant["cache"]), temporary/name, mhr=mhr, historical=name == "p4")
                # The historical comparison is oriented from the P4 to the L40S.
                left, right = (b, a) if name == "p4" else (a, b)
                result, per_row = compare(left, right, directory/f"versus_{name}")
                report["comparisons"][name] = result["totals"]
                if name == "p4":
                    comparison = result
                elif name == "l40s_b":
                    repeats = result
                    repeated_rows = per_row
        benchmark = json.loads((out/"metrics/benchmark_l40s.json").read_text())
        rate = min(benchmark["estimate"]["obs_s_for_projection"], secondary["observations_wall_s"])
        gpu_hours = prepared["observations"]/(3600*rate)
        report["estimate"] = {"obs_s_for_projection": rate, "gpu_hours": gpu_hours,
                              "gpu_hours_guarded": gpu_hours/.8, "observations": prepared["observations"],
                              "reserved_fraction": .2}
        end_time = os.environ.get("SLURM_JOB_END_TIME")
        remaining_hours = ((float(end_time)-time.time())/3600 if end_time
                           else 24 - (time.monotonic()-started)/3600) - .10
        evaluate(report, statistics, comparison, repeats, repeated_rows, primary, secondary, remaining_hours)
        signature = publish_deployment(path, directory, report, primary, audit_job=job)
        print(f"Numerical precheck passed. Production signature {signature}", flush=True)
        return 0
    except Exception as error:
        report.update(state="blocked", diagnostic=f"{type(error).__name__}: {error}")
        write_json(directory/"result.json", report)
        markdown(directory, report)
        print(report["diagnostic"], flush=True)
        return 65


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CAMPAIGN)
    path = parser.parse_args().config.resolve()
    raise SystemExit(run(load_campaign(path), path))
