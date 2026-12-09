"""Publish the approved, saved numerical decision without GPU benchmarking."""

import argparse
import copy
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .campaign_config import DEFAULT_CAMPAIGN, load_campaign, load_deployment, load_prepared
from .common import sha256
from .precision_gate import evaluate, publish_deployment


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def decision(cfg, saved):
    out = cfg["output"]
    prepared = load_prepared(cfg)
    replay = read(saved/"decision_rejouee.json")
    candidate = read(saved/"configuration_candidate.json")
    initial = read(saved/"result.json")
    history = out/"audit_precision/historique/statistics.json"
    if not replay["numerical_criteria_passed"] or replay["production_started"]:
        raise ValueError("This decision did not pass the numerical review before production")
    if (replay["slurm_job"] != initial["slurm_job"]
            or replay["variants"] != initial["variants"]
            or sha256(history) != initial["historical_audit_sha256"]):
        raise ValueError("The audit receipts do not match the saved decision")
    primary = read(saved/"l40s_a/receipt.json")
    secondary = read(saved/"l40s_b/receipt.json")
    if (primary != replay["variants"]["l40s_a"] or secondary != replay["variants"]["l40s_b"]
            or primary["spec"] != secondary["spec"] or candidate["spec"] != primary["spec"]
            or candidate["mhr_roundtrip"] != primary["mhr_roundtrip"]
            or candidate["batch_cap"] != 12):
        raise ValueError("The candidate differs from the two independently audited runs")
    if primary["precision"]["observed"]["head_pose"]["outputs"] != ["torch.float32"]:
        raise ValueError("The audited head did not emit FP32 pose tensors")
    stats = read(out/"metrics/temporal_adaptation.json")["deployment"]
    if stats != {"method": "F", "fold": "eng_fra", "seed": 1235, "rts": .3, "fallback": "E", "fallback_q": .3}:
        raise ValueError("The deployed temporal method differs from the validated pilot")
    original_field = read(cfg["pilot"]["output"]/"predictions/pilot/field_converter.json")
    if original_field["selected_method"] != stats or any(
        sha256(item["path"]) != item["sha256"] for item in original_field["checkpoint_hashes"].values()
    ):
        raise ValueError("Field Converter checkpoints, features or configuration changed")
    evidence = {name: read(saved/f"versus_{name}/statistics.json")
                for name in ("p4", "l40s_b", "l40s_batch6", "l40s_fp32")}
    if evidence != replay["comparisons"]:
        raise ValueError("The saved numerical comparisons have changed")
    estimate = dict(replay["estimate"])
    estimate.update(observations=prepared["observations"], reserved_fraction=.2, allocated_hours=48)
    report = {"slurm_job": replay["slurm_job"], "estimate": estimate,
              "authorized_audit_sha256": sha256(saved/"decision_rejouee.json"),
              "historical_audit_sha256": sha256(history)}
    evaluate(report, read(history), evidence["p4"], evidence["l40s_b"],
             pd.read_parquet(saved/"versus_l40s_b/observations_with_context.parquet"),
             primary, secondary, 24 - replay["slurm_elapsed_seconds"]/3600 - .10)
    if report["criteria"] != replay["criteria"] or not all(report["criteria"].values()):
        raise ValueError("The saved decision could not be reproduced on CPU")
    return report, primary


def check_cpu(cfg, config_path, report, primary, directory):
    deployment = directory/"deployment_l40s.json"
    # Exercise the actual precheck publisher with the dtype that caused the
    # initial Slurm job to stop and with numeric values used in job receipts.
    report = copy.deepcopy(report)
    report["criteria"]["repeated_raw_sam"] = np.bool_(True)
    report["cpu_serialization_proof"] = {"rows": np.int64(575), "metric": np.float32(.5)}
    signature = publish_deployment(deployment, directory, report, primary, audit_job=report["slurm_job"])
    if read(directory/"result.json")["cpu_serialization_proof"] != {"rows": 575, "metric": .5}:
        raise ValueError("NumPy scalars were not round-tripped correctly")
    if read(directory/"result.json")["criteria"]["repeated_raw_sam"] is not True:
        raise ValueError("A NumPy boolean did not round-trip as a JSON boolean")
    rejected = directory/"rejected.json"
    report["criteria"]["repeated_raw_sam"] = np.bool_(False)
    try:
        publish_deployment(rejected, directory, report, primary, audit_job=report["slurm_job"])
    except ValueError:
        if rejected.exists():
            raise
    else:
        raise ValueError("A failed NumPy criterion was allowed to publish a deployment")
    subprocess.run([str(cfg["sam_gpu_python"]), "-m", "experiments.ekstraklasa_3d.campaign_sam", "--config",
                    str(config_path), "--check-deployment", str(deployment)], check=True)
    return signature


def main(config_path, saved, publish):
    cfg = load_campaign(config_path)
    report, primary = decision(cfg, saved)
    with TemporaryDirectory(prefix="ek3d_release_") as temporary:
        signature = check_cpu(cfg, config_path, report, primary, Path(temporary))
    if publish:
        output = cfg["output"]
        path = output/"configs/deployment_l40s.json"
        if path.exists():
            if load_deployment(cfg)["signature"] != signature:
                raise ValueError("A different production configuration is already published")
        else:
            target = output/"audit_precision/release_half2"
            target.mkdir(parents=True, exist_ok=True)
            publish_deployment(path, target, report, primary, audit_job=report["slurm_job"])
        print(f"Published Half 2 production deployment {signature}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    main(args.config.resolve(), args.audit.resolve(), args.publish)
