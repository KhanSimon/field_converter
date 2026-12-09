"""Verify and summarize a completed broadcast half."""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .campaign_config import DEFAULT_CAMPAIGN, cache_directory, half_slug, load_campaign, load_deployment, load_prepared
from .common import KEY, sha256, write_atomic, write_json
from .dataset import BODY25_NAMES, Dataset


def describe(values):
    a = values[np.isfinite(values)]
    if not len(a):
        return {"n": 0}
    quantiles = dict(zip(("median", "p95", "p99", "p99_9"), np.quantile(a, [.5, .95, .99, .999]).tolist()))
    return {"n": len(a), "mean": float(a.mean(dtype=np.float64)), "max": float(a.max()), **quantiles}


def tally(mask):
    count = int(mask.sum())
    return {"count": count, "fraction": count/len(mask) if len(mask) else None}


def penetration(z):
    finite = z[np.isfinite(z)]
    depth = np.maximum(0, -finite)
    return {
        "finite": len(finite), "unavailable": int(z.size-len(finite)), "below_plane": tally(depth > 0),
        "above_depth": {str(cm): tally(depth > cm/100) for cm in (1, 2, 5, 10, 15, 20, 30, 50, 100)},
        "depth_m_all_valid": describe(depth), "depth_m_below_only": describe(depth[depth > 0]),
    }


def count_values(series):
    return {str(value): {"count": int(count), "fraction": count/len(series)}
            for value, count in series.value_counts(dropna=False).items()}


def size(path):
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def gpu_cost(cfg, signature, jobs):
    workers = []
    for path in sorted((cfg["output"]/"metrics").glob("sam_*.json")):
        value = json.loads(path.read_text())
        if value.get("signature") == signature and "elapsed_seconds" in value:
            workers.append(value)
    ids = sorted(set(jobs) | {str(w["slurm_job"]) for w in workers if str(w["slurm_job"]).isdigit()})
    allocations = []
    error = None
    for _ in range(3 if ids else 0):
        try:
            result = subprocess.run(
                ["sacct", "--duplicates", "-nX", "-P", "-j", ",".join(ids),
                 "--format=JobIDRaw,State,ElapsedRaw,AllocTRES,Start,End"],
                check=True, capture_output=True, text=True, timeout=15,
            )
            allocations = [
                {"job": job, "state": state, "seconds": int(elapsed or 0),
                 "allocated_tres": resources, "start": start, "end": end}
                for job, state, elapsed, resources, start, end in
                (line.split("|") for line in result.stdout.splitlines()) if job in ids
            ]
            if {r["job"] for r in allocations} == set(ids):
                break
        except (OSError, subprocess.SubprocessError) as exc:
            error = str(exc)
        time.sleep(3)
    complete = bool(ids) and {r["job"] for r in allocations} == set(ids)
    seconds = sum(r["seconds"] for r in allocations if "gres/gpu=" in r["allocated_tres"])
    return {"jobs": ids, "slurm_accounting_complete": complete, "slurm_gpu_allocation_seconds": seconds if complete else None,
            "allocations": allocations, "worker_elapsed_seconds": sum(w["elapsed_seconds"] for w in workers),
            "worker_attempts": workers, "accounting_diagnostic": None if complete else error or "No complete accounting rows"}


def calculate(root, manifest, source_keys):
    total = manifest["observations"]
    keys_digest = hashlib.sha256()
    z = np.full((total, len(BODY25_NAMES)), np.nan, np.float32)
    root_z = np.full(total, np.nan, np.float32)
    quality = []
    chunk_stats = []
    tracks = set()
    observations, frames = 0, 0
    for entry in manifest["shards"]:
        directory = root / entry["path"]
        if sha256(directory/"manifest.json") != entry["sha256"]:
            raise ValueError(f"{directory}: shard manifest changed")
        dataset = Dataset(directory)
        if (dataset.manifest["sam_signature"] != manifest["sam_signature"]
                or dataset.manifest["half_id"] != manifest["half_id"]
                or entry["first_frame"] != frames or entry["first_observation"] != observations):
            raise ValueError(f"{directory}: unexpected shard identity or non-contiguous range")
        samples = len(dataset.observations)
        stop = observations+samples
        if samples != entry["observations"]:
            raise ValueError(f"{directory}: unexpected observation count")
        keys = dataset.observations[KEY].to_numpy(dtype=np.int64)
        np.testing.assert_array_equal(keys, source_keys[observations:stop])
        np.testing.assert_array_equal(dataset.frames.file_name, np.arange(frames, entry["stop_frame"]))
        keys_digest.update(keys.astype("<i8").tobytes())
        q = dataset.quality
        np.testing.assert_array_equal(q[KEY].to_numpy(), keys)
        quality.append(q)
        tracks.update(dataset.observations.loc[dataset.observations.tracklet_id >= 0, "tracklet_id"])
        z[observations:stop] = dataset.poses["joints_final_world"][:, :, 2]
        root_z[observations:stop] = dataset.poses["root_final_world"][:, 2]
        sizes = dataset.observations.groupby("file_name").size()
        chunk_stats.append({"first_frame": frames, "stop_frame": entry["stop_frame"], "observations": samples,
                            "frames_with_valid_pose": int(q[q.prediction_final_valid].file_name.nunique()),
                            "max_observations_per_frame": int(sizes.max()), "frames_above_22": int((sizes>22).sum()),
                            "valid_pose": tally(q.prediction_final_valid.to_numpy()),
                            "quality": tally(q.passes_quality_filter.to_numpy())})
        observations, frames = stop, entry["stop_frame"]
    if (observations != total or frames != manifest["frames"] or len(source_keys) != total
            or keys_digest.hexdigest() != manifest["observation_key_sha256"]):
        raise ValueError("The broadcast half cardinalities or source key digest differ")
    all_quality = pd.concat(quality, ignore_index=True)
    np.testing.assert_array_equal(all_quality.below_pitch_joint.to_numpy(), (z < -.15).any(axis=1))
    minimum = np.where(np.isfinite(z), z, np.inf).min(axis=1)
    minimum[~np.isfinite(minimum)] = np.nan
    yes = {k: tally(col.to_numpy(dtype=bool)) for k, col in all_quality.items() if col.dtype.kind == "b"}
    distributions = {k: describe(col.to_numpy()) for k, col in all_quality.items() if col.dtype.kind == "f"}
    return {
        "frames": frames, "observations": total, "tracklets": len(tracks), "shards": len(chunk_stats),
        "frames_with_valid_pose": sum(s["frames_with_valid_pose"] for s in chunk_stats),
        "max_observations_per_frame": max(s["max_observations_per_frame"] for s in chunk_stats),
        "frames_above_22": sum(s["frames_above_22"] for s in chunk_stats),
        "keys": {"sha256": keys_digest.hexdigest(), "matched_source_order": True, "parquet_zarr_aligned": True,
                 "shard_manifest_hashes_verified": True},
        "quality": yes, "quality_continuous_distributions": distributions,
        "failures": {name: tally(~all_quality[name].to_numpy()) for name in
                     ("sam_inference_success", "pose_valid", "mesh_valid", "geometric_initialization_valid",
                      "field_converter_prediction_valid", "prediction_final_valid")},
        "sam_status": count_values(all_quality.sam_status), "refinement_methods": count_values(all_quality.refinement_method),
        "penetration": {"reference": "world Z=0", "individual_joints": penetration(z),
                        "player_frames_with_any_joint": penetration(minimum), "roots": penetration(root_z),
                        "by_body25_joint": {name: penetration(z[:, i]) for i, name in enumerate(BODY25_NAMES)}},
        "by_chunk": chunk_stats,
    }


def markdown(out, result, visual_status):
    def metric(item):
        return f"{item['count']:,} ({100*item['fraction']:.2f} %)".replace(",", " ").replace(".", ",")

    size_gb = result["bytes"]["parquet_zarr"]/1e9
    raw_gb = result["bytes"]["sam_cache"]/1e9
    seconds = result["gpu"]["slurm_gpu_allocation_seconds"]
    coverage = result["quality"]
    scale = (f"Le dataset contient **{result['frames']:,} images**, **{result['observations']:,} observations joueur-image** "
             f"et **{result['tracklets']:,} tracklets** dans {result['shards']} partitions.").replace(",", " ")
    slug = half_slug(result)
    lines = [f"# Ekstraklasa-3D · Génération de Half {slug[-1]}", "", scale,
             f"L’export occupe **{size_gb:.2f} Go** et le cache SAM **{raw_gb:.2f} Go**.",
             f"Temps GPU alloué selon Slurm de **{seconds/3600:.2f} h**." if seconds is not None
             else "Le temps comptable Slurm est partiel. Les temps des processus figurent dans le rapport JSON.",
             "", f"Couverture finale de **{metric(coverage['prediction_final_valid'])}**. "
             f"Meshes reconstructibles pour **{metric(coverage['mesh_valid'])}**. "
             f"Observations qui passent le filtre qualité de **{metric(coverage['passes_quality_filter'])}**.",
             "", "## Raffinement", "",
             "| Méthode | Observations |", "| --- | ---: |"]
    lines.extend(f"| {name} | {metric(score)} |" for name, score in result["refinement_methods"].items())
    lines += ["", "## Échecs et indicateurs", "", "| Stade | Échecs ou sorties indisponibles |", "| --- | ---: |"]
    lines.extend(f"| {name} | {metric(score)} |" for name, score in result["failures"].items())
    lines += ["", "Les clés sources et les index des tenseurs ont été rapprochés dans chaque partition. Les sommes de contrôle "
              "des artefacts ont été vérifiées par l’export puis celles des manifestes de partition ont été revérifiées ici.",
              "", "## Pénétration sous le terrain", "",
              "Les profondeurs sont calculées sur les articulations monde finales et les racines, par rapport à Z = 0. "
              "Une observation joueur-image ne compte qu’une fois au seuil considéré.",
              "", "| Unité | Sous le terrain | À plus de 15 cm |", "| --- | ---: | ---: |"]
    for name, key in (("Articulations BODY25", "individual_joints"), ("Observations joueur-image", "player_frames_with_any_joint"),
                      ("Racines", "roots")):
        stats = result["penetration"][key]
        if stats["finite"]:
            lines.append(f"| {name} | {metric(stats['below_plane'])} | {metric(stats['above_depth']['15'])} |")
    lines += ["", f"[Statistiques complètes et vérifications](metrics/production_{slug}.json) · [Manifeste](dataset/manifest.json)",
              "", visual_status]
    write_atomic(out/"rapport_final.md", lambda p: p.write_text("\n".join(lines)+"\n", encoding="utf-8"))


def run(cfg, gpu_jobs, refresh_visuals=False):
    out = cfg["output"]
    root = out/"dataset"
    manifest = json.loads((root/"manifest.json").read_text())
    deployment = load_deployment(cfg)
    prepared = load_prepared(cfg)
    if (manifest["sam_signature"], manifest["half_id"], manifest["frames"], manifest["observations"]) != (
        deployment["signature"], cfg["half_id"], prepared["frames"], prepared["observations"]
    ):
        raise ValueError("This manifest does not describe the completed authorized campaign")
    slug = half_slug(cfg)
    report_path = out/"metrics"/f"production_{slug}.json"
    if refresh_visuals:
        result = json.loads(report_path.read_text())
        if result["sam_signature"] != deployment["signature"]:
            raise ValueError("The report belongs to a different dataset")
    else:
        keys = pd.read_parquet(out/"prepared_annotations/tracklets.parquet", columns=KEY).to_numpy(dtype=np.int64)
        result = calculate(root, manifest, keys)
        result.update(sam_signature=deployment["signature"], half_id=cfg["half_id"],
                      gpu=gpu_cost(cfg, deployment["signature"], gpu_jobs),
                      bytes={"parquet_zarr": size(root), "sam_cache": size(cache_directory(cfg, deployment))})
        write_json(report_path, result)
    visual_receipt = out/"visualizations"/slug/"README.md"
    visual_status = (f"[Vidéos de projection de meshes et images](visualizations/{slug}/README.md)"
                     if visual_receipt.is_file() else "Les visualisations sont générées après la consolidation des statistiques.")
    markdown(out, result, visual_status)
    print(f"Final report verified {result['observations']} source observations", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument("--gpu-job", type=int, action="append", default=[])
    parser.add_argument("--refresh-visuals", action="store_true")
    args = parser.parse_args()
    run(load_campaign(args.config), [str(job) for job in args.gpu_job], args.refresh_visuals)
