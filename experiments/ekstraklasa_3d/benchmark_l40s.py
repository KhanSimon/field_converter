"""Benchmark pilot footage and probe the largest source frame on one L40S."""

import argparse
import csv
import datetime
import gc
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from .campaign_config import DEFAULT_CAMPAIGN, load_campaign, packet_path
from .common import clip_bounds, quantiles, read_npz, sam_directory, write_atomic, write_json
from .mhr import FACES, FIELDS, TOLERANCE_M, VERTICES, Reconstructor
from .provenance import main as fingerprint
from .sam import VERTEX_REF
from .sam_campaign import infer_frame, inference_spec, memory, open_cache, prepare_estimator, setup_cuda, verify_assets
from .video import frames, packet_timestamps

FIELDS_COMPARE = ("pred_keypoints_2d", "pred_keypoints_3d", "pred_cam_t", VERTEX_REF)


def distances(first, second, audit_frames):
    errors = {name: [] for name in FIELDS_COMPARE}
    count = 0
    statuses_equal = True
    for frame in audit_frames:
        a, b = read_npz(first(frame)), read_npz(second(frame))
        for key in ("file_name", "detection_id", "pts_ms", "bbox_source", "sam_K"):
            np.testing.assert_array_equal(a[key], b[key])
        for key in ("status", "pose_valid", "mesh_parameters_valid"):
            statuses_equal &= np.array_equal(a[key], b[key])
        count += len(a["detection_id"])
        for name in errors:
            A, B = a[name], b[name]
            finite = np.isfinite(A).all(axis=-1)
            statuses_equal &= np.array_equal(finite, np.isfinite(B).all(axis=-1))
            if finite.any():
                errors[name].append(np.linalg.norm((A.astype(float)-B)[finite], axis=-1))
    return {"observations": count, "same_validity": bool(statuses_equal),
            "units": {"pred_keypoints_2d": "px", "pred_keypoints_3d": "m", "pred_cam_t": "m", VERTEX_REF: "m"},
            "distances": {name: quantiles(np.concatenate(values)) if values else None for name, values in errors.items()}}


def qualifies(result, tolerance):
    return result["same_validity"] and all(
        result["distances"][field] is not None and result["distances"][field]["max"] <= limit
        for field, limit in tolerance.items()
    )


def phase(cfg, estimator, directory, inputs, pts, cap, spans, *, audit_frames, job, label, warmup=0):
    task = json.dumps([spans, sorted(audit_frames), warmup])
    key = hashlib.sha256(f"{directory.name}:{task}".encode()).hexdigest()
    cache = cfg["output"] / "metrics/benchmark_progress" / f"{label}_{key}.json"
    previous = json.loads(cache.read_text(encoding="utf-8")) if cache.is_file() else {}
    if previous.get("complete"):
        return previous
    start = time.perf_counter()
    wall_start = time.time()
    records = {row["frame"]: row for row in previous.get("per_frame", [])}
    expected = sum(hi-lo for lo, hi in spans)
    measurements = ("decode_seconds", "lease_seconds", "sam_seconds", "crop_seconds",
                    "forward_wall_seconds", "cuda_event_seconds", "write_seconds")
    torch.cuda.reset_peak_memory_stats()

    def save(complete):
        rows = [records[f] for f in sorted(records)]
        measured_rows = rows[warmup:]
        totals = {key: sum(row[key] or 0 for row in measured_rows) for key in measurements}
        pipeline = ("decode_seconds", "lease_seconds", "sam_seconds", "write_seconds")
        measured = sum(totals[key] for key in pipeline)
        successes = sum(row["success"] for row in measured_rows)
        elapsed = previous.get("elapsed_seconds", 0) + time.perf_counter()-start
        peaks = {key: max(value or 0, previous.get(key) or 0) for key, value in memory().items()}
        state = {
            "complete": complete, "frames": len(rows), "measured_frames": len(measured_rows),
            "unmeasured_frames": expected-len(rows), "successful_observations": successes,
            "observations_sam_per_s": successes/totals["sam_seconds"] if totals["sam_seconds"] else None,
            "observations_pipeline_per_s": successes/measured if measured else None,
            "observations_per_wall_second": sum(r["success"] for r in rows)/elapsed,
            "elapsed_seconds": elapsed,
            "wall_windows": [*previous.get("wall_windows", []), [job, wall_start, time.time()]],
            "max_actual_group": max((max(r["batches"], default=0) for r in rows), default=0),
            "seconds": totals, "frame_s_end_to_end": quantiles([sum(r[k] for k in pipeline) for r in measured_rows]),
            **peaks, "per_frame": rows,
        }
        write_json(cache, state)
        return state

    for lo, hi in spans:
        if all(f in records for f in range(lo, hi)):
            continue
        decoded = time.perf_counter()
        for f, pts_ms, bgr in frames(cfg["pilot"], lo, hi, pts):
            decode_seconds = time.perf_counter() - decoded
            row = infer_frame(cfg, estimator, directory, inputs, f, pts_ms, bgr, cap, audit=f in audit_frames)
            if row is not None:
                records[f] = {**row, "decode_seconds": decode_seconds}
                if len(records) % 8 == 0:
                    save(False)
            decoded = time.perf_counter()
    return save(True)


def reconstruct_audit(cfg, directory, frames_to_test):
    reconstruct = Reconstructor(cfg["sam_model"] / "assets/mhr_model.pt", "cuda")
    errors = []
    num = 0
    for f in frames_to_test:
        raw = read_npz(packet_path(cfg, directory, f))
        if not raw["mesh_parameters_valid"].all():
            raise ValueError(f"Incomplete MHR parameters at audit frame {f}")
        for lo in range(0, len(raw["detection_id"]), 6):
            index = slice(lo, lo+6)
            verts = reconstruct({key: raw[key][index] for key in FIELDS})
            reference = raw[VERTEX_REF][index]
            np.testing.assert_equal(verts.shape, reference.shape)
            num += len(verts)
            errors.append(np.linalg.norm(verts.astype(float)-reference, axis=-1).ravel())
    e = np.concatenate(errors)
    faces = read_npz(directory/"topology.npz")["faces"]
    manifest = json.loads((cfg["output"] / "configs/sam_files.json").read_text())
    return {
        "passed": bool(num >= 100 and faces.shape == (FACES, 3) and verts.shape[1] == VERTICES
                       and np.isfinite(e).all() and e.max() <= TOLERANCE_M),
        "observations": num, "vertices_per_mesh": verts.shape[1], "triangles": len(faces),
        "mean_per_vertex_error_m": float(e.mean()), "max_per_vertex_error_m": float(e.max()),
        "p95_per_vertex_error_m": float(np.quantile(e, .95)), "tolerance_m": TOLERANCE_M,
        "asset_sha256": manifest["mhr_asset"]["sha256"],
        "face_sha256": hashlib.sha256(faces.astype("<i8").tobytes()).hexdigest(),
    }


def gpu_utilization(cfg, windows, uuid):
    samples = {}
    for job, begin, end in windows:
        path = cfg["output"] / "logs" / f"nvidia_l40s_{job}.csv"
        if not path.is_file():
            continue
        with path.open() as stream:
            for columns in csv.reader(stream):
                if len(columns) != 5 or "L40S" not in columns[2]:
                    continue
                try:
                    instant = datetime.datetime.strptime(columns[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
                    value = int(columns[3].strip().rstrip(" %"))
                except ValueError:
                    continue
                device = columns[1].strip()
                if begin <= instant <= end and (not uuid or device.lower().removeprefix("gpu-") == uuid):
                    samples.setdefault(device, []).append(value)
    return {device: {"samples": len(values), **quantiles(values)} for device, values in samples.items()}


def summaries(cfg, result):
    def number(value, digits=2):
        return "—" if value is None else f"{value:.{digits}f}".replace(".", ",")

    path = cfg["output"] / "benchmark_l40s.md"
    lines = ["# Benchmark SAM 3D Body sur L40S", "",
             f"Job Slurm {result['slurm_job']}. DINOv3 H+, vidéo 1 920 × 1 080, K Ball3D et même recette BF16 que le pilote. "
             f"Le pilote P4 avait atteint {number(result['p4_obs_s'])} obs/s en moyenne.", "",
             "| Limite du lot | Lot effectif maximal | Obs/s SAM | Obs/s de bout en bout | Pic VRAM réservé (Gio) | Fidélité P4 + L40S/6 | État |",
             "| ---: | ---: | ---: | ---: | ---: | --- | --- |"]
    for row in result["candidates"]:
        p = row.get("tuning", {})
        stress = row.get("stress", {})
        peak = max(p.get("reserved_vram_bytes", 0), stress.get("reserved_vram_bytes", 0))
        group = max(p.get("max_actual_group", 0), stress.get("max_actual_group", 0))
        fidelity = ("oui" if row["acceptable"] else "non") if "acceptable" in row else "—"
        lines.append(f"| {row['cap']} | {group or '—'} | {number(p.get('observations_sam_per_s'))} | "
                     f"{number(p.get('observations_pipeline_per_s'))} | {number(peak/2**30 if peak else None)} | "
                     f"{fidelity} | {row['status']} |")
    if "estimate" in result:
        p, e = result["steady"], result["estimate"]
        pick = next(row for row in result["candidates"] if row["cap"] == result["selected_cap"])
        state = "validé" if e["validated_configuration"] else "évalué"
        lines += [
            "", f"Le lot {state} de {result['selected_cap']} couvre {p['measured_frames']} images "
            f"nouvellement calculées et {p['successful_observations']} poses valides. "
            f"{number(e['obs_s_for_projection'])} obs/s donnent une projection de "
            f"{number(e['gpu_hours'])} h GPU et {number(e['gpu_hours_guarded'])} h GPU avec 20 % de réserve.",
            "", ("La projection avec réserve tient dans cinq jours." if e["within_five_days"]
                 else "La projection avec réserve dépasse cinq jours.") +
            (" La configuration satisfait les contrôles numériques et de stabilité."
             if e["validated_configuration"] else " La configuration est en attente de validation numérique ou de stabilité."),
            "", f"Pic VRAM alloué {number(p['allocated_vram_bytes']/2**30)} Gio, réservé "
            f"{number(p['reserved_vram_bytes']/2**30)} Gio. Pic RAM RSS {number(p['rss_peak_kib']/2**20)} Gio.",
            "", "| Étape du test soutenu | Millisecondes par image en moyenne |",
            "| --- | ---: |",
        ]
        sections = (("Décodage", "decode_seconds"), ("Préparation des crops", "crop_seconds"),
                    ("Inférence GPU mesurée par événements CUDA", "cuda_event_seconds"),
                    ("Acquisition du paquet", "lease_seconds"), ("Écriture atomique", "write_seconds"))
        for label, field in sections:
            lines.append(f"| {label} | {number(1000 * p['seconds'][field] / p['measured_frames'])} |")
        for gpu, utilization in result["gpu_utilization_pct"].items():
            lines += ["", f"Utilisation médiane du GPU {gpu} de {number(utilization['median'])} % "
                      f"sur {utilization['samples']} relevés à 1 Hz."]
        lines += ["", "### Écarts sur les neuf images d’audit", "",
                  "| Référence | Champ | Unité | Médiane | P95 | Max. |",
                  "| --- | --- | --- | ---: | ---: | ---: |"]
        for ref, label in (("relative_to_p4_pilot", "P4 pilote"), ("relative_to_l40s_cap6", "L40S lot 6")):
            for field, scores in pick[ref]["distances"].items():
                values = " | ".join(f"{scores[name]:.6g}" if scores else "—" for name in ("median", "p95", "max"))
                lines.append(f"| {label} | `{field}` | {pick[ref]['units'][field]} | {values} |")
        mhr = result["mhr_roundtrip"]
        if "observations" in mhr:
            lines += ["", f"Reconstruction TorchScript de {mhr['observations']} meshes. "
                      f"Écart maximal de {mhr['max_per_vertex_error_m'] * 1e6:.2f} µm."]
        elif "diagnostic" in mhr:
            lines += ["", "Le test de reconstruction TorchScript a échoué. Le diagnostic figure dans les mesures détaillées."]
    else:
        lines += ["", "Les mesures détaillées avancent par lot et le rapport de stabilité reste à compléter."]
    if "capacity_probe" in result:
        probe = result["capacity_probe"]
        lines += ["", f"Test de capacité sur l’image {result['stress_frame']} à {result['stress_people']} personnes, "
                  f"plafond {probe['cap']}, état `{probe['status']}`."]
    lines += ["", "[Mesures détaillées](metrics/benchmark_l40s.json)", ""]
    write_atomic(path, lambda p: p.write_text("\n".join(lines), encoding="utf-8"))


def run(cfg):
    gpu = setup_cuda()
    job = os.environ.get("SLURM_JOB_ID", "local")
    out = cfg["output"]
    manifest = out / "configs/sam_files.json"
    if not manifest.is_file():
        fingerprint(cfg)
    else:
        verify_assets(cfg)
    pilot = cfg["pilot"]
    inputs = read_npz(pilot["output"] / "predictions/sam_inputs.npz")
    full_inputs = read_npz(out / "predictions/sam_inputs.npz")
    pts = packet_timestamps(pilot)
    refs = {f for clip in pilot["clips"] for f in clip["audit"]}
    b = cfg["benchmark"]
    authorized = {f for c in pilot["clips"] for f in range(*clip_bounds(pilot, c))}
    requested = refs | {f for name in ("tune_spans", "steady_spans") for lo,hi in b[name] for f in range(lo,hi)}
    if not requested <= authorized:
        raise ValueError("The L40S benchmark may only decode the pilot spans")
    frames_all, counts = np.unique(full_inputs["file_name"], return_counts=True)
    f_max = int(frames_all[counts.argmax()])
    stress_span = [(f_max, f_max+1)]
    stress_people = int(counts.max())
    uuid = str(getattr(gpu, "uuid", "") or "").lower().removeprefix("gpu-")
    estimator, loading = prepare_estimator(cfg, profile=True)
    p4_budget = json.loads((pilot["output"]/"metrics/budget_pilot.json").read_text())
    report = {"slurm_job": job, "device": gpu.name, "device_bytes": gpu.total_memory, "device_uuid": uuid,
              "p4_obs_s": p4_budget["average_obs_per_s"], "stress_frame": f_max, "stress_people": stress_people,
              "sam_model_loading_seconds": loading, "candidates": [], "tolerances": b["fidelity_max"]}
    output = out / "metrics/benchmark_l40s.json"
    by_cap = {}
    for cap in b["batch_sizes"]:
        item = {"cap": cap}
        try:
            torch.cuda.empty_cache()
            spec = inference_spec(cfg, cap)
            cache = open_cache(cfg, spec, estimator.faces)
            item["signature"] = cache.name
            item["tuning"] = phase(cfg, estimator, cache, inputs, pts, cap, b["tune_spans"],
                                   audit_frames=refs, warmup=2, job=job, label="tuning")
            item["audit"] = phase(cfg, estimator, cache, inputs, pts, cap, [(f,f+1) for f in sorted(refs)],
                                  audit_frames=refs, job=job, label="audit")
            item["stress"] = phase(cfg, estimator, cache, full_inputs, pts, cap, stress_span,
                                   audit_frames=set(), job=job, label="stress")
            item["status"] = "measured"
            by_cap[cap] = item, cache
        except torch.cuda.OutOfMemoryError as error:
            item.update(status="out_of_memory", diagnostic=str(error))
        report["candidates"].append(item)
        write_json(output, report)
        summaries(cfg, report)
        print(f"L40S batch {cap}: {item['status']}", flush=True)
        gc.collect()
    if 6 not in by_cap:
        summaries(cfg, report)
        raise RuntimeError("The pilot batch of six did not run on the L40S")
    base = by_cap[6][1]
    p4 = sam_directory(pilot)
    for cap, (row, cache) in by_cap.items():
        get = lambda frame: packet_path(cfg, cache, frame)
        row["relative_to_l40s_cap6"] = distances(lambda f: packet_path(cfg, base, f), get, sorted(refs))
        row["relative_to_p4_pilot"] = distances(lambda f: p4/f"{f:06d}.npz", get, sorted(refs))
        within_l40 = qualifies(row["relative_to_l40s_cap6"], b["fidelity_max"])
        within_p4 = qualifies(row["relative_to_p4_pilot"], b["fidelity_max"])
        row.update(acceptable=within_l40 and within_p4, same_configuration_as_p4=False)
    measured = [r for r,_ in by_cap.values() if r["tuning"]["observations_pipeline_per_s"] is not None]
    eligible = [r for r in measured if r["acceptable"]]
    report["any_candidate_within_pilot_tolerance"] = bool(eligible)
    if not measured:
        write_json(output, report)
        summaries(cfg, report)
        raise RuntimeError("No complete uncached tuning measurements are available")
    pick = max(eligible or measured, key=lambda row: row["tuning"]["observations_pipeline_per_s"])
    cap = pick["cap"]
    cache = by_cap[cap][1]
    report["selected_cap"] = cap
    report["selected_signature"] = cache.name
    write_json(output, report)
    print(f"L40S stability run for batch cap {cap}", flush=True)
    steady = phase(cfg, estimator, cache, inputs, pts, cap, b["steady_spans"], audit_frames=refs, job=job, label="steady")
    report["steady"] = steady
    report["gpu_utilization_pct"] = gpu_utilization(cfg, steady["wall_windows"], uuid)
    count = len(full_inputs["file_name"])
    rate = steady["observations_pipeline_per_s"]
    if rate is None:
        write_json(output, report)
        raise RuntimeError("No stability measurements on newly processed frames")
    projected_rate = min(rate, steady["observations_per_wall_second"])
    hours = count/(3600*projected_rate)
    guarded = hours/0.8
    if stress_people > max(b["batch_sizes"]) and max(b["batch_sizes"]) in by_cap:
        probe = {"cap": stress_people, "status": "measured"}
        try:
            torch.cuda.empty_cache()
            candidate = open_cache(cfg, inference_spec(cfg, stress_people), estimator.faces)
            probe["stress"] = phase(cfg, estimator, candidate, full_inputs, pts, stress_people, stress_span,
                                    audit_frames=set(), job=job, label="stress")
        except torch.cuda.OutOfMemoryError as error:
            probe.update(status="out_of_memory", diagnostic=str(error))
        report["capacity_probe"] = probe
    del estimator
    gc.collect()
    torch.cuda.empty_cache()
    try:
        report["mhr_roundtrip"] = reconstruct_audit(cfg, cache, sorted(refs))
    except (ValueError, RuntimeError) as error:
        report["mhr_roundtrip"] = {"passed": False, "diagnostic": str(error)}
    ready = bool(pick["acceptable"] and report["mhr_roundtrip"]["passed"] and steady["measured_frames"] >= 300
                 and sum(r["success"] for r in steady["per_frame"]) == sum(r["observations"] for r in steady["per_frame"]))
    report["estimate"] = {"observations": count, "gpu_hours": hours, "gpu_hours_guarded": guarded,
                          "obs_s_for_projection": projected_rate,
                          "reserved_fraction": .2, "mathematical_obs_per_s": count/(5*24*3600),
                          "operational_minimum_obs_per_s": 3.65, "minimum_with_reserve_obs_per_s": count/(5*24*3600*.8),
                          "practical_target_obs_per_s": [7,8], "within_five_days": guarded <= 120,
                          "validated_configuration": ready,
                          "raw_cache_decimal_gb": count * sum(r["bytes"] for r in steady["per_frame"])
                          / sum(r["observations"] for r in steady["per_frame"]) / 1e9}
    if ready:
        write_json(out/"configs/deployment_l40s.json", {"signature": cache.name, "cap": cap,
                   "benchmark_job": job, "spec": json.loads((cache/"provenance.json").read_text())["spec"],
                   "estimate": report["estimate"], "mhr_roundtrip": report["mhr_roundtrip"]})
    write_json(output, report)
    summaries(cfg, report)
    print(json.dumps(report["estimate"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CAMPAIGN)
    run(load_campaign(parser.parse_args().config))
