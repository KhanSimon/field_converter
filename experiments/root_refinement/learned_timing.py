"""CPU-only checkpoint micro-inference; no training and no new test predictions."""
from __future__ import annotations

import csv
import json
import platform
import resource
import time

import numpy as np
import torch
import yaml

from field_converter.models.root_tcn_refiner import RootTCNRefiner
from field_converter.training.config import InputConfig
from field_converter.training.control_neighbors.windows import build_window_inputs
from experiments.temporal_campaign.models import build_campaign_model

from .common import AB, DATA, FOLDS, MLP, OUT, ab_path, load_npz, mlp_path, row_lookup, sha256, write_csv, write_json


def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rows = []
    batch_size, repetitions, batches_per_repeat = 64, 5, 8
    all_population = list(csv.DictReader((OUT / "tables/population_by_sequence.csv").open()))
    for fold in FOLDS:
        population = [r for r in all_population if r["fold"] == fold and r["split"] == "valid"]
        population.sort(key=lambda r: (int(r["n"]), r["sequence"]))
        sequence = population[len(population)//2]["sequence"]
        keys = load_npz(OUT / "evaluation_keys" / f"{fold}_valid.npz", ("sequences", "seq_id", "person_idx", "frame_idx"))
        sid = list(keys["sequences"]).index(sequence)
        available = np.flatnonzero(keys["seq_id"] == sid)
        sample_rows = available[np.linspace(0, len(available)-1, batch_size, dtype=int)]
        people, frames = keys["person_idx"][sample_rows], keys["frame_idx"][sample_rows]
        config = yaml.safe_load((AB / "eval_reports" / f"control_A_tcn_{fold}_s1235/config_used.yaml").read_text())
        input_config = InputConfig(**config["input_config"])
        directory = DATA / fold / "features_normalized"
        start = time.perf_counter()
        payload = load_npz(directory / "valid" / f"{sequence}.npz", (
            "skel_3d_sam3dbody_from_bbox_gt", "skel_2d_sam3dbody_from_bbox_gt", "skel_2d_sam3dbody_from_bbox_gt_box",
            "pitch_points_2d", "valid_pitch_points", "bbox_feat_clean", "cam_feat_boosted_clean", "ground_intersection", "valid_joints"))
        payload["root_init_norm"] = np.load(DATA / fold / "root_init_cam_normalized/valid" / f"{sequence}.npy")
        # The builder has a training-target return field. Replace it with a
        # constant placeholder: no GT position is loaded or passed to inference.
        payload["Y_root_cam_gt"] = np.zeros_like(payload["root_init_norm"])
        io_seconds = time.perf_counter()-start
        start = time.perf_counter()
        samples = [build_window_inputs(payload, valid_mask_used=np.ones(payload["root_init_norm"].shape[:2], bool),
                    person_idx=int(p), center=int(t), window_size=41, condition="neighbors", input_config=input_config,
                    requires_root_init=True) for p, t in zip(people, frames)]
        xa = torch.from_numpy(np.stack([s["x"] for s in samples]))
        root_init = torch.from_numpy(payload["root_init_norm"][people, frames].copy())
        preprocessing_seconds = time.perf_counter()-start
        for method in ("L1", "B", "A"):
            if method == "L1":
                run_name = f"{fold}_final_mlp_mlp_physical_s1235"
                cfg = yaml.safe_load((MLP / "configs" / f"{run_name}.yaml").read_text())
                assert cfg["input_config"] == config["input_config"]
                model = build_campaign_model("mlp", xa.shape[-1], cfg["model"])
                checkpoint = MLP / "checkpoints" / run_name / "best.pt"
                x = xa[:, 20:21].contiguous()
                reference = load_npz(mlp_path(fold, 1235, "valid"), ("seq_names", "seq_id", "person_idx", "frame_idx", "root_pred_norm"))
                remap = np.array([list(keys["sequences"]).index(str(n)) for n in reference["seq_names"]])
                rsid = remap[reference["seq_id"]]
                predicted_field = "root_pred_norm"
            else:
                model = RootTCNRefiner(input_dim=xa.shape[-1], **config["model"])
                checkpoint = AB / "checkpoints" / f"control_{method}_tcn_{fold}_s1235/best.pt"
                x = xa if method == "A" else xa[:, 20:21].repeat(1, 41, 1)
                reference = load_npz(ab_path(fold, method, 1235, "valid"), ("seq_id", "person_idx", "frame_idx", "pred_norm"))
                rsid, predicted_field = reference["seq_id"], "pred_norm"
            start = time.perf_counter()
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(state["model_state_dict"], strict=True)
            model.eval()
            checkpoint_seconds = time.perf_counter()-start
            def infer():
                output = model(x)
                return output[:, x.shape[1]//2]+root_init
            with torch.inference_mode():
                prediction = infer().numpy()
                where = row_lookup(rsid, reference["person_idx"], reference["frame_idx"], keys["seq_id"][sample_rows], people, frames)
                deviation = float(np.max(np.abs(prediction-reference[predicted_field][where])))
                np.testing.assert_allclose(prediction, reference[predicted_field][where], atol=2e-5, rtol=0)
                for _ in range(3):
                    infer()
                timings = []
                for _ in range(repetitions):
                    start = time.perf_counter()
                    for _ in range(batches_per_repeat):
                        infer()
                    timings.append((time.perf_counter()-start)/(batches_per_repeat*batch_size))
            rows.append({"fold": fold, "method": method, "seed": 1235, "validation_sequence": sequence,
                         "batch_size": batch_size, "input_frames": x.shape[1], "input_dim": x.shape[-1],
                         "parameters": sum(p.numel() for p in model.parameters()), "cpu_ms_per_observation": float(np.mean(timings)*1000),
                         "timing_repeat_sd_ms": float(np.std(timings, ddof=1)*1000), "observations_per_second": 1/float(np.mean(timings)),
                         "source_io_seconds": io_seconds, "feature_preprocessing_batch_seconds": preprocessing_seconds,
                         "checkpoint_loading_seconds": checkpoint_seconds, "peak_process_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                         "maximum_archived_prediction_difference_normalized": deviation, "checkpoint_sha256": sha256(checkpoint),
                         "scope": "warm forward and residual addition only; CPU float32, one thread; batch repeated; no SAM or test inference"})
            print(json.dumps(rows[-1]), flush=True)
            del model
    write_csv(OUT / "tables/learned_cpu_microbenchmark.csv", rows)
    write_json(OUT / "reports/learned_cpu_microbenchmark.json", {"status": "passed", "host": platform.node(), "torch": torch.__version__,
               "numpy": np.__version__, "threads": 1, "new_training": False, "test_inference": False, "rows": rows})


if __name__ == "__main__":
    run()
