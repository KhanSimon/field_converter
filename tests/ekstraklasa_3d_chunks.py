"""Recompute the continuous pilot excerpts and their context-padded exports on CPU."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments.ekstraklasa_3d.campaign_config import DEFAULT_CAMPAIGN, load_campaign
from experiments.ekstraklasa_3d.campaign_export import pilot_checkpoint_hashes, place_work
from experiments.ekstraklasa_3d.common import read_npz, write_json
from experiments.ekstraklasa_3d.dataset import export, validate
from experiments.ekstraklasa_3d.gather import gather, read_ball


def check_prepared_ball(annotations, start):
    source = tuple(pd.read_parquet(annotations / name) for name in ("ball_2d.parquet", "ball_3d.parquet"))
    for frames in (np.arange(start, start + 24), np.array([start, start + 3, start + 12, start + 23])):
        for actual, table in zip(read_ball({"annotations_path": annotations}, frames), source, strict=True):
            expected = table.loc[table.file_name.isin(frames)]
            assert not expected.empty
            pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected.reset_index(drop=True))


def compute(cfg, proof=None):
    with TemporaryDirectory(prefix="ek3d_chunks_", dir=os.environ.get("SLURM_TMPDIR")) as temporary:
        work = Path(temporary)
        view = dict(cfg, working_path=work)
        gather(view, False)
        place_work(view, work)
        central = read_npz(work / "joined.npz")["central"]
        placed = read_npz(work / "placed.npz")
        for key in placed:
            placed[key] = placed[key][central]
        if proof is not None:
            view.update(dataset_path=proof, dataset_scope="half2_shard_test", chunk_index=0, first_observation=0)
            export(view, False)
            shard = validate(proof, checksums=True)
            np.testing.assert_array_equal(shard.frames.file_name, np.unique(placed["file_name"]))
            np.testing.assert_array_equal(shard.observations.detection_id, placed["detection_id"])
            np.testing.assert_array_equal(shard.poses["root_final_world"][:], placed["root_final_world"])
        return placed


def compare(reference, cut, mask):
    errors = {}
    different = {}
    for key, original in reference.items():
        a, b = original[mask], cut[key][mask]
        if a.dtype.kind != "f":
            changed = int((a != b).sum())
            if changed:
                different[key] = changed
            continue
        valid = np.isfinite(a)
        mismatch = int(np.count_nonzero(valid != np.isfinite(b)))
        if mismatch:
            different[key] = mismatch
        if valid.any():
            errors[key] = float(np.max(np.abs(a[valid].astype(float) - b[valid])))
    return {"observations": int(mask.sum()), "max_absolute_delta": errors, "mask_or_key_mismatches": different}


def run(cfg):
    out = cfg["output"]
    check_prepared_ball(out / "prepared_annotations", cfg["pilot"]["clips"][0]["start"])
    pilot = dict(cfg["pilot"], margin_frames=cfg["margin_frames"], field_checkpoint_hashes=pilot_checkpoint_hashes(cfg))
    reference = compute(pilot)
    boundaries = []
    pieces = []
    for clip in pilot["clips"]:
        a, b = clip["start"], clip["stop"]
        boundaries.extend((a+73, a+158))
        for lo, hi in zip((a, a+73, a+158), (a+73, a+158, b)):
            view = dict(pilot, clips=[{**clip, "start": lo, "stop": hi}])
            pieces.append(compute(view, proof=out/"tests/validated_shard" if not pieces else None))
    cut = {key: np.concatenate([piece[key] for piece in pieces]) for key in reference}
    for key in ("file_name", "detection_id"):
        np.testing.assert_array_equal(reference[key], cut[key])
    n = len(reference["file_name"])
    near = np.any(np.abs(reference["file_name"][:, None]-boundaries) <= 5, axis=-1)
    result = {
        "job": os.environ.get("SLURM_JOB_ID"), "input_cache": "P4 pilot", "central_frames": 750,
        "context_frames": pilot["margin_frames"], "boundaries": boundaries, "test_shard": "tests/validated_shard",
        "all": compare(reference, cut, np.ones(n, dtype=bool)), "within_five_frames": compare(reference, cut, near),
        "tolerances": {"metres": 5e-5, "pixels": 1e-3, "speed_mps": 2e-3},
    }
    stats = result["all"]
    tolerance = result["tolerances"]
    result["passed"] = not stats["mask_or_key_mismatches"] and all(
        diff <= tolerance["speed_mps" if key.endswith("_mps") else "pixels" if key.endswith("_px")
                          or key == "joints_2d" else "metres"]
        for key, diff in stats["max_absolute_delta"].items()
    )
    write_json(out/"metrics/chunk_equivalence.json", result)
    if not result["passed"]:
        raise ValueError(f"Chunk equivalence check failed: {out/'metrics/chunk_equivalence.json'}")
    print(f"Matched {n} observations at six internal boundaries; {near.sum()} observations within five frames", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CAMPAIGN)
    run(load_campaign(parser.parse_args().config))
