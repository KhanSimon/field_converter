from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiments.temporal_campaign import submit as slurm
from field_converter.comparison.artifacts import record_artifacts


class SlurmCampaignTests(unittest.TestCase):
    def fixture(self, root: Path) -> tuple[Path, dict, dict, Path]:
        manifest_path = root / "manifest.yaml"
        manifest_path.write_text("campaign: temporal_test\n")
        output = root / "output"
        output.mkdir()
        manifest = {
            "campaign_name": "temporal_test", "notifications": {"email": "test@example.org"},
            "campaign": {"budget": {"concurrency": 2, "pilot": {"job_hours": 4}, "final": {"job_hours": 8}}},
            "slurm": {"partition": "GPU_Compute", "gres": "gpu:L40S:1"},
        }
        plan = {"plan_hash": "test-plan", "runs": {
            phase: [{"run_id": phase + "_0", "index": 0}, {"run_id": phase + "_1", "index": 1}]
            for phase in slurm.ARRAY_PHASES
        }}
        return manifest_path, manifest, plan, output

    def complete(self, output: Path, plan: dict, phase: str, index: int) -> None:
        run = plan["runs"][phase][index]
        artifact = output / f"{run['run_id']}.pt"
        artifact.write_bytes(b"checkpoint")
        states = output / "states"
        states.mkdir(exist_ok=True)
        (states / f"{run['run_id']}.json").write_text(json.dumps({
            "status": "complete", "plan_hash": plan["plan_hash"],
            "artifact_fingerprints": record_artifacts([artifact]),
        }))

    def dry_submit(self, resolved: Path, manifest: dict, plan: dict, output: Path) -> dict:
        with contextlib.redirect_stdout(io.StringIO()):
            return slurm._submit_plan(resolved, manifest, plan, output, dry_run=True)

    def test_sparse_array_and_invalid_concurrency(self) -> None:
        self.assertEqual(slurm.array_specification([8, 0, 1, 4, 5, 6, 8], 2), "--array=0-1,4-6,8%2")
        for indices, concurrency in (([], 1), ([0], 0), ([0], True), ([-1], 1), ([False], 1)):
            with self.assertRaises(ValueError):
                slurm.array_specification(indices, concurrency)

    def test_resources_use_gpu_only_for_training_and_accept_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, manifest, _, _ = self.fixture(Path(tmp))
            manifest["slurm"].update(cpu_partition="CPU_Compute", cpus_per_task=6, mem="32G",
                                    stages={"pilot-a": {"time": "04:00:00", "mem": "40G"},
                                            "milestone": {"time": "01:00:00"}})
            gpu = slurm._resources(manifest, "pilot-a")
            cpu = slurm._resources(manifest, "milestone-pilot-a")
            self.assertIn("--gres=gpu:L40S:1", gpu)
            self.assertIn("--time=04:00:00", gpu)
            self.assertIn("--mem=40G", gpu)
            self.assertIn("--cpus-per-task=6", gpu)
            self.assertIn("--partition=CPU_Compute", cpu)
            self.assertIn("--mem=4G", cpu)
            self.assertIn("--time=01:00:00", cpu)
            self.assertFalse(any(arg.startswith("--gres") for arg in cpu))
            self.assertIn("--time=08:00:00", slurm._resources(manifest, "final"))

    def test_gpu_walltimes_cannot_bypass_the_declared_allocation_bound(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, manifest, _, _ = self.fixture(Path(tmp))
            manifest["slurm"]["stages"] = {"pilot-a": {"time": "05:00:00"}}
            with self.assertRaisesRegex(ValueError, "allocation bound"):
                slurm._resources(manifest, "pilot-a")
            manifest["slurm"]["stages"]["pilot-a"]["time"] = "0-04:00:00"
            self.assertIn("--time=0-04:00:00", slurm._resources(manifest, "pilot-a"))
            for value in ("00:99:00", "00:00:00", "1-25:00:00"):
                with self.assertRaises(ValueError):
                    slurm._duration_seconds(value)

    def test_dry_run_builds_gated_pipeline_and_does_not_contact_slurm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolved, manifest, plan, output = self.fixture(Path(tmp))
            with patch.object(slurm.subprocess, "run", side_effect=AssertionError("Slurm must not be contacted")):
                result = self.dry_submit(resolved, manifest, plan, output)
            commands = {record["stage"]: record["argv"] for record in result["commands"]}
            self.assertEqual(len(commands), 16)
            self.assertEqual(result["status"], "dry_run")
            self.assertEqual(result["campaign_status"], "queued")
            for phase, selection in slurm.PIPELINE:
                self.assertIn("--mail-type=NONE", commands[phase])
                self.assertIn("--array=0-1%2", commands[phase])
                watcher = commands[f"milestone-{phase}"]
                self.assertIn(f"--dependency=afterany:{result['jobs'][phase]}", watcher)
                self.assertIn("--mail-type=END,FAIL", watcher)
                self.assertIn("--mail-user=test@example.org", watcher)
                self.assertEqual(watcher[-1], phase)
                self.assertIn(f"--dependency=afterok:{result['jobs'][f'milestone-{phase}']}", commands[selection])
                self.assertIn("--kill-on-invalid-dep=yes", commands[selection])
            self.assertIn("--dependency=afterok:PREPARE_JOB", commands["pilot-a"])
            self.assertIn("--dependency=afterok:SELECT_JOB", commands["final"])
            saved = json.loads((output / "submission_dry_run.json").read_text())
            self.assertEqual(saved["jobs"], result["jobs"])
            self.assertFalse((output / "submission.json").exists())

    def test_resume_schedules_only_missing_or_incomplete_indices(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolved, manifest, plan, output = self.fixture(Path(tmp))
            self.complete(output, plan, "pilot-a", 0)
            for index in range(2):
                self.complete(output, plan, "pilot-b", index)
            result = self.dry_submit(resolved, manifest, plan, output)
            commands = {record["stage"]: record["argv"] for record in result["commands"]}
            self.assertIn("--array=1%2", commands["pilot-a"])
            self.assertNotIn("pilot-b", commands)
            self.assertNotIn("milestone-pilot-b", commands)
            self.assertIn("--dependency=afterok:SELECT_A_JOB", commands["select-b"])

    def test_pending_indices_reject_stale_or_modified_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, _, plan, output = self.fixture(Path(tmp))
            self.complete(output, plan, "pilot-a", 0)
            (output / "pilot-a_0.pt").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                slurm.pending_indices(output, plan, "pilot-a")
            state_path = output / "states" / "pilot-a_0.json"
            state = json.loads(state_path.read_text())
            state["plan_hash"] = "another-plan"
            state_path.write_text(json.dumps(state))
            with self.assertRaisesRegex(ValueError, "another frozen plan"):
                slurm.pending_indices(output, plan, "pilot-a")

    def test_frozen_code_and_manifest_are_exported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            resolved, manifest, plan, output = self.fixture(root)
            code_root = root / "source"
            shutil.copytree(slurm.PROJECT_ROOT / "scripts" / "temporal_campaign", code_root / "scripts" / "temporal_campaign")
            frozen_manifest = root / "manifest_used.yaml"
            frozen_manifest.write_text(resolved.read_text())
            plan.update(code_root=str(code_root), manifest=str(frozen_manifest))
            result = self.dry_submit(resolved, manifest, plan, output)
            argv = result["commands"][0]["argv"]
            self.assertEqual(argv[-1], str(code_root / "scripts" / "temporal_campaign" / "prepare.sh"))
            exported = next(arg for arg in argv if arg.startswith("--export="))
            self.assertIn(f"TEMPORAL_CAMPAIGN_CODE_ROOT={code_root}", exported)
            self.assertIn(f"TEMPORAL_CAMPAIGN_MANIFEST={frozen_manifest}", exported)

    def test_missing_frozen_files_refuse_submission(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            resolved, manifest, plan, output = self.fixture(root)
            plan["code_root"] = str(root / "missing-code")
            with self.assertRaises(FileNotFoundError):
                self.dry_submit(resolved, manifest, plan, output)

    def test_wrapper_works_from_a_slurm_spool_copy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frozen = root / "frozen_source"
            scripts = frozen / "scripts" / "temporal_campaign"
            scripts.mkdir(parents=True)
            (scripts / "run_stage.sh").write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
            spool = root / "spool" / "slurm_script"
            spool.parent.mkdir()
            shutil.copy2(slurm.PROJECT_ROOT / "scripts" / "temporal_campaign" / "pilot-a.sh", spool)
            environment = dict(os.environ, FIELD_CONVERTER_ROOT=str(root),
                               TEMPORAL_CAMPAIGN_CODE_ROOT=str(frozen), SLURM_SUBMIT_DIR=str(root))
            result = subprocess.run(["bash", str(spool), "argument with spaces"],
                                    env=environment, check=True, capture_output=True, text=True)
            self.assertEqual(result.stdout.splitlines(), ["pilot-a", "argument with spaces"])

    def test_real_resubmission_requires_resume_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolved, manifest, plan, output = self.fixture(Path(tmp))
            (output / "submission.json").write_text(json.dumps({"jobs": {"prepare": "123"}}))
            with patch.object(slurm, "refuse_active_submission"), patch.object(slurm, "_submit"):
                with self.assertRaisesRegex(RuntimeError, "use --resume"):
                    slurm._submit_plan(resolved, manifest, plan, output, dry_run=False)

    def test_active_array_job_is_detected_from_journal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, _, _, output = self.fixture(Path(tmp))
            (output / "submission.json").write_text(json.dumps({"jobs": {"pilot-a": "234"}, "dry_run": False}))
            with patch.object(slurm.subprocess, "run", return_value=SimpleNamespace(stdout="234_[2-9]|\n")):
                with self.assertRaisesRegex(RuntimeError, "active Slurm jobs"):
                    slurm.refuse_active_submission(output)

    def test_orphaned_job_is_detected_from_slurm_comment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, _, _, output = self.fixture(Path(tmp))
            comment = f"fc_temporal:{slurm._campaign_token(output)}:unknown_submission:pilot-a"
            with patch.object(slurm.subprocess, "run", return_value=SimpleNamespace(stdout=f"987_[0-4]|{comment}\n")):
                with self.assertRaisesRegex(RuntimeError, "987"):
                    slurm.refuse_active_submission(output)

    def test_unavailable_queue_refuses_real_submission(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolved, manifest, plan, output = self.fixture(Path(tmp))
            with patch.object(slurm.subprocess, "run", side_effect=FileNotFoundError("squeue")):
                with self.assertRaisesRegex(RuntimeError, "Cannot check active Slurm"):
                    slurm._submit_plan(resolved, manifest, plan, output, dry_run=False)
            self.assertFalse((output / "submission.json").exists())

    def test_journal_persists_each_id_and_partial_submission_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolved, manifest, plan, output = self.fixture(Path(tmp))
            calls = []
            def submit(command, **kwargs):
                state = json.loads((output / "submission.json").read_text())
                self.assertEqual(len(state["jobs"]), len(calls))
                self.assertEqual(len(state["commands"]), len(calls) + 1)
                if len(calls) == 3:
                    raise RuntimeError("quota exceeded")
                calls.append(command)
                return str(100 + len(calls))
            with patch.object(slurm, "refuse_active_submission"), patch.object(slurm, "_submit", side_effect=submit):
                with self.assertRaisesRegex(RuntimeError, "quota exceeded"):
                    slurm._submit_plan(resolved, manifest, plan, output, dry_run=False)
            saved = json.loads((output / "submission.json").read_text())
            self.assertEqual(saved["status"], "submission_failed")
            self.assertEqual(len(saved["jobs"]), 3)
            self.assertIn("quota exceeded", saved["error"])

    def test_submission_environment_does_not_leak_submitter_tmp_or_sbatch_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolved, manifest, plan, output = self.fixture(Path(tmp))
            seen = []
            def submit(command, **kwargs):
                seen.append(kwargs["env"])
                return str(100 + len(seen))
            with patch.dict(os.environ, {"TMPDIR": "/long/path", "SBATCH_GRES": "gpu:8", "SBATCH_MAIL_TYPE": "ALL"}):
                with patch.object(slurm, "refuse_active_submission"), patch.object(slurm, "_submit", side_effect=submit):
                    with contextlib.redirect_stdout(io.StringIO()):
                        result = slurm._submit_plan(resolved, manifest, plan, output, dry_run=False)
            self.assertEqual(result["status"], "submitted")
            self.assertTrue(seen)
            self.assertTrue(all("TMPDIR" not in env and "SBATCH_GRES" not in env and "SBATCH_MAIL_TYPE" not in env for env in seen))

    def test_invalid_configuration_cannot_partially_submit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolved, manifest, plan, output = self.fixture(Path(tmp))
            manifest["slurm"]["stages"] = {"final": {"cpus_per_task": 0}}
            with patch.object(slurm, "_submit", side_effect=AssertionError("must validate before submission")):
                with self.assertRaisesRegex(ValueError, "CPUs"):
                    slurm._submit_plan(resolved, manifest, plan, output, dry_run=False)

    def test_sbatch_failure_and_invalid_id_are_clear(self) -> None:
        with patch.object(slurm.subprocess, "run", side_effect=subprocess.CalledProcessError(1, ["sbatch"], stderr="invalid partition")):
            with self.assertRaisesRegex(RuntimeError, "invalid partition"):
                slurm._submit(["sbatch"], dry_run=False, dry_id="unused", env={})
        with patch.object(slurm.subprocess, "run", return_value=SimpleNamespace(stdout="not an ID\n")):
            with self.assertRaisesRegex(RuntimeError, "invalid job ID"):
                slurm._submit(["sbatch"], dry_run=False, dry_id="unused", env={})
        with patch.object(slurm.subprocess, "run", return_value=SimpleNamespace(stdout="123;cluster\n")):
            self.assertEqual(slurm._submit(["sbatch"], dry_run=False, dry_id="unused", env={}), "123")


if __name__ == "__main__":
    unittest.main()
