"""Verify Slurm command construction without activating Conda or running models."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from field_converter.inference.settings import load_inference_settings


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "inference"


class InferenceSlurmTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)
        self.project = self.work / "project with spaces"
        self.project.mkdir()
        self.bin = self.work / "bin"
        self.bin.mkdir()
        # Only expose commands required by these scripts. Conda and module
        # cannot be discovered, even on a host where both are installed.
        for name in ("mkdir", "dirname"):
            command = shutil.which(name)
            if command is None:
                self.skipTest(f"Shell dependency is unavailable: {name}")
            (self.bin / name).symlink_to(command)
        python = self.bin / "python"
        python.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "Path(os.environ['CAPTURE']).write_text(json.dumps({"
            "'argv':sys.argv[1:], 'cwd':os.getcwd(), "
            "'tmp':os.environ['TMPDIR'], 'pythonpath':os.environ['PYTHONPATH']}))\n",
            encoding="utf-8",
        )
        python.chmod(0o755)
        self.capture = self.work / "command.json"
        self.env = {
            "PATH": str(self.bin),
            "FIELD_CONVERTER_ROOT": str(self.project),
            "CAPTURE": str(self.capture),
        }
        self.bash = shutil.which("bash")
        if self.bash is None:
            self.skipTest("Bash is unavailable")

    def run_script(self, args: list[str], *, script: Path | None = None,
                   env: dict[str, str] | None = None, expected: int = 0) -> list[str]:
        result = subprocess.run(
            [self.bash, str(script or SCRIPTS / "run_inference.sh"), *args],
            cwd=self.work, env=self.env if env is None else env,
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, expected, result.stderr)
        if expected:
            self.assertFalse(self.capture.exists())
            return []
        captured = json.loads(self.capture.read_text(encoding="utf-8"))
        self.assertEqual(captured["cwd"], str(self.project))
        self.assertTrue(captured["tmp"].startswith(str(self.project / ".cache" / "inference_jobs")))
        self.assertEqual(captured["pythonpath"], str(self.project / "src"))
        return captured["argv"]

    @staticmethod
    def last_value(args: list[str], option: str) -> str:
        index = max(i for i, item in enumerate(args) if item == option)
        return args[index + 1]

    def test_scripts_have_valid_bash_syntax(self) -> None:
        for name in ("run_inference.sh", "postprocess_predictions.sh"):
            with self.subTest(script=name):
                result = subprocess.run([self.bash, "-n", str(SCRIPTS / name)],
                                        capture_output=True, text=True, check=False)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_ekstraklasa_defaults(self) -> None:
        args = self.run_script([])
        self.assertEqual(args[:2], ["-m", "field_converter.inference"])
        self.assertEqual(self.last_value(args, "--model-type"), "transformer")
        self.assertEqual(self.last_value(args, "--inference-config"), "configs/inference/ekstraklasa_smooth.yaml")
        self.assertEqual(self.last_value(args, "--sequence"), "ekstraklasa_001999")
        self.assertNotIn("--source-fps", args)
        self.assertNotIn("--target-fps", args)
        profile = load_inference_settings(SCRIPTS.parents[1] / self.last_value(args, "--inference-config"))
        self.assertEqual(profile.source_fps, 25.)
        self.assertEqual(profile.target_fps, 50.)

    def test_explicit_sequence_and_options_override_defaults(self) -> None:
        args = self.run_script(["--sequence", "other", "--inference-stride", "2", "--source-fps", "30"])
        self.assertEqual(args.count("--sequence"), 1)
        self.assertEqual(self.last_value(args, "--sequence"), "other")
        self.assertEqual(self.last_value(args, "--source-fps"), "30")
        self.assertEqual(args[-4:], ["--inference-stride", "2", "--source-fps", "30"])

    def test_generic_temporal_defaults_and_checkpoint(self) -> None:
        args = self.run_script(["transformer", "my exact config.yaml", "last", "--inference-stride", "1"])
        self.assertEqual(self.last_value(args, "--config"), "my exact config.yaml")
        self.assertEqual(self.last_value(args, "--checkpoint"), "last")
        self.assertEqual(self.last_value(args, "--inference-stride"), "1")
        self.assertEqual(self.last_value(args, "--smoothing-config"), "configs/inference/butterworth_2hz.json")
        for option in ("--sequence", "--source-fps", "--target-fps"):
            self.assertNotIn(option, args)

    def test_omitted_checkpoint_defaults_to_best(self) -> None:
        args = self.run_script(["tcn", "config.yaml", "--no-csv"])
        self.assertEqual(self.last_value(args, "--checkpoint"), "best")
        self.assertEqual(self.last_value(args, "--inference-stride"), "5")
        self.assertEqual(args[-1], "--no-csv")

    def test_generic_mlp_has_filter_but_no_stride(self) -> None:
        args = self.run_script(["mlp", "config.yaml"])
        self.assertEqual(self.last_value(args, "--model-type"), "mlp")
        self.assertNotIn("--inference-stride", args)
        self.assertEqual(self.last_value(args, "--smoothing-config"), "configs/inference/butterworth_2hz.json")
        self.assertEqual(self.last_value(args, "--output-dir"), "outputs/predictions/inference_smoothed")

    def test_explicit_profile_supplies_generic_defaults(self) -> None:
        for profile_args in (["--inference-config", "custom.yaml"], ["--inference-config=custom.json"]):
            with self.subTest(profile=profile_args):
                args = self.run_script(["transformer", "config.yaml", "best", *profile_args])
                for option in ("--inference-stride", "--smoothing-config", "--output-dir"):
                    self.assertNotIn(option, args)

    def test_literal_arguments_are_preserved(self) -> None:
        filename = "path with $(literal) spaces.npy"
        args = self.run_script(["tcn", "my config.yaml", "--timestamps-path", filename])
        self.assertEqual(args[-2:], ["--timestamps-path", filename])

    def test_missing_positional_config_fails_before_python(self) -> None:
        self.run_script(["transformer"], expected=2)

    def test_cpu_postprocessing_passes_arguments(self) -> None:
        options = ["--input", "sample.npz", "--output-dir", "folder with spaces", "--smoothing-config", "filter.json"]
        args = self.run_script(options, script=SCRIPTS / "postprocess_predictions.sh")
        self.assertEqual(args, ["-m", "field_converter.inference.postprocess", *options])

    def test_slurm_spool_copy_uses_submit_directory(self) -> None:
        spool = self.work / "slurm_script"
        shutil.copy(SCRIPTS / "run_inference.sh", spool)
        env = {key: value for key, value in self.env.items() if key != "FIELD_CONVERTER_ROOT"}
        env.update(SLURM_SUBMIT_DIR=str(self.project), SLURM_JOB_ID="mock_job")
        args = self.run_script(["--inference-stride", "2"], script=spool, env=env)
        self.assertEqual(args[-2:], ["--inference-stride", "2"])


if __name__ == "__main__":
    unittest.main()
