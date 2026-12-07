"""Orchestrator tests use fake solver results and never submit IBM jobs."""

from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import experiment_sweep as sweep


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "results with spaces"
        self.config = self.root / "grid.json"
        grid = json.loads((sweep.HERE / "experiment_grid.json").read_text())
        grid["instances"] = [str(sweep.HERE / grid["instances"][0])]
        grid["settings"] = [{"batch": 1, "shots": 256}]
        grid["modes"] = ["analytic", "aer"]
        grid["hardware_qubit_sizes"] = [10]
        self.config.write_text(json.dumps(grid))

    def invoke(self, *extra):
        with (redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()),
              patch.object(sweep, "preflight"),
              patch.object(sweep.platform, "platform", return_value="test-platform")):
            return sweep.main(["--config", str(self.config), "--output-dir", str(self.output), *extra])

    def manifest(self):
        return json.loads((self.output / "manifest.json").read_text())

    @staticmethod
    def solver_success(command, **kwargs):
        config = {"instance": command[3]}
        for key, value in zip(command[4::2], command[5::2]):
            config[key[2:].replace("-", "_")] = value if key in ("--mode", "--output") else int(value)
        mode = config["mode"]
        rounds = [] if mode == "analytic" else [{
            "mode": mode, "compile_s": 0.2, "submit_to_result_s": 10,
            "job_id": "test-id", "job_metrics": {"usage": {"quantum_seconds": 0.4}},
        }]
        Path(config["output"]).write_text(json.dumps({
            "status": "complete", "config": config, "energy": -2,
            "wall_s": 11, "cpu_s": 0.3, "rounds": rounds,
        }))
        return subprocess.CompletedProcess(command, 0)

    def test_default_grid(self):
        plan = sweep.make_plan(sweep.HERE / "experiment_grid.json")
        self.assertEqual(len(plan), 108)
        self.assertEqual(sum(not p["skip_reason"] for p in plan), 72)
        self.assertEqual(sorted({p["n"] for p in plan}), [10, 12, 16, 20, 30, 40])
        runnable = [p for p in plan if not p["skip_reason"]]
        self.assertEqual(sum(p["mode"] == "analytic" for p in runnable), 36)
        self.assertEqual(sum(p["mode"] == "aer" for p in runnable), 24)
        self.assertEqual(sum(p["mode"] == "hardware" for p in runnable), 12)
        self.assertEqual({p["n"] for p in runnable if p["mode"] == "hardware"}, {30, 40})
        self.assertTrue(all((p["mode"] == "aer" and p["n"] > 20)
                            or (p["mode"] == "hardware" and p["n"] not in (30, 40))
                            for p in plan if p["skip_reason"]))

    def test_hardware_only_submits_selected_sizes(self):
        grid = json.loads(self.config.read_text())
        grid["instances"] += [str(sweep.HERE / "data/5x6_crop_seed1.txt"),
                              str(sweep.HERE / "data/5x8_crop_seed1.txt")]
        grid["hardware_qubit_sizes"] = [30, 40]
        self.config.write_text(json.dumps(grid))
        with patch.object(sweep.subprocess, "run", side_effect=self.solver_success) as child:
            self.assertEqual(self.invoke("--modes", "hardware"), 0)
            self.assertEqual(child.call_count, 2)
        rows = self.manifest()["runs"]
        self.assertEqual([r["status"] for r in rows], ["skipped", "complete", "complete"])
        self.assertEqual([r["spec"]["n"] for r in rows if r["status"] == "complete"], [30, 40])

    def test_dry_run_has_no_side_effects(self):
        with (patch.object(sweep, "preflight") as preflight,
              patch.object(sweep.subprocess, "run") as child,
              redirect_stdout(io.StringIO())):
            self.assertEqual(sweep.main(["--config", str(self.config),
                                        "--output-dir", str(self.output), "--dry-run"]), 0)
            child.assert_not_called()
            preflight.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_sequential_results_and_resume(self):
        with patch.object(sweep.subprocess, "run", side_effect=self.solver_success) as child:
            self.assertEqual(self.invoke(), 0)
            self.assertEqual(child.call_count, 2)
            self.assertEqual([c.args[0][5] for c in child.call_args_list], ["analytic", "aer"])
        self.assertTrue(all(r["status"] == "complete" for r in self.manifest()["runs"]))
        summary = (self.output / "summary.md").read_text(encoding="utf-8")
        self.assertIn("-2.000000", summary)
        self.assertIn("-0.153846", summary)
        self.assertIn("11.000", summary)
        self.assertNotIn("| running |", summary)
        with patch.object(sweep.subprocess, "run") as child:
            self.assertEqual(self.invoke("--resume"), 0)
            child.assert_not_called()
        self.assertEqual(self.invoke("--summarize-only"), 0)

    def test_failure_continues_and_returns_nonzero(self):
        calls = []
        def fake(command, **kwargs):
            calls.append(command)
            return subprocess.CompletedProcess(command, 7) if len(calls) == 1 else self.solver_success(command)
        with patch.object(sweep.subprocess, "run", side_effect=fake):
            self.assertEqual(self.invoke(), 1)
        self.assertEqual([r["status"] for r in self.manifest()["runs"]], ["failed", "complete"])
        self.assertEqual(self.manifest()["runs"][0]["returncode"], 7)

    def test_does_not_automatically_resubmit_hardware(self):
        grid = json.loads(self.config.read_text())
        grid["modes"] = ["hardware"]
        self.config.write_text(json.dumps(grid))
        with patch.object(sweep.subprocess, "run", return_value=subprocess.CompletedProcess([], 7)):
            self.assertEqual(self.invoke(), 1)
        with patch.object(sweep.subprocess, "run") as child:
            self.assertEqual(self.invoke("--resume"), 1)
            child.assert_not_called()
        self.assertEqual(self.manifest()["runs"][0]["status"], "needs_review")
        with patch.object(sweep.subprocess, "run", side_effect=self.solver_success) as child:
            self.assertEqual(self.invoke("--resume", "--retry-incomplete-hardware"), 0)
            self.assertEqual(child.call_count, 1)
        self.assertIn("0.400", (self.output / "summary.md").read_text(encoding="utf-8"))

    def test_resume_rejects_changed_inputs(self):
        with patch.object(sweep.subprocess, "run", side_effect=self.solver_success):
            self.assertEqual(self.invoke(), 0)
        grid = json.loads(self.config.read_text())
        grid["budget"] += 1
        self.config.write_text(json.dumps(grid))
        with patch.object(sweep.subprocess, "run") as child:
            self.assertEqual(self.invoke("--resume"), 2)
            child.assert_not_called()

    def test_resume_rejects_changed_instance_contents(self):
        grid = json.loads(self.config.read_text())
        instance = self.root / "instance.txt"
        instance.write_bytes(Path(grid["instances"][0]).read_bytes())
        grid["instances"] = [str(instance)]
        self.config.write_text(json.dumps(grid))
        with patch.object(sweep.subprocess, "run", side_effect=self.solver_success):
            self.assertEqual(self.invoke(), 0)
        instance.write_text(instance.read_text() + "\n")
        with patch.object(sweep.subprocess, "run") as child:
            self.assertEqual(self.invoke("--resume"), 2)
            child.assert_not_called()

    def test_lock_prevents_concurrent_runs(self):
        self.output.mkdir()
        (self.output / ".sweep-lock").mkdir()
        with patch.object(sweep.subprocess, "run") as child:
            self.assertEqual(self.invoke(), 2)
            child.assert_not_called()

    def test_success_exit_without_result_is_failure(self):
        with patch.object(sweep.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)):
            self.assertEqual(self.invoke(), 1)
        self.assertTrue(all(r["status"] == "failed" for r in self.manifest()["runs"]))

    def test_real_child_process_and_log_capture(self):
        stub = self.root / "fake solver.py"
        stub.write_text(
            "import json, pathlib, sys\n"
            "config = {'instance': sys.argv[1]}\n"
            "for key, value in zip(sys.argv[2::2], sys.argv[3::2]):\n"
            "    config[key[2:]] = value if key in ('--mode', '--output') else int(value)\n"
            "pathlib.Path(config['output']).write_text(json.dumps({\n"
            "    'status': 'complete', 'config': config, 'energy': -3,\n"
            "    'wall_s': 0.1, 'cpu_s': 0.1, 'rounds': []}))\n"
            "print('fake solver completed')\n"
        )
        with patch.object(sweep, "SOLVER", stub):
            self.assertEqual(self.invoke(), 0)
        for row in self.manifest()["runs"]:
            self.assertEqual(row["status"], "complete")
            self.assertIn("fake solver completed", (self.output / row["log"]).read_text())

    def test_missing_usage_is_not_reported_as_zero(self):
        def fake(command, **kwargs):
            done = self.solver_success(command)
            path = Path(command[-1])
            data = json.loads(path.read_text())
            if data["rounds"]:
                data["rounds"].append({"mode": "aer"})
            path.write_text(json.dumps(data))
            return done
        with patch.object(sweep.subprocess, "run", side_effect=fake):
            self.assertEqual(self.invoke(), 0)
        summary = (self.output / "summary.md").read_text(encoding="utf-8")
        self.assertIn("| 2 | 0.200 | 10.000 | — |", summary)


if __name__ == "__main__":
    unittest.main()
