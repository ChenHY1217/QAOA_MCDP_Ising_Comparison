"""Offline tests: sampler results are mocked; no quantum circuits are executed."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import experiment_sweep as sweep
import analyze
import main as runner
from experiment_utils import read_parameters, runtime_timings, write_json
from ising import compute_energy, load_ising, summarize_counts


def test_dataset_sizes_and_endianness():
    for n, shape in sweep.DATASETS:
        actual, edges = load_ising(sweep.REPO / "dataset" / "data" / f"{shape}_crop_seed1.txt")
        assert actual == n
        assert len({i for a, b, _ in edges for i in (a, b)}) == n
    assert compute_energy("001", [(0, 1, 2), (1, 2, 3)]) == 1


@pytest.mark.parametrize("content", ["3 2\n1 2 1\n", "2 1\n0 2 1\n", "2 1\n1 1 1\n",
                                         "2 1\n1 2 nan\n", "2 2\n1 2 1\n2 1 2\n"])
def test_malformed_instances_rejected(tmp_path, content):
    path = tmp_path / "invalid.txt"
    path.write_text(content)
    with pytest.raises(ValueError):
        load_ising(path)


def test_sampling_uncertainty():
    stats = summarize_counts({"00": 1, "01": 3}, [(0, 1, 2)])
    assert stats["expected_energy"] == -1
    assert stats["batch_best_energy"] == -2
    assert stats["energy_variance"] == 4
    assert stats["energy_standard_error"] == 1
    assert stats["normalized_standard_error"] == 0.5
    assert summarize_counts({"00": 1}, [(0, 1, 2)])["energy_standard_error"] is None


def test_default_plan_and_matching_parameter_sources(tmp_path):
    args = sweep.parse_args(["all", "--output-root", str(tmp_path)])
    steps = sweep.build_plan(args)
    hardware = [step for step in steps if not step.simulate]
    assert sum(step.job_limit(args.maxiter) for step in hardware) == 52
    assert sum(step.shots * step.job_limit(args.maxiter) for step in hardware) == 71680
    assert [step.n for step in hardware if step.training] == [30, 40]
    assert {step.shots for step in steps} == {1024, 4096}
    assert {step.n for step in steps if step.simulate} == {10, 12, 16, 20}
    for n in (10, 12, 16, 20):
        evaluations = [step for step in steps if step.n == n and not step.training]
        assert len({step.parameters for step in evaluations}) == 1


def test_repetition_job_count(tmp_path):
    args = sweep.parse_args(["hardware", "--repetitions", "3", "--output-root", str(tmp_path)])
    steps = sweep.build_plan(args)
    assert sum(step.job_limit(args.maxiter) for step in steps) == 76


def test_resume_requires_a_matching_completed_run(tmp_path):
    args = sweep.parse_args(["simulate", "--output-root", str(tmp_path)])
    step = sweep.build_plan(args)[0]
    step.output.mkdir(parents=True)
    metadata = {
        "status": "complete", "instance_sha256": step.fingerprint,
        "configuration": {"invocation": sweep.command_for(step, args)[2:], "parameter_file_sha256": None},
    }
    write_json(step.output / "run.json", metadata)
    write_json(step.output / "parameters.json", {"gamma": [0.5], "beta": [0.3]})
    (step.output / "qaoa_convergence.csv").write_text("iteration\n1\n")
    assert sweep.is_complete(step, args)
    metadata["status"] = "failed"
    write_json(step.output / "run.json", metadata)
    with pytest.raises(ValueError, match="incomplete or settings/inputs changed"):
        sweep.is_complete(step, args)


def test_dry_run_never_launches_commands(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("Dry run attempted to execute a subprocess")
    monkeypatch.setattr(sweep.subprocess, "run", forbidden)
    sweep.main(["all", "--dry-run"])
    output = capsys.readouterr().out
    assert '"hardware_jobs": 52' in output
    assert "DRY RUN" in output


def test_missing_simulation_parameters_stop_hardware_before_submission(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Hardware launched before parameter preflight completed")
    monkeypatch.setattr(sweep.subprocess, "run", forbidden)
    with pytest.raises(ValueError, match="Missing simulation-trained"):
        sweep.main(["hardware", "--crn", "crn:offline-test", "--output-root", str(tmp_path)])


def test_parameter_files_are_bound_to_instance_and_depth(tmp_path):
    path = tmp_path / "parameters.json"
    write_json(path, {"n": 2, "p": 1, "instance_sha256": "a", "gamma": [0.1], "beta": [0.2]})
    assert read_parameters(path, 2, 1, "a") == [0.1, 0.2]
    with pytest.raises(ValueError, match="does not match"):
        read_parameters(path, 2, 1, "b")
    with pytest.raises(ValueError, match="does not match"):
        read_parameters(path, 2, 2, "a")


def test_remote_timings_are_not_local_wall_time():
    timings = runtime_timings({
        "timestamps": {"created": "2026-12-09T12:00:00Z", "running": "2026-12-09T12:01:00Z",
                       "finished": "2026-12-09T12:01:05Z"},
        "usage": {"quantum_seconds": 2.5},
    })
    assert timings == {"queue_and_service_wait_seconds": 60, "remote_running_wall_seconds": 5,
                       "qpu_usage_seconds": 2.5}
    assert all(value is None for value in runtime_timings({}).values())


@pytest.fixture
def fake_sampler(monkeypatch):
    """Replace execution, while retaining real circuit construction and binding."""
    import qiskit.primitives

    class FakeJob:
        def __init__(self, circuit, shots, index):
            self.circuit, self.shots, self.index = circuit, shots, index

        def job_id(self):
            return f"mock-job-{self.index}"

        def result(self):
            n = self.circuit.num_clbits
            counts = {"0" * n: self.shots // 2, "1" + "0" * (n - 1): self.shots - self.shots // 2}
            data = SimpleNamespace(meas=SimpleNamespace(get_counts=lambda: counts))
            return [SimpleNamespace(data=data, metadata={"offline_test": True})]

        def metrics(self):
            return {"usage": {"quantum_seconds": 0.25}}

    class FakeSampler:
        calls = []
        instances = []

        def __init__(self, **kwargs):
            from qiskit_ibm_runtime.options import SamplerOptions
            self.options = SamplerOptions()
            self.instances.append(self)

        def run(self, circuits, shots):
            assert circuits[0].num_parameters == 0
            self.calls.append((circuits[0], shots))
            return FakeJob(circuits[0], shots, len(self.calls))

    monkeypatch.setattr(qiskit.primitives, "StatevectorSampler", FakeSampler)
    return FakeSampler


def synthetic_arguments(tmp_path, *extra):
    instance = tmp_path / "two_spins.txt"
    instance.write_text("2 1\n1 2 1.0\n")
    return ["--instance", str(instance), "--shots", "8", "--output-dir", str(tmp_path / "run"), *extra]


def test_mocked_training_and_fixed_parameter_replay(tmp_path, fake_sampler):
    arguments = synthetic_arguments(tmp_path, "--simulate", "--maxiter", "4")
    runner.main(arguments)
    output = tmp_path / "run"
    metadata = json.loads((output / "run.json").read_text())
    assert metadata["status"] == "complete"
    assert metadata["sampler_jobs"] == 4
    assert metadata["hardware_jobs"] == 0
    assert metadata["resources"]["peak_sampled_rss_bytes"] > 0
    assert len(list((output / "jobs").glob("*.json"))) == 4
    replay = arguments.copy()
    replay[replay.index("--output-dir") + 1] = str(tmp_path / "replay")
    replay.extend(["--evaluate-only", "--parameters-file", str(output / "parameters.json")])
    runner.main(replay)
    assert len(fake_sampler.calls) == 5
    assert json.loads((tmp_path / "replay" / "parameters.json").read_text())["gamma"] == json.loads(
        (output / "parameters.json").read_text())["gamma"]
    with pytest.raises(FileExistsError):
        runner.main(arguments)


def test_mocked_hardware_tags_crn_and_transpilation(tmp_path, monkeypatch, fake_sampler):
    import qiskit_ibm_runtime
    from qiskit.providers.fake_provider import GenericBackendV2

    backend = GenericBackendV2(3, basis_gates=["rz", "sx", "x", "cx"], seed=1)
    settings = {}

    def fake_service(**kwargs):
        settings.update(kwargs)
        return SimpleNamespace(backend=lambda name: backend)

    monkeypatch.setattr(qiskit_ibm_runtime, "QiskitRuntimeService", fake_service)
    monkeypatch.setattr(qiskit_ibm_runtime, "SamplerV2", fake_sampler)
    arguments = synthetic_arguments(tmp_path, "--evaluate-only", "--crn", "crn:offline-test", "--job-tag", "offline-tag")
    runner.main(arguments)
    metadata = json.loads((tmp_path / "run" / "run.json").read_text())
    assert settings["instance"] == "crn:offline-test"
    assert fake_sampler.instances[-1].options.environment.job_tags == ["offline-tag"]
    assert metadata["hardware_jobs"] == 1
    assert metadata["participating_problem_qubits"] == 2
    assert metadata["executed_circuit"]["width_including_idle_physical_qubits"] == 3
    assert metadata["logical_circuit"]["two_qubit_gate_count"] == 1
    record = json.loads((tmp_path / "run" / "jobs" / "0001.json").read_text())
    assert record["runtime_metrics"]["usage"]["quantum_seconds"] == 0.25
    # Analysis uses the saved mock result only; it cannot launch a quantum job.
    analyze.main([str(tmp_path)])
    assert (tmp_path / "analysis" / "summary.csv").is_file()
    assert (tmp_path / "analysis" / "shot_scaling.png").is_file()
    assert (tmp_path / "analysis" / "circuit_scaling.png").is_file()
    assert (tmp_path / "analysis" / "classical_resources.png").is_file()


def test_interrupted_mock_job_preserves_id(tmp_path, monkeypatch, fake_sampler):
    original_run = fake_sampler.run

    def interrupted(self, circuits, shots):
        job = original_run(self, circuits, shots)
        def fail():
            raise RuntimeError("offline interruption")
        job.result = fail
        return job

    monkeypatch.setattr(fake_sampler, "run", interrupted)
    with pytest.raises(RuntimeError, match="offline interruption"):
        runner.main(synthetic_arguments(tmp_path, "--simulate", "--test"))
    metadata = json.loads((tmp_path / "run" / "run.json").read_text())
    record = json.loads((tmp_path / "run" / "jobs" / "0001.json").read_text())
    assert metadata["status"] == "failed"
    assert metadata["sampler_jobs_submitted"] == 1
    assert record["status"] == "submitted"
    assert record["job_id"] == "mock-job-1"
