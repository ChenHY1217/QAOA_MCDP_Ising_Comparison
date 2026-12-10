"""Train QAOA or evaluate saved parameters on a dataset instance or generated grid."""

import argparse
import hashlib
import os
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path

from experiment_utils import (
    ResourceMonitor, circuit_resources, instance_fingerprint, read_parameters,
    runtime_timings, software_versions, utc_now, write_json,
)
from ising import generate_ising, load_ising, summarize_counts


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", type=Path, help="Dataset file with an n m header and 1-based edges")
    parser.add_argument("--rows", type=int, default=2, help="Generated grid only")
    parser.add_argument("--cols", type=int, default=5, help="Generated grid only")
    parser.add_argument("--p", type=int, default=1)
    parser.add_argument("--shots", type=int, default=1024)
    parser.add_argument("--maxiter", type=int, default=20, help="Maximum sampler jobs during training")
    parser.add_argument("--seed", type=int, default=42, help="Generated instance and transpiler seed")
    parser.add_argument("--sampler-seed", type=int, default=123, help="Independent simulator sampling seed")
    parser.add_argument("--backend", default="ibm_rensselaer")
    parser.add_argument("--crn", default=os.environ.get("IBM_QUANTUM_CRN"), help="Assigned class instance CRN")
    parser.add_argument("--account", help="Optional saved IBM account name")
    parser.add_argument("--job-tag", default="qaoa-ising-capstone-2026")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--test", "--evaluate-only", dest="test", action="store_true",
                        help="One evaluation, with no optimization")
    parser.add_argument("--parameters-file", type=Path, help="Saved parameters.json; requires --evaluate-only")
    args = parser.parse_args(argv)
    if min(args.p, args.rows, args.cols, args.shots, args.maxiter) < 1:
        parser.error("rows, cols, p, shots and maxiter must be positive")
    if not args.test and args.maxiter < 2 * args.p + 2:
        parser.error("COBYLA needs maxiter >= 2*p+2; use --test for a single evaluation")
    if args.parameters_file and not args.test:
        parser.error("--parameters-file requires --evaluate-only (or --test)")
    if not args.simulate and (not args.crn or not args.crn.startswith("crn:")):
        parser.error("Hardware requires --crn or IBM_QUANTUM_CRN containing the assigned class CRN")
    if not args.simulate and not args.job_tag.strip():
        parser.error("Hardware requires a nonempty --job-tag")
    return args


def run(args, invocation):
    n, edges = load_ising(args.instance) if args.instance else generate_ising(args.rows, args.cols, args.seed)
    participating = {i for a, b, w in edges if w != 0 for i in (a, b)}
    if len(participating) != n:
        raise ValueError("Every problem qubit must have a nonzero interaction; isolated/padded qubits are not supported")
    fingerprint = instance_fingerprint(n, edges)
    initial_params = [0.5] * args.p + [0.3] * args.p
    if args.parameters_file:
        initial_params = read_parameters(args.parameters_file, n, args.p, fingerprint)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite an existing run: {out}")
    (out / "jobs").mkdir()
    configuration = {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "invocation": invocation,
        "parameter_file_sha256": hashlib.sha256(args.parameters_file.read_bytes()).hexdigest()
        if args.parameters_file else None,
    }
    metadata = {
        "status": "running", "started_utc": utc_now(), "configuration": configuration,
        "n": n, "participating_problem_qubits": len(participating), "num_edges": len(edges),
        "instance_sha256": fingerprint, "python": sys.version, "platform": platform.platform(),
        "backend": "StatevectorSampler" if args.simulate else args.backend,
        "software_versions": software_versions(),
        "resource_notes": [
            "CPU time is local process CPU time, including local simulation when used.",
            "Queue/service wait is created-to-running latency, not pure queue time.",
            "QPU usage is IBM-reported lock time, not the sum of circuit gate durations.",
            "Unavailable remote timing fields are null; the local simulator does not use a GPU.",
        ],
    }
    write_json(out / "instance.json", {"n": n, "edges": edges, "instance_sha256": fingerprint})
    write_json(out / "run.json", metadata)
    monitor = ResourceMonitor()
    try:
        _execute(args, n, edges, fingerprint, initial_params, metadata, out)
        metadata["status"] = "complete"
    except BaseException as error:
        metadata["status"] = "failed"
        metadata["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        metadata["resources"] = monitor.finish()
        metadata["finished_utc"] = utc_now()
        write_json(out / "run.json", metadata)
    return metadata


def _execute(args, n, edges, fingerprint, initial_params, metadata, out):
    import numpy as np
    from qiskit import qpy
    from qiskit.primitives import StatevectorSampler
    from scipy.optimize import minimize

    from plot import save_results
    from qaoa import build_qaoa

    construction_start = time.perf_counter()
    qc, gamma, beta = build_qaoa(n, edges, args.p)
    metadata["construction_wall_seconds"] = time.perf_counter() - construction_start
    metadata["logical_circuit"] = circuit_resources(qc)
    with (out / "logical_circuit.qpy").open("wb") as stream:
        qpy.dump(qc, stream)

    if args.simulate:
        # A Generator advances between evaluations; an integer seed can reset sampling.
        sampler = StatevectorSampler(seed=np.random.default_rng(args.sampler_seed))
        isa_circuit = qc
        metadata["transpilation_wall_seconds"] = 0.0
        metadata["transpilation"] = "Not applied: ideal logical circuit simulated directly"
    else:
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

        service_settings = {"channel": "ibm_quantum_platform", "instance": args.crn}
        if args.account:
            service_settings["name"] = args.account
        if os.environ.get("IBM_QUANTUM_TOKEN"):
            service_settings["token"] = os.environ["IBM_QUANTUM_TOKEN"]
        service = QiskitRuntimeService(**service_settings)
        backend = service.backend(args.backend)
        metadata["backend"] = backend.name
        if backend.num_qubits < n:
            raise ValueError(f"Backend has {backend.num_qubits} qubits, but instance needs {n}")
        transpile_start = time.perf_counter()
        pm = generate_preset_pass_manager(backend=backend, optimization_level=3, seed_transpiler=args.seed)
        isa_circuit = pm.run(qc)
        metadata["transpilation_wall_seconds"] = time.perf_counter() - transpile_start
        metadata["transpilation"] = {"optimization_level": 3, "seed_transpiler": args.seed}
        metadata["final_logical_to_physical_layout"] = isa_circuit.layout.final_index_layout()
        metadata["backend_version"] = str(backend.backend_version)
        metadata["backend_dt_seconds"] = backend.dt
        metadata["assigned_crn"] = args.crn
        sampler = SamplerV2(mode=backend)
        sampler.options.environment.job_tags = [args.job_tag]
        metadata["sampler_options"] = asdict(sampler.options)

    metadata["executed_circuit"] = circuit_resources(isa_circuit)
    with (out / "executed_circuit.qpy").open("wb") as stream:
        qpy.dump(isa_circuit, stream)
    write_json(out / "run.json", metadata)
    print(f"{n} qubits, {len(edges)} interactions, p={args.p}, shots={args.shots}", flush=True)
    print(f"Backend: {metadata['backend']}; depth: {isa_circuit.depth()}", flush=True)

    history = []
    best_energy = float("inf")
    best_bitstring = None
    optimization_start = time.perf_counter()

    def objective(params):
        nonlocal best_energy, best_bitstring
        # This guard also protects the promised job cap across SciPy versions.
        limit = 1 if args.test else args.maxiter
        if len(history) >= limit:
            raise RuntimeError("Optimizer attempted to exceed the configured sampler job limit")
        index = len(history) + 1
        cpu_start, local_start = time.process_time(), time.perf_counter()
        parameter_map = {
            **{gamma[k]: float(params[k]) for k in range(args.p)},
            **{beta[k]: float(params[args.p + k]) for k in range(args.p)},
        }
        bound = isa_circuit.assign_parameters(parameter_map)
        local_seconds = time.perf_counter() - local_start
        record = {
            "iteration": index, "status": "submitting", "submitted_utc": utc_now(),
            "gamma": list(map(float, params[:args.p])), "beta": list(map(float, params[args.p:])),
            "requested_shots": args.shots,
        }
        record_path = out / "jobs" / f"{index:04d}.json"
        write_json(record_path, record)
        wait_start = time.perf_counter()
        job = sampler.run([bound], shots=args.shots)
        record.update(job_id=job.job_id(), status="submitted")
        # Persist the ID before waiting so interrupted jobs can be retrieved without resubmission.
        write_json(record_path, record)
        metadata.setdefault("submitted_jobs", []).append(record["job_id"])
        metadata["sampler_jobs_submitted"] = len(metadata["submitted_jobs"])
        metadata["hardware_jobs_submitted"] = 0 if args.simulate else len(metadata["submitted_jobs"])
        write_json(out / "run.json", metadata)
        print(f"Job {index}/{limit}: {record['job_id']}", flush=True)
        result = job.result()
        wait_seconds = time.perf_counter() - wait_start
        local_start = time.perf_counter()
        counts = result[0].data.meas.get_counts()
        record.update(counts=counts, status="complete", completed_utc=utc_now())
        record["result_metadata"] = result[0].metadata
        # Save measurements before optional metrics retrieval or plotting.
        write_json(record_path, record)
        stats = summarize_counts(counts, edges)
        if stats["shots"] != args.shots:
            raise RuntimeError("Returned shot count differs from the requested count")
        if stats["batch_best_energy"] < best_energy:
            best_energy = stats["batch_best_energy"]
            best_bitstring = stats["batch_best_bitstring"]
        local_seconds += time.perf_counter() - local_start
        metrics = {}
        if not args.simulate:
            try:
                metrics = job.metrics()
            except Exception as error:
                record["metrics_unavailable"] = f"{type(error).__name__}: {error}"
        record["runtime_metrics"] = metrics
        write_json(record_path, record)
        row = {
            "iteration": index, **stats, "best_so_far": best_energy, "best_bitstring": best_bitstring,
            "gamma": record["gamma"], "beta": record["beta"],
            "elapsed_time": time.perf_counter() - optimization_start,
            "local_cpu_seconds": time.process_time() - cpu_start,
            "bind_and_postprocess_wall_seconds": local_seconds,
            "sampler_submit_and_result_wall_seconds": wait_seconds,
            **runtime_timings(metrics), "job_id": record["job_id"],
        }
        history.append(row)
        save_results(history, out, plots=False)
        print(f"Mean: {stats['expected_energy']:.6f}; best: {best_energy:.6f}", flush=True)
        return stats["expected_energy"]

    if args.test:
        objective(initial_params)
        selected_params = initial_params
        metadata["optimizer"] = None
    else:
        result = minimize(objective, initial_params, method="COBYLA", options={"maxiter": args.maxiter})
        selected_params = result.x.tolist()
        metadata["optimizer"] = {
            "method": "COBYLA", "success": bool(result.success), "message": str(result.message),
            "nfev": int(result.nfev), "fun": float(result.fun),
            "note": "Reaching the evaluation budget is a completed experiment, not proof of convergence.",
        }
    write_json(out / "parameters.json", {
        "n": n, "p": args.p, "instance_sha256": fingerprint,
        "gamma": list(map(float, selected_params[:args.p])),
        "beta": list(map(float, selected_params[args.p:])),
        "source": "fixed_evaluation" if args.test else "COBYLA",
    })
    metadata["sampler_jobs"] = len(history)
    metadata["hardware_jobs"] = 0 if args.simulate else len(history)
    metadata["total_shots"] = sum(row["shots"] for row in history)
    metadata["best_energy"] = best_energy
    metadata["best_bitstring"] = best_bitstring
    save_results(history, out)


def main(argv=None):
    invocation = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(invocation)
    run(args, invocation)


if __name__ == "__main__":
    main()
