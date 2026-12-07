import argparse
import json
import time
import os
from qiskit.circuit.library import qaoa_ansatz
from qiskit.quantum_info import SparsePauliOp
from qiskit import transpile

try:
    import resource
except ImportError:
    resource = None

from pathlib import Path

import numpy as np
from scipy.optimize import minimize


def load(path):
    rows = Path(path).read_text().splitlines()
    n, m = map(int, rows[0].split())
    J = np.zeros((n, n))
    seen = set()
    for row in rows[1:]:
        if not row.strip():
            continue
        a, b, w = row.split()
        i, j = int(a) - 1, int(b) - 1
        assert 0 <= i < n and 0 <= j < n and i != j
        key = tuple(sorted((i, j)))
        assert key not in seen
        seen.add(key)
        J[i, j] = J[j, i] = float(w)
    assert len(seen) == m
    return J


def energy(J, s):
    return float(s @ J @ s / 2)


def correlations(J, beta, gamma):
    # Exact depth-one, zero-field QAOA, H=+sum J ZZ, mixer=+sum X.
    i, j = np.where(np.triu(J != 0, 1))
    a = J[i].copy()
    b = J[j].copy()
    k = np.arange(len(i))
    a[k, j] = 0
    b[k, i] = 0
    x = 2 * gamma * a
    y = 2 * gamma * b
    c = (
        np.sin(4 * beta)
        / 2
        * np.sin(2 * gamma * J[i, j])
        * (np.cos(x).prod(1) + np.cos(y).prod(1))
    )
    c += (
        np.sin(2 * beta) ** 2
        / 2
        * (np.cos(x - y).prod(1) - np.cos(x + y).prod(1))
    )
    return i, j, c


def optimize(J, previous=None, budget=80):
    scale = max(np.max(np.abs(J)), 1e-12)
    K = J / scale

    def objective(x):
        i, j, c = correlations(K, *x)
        return float(K[i, j] @ c)

    seeds = [(b, g) for b in [-0.6, -0.3, 0.3, 0.6] for g in [0.2, 0.6, 1.2]]
    if previous is not None:
        seeds.append((previous[0], previous[1] * scale))
    start = min(seeds, key=objective)
    result = minimize(
        objective,
        start,
        method="COBYLA",
        options={"maxiter": budget, "rhobeg": 0.2},
    )
    x = result.x if result.fun <= objective(start) else start
    return float(x[0]), float(x[1] / scale), int(result.nfev) + len(seeds) + 1


def contract(J, active, i, j, sign):
    # i,j are current local indices; store original labels for reversal.
    offset = sign * J[i, j]
    record = (active[i], active[j], int(sign))
    J = J.copy()
    J[i, :] += sign * J[j, :]
    J[:, i] = J[i, :]
    J[i, i] = 0
    J = np.delete(np.delete(J, j, 0), j, 1)
    active.pop(j)
    return J, record, float(offset)


def exact(J):
    n = len(J)
    best = float("inf")
    solution = None
    for start in range(0, 2**n, 4096):
        x = np.arange(start, min(start + 4096, 2**n), dtype=np.uint64)
        s = 1 - 2 * ((x[:, None] >> np.arange(n, dtype=np.uint64)) & 1).astype(np.int8)
        e = np.einsum("bi,ij,bj->b", s, J, s) / 2
        k = int(np.argmin(e))
        if e[k] < best:
            best = float(e[k])
            solution = s[k].copy()
    return solution, best

# Run a single round of QAOA and return the correlations of the measured bitstrings.
def sample(J, beta, gamma, shots, mode, seed, backend=None, job_log_path=None):

    i, j = np.where(np.triu(J != 0, 1))
    n = len(J)
    H = SparsePauliOp.from_sparse_list(
        [("ZZ", [int(a), int(b)], J[a, b]) for a, b in zip(i, j)],
        num_qubits=n,
    )
    qc = qaoa_ansatz(H, reps=1, flatten=True)
    qc = qc.assign_parameters(
        {p: beta if p.name.startswith("β") else gamma for p in qc.parameters}
    )
    qc.measure_all()
    logical = qc.decompose()
    t = time.perf_counter()
    if mode == "hardware":
        from qiskit_ibm_runtime import SamplerV2

        isa = transpile(
            qc, backend=backend, optimization_level=2, seed_transpiler=seed
        )
        sampler = SamplerV2(mode=backend)
        sampler.options.environment.job_tags = [
            os.environ.get("IBM_QUANTUM_JOB_TAG", "qcog-capstone-rqaoa")
        ]
    else:
        from qiskit_aer import AerSimulator
        from qiskit_aer.primitives import SamplerV2

        isa = transpile(
            qc, AerSimulator(), optimization_level=1, seed_transpiler=seed
        )
        sampler = SamplerV2(seed=seed)
    compile_s = time.perf_counter() - t
    t = time.perf_counter()
    job = sampler.run([isa], shots=shots)
    if mode == "hardware":
        # Persist the ID before waiting, so an interrupted driver can find the job.
        print("Submitted hardware job:", job.job_id(), flush=True)
        if job_log_path is not None:
            with Path(job_log_path).open("a", encoding="utf-8") as job_log:
                job_log.write(json.dumps({
                    "job_id": job.job_id(), "backend": backend.name,
                    "submitted_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "n": n, "shots": shots, "seed": seed,
                    "beta": beta, "gamma": gamma,
                }) + "\n")
                job_log.flush()
                os.fsync(job_log.fileno())
    result = job.result()
    elapsed = time.perf_counter() - t
    counts = result[0].data.meas.get_counts()
    c = np.zeros(len(i))
    for bitstring, count in counts.items():
        s = 1 - 2 * np.array(list(bitstring.replace(" ", "")[::-1]), dtype=int)
        c += count * s[i] * s[j]

    def stats(circuit):
        return {
            "width": circuit.num_qubits,
            "depth": circuit.depth(),
            "gates": dict(circuit.count_ops()),
            "two_qubit_gates": sum(len(x.qubits) == 2 for x in circuit.data),
        }

    info = {
        "shots": shots,
        "compile_s": compile_s,
        "submit_to_result_s": elapsed,
        "job_id": job.job_id(),
        "logical": stats(logical),
        "transpiled": stats(isa),
        "counts": counts,
    }
    if mode == "hardware":
        info["backend"] = backend.name
        try:
            info["job_metrics"] = job.metrics()
        except Exception as e:
            info["job_metrics_error"] = str(e)
    return i, j, c / sum(counts.values()), info


def run(args):
    original = load(args.instance)
    J = original.copy()
    active = list(range(len(J)))
    history = []
    records = []
    offset = 0.0
    previous = None
    backend = None
    if args.mode == "hardware":
        from qiskit_ibm_runtime import QiskitRuntimeService

        service = QiskitRuntimeService(instance=os.environ["IBM_QUANTUM_INSTANCE"])
        backend = service.backend(os.environ["IBM_QUANTUM_BACKEND"])
    start = time.perf_counter()
    cpu = time.process_time()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    while len(J) > args.cutoff and np.any(J):
        t = time.perf_counter()
        beta, gamma, evals = optimize(J, previous, args.budget)
        previous = (beta, gamma)
        mode = (
            args.mode
            if args.quantum_rounds is None or len(history) < args.quantum_rounds
            else "analytic"
        )
        if mode == "analytic":
            i, j, c = correlations(J, beta, gamma)
            info = {}
        else:
            i, j, c, info = sample(
                J, beta, gamma, args.shots, mode, args.seed + len(history), backend,
                job_log_path=out.with_suffix(".jobs.jsonl"),
            )
        # Select disjoint pairs in current labels; transform sequentially.
        used = set()
        choices = []
        n = len(J)
        for k in np.argsort(-np.abs(c), kind="stable"):
            a, b = active[i[k]], active[j[k]]
            if a in used or b in used:
                continue
            choices.append((a, b, 1 if c[k] >= 0 else -1, float(c[k])))
            used.update((a, b))
            if len(choices) >= min(args.batch, n - args.cutoff):
                break
        for a, b, sign, _ in choices:
            J, record, delta = contract(
                J, active, active.index(a), active.index(b), sign
            )
            records.append(record)
            offset += delta
        history.append(
            dict(
                n=n,
                edges=len(i),
                mode=mode,
                beta=beta,
                gamma=gamma,
                objective_evals=evals,
                choices=choices,
                round_s=time.perf_counter() - t,
                **info,
            )
        )
        out.write_text(
            json.dumps(
                {"status": "partial", "rounds": history, "records": records},
                indent=2,
                default=str,
            )
        )
    if np.any(J):
        core, core_energy = exact(J)
    else:
        core = np.ones(len(J), dtype=int)
        core_energy = 0.0
    spins = dict(zip(active, map(int, core)))
    for a, b, sign in reversed(records):
        spins[b] = sign * spins[a]
    s = np.array([spins[k] for k in range(len(original))])
    e = energy(original, s)
    assert np.isclose(e, core_energy + offset)
    from importlib.metadata import version, PackageNotFoundError

    versions = {}
    for pkg in ["numpy", "scipy", "qiskit", "qiskit-aer", "qiskit-ibm-runtime"]:
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    result = dict(
        status="complete",
        config=vars(args),
        versions=versions,
        energy=e,
        spins=s.tolist(),
        offset=offset,
        core_energy=core_energy,
        wall_s=time.perf_counter() - start,
        cpu_s=time.process_time() - cpu,
        peak_rss_platform_units=(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource else None
        ),
        rounds=history,
        records=records,
    )
    out.write_text(json.dumps(result, indent=2, default=str))
    print("Energy:", e, "rounds:", len(history), "wall seconds:", result["wall_s"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("instance")
    p.add_argument("--mode", choices=["analytic", "aer", "hardware"], default="analytic")
    p.add_argument("--batch", type=int, default=5)
    p.add_argument("--cutoff", type=int, default=12)
    p.add_argument("--budget", type=int, default=80)
    p.add_argument("--shots", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quantum-rounds", type=int)
    p.add_argument("--output", default="results/run.json")
    a = p.parse_args()
    assert a.batch >= 1 and 1 <= a.cutoff <= 20 and a.shots > 0
    run(a)
