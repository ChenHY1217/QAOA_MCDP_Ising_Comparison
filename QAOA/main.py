import argparse
import time
import numpy as np

from scipy.optimize import minimize

from qiskit_ibm_runtime import (
    QiskitRuntimeService,
    SamplerV2
)

from qiskit.primitives import StatevectorSampler

from qiskit.transpiler.preset_passmanagers import (
    generate_preset_pass_manager
)

from qaoa import build_qaoa

from ising import (
    generate_ising,
    evaluate_counts,
    build_J
)

from plot import save_results


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--rows", type=int, default=2)
    parser.add_argument("--cols", type=int, default=5)
    parser.add_argument("--p", type=int, default=1)

    parser.add_argument(
        "--shots", type=int, default=1024
    )

    parser.add_argument(
        "--maxiter", type=int, default=20
    )

    parser.add_argument(
        "--seed", type=int, default=42
    )

    parser.add_argument(
        "--backend",
        default="ibm_rensselaer"
    )

    parser.add_argument(
        "--output-dir",
        default="results"
    )

    parser.add_argument(
        "--simulate",
        action="store_true"
    )

    parser.add_argument(
        "--test",
        action="store_true"
    )

    args = parser.parse_args()

    if args.p < 1 or args.rows < 1 or args.cols < 1:
        parser.error("rows, cols and p must be positive")

    if args.shots < 1 or args.maxiter < 1:
        parser.error("shots and maxiter must be positive")

    # ----------------------------------
    # Step 1: Generate the Ising problem
    # ----------------------------------

    n, edges = generate_ising(
        args.rows,
        args.cols,
        args.seed
    )

    J = build_J(n, edges)

    print("Number of qubits:", n)
    print("Number of interactions:", len(edges))

    print("Coupling matrix J:")
    print(J)

    # ----------------------------------
    # Step 2: Build the QAOA circuit
    # ----------------------------------

    qc, gamma, beta = build_qaoa(
        n,
        edges,
        args.p
    )

    # ----------------------------------
    # Step 3: Select execution device
    # ----------------------------------

    if args.simulate:

        print("Using statevector simulation")

        sampler = StatevectorSampler(
            seed=args.seed
        )

        isa_circuit = qc

    else:

        service = QiskitRuntimeService()

        backend = service.backend(
            args.backend
        )

        print("Backend:", backend.name)

        pm = generate_preset_pass_manager(
            backend=backend,
            optimization_level=3,
            seed_transpiler=args.seed
        )

        isa_circuit = pm.run(qc)

        sampler = SamplerV2(
            mode=backend
        )

    print("Circuit depth:", isa_circuit.depth())
    print("Gate counts:", isa_circuit.count_ops())

    # ----------------------------------
    # Step 4: Initialize parameters
    # ----------------------------------

    initial_params = np.concatenate([

        np.full(args.p, 0.5),  # gamma

        np.full(args.p, 0.3)   # beta

    ])

    history = []

    best_so_far = float("inf")
    best_solution = None

    start_time = time.perf_counter()

    # ----------------------------------
    # Step 5: Objective function
    # ----------------------------------

    def objective(params):

        nonlocal best_so_far
        nonlocal best_solution

        gamma_values = params[:args.p]
        beta_values = params[args.p:]

        parameter_map = {}

        for layer in range(args.p):

            parameter_map[gamma[layer]] = float(
                gamma_values[layer]
            )

            parameter_map[beta[layer]] = float(
                beta_values[layer]
            )

        # Assign numerical parameters
        bound_circuit = isa_circuit.assign_parameters(
            parameter_map
        )

        # Execute the quantum circuit
        job = sampler.run(
            [bound_circuit],
            shots=args.shots
        )

        job_id = job.job_id()

        print("Job ID:", job_id, flush=True)

        result = job.result()

        counts = (
            result[0]
            .data.meas
            .get_counts()
        )

        # Calculate energies
        expected, best, bitstring = evaluate_counts(
            counts,
            edges
        )

        if best < best_so_far:

            best_so_far = best
            best_solution = bitstring

        iteration = len(history) + 1

        elapsed = time.perf_counter() - start_time

        history.append({

            "iteration": iteration,

            "expected_energy": expected,

            "batch_best_energy": best,

            "best_so_far": best_so_far,

            "best_bitstring": best_solution,

            "gamma": gamma_values.tolist(),

            "beta": beta_values.tolist(),

            "elapsed_time": elapsed,

            "shots": sum(counts.values()),

            "job_id": job_id

        })

        print(
            f"Iteration: {iteration} | "
            f"Expected: {expected:.6f} | "
            f"Best: {best_so_far:.6f}",
            flush=True
        )

        # Save progress after each evaluation
        save_results(
            history,
            args.output_dir
        )

        # COBYLA minimizes expected energy
        return expected

    # ----------------------------------
    # Step 6: Classical optimization
    # ----------------------------------

    if args.test:

        print("Running single circuit test")

        objective(initial_params)

    else:

        result = minimize(
            objective,
            initial_params,
            method="COBYLA",
            options={
                "maxiter": args.maxiter
            }
        )

        print("Optimized parameters:", result.x)
        print("Optimizer message:", result.message)
        print("Optimizer loss:", result.fun)

    # ----------------------------------
    # Step 7: Final results
    # ----------------------------------

    print("\nFinal Results")

    print("Best energy:", best_so_far)
    print("Best solution:", best_solution)

    print(
        "Total elapsed time:",
        time.perf_counter() - start_time
    )

    save_results(
        history,
        args.output_dir
    )


if __name__ == "__main__":
    main()