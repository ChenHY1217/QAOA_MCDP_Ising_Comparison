import numpy as np


def generate_ising(rows, cols, seed=42):

    rng = np.random.default_rng(seed)

    n = rows * cols
    edges = []

    for r in range(rows):
        for c in range(cols):

            i = r * cols + c

            # Horizontal interaction
            if c + 1 < cols:

                j = i + 1
                weight = rng.uniform(-1, 1)

                edges.append((i, j, weight))

            # Vertical interaction
            if r + 1 < rows:

                j = i + cols
                weight = rng.uniform(-1, 1)

                edges.append((i, j, weight))

    return n, edges


def build_J(n, edges):

    J = np.zeros((n, n))

    for i, j, weight in edges:

        J[i, j] = weight
        J[j, i] = weight

    return J


def compute_energy(bitstring, edges):

    # Qiskit places qubit 0 on the right
    bits = bitstring[::-1]

    # Convert binary to Ising spins
    x = np.array([
        1 if bit == "0" else -1
        for bit in bits
    ])

    energy = 0.0

    for i, j, weight in edges:

        energy += weight * x[i] * x[j]

    return float(energy)


def evaluate_counts(counts, edges):

    total_shots = sum(counts.values())

    expected_energy = 0.0
    best_energy = float("inf")
    best_bitstring = None

    for bitstring, count in counts.items():

        energy = compute_energy(
            bitstring, edges
        )

        expected_energy += (
            count * energy / total_shots
        )

        if energy < best_energy:

            best_energy = energy
            best_bitstring = bitstring

    return (
        expected_energy,
        best_energy,
        best_bitstring
    )