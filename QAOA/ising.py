"""Ising instances use E(z) = sum(J_ij * z_i * z_j), counting each edge once."""

import math
from pathlib import Path


def load_ising(path):
    """Read the dataset's ``n m`` header and 1-based ``i j weight`` edges."""
    lines = [
        line.split("#", 1)[0].strip()
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
    ]
    lines = [line for line in lines if line]
    if not lines or len(lines[0].split()) != 2:
        raise ValueError("Instance must begin with a 'number_of_spins number_of_edges' header")
    n, declared_edges = map(int, lines[0].split())
    if n < 1 or declared_edges < 0 or len(lines) - 1 != declared_edges:
        raise ValueError("Invalid instance size or edge count does not match header")
    edges, seen = [], set()
    for line in lines[1:]:
        fields = line.split()
        if len(fields) != 3:
            raise ValueError(f"Expected 'i j weight', got: {line}")
        i, j = int(fields[0]) - 1, int(fields[1]) - 1
        weight = float(fields[2])
        if not (0 <= i < n and 0 <= j < n) or i == j or not math.isfinite(weight):
            raise ValueError(f"Invalid interaction: {line}")
        key = tuple(sorted((i, j)))
        if key in seen:
            raise ValueError(f"Duplicate interaction: {line}")
        seen.add(key)
        edges.append((i, j, weight))
    return n, edges


def generate_ising(rows, cols, seed=42):

    import numpy as np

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

    import numpy as np

    J = np.zeros((n, n))

    for i, j, weight in edges:

        J[i, j] = weight
        J[j, i] = weight

    return J


def compute_energy(bitstring, edges):

    # Qiskit places qubit 0 on the right
    bits = bitstring[::-1]

    # Convert binary to Ising spins
    x = [
        1 if bit == "0" else -1
        for bit in bits
    ]

    energy = 0.0

    for i, j, weight in edges:

        energy += weight * x[i] * x[j]

    return float(energy)


def evaluate_counts(counts, edges):

    if not counts or any(count < 1 for count in counts.values()):
        raise ValueError("Counts must contain positive frequencies")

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


def summarize_counts(counts, edges):
    """Include sampling uncertainty for the mean; the best energy has no such SE."""
    expected, best, bitstring = evaluate_counts(counts, edges)
    shots = sum(counts.values())
    squared_deviations = sum(
        count * (compute_energy(bits, edges) - expected) ** 2
        for bits, count in counts.items()
    )
    variance = squared_deviations / (shots - 1) if shots > 1 else None
    scale = sum(abs(weight) for _, _, weight in edges)
    return {
        "expected_energy": expected,
        "batch_best_energy": best,
        "batch_best_bitstring": bitstring,
        "energy_variance": variance,
        "energy_standard_error": math.sqrt(variance / shots) if variance is not None else None,
        "normalized_energy": expected / scale if scale else None,
        "normalized_standard_error": math.sqrt(variance / shots) / scale
        if variance is not None and scale else None,
        "shots": shots,
    }
