import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


def save_results(history, output_dir="results", plots=True):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    if not history:
        return

    # Save CSV
    csv_path = output_dir / "qaoa_convergence.csv"

    with open(csv_path, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=history[0].keys()
        )

        writer.writeheader()
        writer.writerows(history)

    if not plots:
        return

    iterations = [
        row["iteration"] for row in history
    ]

    expected = [
        row["expected_energy"] for row in history
    ]

    best = [
        row["best_so_far"] for row in history
    ]

    # Plot 1: Best solution
    plt.figure(figsize=(8, 5))

    plt.step(
        iterations,
        best,
        where="post",
        label="QAOA"
    )

    plt.xlabel("Objective Evaluation")
    plt.ylabel("Minimum f(x)")
    plt.title("QAOA Convergence")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "qaoa_convergence.png",
        dpi=300
    )

    plt.close()

    # Plot 2: Expected energy
    plt.figure(figsize=(8, 5))

    plt.plot(
        iterations,
        expected,
        marker="o",
        markersize=3,
        label="Expected energy"
    )

    plt.xlabel("Objective Evaluation")
    plt.ylabel("Expected Energy")
    plt.title("QAOA Training Loss")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "qaoa_loss.png",
        dpi=300
    )

    plt.close()
