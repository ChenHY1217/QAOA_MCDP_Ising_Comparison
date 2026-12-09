import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_from_csv(csv_path, output_dir=None):
    csv_path = Path(csv_path)
    output = Path(output_dir) if output_dir else csv_path.parent
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"iteration", "elapsed_time", "min_f"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("CSV must contain iteration, elapsed_time, min_f")
        rows = list(reader)
    if not rows:
        raise ValueError("CSV contains no experiment data")

    iterations = [int(row["iteration"]) for row in rows]
    times = [float(row["elapsed_time"]) for row in rows]
    energies = [float(row["min_f"]) for row in rows]
    output.mkdir(parents=True, exist_ok=True)

    for x, xlabel, filename in [
        (iterations, "Iteration (training epoch)", "mcpg_iteration_vs_energy.png"),
        (times, "Elapsed time (seconds)", "mcpg_time_vs_energy.png"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.step(x, energies, where="post", label="MCPG", marker="." if len(x) == 1 else None)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Minimum f(x) found so far")
        ax.set_title("MCPG convergence")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        path = output / filename
        fig.savefig(path, dpi=300)
        plt.close(fig)
        print(f"Saved: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_file", help="Path to MCPG convergence CSV")
    parser.add_argument("--output-dir", default=None, help="Plot directory (default: CSV directory)")
    args = parser.parse_args()
    plot_from_csv(args.csv_file, args.output_dir)
