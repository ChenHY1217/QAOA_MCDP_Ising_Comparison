from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent / "results" / "cci"

DATASETS = {
    10: "2x5",
    12: "3x4",
    16: "4x4",
    20: "4x5",
    30: "5x6",
    40: "5x8",
}


def get_runtime(csv_path):
    if not csv_path.exists():
        return np.nan

    with csv_path.open(newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        return np.nan

    return float(rows[-1]["elapsed_time"])


def collect_runtime(mode, n):
    folder = ROOT / mode / f"n{n}"

    if not folder.exists():
        return np.nan

    files = list(folder.glob("*/qaoa_convergence.csv"))

    if not files:
        return np.nan

    times = [get_runtime(file) for file in files]

    if any(np.isnan(t) for t in times):
        return np.nan

    return sum(times)


simulation_times = []
hardware_times = []

for n in DATASETS:
    simulation_times.append(collect_runtime("simulate", n))
    hardware_times.append(collect_runtime("hardware", n))

x = np.arange(len(DATASETS))
width = 0.35

fig, ax = plt.subplots(figsize=(11, 6))

bars1 = ax.bar(
    x - width / 2,
    simulation_times,
    width,
    label="QAOA Simulation",
    color="steelblue",
)

bars2 = ax.bar(
    x + width / 2,
    hardware_times,
    width,
    label="QAOA Hardware",
    color="darkorange",
)

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()

        if np.isfinite(height) and height > 0:
            ax.annotate(
                f"{height:.3f}s",
                xy=(
                    bar.get_x() + bar.get_width() / 2,
                    height,
                ),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

ax.set_xticks(x)
ax.set_xticklabels(DATASETS.values())
ax.set_xlabel("Ising Problem Size")
ax.set_ylabel("Total Runtime (seconds)")
ax.set_title("QAOA Total Runtime vs. Problem Size")

ax.set_yscale("log")
ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.legend()

plt.tight_layout()

output_dir = ROOT / "analysis"
output_dir.mkdir(parents=True, exist_ok=True)

output = output_dir / "total_runtime_bar.png"

plt.savefig(output, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Saved: {output}")

print("\nRuntime Summary:")
for i, (n, name) in enumerate(DATASETS.items()):
    print(
        f"{name:>4} ({n:>2} qubits): "
        f"Simulation = {simulation_times[i]:.4f}s, "
        f"Hardware = {hardware_times[i]:.4f}s"
    )
