import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent / "results" / "cci"
OUTPUT = ROOT / "analysis"

DATASETS = [
    ("2x5", 10),
    ("3x4", 12),
    ("4x4", 16),
    ("4x5", 20),
    ("5x6", 30),
    ("5x8", 40),
]


def get_time_to_best(mode, n):
    folder = ROOT / mode / f"n{n}"

    # Training results
    train_file = folder / "train_s1024" / "qaoa_convergence.csv"

    # Hardware evaluation for simulator-trained problems
    eval_file = (
        folder / "evaluate_s1024_r1" / "qaoa_convergence.csv"
    )

    if train_file.exists():
        csv_path = train_file
    elif eval_file.exists():
        csv_path = eval_file
    else:
        return None

    with csv_path.open(newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        return None

    best_energy = min(float(row["best_so_far"]) for row in rows)

    first_best = next(
        row for row in rows
        if float(row["best_so_far"]) == best_energy
    )

    time_to_best = float(first_best["elapsed_time"])

    return time_to_best, best_energy


def plot_time_to_best(mode, title):
    names = []
    times = []
    energies = []

    for name, n in DATASETS:
        result = get_time_to_best(mode, n)

        if result is None:
            continue

        time_to_best, best_energy = result

        names.append(name)
        times.append(time_to_best)
        energies.append(best_energy)

    if not names:
        print(f"No results found for {mode}")
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(names, times, color="steelblue", width=0.6)

    for bar, energy in zip(bars, energies):
        ax.annotate(
            f"E={energy:.2f}",
            xy=(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
            ),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax.set_xlabel("Ising problem size")
    ax.set_ylabel("Time to best energy (s)")
    ax.set_title(title)

    ax.set_ylim(0, max(times) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    plt.tight_layout()

    OUTPUT.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT / f"{mode}_time_to_best_bar.png"

    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved: {output_file}")

    for name, time, energy in zip(names, times, energies):
        print(f"{name}: Time={time:.6f}s, Energy={energy:.6f}")


plot_time_to_best(
    "simulate",
    "QAOA Simulation: Time to Best Energy",
)

plot_time_to_best(
    "hardware",
    "QAOA Hardware: Time to Best Energy",
)
