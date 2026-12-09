import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# ==================================================
# Paths and configurations
# ==================================================

ROOT = Path(__file__).resolve().parent

MCPG_NO_LS = ROOT / "MCPG/results/small-isingsmall-100"
MCPG_LS = ROOT / "MCPG/results/small-isingsmall-ls1"
QAOA_HW = ROOT / "QAOA/results/cci/hardware"

OUTPUT = ROOT / "comparison_results"
OUTPUT.mkdir(parents=True, exist_ok=True)

DATASETS = [
    ("2x5", 10),
    ("3x4", 12),
    ("4x4", 16),
    ("4x5", 20),
    ("5x6", 30),
    ("5x8", 40),
]

METHODS = [
    "MCPG without LS",
    "MCPG with LS",
    "QAOA Hardware",
]

COLORS = [
    "steelblue",
    "seagreen",
    "darkorange",
]


# ==================================================
# Timing utilities
# ==================================================

def read_optional_time(row, column):

    value = row.get(column)

    if value is None or not value.strip():
        return np.nan

    try:
        value = float(value)
    except ValueError:
        return np.nan

    if not np.isfinite(value) or value < 0:
        return np.nan

    return value


def valid_positive_time(value, path, description):

    if not np.isfinite(value) or value <= 0:

        print(
            f"Warning: Missing or invalid "
            f"{description}: {path}"
        )

        return np.nan

    return float(value)


# ==================================================
# Read experimental results
# ==================================================

def read_result(path, energy_column):

    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError(f"Empty CSV: {path}")

    energies = np.array([
        float(row[energy_column])
        for row in rows
    ])

    times = np.array([
        float(row["elapsed_time"])
        for row in rows
    ])

    if not np.all(np.isfinite(energies)):
        raise ValueError(f"Invalid energy data: {path}")

    if not np.all(np.isfinite(times)):
        raise ValueError(f"Invalid elapsed time: {path}")

    if np.any(times < 0) or np.any(np.diff(times) < 0):
        raise ValueError(f"Invalid time sequence: {path}")

    # First iteration reaching the lowest observed energy
    best_index = int(np.argmin(energies))

    best_energy = energies[best_index]
    best_iteration = int(rows[best_index]["iteration"])

    time_to_best = times[best_index]
    total_time = times[-1]

    queue_time_to_best = 0.0
    total_queue_time = 0.0

    qpu_time_to_best = np.nan
    total_qpu_time = np.nan

    circuit_time_to_best = np.nan
    total_circuit_time = np.nan

    # ==============================================
    # QAOA-specific timing information
    # ==============================================

    if energy_column == "best_so_far":

        queue_times = np.array([
            read_optional_time(
                row,
                "queue_and_service_wait_seconds",
            )
            for row in rows
        ])

        qpu_times = np.array([
            read_optional_time(
                row,
                "qpu_usage_seconds",
            )
            for row in rows
        ])

        circuit_times = np.array([
            read_optional_time(
                row,
                "circuits_execution_seconds",
            )
            for row in rows
        ])

        # Queue and service wait
        queue_time_to_best = np.sum(
            queue_times[:best_index + 1]
        )

        total_queue_time = np.sum(queue_times)

        # QPU charge time
        qpu_time_to_best = np.sum(
            qpu_times[:best_index + 1]
        )

        total_qpu_time = np.sum(qpu_times)

        # Circuit execution time
        circuit_time_to_best = np.sum(
            circuit_times[:best_index + 1]
        )

        total_circuit_time = np.sum(circuit_times)

    # ==============================================
    # Wall-clock time excluding queue
    # ==============================================

    time_to_best_no_queue = valid_positive_time(
        time_to_best - queue_time_to_best,
        path,
        "adjusted time to best",
    )

    total_time_no_queue = valid_positive_time(
        total_time - total_queue_time,
        path,
        "adjusted total runtime",
    )

    # ==============================================
    # Comparison timing metrics
    # ==============================================

    if energy_column == "best_so_far":

        qpu_comparison_time = valid_positive_time(
            qpu_time_to_best,
            path,
            "QPU time to best",
        )

        circuit_comparison_time = valid_positive_time(
            circuit_time_to_best,
            path,
            "circuit execution time to best",
        )

    else:

        # MCPG always uses its full elapsed time
        qpu_comparison_time = time_to_best
        circuit_comparison_time = time_to_best

    return {
        "best_energy": best_energy,
        "best_iteration": best_iteration,

        "time_to_best": time_to_best,
        "total_time": total_time,

        "queue_time_to_best": queue_time_to_best,
        "total_queue_time": total_queue_time,

        "time_to_best_no_queue": time_to_best_no_queue,
        "total_time_no_queue": total_time_no_queue,

        "qpu_time_to_best": qpu_time_to_best,
        "total_qpu_time": total_qpu_time,

        "circuit_time_to_best": circuit_time_to_best,
        "total_circuit_time": total_circuit_time,

        "qpu_comparison_time": qpu_comparison_time,
        "circuit_comparison_time": circuit_comparison_time,

        "source": str(path.relative_to(ROOT)),
    }


# ==================================================
# Collect results for all datasets
# ==================================================

results = {
    method: []
    for method in METHODS
}

for name, n in DATASETS:

    # MCPG without local search
    results[METHODS[0]].append(
        read_result(
            MCPG_NO_LS / name / "mcpg_convergence.csv",
            "min_f",
        )
    )

    # MCPG with local search
    results[METHODS[1]].append(
        read_result(
            MCPG_LS / name / "mcpg_convergence.csv",
            "min_f",
        )
    )

    # QAOA Hardware
    folder = QAOA_HW / f"n{n}"

    if n <= 20:

        # Parameters optimized using simulation
        path = folder / "evaluate_s1024_r1"

    else:

        # Parameters optimized directly on hardware
        path = folder / "train_s1024"

    results[METHODS[2]].append(
        read_result(
            path / "qaoa_convergence.csv",
            "best_so_far",
        )
    )


# ==================================================
# Grouped bar graph function
# ==================================================

def plot_bar(
    metric,
    ylabel,
    title,
    filename,
    log=False,
):

    x = np.arange(len(DATASETS))
    width = 0.25

    fig, ax = plt.subplots(figsize=(13, 6))

    if log:
        ax.set_yscale("log")

    for i, method in enumerate(METHODS):

        values = np.array([
            result[metric]
            for result in results[method]
        ], dtype=float)

        if log:
            values[values <= 0] = np.nan

        bars = ax.bar(
            x + (i - 1) * width,
            values,
            width,
            label=method,
            color=COLORS[i],
        )

        for j, bar in enumerate(bars):

            height = bar.get_height()
            center = bar.get_x() + bar.get_width() / 2

            if not np.isfinite(height):

                ax.annotate(
                    "N/A",
                    xy=(center, 0.02),
                    xycoords=ax.get_xaxis_transform(),
                    ha="center",
                    fontsize=8,
                )

                continue

            # Display best energy above timing bars
            if metric in (
                "time_to_best",
                "time_to_best_no_queue",
                "qpu_comparison_time",
                "circuit_comparison_time",
            ):

                energy = results[method][j]["best_energy"]

                label = f"E={energy:.2f}"

            elif metric == "best_energy":

                label = f"{height:.2f}"

            else:

                label = f"{height:.3g}s"

            ax.annotate(
                label,
                xy=(center, height),
                xytext=(
                    0,
                    5 if height >= 0 else -5,
                ),
                textcoords="offset points",
                ha="center",
                va="bottom" if height >= 0 else "top",
                fontsize=8,
            )

    ax.set_xticks(x)

    ax.set_xticklabels([
        name
        for name, n in DATASETS
    ])

    ax.set_xlabel("Ising Problem Size")
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    ax.margins(y=0.2)

    ax.legend()

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3,
    )

    ax.set_axisbelow(True)

    plt.tight_layout()

    output = OUTPUT / filename

    plt.savefig(
        output,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {output}")


# ==================================================
# QAOA-only bar graph function
# ==================================================

def plot_qaoa_bar(
    metric,
    ylabel,
    title,
    filename,
):

    qaoa_results = results["QAOA Hardware"]

    names = [
        name
        for name, n in DATASETS
    ]

    times = [
        result[metric]
        for result in qaoa_results
    ]

    energies = [
        result["best_energy"]
        for result in qaoa_results
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        names,
        times,
        color="darkorange",
        width=0.6,
    )

    for bar, energy, runtime in zip(
        bars,
        energies,
        times,
    ):

        center = bar.get_x() + bar.get_width() / 2

        if not np.isfinite(runtime):

            ax.annotate(
                "N/A",
                xy=(center, 0.02),
                xycoords=ax.get_xaxis_transform(),
                ha="center",
            )

            continue

        ax.annotate(
            f"E={energy:.2f}\n{runtime:.4f}s",
            xy=(center, runtime),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax.set_xlabel("Ising Problem Size")
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    valid_times = [
        t for t in times
        if np.isfinite(t)
    ]

    if valid_times and max(valid_times) > 0:
        ax.set_ylim(0, max(valid_times) * 1.25)
    else:
        ax.set_ylim(0, 1)

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3,
    )

    ax.set_axisbelow(True)

    plt.tight_layout()

    output = OUTPUT / filename

    plt.savefig(
        output,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {output}")


# ==================================================
# Graph 1: Time to Best Energy
# ==================================================

plot_bar(
    metric="time_to_best",
    ylabel="Time to Best Energy (seconds)",
    title=(
        "MCPG vs QAOA Hardware: "
        "Time to Best Energy"
    ),
    filename="compare_time_to_best.png",
    log=True,
)


# ==================================================
# Graph 2: Best Found Energy
# ==================================================

plot_bar(
    metric="best_energy",
    ylabel="Best Found Energy",
    title=(
        "MCPG vs QAOA Hardware: "
        "Best Found Energy"
    ),
    filename="compare_best_energy.png",
)


# ==================================================
# Graph 3: Total Recorded Runtime
# ==================================================

plot_bar(
    metric="total_time",
    ylabel="Recorded Runtime (seconds)",
    title=(
        "MCPG vs QAOA Hardware: "
        "Recorded Runtime"
    ),
    filename="compare_runtime.png",
    log=True,
)


# ==================================================
# Graph 4: Time to Best Excluding Queue
# ==================================================

plot_bar(
    metric="time_to_best_no_queue",
    ylabel="Adjusted Time to Best Energy (seconds)",
    title=(
        "MCPG vs QAOA Hardware: Time to Best Energy\n"
        "(Excluding Queue and Service Wait)"
    ),
    filename="compare_time_to_best_no_queue.png",
    log=True,
)


# ==================================================
# Graph 5: QAOA QPU Charge Time
# ==================================================

plot_qaoa_bar(
    metric="qpu_time_to_best",
    ylabel="QPU Charge Time to Best Energy (seconds)",
    title=(
        "QAOA Hardware: "
        "QPU Charge Time to Best Energy"
    ),
    filename="qaoa_qpu_time_to_best.png",
)


# ==================================================
# Graph 6: MCPG vs QAOA QPU Charge Time
# ==================================================

plot_bar(
    metric="qpu_comparison_time",
    ylabel="Time (seconds)",
    title=(
        "MCPG Time to Best Energy vs. "
        "QAOA QPU Charge Time"
    ),
    filename="compare_qpu_time_to_best.png",
    log=True,
)


# ==================================================
# Graph 7: QAOA Circuit Execution Time
# ==================================================

plot_qaoa_bar(
    metric="circuit_time_to_best",
    ylabel="Circuit Execution Time to Best Energy (seconds)",
    title=(
        "QAOA Hardware: "
        "Circuit Execution Time to Best Energy"
    ),
    filename="qaoa_circuit_time_to_best.png",
)


# ==================================================
# Graph 8: MCPG vs QAOA Circuit Execution Time
# ==================================================

plot_bar(
    metric="circuit_comparison_time",
    ylabel="Time (seconds)",
    title=(
        "MCPG Time to Best Energy vs. "
        "QAOA Circuit Execution Time"
    ),
    filename="compare_circuit_time_to_best.png",
    log=True,
)


# ==================================================
# Save complete comparison summary
# ==================================================

summary = OUTPUT / "comparison_summary.csv"

columns = [
    "best_energy",
    "best_iteration",

    "time_to_best",
    "total_time",

    "queue_time_to_best",
    "total_queue_time",

    "time_to_best_no_queue",
    "total_time_no_queue",

    "qpu_time_to_best",
    "total_qpu_time",

    "circuit_time_to_best",
    "total_circuit_time",

    "qpu_comparison_time",
    "circuit_comparison_time",

    "source",
]

with summary.open("w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "dataset",
        "qubits",
        "method",
        *columns,
    ])

    for i, (name, n) in enumerate(DATASETS):

        for method in METHODS:

            result = results[method][i]

            writer.writerow([
                name,
                n,
                method,
                *[
                    result[column]
                    for column in columns
                ],
            ])

print(f"Saved: {summary}")


# ==================================================
# Save QPU timing summary
# ==================================================

qpu_summary = OUTPUT / "qpu_timing_summary.csv"

with qpu_summary.open("w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "dataset",
        "qubits",
        "best_energy",
        "best_iteration",
        "wall_time_to_best",
        "queue_time_to_best",
        "no_queue_time_to_best",
        "qpu_charge_time_to_best",
        "total_qpu_charge_time",
        "source",
    ])

    for i, (name, n) in enumerate(DATASETS):

        result = results["QAOA Hardware"][i]

        writer.writerow([
            name,
            n,
            result["best_energy"],
            result["best_iteration"],
            result["time_to_best"],
            result["queue_time_to_best"],
            result["time_to_best_no_queue"],
            result["qpu_time_to_best"],
            result["total_qpu_time"],
            result["source"],
        ])

print(f"Saved: {qpu_summary}")


# ==================================================
# Save complete hardware timing summary
# ==================================================

timing_summary = OUTPUT / "complete_timing_summary.csv"

with timing_summary.open("w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "dataset",
        "qubits",
        "best_energy",
        "best_iteration",

        "wall_time_to_best",
        "queue_time_to_best",
        "no_queue_time_to_best",

        "qpu_charge_time_to_best",
        "circuit_execution_time_to_best",

        "total_wall_time",
        "total_queue_time",
        "total_wall_time_no_queue",
        "total_qpu_charge_time",
        "total_circuit_execution_time",

        "source",
    ])

    for i, (name, n) in enumerate(DATASETS):

        result = results["QAOA Hardware"][i]

        writer.writerow([
            name,
            n,
            result["best_energy"],
            result["best_iteration"],

            result["time_to_best"],
            result["queue_time_to_best"],
            result["time_to_best_no_queue"],

            result["qpu_time_to_best"],
            result["circuit_time_to_best"],

            result["total_time"],
            result["total_queue_time"],
            result["total_time_no_queue"],
            result["total_qpu_time"],
            result["total_circuit_time"],

            result["source"],
        ])

print(f"Saved: {timing_summary}")


# ==================================================
# Print complete hardware timing breakdown
# ==================================================

print("\n" + "=" * 110)
print("Complete QAOA Hardware Timing Breakdown")
print("=" * 110)

for i, (name, n) in enumerate(DATASETS):

    result = results["QAOA Hardware"][i]

    print(
        f"{name:>4} ({n:>2} qubits) | "
        f"E: {result['best_energy']:.4f} | "
        f"Wall: {result['time_to_best']:.4f}s | "
        f"Queue: {result['queue_time_to_best']:.4f}s | "
        f"No queue: "
        f"{result['time_to_best_no_queue']:.4f}s | "
        f"QPU charge: "
        f"{result['qpu_time_to_best']:.4f}s | "
        f"Circuit: "
        f"{result['circuit_time_to_best']:.4f}s"
    )

print("=" * 110)

print("\nAll comparison graphs generated.")
print(f"Output directory: {OUTPUT}")
