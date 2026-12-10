"""Create summary tables and plots from saved runs, without executing circuits."""

import argparse
import csv
import json
import math
from pathlib import Path


def best_energy_timing(history):
    """Find the first batch attaining the lowest sampled energy in this run.

    elapsed_time starts at the optimization/evaluation loop, after setup. It
    measures when the result was processed, not the time of an individual shot.
    """
    if not history:
        raise ValueError("Cannot determine time to best energy from empty history")
    energies = [float(row["best_so_far"]) for row in history]
    if not all(math.isfinite(energy) for energy in energies):
        raise ValueError("Best-energy history must contain finite energies")
    # min returns the first index on ties: later repeats must not shift the time.
    index = min(range(len(history)), key=energies.__getitem__)
    first = history[index]
    elapsed = float(first["elapsed_time"])
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Time to best energy must be finite and nonnegative")
    return {
        "best_energy_evaluation": int(first["iteration"]),
        "time_to_best_seconds": elapsed,
        "shots_to_best": sum(int(row["shots"]) for row in history[:index + 1]),
        "best_energy_job_id": first["job_id"],
    }


def collect_rows(root):
    rows = []
    for path in sorted(root.rglob("run.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        if run.get("status") != "complete":
            continue
        with (path.parent / "qaoa_convergence.csv").open(newline="", encoding="utf-8") as stream:
            history = list(csv.DictReader(stream))
        if not history:
            continue
        settings, resources = run["configuration"], run["resources"]
        last = history[-1]
        rows.append({
            "run_dir": str(path.parent), "platform": "simulation" if settings["simulate"] else "hardware",
            "phase": "evaluation" if settings["test"] else "training", "n": run["n"], "p": settings["p"],
            "shots_per_job": settings["shots"], "jobs": run["sampler_jobs"], "total_shots": run["total_shots"],
            "expected_energy": float(last["expected_energy"]), "best_energy": run["best_energy"],
            **best_energy_timing(history),
            "normalized_energy": float(last["normalized_energy"]),
            "normalized_standard_error": float(last["normalized_standard_error"])
            if last["normalized_standard_error"] else None,
            "instance_sha256": run["instance_sha256"],
            "parameter_file_sha256": settings["parameter_file_sha256"],
            "sampler_seed": settings["sampler_seed"],
            "logical_depth": run["logical_circuit"]["depth"],
            "executed_depth": run["executed_circuit"]["depth"],
            "logical_two_qubit_gates": run["logical_circuit"]["two_qubit_gate_count"],
            "executed_two_qubit_gates": run["executed_circuit"]["two_qubit_gate_count"],
            "transpilation_wall_seconds": run["transpilation_wall_seconds"],
            "process_cpu_seconds": resources["process_cpu_seconds"],
            "peak_sampled_rss_mib": resources["peak_sampled_rss_bytes"] / 2**20,
            "wall_seconds": resources["wall_seconds"],
            "queue_and_service_wait_seconds": sum_available(history, "queue_and_service_wait_seconds"),
            "qpu_usage_seconds": sum_available(history, "qpu_usage_seconds"),
            "job_ids": ";".join(row["job_id"] for row in history),
        })
    return rows


def sum_available(history, field):
    values = [row[field] for row in history if row.get(field) not in (None, "")]
    # A partial sum would understate total usage, so missing measurements stay null.
    return sum(map(float, values)) if len(values) == len(history) else None


def plot_time_to_best(rows, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, phase, title in zip(axes, ("training", "evaluation"),
                               ("Training search", "Fixed-parameter evaluation (one batch)")):
        selected = [row for row in rows if row["phase"] == phase]
        series = sorted({(row["platform"], row["p"], row["shots_per_job"]) for row in selected})
        for platform, p, shots in series:
            curve = sorted((row for row in selected if
                            (row["platform"], row["p"], row["shots_per_job"]) == (platform, p, shots)),
                           key=lambda row: row["n"])
            # Show individual runs, including repetitions, without inventing an
            # error bar or connecting different repetitions at the same size.
            ax.plot([row["n"] for row in curve], [row["time_to_best_seconds"] for row in curve],
                    "o", label=f"{platform}, p={p}, {shots:,} shots/job")
        ax.set(title=title, xlabel="Problem qubits", ylabel="Elapsed wall time to best observed energy (s)")
        if selected:
            ax.set_xticks(sorted({row["n"] for row in selected}))
            if all(row["time_to_best_seconds"] > 0 for row in selected):
                ax.set_yscale("log")
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "No completed runs", ha="center", va="center", transform=ax.transAxes)
        ax.grid(alpha=0.3, which="both")
    fig.suptitle("First attainment of each run's best sampled energy")
    fig.text(0.5, 0.01, "Time starts after setup; hardware includes waiting. Positive times use a log scale.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(output / "time_to_best.png", dpi=200)
    plt.close(fig)


def create_plots(rows, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    evaluations = [row for row in rows if row["phase"] == "evaluation"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, platform in zip(axes, ("simulation", "hardware")):
        selected = [row for row in evaluations if row["platform"] == platform]
        for n in sorted({row["n"] for row in selected}):
            curve = sorted((row for row in selected if row["n"] == n), key=lambda row: row["shots_per_job"])
            ax.errorbar([row["shots_per_job"] for row in curve], [row["normalized_energy"] for row in curve],
                        yerr=[row["normalized_standard_error"] or 0 for row in curve],
                        fmt="o", capsize=3, label=f"{n} qubits")
        ax.set(title=platform.capitalize(), xlabel="Shots (fixed trained parameters)", xscale="log")
        ax.grid(alpha=0.3)
        if selected:
            ax.legend()
    axes[0].set_ylabel("Mean energy / sum |J| (error bars: sampling SE)")
    fig.tight_layout()
    fig.savefig(output / "shot_scaling.png", dpi=200)
    plt.close(fig)

    # Use one representative fixed evaluation at each size/platform for resources.
    representatives = {}
    for row in sorted(evaluations, key=lambda item: (item["shots_per_job"], item["run_dir"])):
        representatives.setdefault((row["platform"], row["n"]), row)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for platform in ("simulation", "hardware"):
        selected = sorted((row for (kind, _), row in representatives.items() if kind == platform), key=lambda row: row["n"])
        if not selected:
            continue
        for ax, field in zip(axes, ("depth", "two_qubit_gates")):
            ax.plot([row["n"] for row in selected], [row[f"logical_{field}"] for row in selected],
                    "o--", label=f"{platform}: logical")
            ax.plot([row["n"] for row in selected], [row[f"executed_{field}"] for row in selected],
                    "s-", label=f"{platform}: executed")
    for ax, label in zip(axes, ("Circuit depth", "Two-qubit gates (logical RZZ / hardware native)")):
        ax.set(xlabel="Problem qubits", ylabel=label)
        ax.grid(alpha=0.3)
        if representatives:
            ax.legend()
    fig.tight_layout()
    fig.savefig(output / "circuit_scaling.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for platform in ("simulation", "hardware"):
        selected = sorted((row for (kind, _), row in representatives.items() if kind == platform), key=lambda row: row["n"])
        if not selected:
            continue
        for ax, field in zip(axes, ("process_cpu_seconds", "peak_sampled_rss_mib")):
            ax.plot([row["n"] for row in selected], [row[field] for row in selected], "o-", label=platform)
    for ax, label in zip(axes, ("Local run CPU seconds", "Maximum sampled process RSS (MiB)")):
        ax.set(xlabel="Problem qubits", ylabel=label)
        ax.grid(alpha=0.3)
        if representatives:
            ax.legend()
    fig.tight_layout()
    fig.savefig(output / "classical_resources.png", dpi=200)
    plt.close(fig)
    plot_time_to_best(rows, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path(__file__).resolve().parent / "results" / "capstone")
    args = parser.parse_args(argv)
    rows = collect_rows(args.root)
    if not rows:
        parser.error(f"No completed experiment runs found under {args.root}")
    output = args.root / "analysis"
    output.mkdir(exist_ok=True)
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    time_fields = [
        "platform", "phase", "n", "p", "shots_per_job", "best_energy",
        "best_energy_evaluation", "time_to_best_seconds", "shots_to_best", "best_energy_job_id", "run_dir",
    ]
    with (output / "time_to_best.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=time_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    create_plots(rows, output)
    print(f"Wrote summary.csv, time_to_best.csv, and shot/circuit/classical-resource/time-to-best plots to {output}")


if __name__ == "__main__":
    main()
