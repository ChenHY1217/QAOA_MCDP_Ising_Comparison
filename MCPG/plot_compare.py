from pathlib import Path
import argparse
import pandas as pd
import matplotlib.pyplot as plt


def load_results(result_root):
    result_root = Path(result_root)

    datasets = [
        ("2x5", 10),
        ("3x4", 12),
        ("4x4", 16),
        ("4x5", 20),
        ("5x6", 30),
        ("5x8", 40),
    ]

    result_map = {}

    for name, spins in datasets:
        csv_path = result_root / name / "mcpg_convergence.csv"
        if csv_path.exists():
            result_map[name] = {
                "spins": spins,
                "csv": csv_path
            }

    return result_map


def plot_iteration_vs_energy(result_map, output_dir):
    plt.figure(figsize=(8, 5))

    for name, info in result_map.items():
        df = pd.read_csv(info["csv"])
        plt.step(
            df["iteration"],
            df["min_f"],
            where="post",
            label=f"{name} ({info['spins']} spins)"
        )

    plt.xlabel("Iteration (training epoch)")
    plt.ylabel("Best energy found so far")
    plt.title("MCPG — Small Ising comparison")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "compare_iteration_vs_energy.png", dpi=300)
    plt.close()


def plot_time_vs_energy(result_map, output_dir):
    plt.figure(figsize=(8, 5))

    for name, info in result_map.items():
        df = pd.read_csv(info["csv"])
        plt.step(
            df["elapsed_time"],
            df["min_f"],
            where="post",
            label=f"{name} ({info['spins']} spins)"
        )

    plt.xlabel("Elapsed solver time (s)")
    plt.ylabel("Best energy found so far")
    plt.title("MCPG — Small Ising comparison")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "compare_time_vs_energy.png", dpi=300)
    plt.close()


def plot_time_to_best_energy(result_map, output_dir):
    labels = []
    best_energies = []
    times_to_best = []

    for name, info in result_map.items():
        df = pd.read_csv(info["csv"])

        final_best = df["min_f"].iloc[-1]
        first_idx = df.index[df["min_f"] == final_best][0]
        t_best = df.loc[first_idx, "elapsed_time"]

        labels.append(name)
        best_energies.append(final_best)
        times_to_best.append(t_best)

    plt.figure(figsize=(8, 5))
    bars = plt.bar(labels, times_to_best)

    for bar, energy in zip(bars, best_energies):
        x = bar.get_x() + bar.get_width() / 2
        y = bar.get_height()
        plt.text(
            x, y,
            f"{energy:.2f}",
            ha="center",
            va="bottom",
            fontsize=9
        )

    plt.xlabel("Dataset")
    plt.ylabel("Elapsed time to best found energy (s)")
    plt.title("MCPG — Time to best found energy")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "compare_time_to_best_energy_bar.png", dpi=300)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        default="results/small-isingsmall-100",
        help="Root directory containing dataset subfolders"
    )
    args = parser.parse_args()

    result_root = Path(args.input_dir)
    output_dir = result_root

    result_map = load_results(result_root)

    if not result_map:
        raise RuntimeError(f"No CSV results found in {result_root}")

    plot_iteration_vs_energy(result_map, output_dir)
    plot_time_vs_energy(result_map, output_dir)
    plot_time_to_best_energy(result_map, output_dir)

    print("Saved:")
    print(output_dir / "compare_iteration_vs_energy.png")
    print(output_dir / "compare_time_vs_energy.png")
    print(output_dir / "compare_time_to_best_energy_bar.png")


if __name__ == "__main__":
    main()