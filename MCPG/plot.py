import csv
from pathlib import Path
import matplotlib.pyplot as plt


def save_convergence(history, output_dir="results"):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    epochs = range(len(history))
    csv_path = output / "mcpg_convergence.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration", "min_f"])
        writer.writerows(zip(epochs, history))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.step(epochs, history, where="post", label="MCPG")
    ax.set_xlabel("Iteration (training epoch)")
    ax.set_ylabel("Minimum f(x) found so far")
    ax.set_title("MCPG convergence")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    png_path = output / "mcpg_convergence.png"
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"Convergence CSV: {csv_path}")
    print(f"Convergence plot: {png_path}")
