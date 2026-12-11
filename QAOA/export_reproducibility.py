"""Build submission records from saved CCI runs without contacting IBM.

Run from the repository root:
    python QAOA/export_reproducibility.py

Only the inventory, settings JSON, and two job-table snippets are generated.
The surrounding code_and_reproducibility.tex section is edited separately.
"""

import csv
import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "QAOA/results/cci/reproducibility"
CAMPAIGN = ROOT / "QAOA/results/cci"
GRID = {10: "2x5", 12: "3x4", 16: "4x4", 20: "4x5", 30: "5x6", 40: "5x8"}


def collect_jobs():
    runs, rows = [], []
    for path in (CAMPAIGN / "hardware").glob("n*/*/run.json"):
        run = json.loads(path.read_text(encoding="utf-8"))
        config = run["configuration"]
        assert run["status"] == "complete" and not config["simulate"], path
        assert run["backend"] == "ibm_rensselaer", path
        assert config["job_tag"] == "qaoa-ising-capstone-2026", path
        assert config["p"] == 1 and config["maxiter"] == 20, path
        assert run["participating_problem_qubits"] == run["n"], path
        assert run["transpilation"] == {"optimization_level": 3, "seed_transpiler": 42}, path
        phase = "evaluation" if config["test"] else "training"
        history = list(csv.DictReader((path.parent / "qaoa_convergence.csv").open(encoding="utf-8")))
        jobs = sorted((path.parent / "jobs").glob("*.json"))
        assert len(jobs) == len(history) == run["sampler_jobs"] == run["hardware_jobs"], path
        assert len(jobs) == (1 if phase == "evaluation" else 20), path
        assert [json.loads(p.read_text())["job_id"] for p in jobs] == run["submitted_jobs"], path
        assert sum(int(row["shots"]) for row in history) == run["total_shots"], path
        runs.append(run)
        for job_path, saved in zip(jobs, history):
            job = json.loads(job_path.read_text(encoding="utf-8"))
            assert job["status"] == "complete", job_path
            assert job["job_id"] == saved["job_id"], job_path
            assert sum(job["counts"].values()) == job["requested_shots"] == int(saved["shots"]), job_path
            metrics = job.get("runtime_metrics", {})
            timestamps = metrics.get("timestamps", {})
            rows.append({
                "n": run["n"], "grid": GRID[run["n"]], "phase": phase,
                "evaluation_index": job["iteration"], "shots": job["requested_shots"],
                "p": config["p"], "backend": run["backend"], "job_tag": config["job_tag"],
                "job_id": job["job_id"], "status": job["status"],
                "submitted_utc": job["submitted_utc"], "completed_utc": job["completed_utc"],
                "service_created_utc": timestamps.get("created"),
                "service_running_utc": timestamps.get("running"),
                "service_finished_utc": timestamps.get("finished"),
                "instance_sha256": run["instance_sha256"],
                "parameter_file_sha256": config["parameter_file_sha256"],
                "source_job_json": job_path.relative_to(ROOT).as_posix(),
                "source_run_json": path.relative_to(ROOT).as_posix(),
            })
    rows.sort(key=lambda r: (r["n"], r["phase"] != "training", r["shots"], r["evaluation_index"]))
    assert len(runs) == 14 and len(rows) == len({r["job_id"] for r in rows}) == 52
    assert sum(r["shots"] for r in rows) == 71680
    assert sum(r["phase"] == "training" for r in rows) == 40
    return runs, rows


def main():
    OUTPUT.mkdir(exist_ok=True)
    runs, rows = collect_jobs()
    with (OUTPUT / "hardware_jobs.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Select fields explicitly: no CRN, API key, account file, or invocation with a CRN.
    versions = {json.dumps(r["software_versions"], sort_keys=True) for r in runs}
    assert len(versions) == 1
    assert len({r["python"] for r in runs}) == 1
    assert len({r["platform"] for r in runs}) == 1
    assert len({r["backend_version"] for r in runs}) == 1
    assert len({json.dumps(r["sampler_options"], sort_keys=True) for r in runs}) == 1
    settings = {
        "repository_url": "https://github.com/ChenHY1217/QAOA_MCDP_Ising_Comparison",
        "documentation_base_commit": "9a3fae311486cc2e40fad8c72f15a2e1d296367c",
        "final_submitted_revision": None,
        "revision_note": "Fill the final submitted revision after committing and publishing documentation/report changes.",
        "backend": runs[0]["backend"], "backend_version": runs[0]["backend_version"],
        "backend_dt_seconds": runs[0]["backend_dt_seconds"],
        "hardware_run_started_utc": min(r["started_utc"] for r in runs),
        "hardware_run_finished_utc": max(r["finished_utc"] for r in runs),
        "first_job_submitted_utc": min(r["submitted_utc"] for r in rows),
        "last_job_completed_utc": max(r["completed_utc"] for r in rows),
        "job_tag": "qaoa-ising-capstone-2026", "runtime_channel": "ibm_quantum_platform",
        "primitive": "SamplerV2", "execution_mode": "job",
        "hardware_jobs": 52, "hardware_shots": 71680, "hardware_training_jobs": 40,
        "hardware_evaluation_jobs": 12, "hardware_problem_sizes": sorted(GRID),
        "simulation_problem_sizes": [10, 12, 16, 20],
        "p": 1, "optimizer": "COBYLA", "maximum_objective_evaluations": 20,
        "initial_gamma": [0.5], "initial_beta": [0.3],
        "training_shots": 1024, "evaluation_shots": [1024, 4096],
        "fixed_evaluation_repetitions": 1, "transpilation_optimization_level": 3,
        "seed_transpiler": 42, "training_sampler_seed": 123,
        "evaluation_sampler_seeds": [1123, 1124],
        "python": runs[0]["python"], "platform": runs[0]["platform"],
        "software_versions": runs[0]["software_versions"],
        "sampler_options": runs[0]["sampler_options"],
        "notes": [
            "Sampler seeds do not control physical hardware outcomes.",
            "Unset sampler options retain service defaults, not documented fixed values.",
            "Recorded Matplotlib version is unavailable; MCPG package versions and RNG seed were not retained.",
            "The final source revision must identify the committed and published submission.",
        ],
    }
    (OUTPUT / "execution_settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

    evaluations = {(r["n"], r["shots"]): r["job_id"] for r in rows if r["phase"] == "evaluation"}
    lines = [
        "% Generated from saved CCI job records; do not hand-edit IDs.",
        r"\begin{table}[htbp]", r"\centering", r"\small",
        r"\begin{tabular}{@{}rll@{}}", r"\toprule",
        r"Qubits & 1,024-shot evaluation & 4,096-shot evaluation \\",
        r"\midrule",
    ]
    for n in sorted(GRID):
        lines.append(f"{n} & \\texttt{{{evaluations[n, 1024]}}} & \\texttt{{{evaluations[n, 4096]}}} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{All 12 fresh hardware evaluation jobs. Each uses $p=1$ and fixed trained parameters, separate from training measurements.}",
              r"\label{tab:repro_evaluation_jobs}", r"\end{table}"]
    (OUTPUT / "hardware_evaluation_jobs.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    training = {(r["n"], r["evaluation_index"]): r["job_id"] for r in rows if r["phase"] == "training"}
    lines = [
        "% Generated from saved CCI job records; requires longtable and booktabs.",
        r"\begingroup", r"\small", r"\begin{longtable}{@{}rll@{}}",
        r"\caption{All 40 hardware training jobs: 20 objective evaluations per instance, 1,024 shots per job, and $p=1$.}\label{tab:repro_training_jobs}\\",
        r"\toprule", r"Evaluation & 30-qubit training job & 40-qubit training job \\",
        r"\midrule", r"\endfirsthead",
        r"\toprule", r"Evaluation & 30-qubit training job & 40-qubit training job \\",
        r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot",
    ]
    for i in range(1, 21):
        lines.append(f"{i} & \\texttt{{{training[30, i]}}} & \\texttt{{{training[40, i]}}} \\\\")
    lines += [r"\end{longtable}", r"\endgroup"]
    (OUTPUT / "hardware_training_jobs.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # Report sources are a separate, optionally present local workspace.
    # Keep its input tables synchronized when the report folder is available.
    report_directory = ROOT / "report/reproducibility"
    if report_directory.is_dir():
        for name in ("hardware_jobs.csv", "execution_settings.json",
                     "hardware_evaluation_jobs.tex", "hardware_training_jobs.tex"):
            shutil.copy2(OUTPUT / name, report_directory / name)
    print(f"Validated and exported {len(rows)} unique hardware jobs / 71,680 shots.")
    print(f"Hardware run interval (UTC): {settings['hardware_run_started_utc']} to {settings['hardware_run_finished_utc']}")
    print(f"Records: {OUTPUT}")


if __name__ == "__main__":
    main()
