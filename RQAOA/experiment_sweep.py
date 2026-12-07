"""Sequential RQAOA experiment driver; orchestration needs only Python's stdlib."""

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time
from urllib.parse import quote


HERE = Path(__file__).resolve().parent
SOLVER = HERE / "rqaoa.py"
MODES = ("analytic", "aer", "hardware")


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def positive_int(value, label):
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def make_plan(config_path, selected_modes=None):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    modes = selected_modes or config["modes"]
    if not modes or len(set(modes)) != len(modes) or any(m not in MODES for m in modes):
        raise ValueError(f"modes must be unique members of {MODES}")
    for field in ("cutoff", "budget", "aer_max_qubits"):
        positive_int(config[field], field)
    if config["cutoff"] > 20:
        raise ValueError("cutoff must be <= 20")
    if type(config["seed"]) is not int or config["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not config["instances"] or not config["settings"]:
        raise ValueError("instances and settings must not be empty")
    hardware_sizes = config.get("hardware_qubit_sizes")
    if hardware_sizes is not None:
        if not isinstance(hardware_sizes, list):
            raise ValueError("hardware_qubit_sizes must be a list of positive integers")
        for size in hardware_sizes:
            positive_int(size, "hardware_qubit_sizes entry")
        if len(set(hardware_sizes)) != len(hardware_sizes):
            raise ValueError("hardware_qubit_sizes must contain unique sizes")
    rows = []
    identifiers = set()
    for instance in config["instances"]:
        path = (config_path.parent / instance).resolve()
        contents = path.read_bytes()
        n, edges = map(int, contents.splitlines()[0].split())
        if n <= config["cutoff"]:
            raise ValueError(f"{path}: n must exceed cutoff to exercise RQAOA")
        if edges < 1:
            raise ValueError(f"{path}: expected at least one edge")
        for mode in modes:
            for setting in config["settings"]:
                batch = positive_int(setting["batch"], "batch")
                shots = positive_int(setting["shots"], "shots")
                run_id = f"{path.stem}_{mode}_b{batch}_s{shots}_seed{config['seed']}"
                if run_id in identifiers:
                    raise ValueError(f"Duplicate run: {run_id}")
                identifiers.add(run_id)
                skip_reason = ""
                if mode == "aer" and n > config["aer_max_qubits"]:
                    skip_reason = f"Aer limit: {config['aer_max_qubits']} qubits"
                elif mode == "hardware" and hardware_sizes is not None and n not in hardware_sizes:
                    skip_reason = "Hardware size excluded by hardware_qubit_sizes"
                rows.append({
                    "id": run_id, "instance": str(path),
                    "instance_sha256": hashlib.sha256(contents).hexdigest(),
                    "n": n, "edges": edges, "mode": mode,
                    "batch": batch, "shots": shots, "seed": config["seed"],
                    "cutoff": config["cutoff"], "budget": config["budget"],
                    "skip_reason": skip_reason,
                })
    return rows


def command_for(spec, output):
    return [sys.executable, "-u", str(SOLVER), spec["instance"],
            "--mode", spec["mode"], "--batch", str(spec["batch"]),
            "--shots", str(spec["shots"]), "--seed", str(spec["seed"]),
            "--cutoff", str(spec["cutoff"]), "--budget", str(spec["budget"]),
            "--output", str(output)]


def read_complete(path):
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("status") == "complete":
            return result
    except (OSError, ValueError):
        pass
    return None


def result_matches(result, spec):
    if not result:
        return False
    config = result.get("config", {})
    return all(config.get(key) == spec[key]
               for key in ("instance", "mode", "batch", "shots", "seed", "cutoff", "budget"))


def fmt(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def link(path, label):
    return f"[{label}]({quote(path, safe='/')})"


def report(output, manifest):
    counts = Counter(row["status"] for row in manifest["runs"])
    lines = ["# RQAOA experiment results", "",
             f"Updated (UTC): {utc_now()}", "",
             f"Host: `{manifest['host']}`; Python: `{manifest['python']}`; "
             f"backend: `{manifest.get('backend') or 'not configured'}`.", "",
             f"Cutoff: **{manifest['runs'][0]['spec']['cutoff']}**; "
             f"optimizer budget: **{manifest['runs'][0]['spec']['budget']}**; "
             f"seed: **{manifest['runs'][0]['spec']['seed']}**.", "",
             " · ".join(f"**{status}: {count}**" for status, count in sorted(counts.items())), "",
             "Runs execute sequentially, grouped by instance, then mode, then setting. "
             "Every run uses the same configured cutoff, optimizer budget, and seed. "
             "Hardware uses every recursive round (no analytic fallback).", "",
             "Energy is minimized using E = sum over unique edges J_ij s_i s_j. "
             "Energy/edge divides by the original input edge count. "
             "Solver wall time includes optimization, contraction, the exact residual solve, "
             "spin reconstruction, and final energy evaluation; hardware waiting is included. "
             "It excludes instance loading, IBM service setup, and final result-file writing. "
             "Process time includes interpreter startup and all solver setup. "
             "CPU time measures local process CPU only, excluding QPU work.", "",
             "Shots have no effect on analytic mode: its three shot settings per batch "
             "are repeated deterministic solves, not independent quality trials. "
             "The fixed seed controls simulator sampling and transpilation, not hardware noise. "
             "These input crops are related instances, not independent disorder samples.", "",
             "## Main results", "",
             "| Qubits | Mode | Batch | Shots/round | Status | Energy | Energy/edge | Solver wall (s) | CPU (s) | Rounds | Files |",
             "| ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    timing = []
    notes = []
    for row in manifest["runs"]:
        spec = row["spec"]
        result = read_complete(output / row["result"]) if row["status"] == "complete" else None
        rounds = result.get("rounds", []) if result else []
        energy = result.get("energy") if result else None
        files = []
        for key, label in (("result", "JSON"), ("log", "log"), ("jobs", "jobs")):
            if (output / row[key]).exists():
                files.append(link(row[key], label))
        cells = [spec["n"], spec["mode"], spec["batch"],
                 "—" if spec["mode"] == "analytic" else spec["shots"], row["status"],
                 fmt(energy, 6), fmt(energy / spec["edges"] if energy is not None else None, 6),
                 fmt(result.get("wall_s") if result else None),
                 fmt(result.get("cpu_s") if result else None),
                 len(rounds) if result else "—", ", ".join(files) or "—"]
        lines.append("| " + " | ".join(map(str, cells)) + " |")
        if result:
            sampled = [r for r in rounds if r.get("mode") in ("aer", "hardware")]
            usages = [r.get("job_metrics", {}).get("usage", {}).get("quantum_seconds")
                      for r in sampled]
            # Older Runtime responses use seconds; use actual usage, never usage_estimation.
            usages = [u if u is not None else r.get("job_metrics", {}).get("usage", {}).get("seconds")
                      for u, r in zip(usages, sampled)]
            qpu = sum(usages) if sampled and all(isinstance(u, (int, float)) for u in usages) else None
            timing.append([spec["n"], spec["mode"], spec["batch"],
                           "—" if spec["mode"] == "analytic" else spec["shots"],
                           len(sampled), fmt(sum(r.get("compile_s", 0) for r in sampled)),
                           fmt(sum(r.get("submit_to_result_s", 0) for r in sampled)),
                           fmt(qpu), fmt(row.get("process_wall_s"))])
        if row.get("note"):
            notes.append(f"- `{spec['id']}`: {row['note']}")
    lines += ["", "## Timing breakdown", "",
              "Submission-to-result time includes submission, queueing, remote processing, and "
              "retrieval; it is not pure QPU execution time. QPU usage comes from IBM job metrics. "
              "A dash means unavailable, not zero; if any job lacks usage, the total stays unavailable.", "",
              "| Qubits | Mode | Batch | Shots/round | Sample jobs | Compile/setup (s) | Submit→result (s) | QPU usage (s) | Process wall (s) |",
              "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    lines += ["| " + " | ".join(map(str, cells)) + " |" for cells in timing]
    lines += ["", "## Planning estimate", "",
              "The default grid has 108 entries: 72 runnable experiments, 12 skipped Aer "
              "entries above 20 qubits, and 24 skipped hardware entries below 30 qubits. "
              "Hardware runs only at 30 and 40 qubits. Budget roughly **210 hardware jobs** (about 0.38 million "
              "shots). This is a planning estimate: contraction choices and zero residuals change "
              "the number of rounds. Each hardware run submits one job per recursive round.", "",
              "| Assumed mean submission-to-result time per hardware job | Hardware waiting/execution total (210 jobs) |",
              "| ---: | ---: |", "| 1 minute | 3.5 hours |", "| 5 minutes | 17.5 hours |",
              "| 15 minutes | 52.5 hours (2.2 days) |", "",
              "Add local compilation, optimization, and Aer runs to these totals. These are "
              "conditional scenarios, not measured IBM queue predictions or QPU quota estimates. "
              "Saved batch-5 analytic runs for these sizes took about 0.09–0.24 seconds each on "
              "their original machine; CCI speed and Aer runtime must be measured. "
              "Custom grids need their own job-count estimate.", "",
              "## Run notes", ""]
    lines += notes or ["No failures or skips recorded."]
    lines += ["", "The manifest records commands, input hashes, timestamps, and per-run state. "
              "Completed runs can be reused with --resume. An incomplete hardware run needs "
              "manual inspection before --retry-incomplete-hardware: that flag starts the entire "
              "run again and can submit duplicate jobs; it does not resume RQAOA within a run.", ""]
    temporary = output / "summary.md.tmp"
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(output / "summary.md")


@contextmanager
def sweep_lock(output):
    lock = output / ".sweep-lock"
    try:
        lock.mkdir()
    except FileExistsError:
        raise ValueError(f"Another sweep may be using {output}. If no sweep is running, "
                         f"remove {lock} and retry.") from None
    try:
        yield
    finally:
        lock.rmdir()


def preflight(plan):
    modes = {row["mode"] for row in plan if not row["skip_reason"]}
    packages = ["numpy", "scipy", "qiskit"]
    if "aer" in modes:
        packages.append("qiskit_aer")
    if "hardware" in modes:
        packages.append("qiskit_ibm_runtime")
        missing = [name for name in ("IBM_QUANTUM_INSTANCE", "IBM_QUANTUM_BACKEND")
                   if not os.environ.get(name)]
        if missing:
            raise ValueError("Set hardware environment variables: " + ", ".join(missing))
    missing = [name for name in packages if importlib.util.find_spec(name) is None]
    if missing:
        raise ValueError("Missing Python dependencies: " + ", ".join(missing)
                         + ". Install RQAOA/requirements.txt in the active environment.")


def execute(args, output, plan):
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        if not args.resume:
            raise ValueError("Output already has a manifest. Use --resume or a new --output-dir.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if [row["spec"] for row in manifest["runs"]] != plan:
            raise ValueError("Grid or input contents changed; use a new output directory.")
        if (any(p["mode"] == "hardware" for p in plan)
                and manifest.get("backend") != os.environ.get("IBM_QUANTUM_BACKEND")):
            raise ValueError("Hardware backend changed; use a new output directory.")
    else:
        manifest = {"created_utc": utc_now(), "host": socket.gethostname(),
                    "python": sys.version.split()[0], "platform": platform.platform(),
                    "backend": os.environ.get("IBM_QUANTUM_BACKEND"),
                    "runs": [{"spec": p, "status": "skipped" if p["skip_reason"] else "pending",
                              "note": p["skip_reason"],
                              "result": f"runs/{p['id']}.json", "log": f"logs/{p['id']}.log",
                              "jobs": f"runs/{p['id']}.jobs.jsonl"} for p in plan]}
    def save():
        write_json(manifest_path, manifest)
        report(output, manifest)
    save()
    for index, row in enumerate(manifest["runs"], 1):
        spec = row["spec"]
        if row["status"] == "skipped":
            continue
        result_path = output / row["result"]
        previous = read_complete(result_path)
        if args.resume and result_matches(previous, spec):
            row.update(status="complete", note="")
            save()
            continue
        if spec["mode"] == "hardware" and row["status"] != "pending" and not args.retry_incomplete_hardware:
            row.update(status="needs_review", note="Incomplete hardware attempt; inspect job ledger/log "
                       "before restarting with --retry-incomplete-hardware.")
            save()
            continue
        command = command_for(spec, result_path)
        row.update(status="running", command=command, started_utc=utc_now(), note="")
        row.pop("process_wall_s", None)
        save()
        print(f"[{index}/{len(plan)}] {spec['id']}", flush=True)
        started = time.perf_counter()
        try:
            with (output / row["log"]).open("a", encoding="utf-8") as log:
                log.write(f"\n=== Attempt {utc_now()} ===\n{json.dumps(command)}\n")
                log.flush()
                child = subprocess.run(command, cwd=HERE, stdout=log, stderr=subprocess.STDOUT, check=False)
            row["returncode"] = child.returncode
            result = read_complete(result_path)
            if child.returncode == 0 and result_matches(result, spec):
                row.update(status="complete", note="")
            else:
                row.update(status="failed", note=f"Exit code {child.returncode}; see log. "
                           "A successful run must also write a matching complete result.")
        except KeyboardInterrupt:
            row.update(status="interrupted", note="Driver interrupted; see log and any saved jobs.")
            raise
        except OSError as exc:
            row.update(status="failed", note=str(exc))
        finally:
            row.update(finished_utc=utc_now(), process_wall_s=time.perf_counter() - started)
            save()
        print(f"  {row['status']}; summary: {output / 'summary.md'}", flush=True)
    save()
    return 1 if any(row["status"] not in ("complete", "skipped") for row in manifest["runs"]) else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "experiment_grid.json")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--modes", nargs="+", choices=MODES, help="Override modes in the grid")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without imports, files, or IBM submissions")
    parser.add_argument("--resume", action="store_true", help="Reuse completed runs in --output-dir")
    parser.add_argument("--retry-incomplete-hardware", action="store_true", help="Restart incomplete hardware runs, potentially duplicating jobs")
    parser.add_argument("--summarize-only", action="store_true", help="Rebuild summary from an existing manifest")
    args = parser.parse_args(argv)
    if (args.resume or args.summarize_only) and args.output_dir is None:
        parser.error("--resume and --summarize-only require --output-dir")
    if args.retry_incomplete_hardware and not args.resume:
        parser.error("--retry-incomplete-hardware requires --resume")
    output = (args.output_dir or HERE / "results" / datetime.now(timezone.utc).strftime("sweep_%Y%m%dT%H%M%S_%fZ")).resolve()
    try:
        if args.summarize_only:
            report(output, json.loads((output / "manifest.json").read_text(encoding="utf-8")))
            print(output / "summary.md")
            return 0
        plan = make_plan(args.config.resolve(), args.modes)
        runnable = sum(not p["skip_reason"] for p in plan)
        print(f"Plan: {runnable} runs, {len(plan) - runnable} skips; sequential execution.")
        if args.dry_run:
            for p in plan:
                print(f"{'SKIP' if p['skip_reason'] else 'RUN ':4} {p['id']} {p['skip_reason']}")
            return 0
        preflight(plan)
        output.mkdir(parents=True, exist_ok=True)
        with sweep_lock(output):
            (output / "runs").mkdir(exist_ok=True)
            (output / "logs").mkdir(exist_ok=True)
            return execute(args, output, plan)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrupted. Saved state can be inspected with --summarize-only.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
