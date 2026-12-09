"""Plan or launch the dataset-based capstone sweep. Planning never contacts IBM."""

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from experiment_utils import instance_fingerprint, read_parameters
from ising import load_ising

REPO = Path(__file__).resolve().parents[1]
DATASETS = ((10, "2x5"), (12, "3x4"), (16, "4x4"), (20, "4x5"), (30, "5x6"), (40, "5x8"))


@dataclass
class Step:
    n: int
    instance: Path
    fingerprint: str
    simulate: bool
    training: bool
    shots: int
    sampler_seed: int
    output: Path
    parameters: Path | None = None

    def job_limit(self, maxiter):
        return maxiter if self.training else 1


def build_plan(args):
    steps = []
    for simulate in (True, False):
        if (simulate and args.mode == "hardware") or (not simulate and args.mode == "simulate"):
            continue
        for n, shape in DATASETS:
            if simulate and n > 20:
                continue
            instance = (args.dataset_dir / f"{shape}_crop_seed1.txt").resolve()
            actual_n, edges = load_ising(instance)
            if actual_n != n:
                raise ValueError(f"{instance}: expected {n} spins, found {actual_n}")
            participating = {i for a, b, weight in edges if weight != 0 for i in (a, b)}
            if len(participating) != n:
                raise ValueError(f"{instance}: not all {n} spins participate in nonzero interactions")
            fingerprint = instance_fingerprint(n, edges)
            platform = "simulate" if simulate else "hardware"
            base = args.output_root.resolve() / platform / f"n{n}"
            # Matching hardware sizes replay simulation-trained parameters. Only the
            # 30/40-qubit instances require hardware optimization.
            if simulate or n > 20:
                train_dir = base / f"train_s{args.shots[0]}"
                steps.append(Step(n, instance, fingerprint, simulate, True, args.shots[0],
                                  args.sampler_seed, train_dir))
            else:
                train_dir = args.output_root.resolve() / "simulate" / f"n{n}" / f"train_s{args.shots[0]}"
            for shot_index, shots in enumerate(args.shots):
                for repeat in range(args.repetitions):
                    steps.append(Step(
                        n, instance, fingerprint, simulate, False, shots,
                        args.sampler_seed + 1000 + shot_index * args.repetitions + repeat,
                        base / f"evaluate_s{shots}_r{repeat + 1}", train_dir / "parameters.json",
                    ))
    return steps


def command_for(step, args):
    command = [
        sys.executable, str(REPO / "QAOA" / "main.py"),
        "--instance", str(step.instance), "--p", str(args.p),
        "--shots", str(step.shots), "--maxiter", str(args.maxiter),
        "--seed", str(args.seed), "--sampler-seed", str(step.sampler_seed),
        "--output-dir", str(step.output),
    ]
    if step.simulate:
        command.append("--simulate")
    else:
        command.extend(["--backend", args.backend, "--job-tag", args.job_tag])
        if args.crn:
            command.extend(["--crn", args.crn])
        if args.account:
            command.extend(["--account", args.account])
    if step.parameters:
        command.extend(["--evaluate-only", "--parameters-file", str(step.parameters)])
    return command


def is_complete(step, args):
    """Skip only a completed run with the exact request and unchanged inputs."""
    if not step.output.exists() or not any(step.output.iterdir()):
        return False
    metadata_path = step.output / "run.json"
    if not metadata_path.exists():
        raise ValueError(f"Existing output has no run.json; choose a fresh --output-root: {step.output}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    configuration = metadata["configuration"]
    expected_parameter_hash = hashlib.sha256(step.parameters.read_bytes()).hexdigest() if step.parameters else None
    if (
        metadata.get("status") == "complete"
        and metadata.get("instance_sha256") == step.fingerprint
        and configuration.get("invocation") == command_for(step, args)[2:]
        and configuration.get("parameter_file_sha256") == expected_parameter_hash
        and (step.output / "parameters.json").is_file()
        and (step.output / "qaoa_convergence.csv").is_file()
    ):
        return True
    raise ValueError(
        f"Existing run is incomplete or settings/inputs changed: {step.output}. "
        "Inspect saved jobs before retrying; use a fresh --output-root for a new campaign."
    )


def preflight(steps, args):
    """Validate every external parameter dependency before any hardware submission."""
    produced = set()
    for step in steps:
        if step.parameters and step.parameters not in produced:
            if not step.parameters.is_file():
                raise ValueError(
                    f"Missing simulation-trained parameters: {step.parameters}. "
                    "Run the simulate mode first with the same settings/output root, or use all mode."
                )
            read_parameters(step.parameters, step.n, args.p, step.fingerprint)
        if step.training:
            produced.add(step.output / "parameters.json")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("simulate", "hardware", "all"), nargs="?", default="simulate")
    parser.add_argument("--dry-run", action="store_true", help="Print commands and job limits; do not execute")
    parser.add_argument("--shots", nargs=2, type=int, default=[1024, 4096], metavar=("TRAIN_SHOTS", "OTHER_SHOTS"))
    parser.add_argument("--maxiter", type=int, default=20)
    parser.add_argument("--p", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=1, help="Fixed-parameter repetitions per shot count")
    parser.add_argument("--seed", type=int, default=42, help="Transpiler seed; dataset seed stays 1")
    parser.add_argument("--sampler-seed", type=int, default=123)
    parser.add_argument("--dataset-dir", type=Path, default=REPO / "dataset" / "data")
    parser.add_argument("--output-root", type=Path, default=REPO / "QAOA" / "results" / "capstone")
    parser.add_argument("--backend", default="ibm_rensselaer")
    parser.add_argument("--crn", default=os.environ.get("IBM_QUANTUM_CRN"))
    parser.add_argument("--account", help="Optional saved IBM account name")
    parser.add_argument("--job-tag", default="qaoa-ising-capstone-2026")
    args = parser.parse_args(argv)
    if min(args.p, args.repetitions, *args.shots) < 1 or args.shots[0] == args.shots[1]:
        parser.error("p/repetitions must be positive and shots must be two distinct positive counts")
    if args.maxiter < 2 * args.p + 2:
        parser.error("maxiter must be at least 2*p+2 for COBYLA")
    return args


def main(argv=None):
    args = parse_args(argv)
    steps = build_plan(args)
    limits = {
        platform: sum(step.job_limit(args.maxiter) for step in steps if step.simulate == simulate)
        for platform, simulate in (("simulation_sampler_jobs", True), ("hardware_jobs", False))
    }
    hardware_shots = sum(step.job_limit(args.maxiter) * step.shots for step in steps if not step.simulate)
    print(f"Sizes: simulation 10/12/16/20; hardware 10/12/16/20/30/40; p={args.p}")
    print(f"Shot counts: {args.shots}; training at {args.shots[0]}; repetitions={args.repetitions}")
    print(f"Fresh campaign limits for mode {args.mode}: {json.dumps(limits)}")
    print(f"Maximum hardware shots: {hardware_shots:,}", flush=True)
    if args.dry_run:
        for step in steps:
            print(shlex.join(command_for(step, args)))
        print("DRY RUN: no circuits executed and no IBM connection made.")
        return
    if args.mode != "simulate" and (not args.crn or not args.crn.startswith("crn:")):
        raise ValueError("Set IBM_QUANTUM_CRN or pass --crn with the assigned class CRN")
    if args.mode != "simulate" and not args.job_tag.strip():
        raise ValueError("Hardware requires a nonempty project --job-tag")
    preflight(steps, args)
    # Check all existing output folders before launching any new jobs.
    completed = {step.output for step in steps if is_complete(step, args)}
    remaining_jobs = sum(step.job_limit(args.maxiter) for step in steps
                         if not step.simulate and step.output not in completed)
    print(f"Remaining hardware jobs: at most {remaining_jobs} (completed runs are skipped)", flush=True)
    for step in steps:
        if step.output in completed:
            print(f"SKIP complete: {step.output}", flush=True)
            continue
        print(f"RUN: {shlex.join(command_for(step, args))}", flush=True)
        subprocess.run(command_for(step, args), check=True)
    print(f"Results: {args.output_root.resolve()}", flush=True)
    print(f"Analyze: {shlex.join([sys.executable, str(REPO / 'QAOA' / 'analyze.py'), str(args.output_root.resolve())])}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"Sweep stopped: {error}", file=sys.stderr)
        sys.exit(1)
