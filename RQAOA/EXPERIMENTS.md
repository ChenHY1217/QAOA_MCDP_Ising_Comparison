# Sequential RQAOA experiments on CCI

The Bash launcher runs the Python driver using the active environment. It runs
one solver process at a time and writes `summary.md` after every experiment.
No IBM jobs are submitted by `--dry-run` or `--summarize-only`.

The default grid in `experiment_grid.json` is:

| Parameter | Values |
| --- | --- |
| Qubit counts | 10, 12, 16, 20, 30, 40 |
| Modes | analytic, aer, hardware |
| Batch sizes | 1, 5 |
| Shots per sampled round | 256, 1024, 4096 |
| Exact-solve cutoff | 6 |
| Optimizer budget | 80 |
| Seed | 42 |
| Aer maximum | 20 qubits |
| Hardware sizes | 30, 40 qubits only |

Each size has six batch/shot settings. The 108 planned entries include 12
explicit skips for Aer at 30 and 40 qubits and 24 skips for hardware at
10, 12, 16, and 20 qubits, so **72 experiments execute**:
36 analytic, 24 Aer, and 12 hardware. Hardware runs use the QPU in every
recursive round. Analytic runs do not use shots; repeating their three shot
settings gives duplicate deterministic algorithm configurations, not independent
quality trials. Modes run in the grid's order for each instance, and settings
run in listed order within each mode. All modes use identical instance files.

## Start the sweep

Run these commands from the repository root on CCI after activating the Python
environment with the RQAOA dependencies installed. Configure your saved IBM
account on CCI as well; credentials stored on your laptop are not automatically
available on the server.

```bash
export IBM_QUANTUM_INSTANCE='your-assigned-instance-CRN'
export IBM_QUANTUM_BACKEND='your-authorized-backend'
export IBM_QUANTUM_JOB_TAG='qcog-capstone-rqaoa'

# Optional if your environment uses "python" rather than "python3":
export PYTHON=python

# Inspect the entire plan without running any solver or contacting IBM.
bash RQAOA/run_experiments.sh --dry-run

# Choose a new directory for this sweep. Do not reuse an old sweep directory.
mkdir -p RQAOA/results/cci_sweep
nohup bash RQAOA/run_experiments.sh \
  --output-dir RQAOA/results/cci_sweep \
  > RQAOA/results/cci_sweep/driver.log 2>&1 < /dev/null &
echo "Driver PID: $!"
```

You can disconnect SSH after starting the detached process. The controller
continues on CCI and submits subsequent hardware rounds as results arrive.
If your CCI allocation requires a scheduler such as Slurm, run the launcher
inside an allocated compute job using your site's account, partition, and time
limits. `nohup` does not extend a scheduler allocation or override site policies.

To run only local modes, use `--modes analytic aer`; for a hardware-only sweep,
use `--modes hardware` and a separate output directory; the hardware size filter
still applies. `hardware_qubit_sizes` selects allowed hardware sizes in the grid.
Edit a copy of
`experiment_grid.json` to customize the grid and pass `--config path/to/grid.json`.
Instance paths are relative to the configuration file's directory, or absolute.
The Bash launcher works from any directory; relative CLI output paths are
relative to your current shell directory.

## Retrieve results

```bash
tail -f RQAOA/results/cci_sweep/driver.log
cat RQAOA/results/cci_sweep/summary.md
```

The output directory contains:

- `summary.md`: main energy/runtime table, timing breakdown, estimates, and errors/skips.
- `manifest.json`: commands, input hashes, timestamps, process elapsed times, and run status.
- `runs/*.json`: complete solver outputs or partial solver progress.
- `runs/*.jobs.jsonl`: hardware job IDs, saved immediately after submission.
- `logs/*.log`: individual solver logs, including tracebacks on failure.

The report links to each run's JSON, log, and job ledger when available. It shows
energy, energy per original edge, solver wall and CPU times, round count,
compilation/setup time, submission-to-result time, and available IBM QPU usage.
Queueing remains part of submission-to-result time; that field is not QPU usage.
The driver returns a nonzero exit status if any runnable experiment failed or
needs review, while continuing to the remaining experiments after a run failure.

Rebuild the report without running experiments or requiring IBM credentials:

```bash
bash RQAOA/run_experiments.sh \
  --output-dir RQAOA/results/cci_sweep --summarize-only
```

## Restart after interruption

```bash
nohup bash RQAOA/run_experiments.sh \
  --output-dir RQAOA/results/cci_sweep --resume \
  >> RQAOA/results/cci_sweep/driver.log 2>&1 < /dev/null &
```

`--resume` reuses complete, matching results and reruns incomplete local solves.
It rejects changed grids, input contents, or hardware backends. It does not
restore the state of an individual partially completed RQAOA solve. Incomplete
hardware attempts are marked `needs_review` and skipped to avoid automatically
submitting their jobs again. Inspect their logs and job ledgers first. You can
retrieve an existing job using your saved account and instance:

```python
import os
from qiskit_ibm_runtime import QiskitRuntimeService

service = QiskitRuntimeService(instance=os.environ["IBM_QUANTUM_INSTANCE"])
job = service.job("job-id-from-the-ledger")
print(job.status())
# Blocks until completion if the job is still running:
result = job.result()
```

Retrieving a round's job does not itself finish the remaining recursive solve.
To intentionally restart incomplete hardware experiments from their beginning,
add `--retry-incomplete-hardware` to the `--resume` command. This can submit
duplicate jobs and consume additional quota. Completed experiments remain reused.

A lock directory prevents simultaneous drivers from using the same output.
A forcibly killed driver may leave `.sweep-lock` behind. Only after confirming
no driver is using that directory, remove the empty lock with
`rmdir RQAOA/results/cci_sweep/.sweep-lock` and resume.

## Estimated duration

Budget approximately **210 hardware jobs and 0.38 million shots** for the default
grid, with hardware restricted to 30 and 40 qubits. Batch-1 runs need up to
24 and 34 rounds for those sizes; saved batch-5 analytic runs used 5 and 7 rounds.
Applying those round counts to all three shot settings gives 210 hardware jobs
and 376,320 shots.
Hardware measurements can select different contractions, so this is an estimate.

| Assumed average submission-to-result time per job | Approximate hardware total |
| ---: | ---: |
| 1 minute | 3.5 hours |
| 5 minutes | 17.5 hours |
| 15 minutes | 52.5 hours / 2.2 days |

Add local compilation, classical optimization, interpreter startup, and the Aer
runs to those totals. Existing batch-5 analytic solves took about 0.09–0.24 seconds
each on their original machine, so those measurements suggest local analytic
work will be a small fraction of a hardware sweep taking hours. Aer has not been
benchmarked for this grid on CCI. The table is a set of conditional scenarios,
not an IBM queue prediction or an estimate of charged QPU time. Use the first
completed hardware runs' submission-to-result measurements to refine the forecast;
queue conditions and shot counts can change turnaround during the sweep.

## Validation

The orchestration tests use fake solver results and never submit IBM jobs:

```bash
python -m unittest discover -s RQAOA -p test_experiment_sweep.py -v
```
