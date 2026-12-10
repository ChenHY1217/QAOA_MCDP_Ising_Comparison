# Dataset-based QAOA experiments

The Bash entry point is `QAOA/run_experiments.sh`. Run the commands below from
the repository root in **Git Bash** on Windows, or Bash on Linux/macOS.
The script selects the repository's `.venv` automatically. Set `PYTHON` to an
interpreter path to override that selection.

## Environment

Windows / Git Bash:

```bash
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r QAOA/requirements.txt
```

Linux/macOS:

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r QAOA/requirements.txt
```

The code was checked with Python 3.14, Qiskit 2.6.3, qiskit-ibm-runtime 0.52.1,
NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2, and psutil 7.2.2 on Windows.
These checks used mocked sampler results; the capstone experiments were not run.
Each real run records the installed package versions in `run.json`.
To freeze the environment used for your report, run the appropriate interpreter's
`-m pip freeze` and save its output alongside your submitted results.

## Experiment design

Every instance is loaded from `dataset/data`, with its original weights and
one-based node IDs. The loader converts IDs to zero-based qubit indices.
It does not regenerate random couplings or load the much larger EA files.

| Qubits | Dataset file | Simulation | Hardware |
| ---: | --- | :---: | :---: |
| 10 | `2x5_crop_seed1.txt` | Yes | Yes |
| 12 | `3x4_crop_seed1.txt` | Yes | Yes |
| 16 | `4x4_crop_seed1.txt` | Yes | Yes |
| 20 | `4x5_crop_seed1.txt` | Yes | Yes |
| 30 | `5x6_crop_seed1.txt` | No | Yes |
| 40 | `5x8_crop_seed1.txt` | No | Yes |

Defaults: `p=1`, two shot counts **1024 and 4096**, COBYLA budget **20 objective
evaluations**, one independent fixed-parameter evaluation per shot count.
The first shot count is used for training.

1. Train each 10/12/16/20-qubit instance once using the ideal sampled simulator
   at 1024 shots. Save the optimized gamma/beta parameters.
2. Evaluate those saved parameters at both 1024 and 4096 shots in simulation.
3. Evaluate the **same saved parameters and instances** at both shot counts on
   RPI hardware for 10/12/16/20 qubits. This is the controlled simulation/hardware
   comparison; these hardware runs do not retrain.
4. Train the 30- and 40-qubit instances on hardware at 1024 shots, then evaluate
   each saved parameter vector at both shot counts.

Within a size, both shot counts always use the same parameter vector. Training
measurements are kept separate from these fresh evaluations. Evaluation is one
sampler job per shot count; training submits one job per objective evaluation.

All spins must participate in a nonzero interaction. The 40-qubit computation
therefore has 40 participating problem qubits, regardless of extra idle wires
introduced by transpilation to a larger processor.

## Commands

Preview **without executing circuits or connecting to IBM**:

```bash
bash QAOA/run_experiments.sh all --dry-run
```

Run only the 10–20-qubit simulation requirement:

```bash
bash QAOA/run_experiments.sh simulate
```

For hardware, use your class-assigned CRN and an existing saved IBM account,
or provide its API key through `IBM_QUANTUM_TOKEN`. Tokens are never written to
experiment settings or passed as command-line arguments. If needed, enter the
token without putting it into shell history:

```bash
export IBM_QUANTUM_CRN='crn:YOUR_CLASS_ASSIGNED_CRN'
read -r -s -p 'IBM API key: ' IBM_QUANTUM_TOKEN
printf '\n'
export IBM_QUANTUM_TOKEN
```

After simulation completes, run the 10–40-qubit hardware requirement:

```bash
bash QAOA/run_experiments.sh hardware
```

Or run simulation followed by hardware in one invocation:

```bash
bash QAOA/run_experiments.sh all
```

The default backend is `ibm_rensselaer`. The consistent project job tag is
`qaoa-ising-capstone-2026`; include this tag in the report. Override the backend,
CRN, or saved account explicitly if needed:

```bash
bash QAOA/run_experiments.sh hardware --backend ibm_rensselaer --account YOUR_SAVED_ACCOUNT
```

The hardware-only command validates all four simulation parameter dependencies
before submitting any hardware job. Completed runs with identical settings and
unchanged input/parameter fingerprints are skipped. Incomplete or mismatched
outputs stop the sweep; it does not automatically resubmit failed jobs. Use a
fresh `--output-root` for an intentionally new campaign or changed settings.

JSON saves retry short-lived file-access errors before stopping. If Windows
still reports access denied, a sync client or another process may be holding a
file open. The last completed destination and any temporary JSON are retained.
For a failed **simulation** run, preserve its folder under a different name and
rerun the original simulation command: matching completed sizes are skipped,
while that failed run starts again. The optimizer's internal state is not saved,
so this restarts its training rather than continuing at the next evaluation.
For hardware, inspect saved job IDs and retrieve existing results before deciding
whether to repeat a run; do not discard the partial job records.

To change settings, preview the resulting job budget first:

```bash
bash QAOA/run_experiments.sh all --shots 1024 4096 --maxiter 30 --repetitions 3 --output-root QAOA/results/repeated --dry-run
```

`--repetitions` repeats fixed-parameter evaluations, not optimizer training.
`--sampler-seed` is separate from the dataset's fixed instance seed (1).
The simulator advances its random generator between training evaluations.
Hardware sampling is stochastic; the recorded sampler seed does not control it.

## Hardware job budget

For a fresh default campaign:

| Purpose | Hardware jobs | Hardware shots |
| --- | ---: | ---: |
| Replay 10/12/16/20 qubits at two shot counts | 8 | 20,480 |
| Train 30 and 40 qubits, at most 20 evaluations each | At most 40 | At most 40,960 |
| Evaluate 30 and 40 qubits at two shot counts | 4 | 10,240 |
| **Total** | **At most 52** | **At most 71,680** |

The general bound is `2 * maxiter + 6 * 2 * repetitions` hardware jobs.
Early optimizer termination can reduce the training jobs. There are no automatic
retries or hidden final evaluations. A fresh simulation campaign uses at most
88 local sampler jobs and submits **zero** IBM jobs.

## Saved results and analysis

The default destination is `QAOA/results/capstone`. Platform and size directories
contain separate `train_s1024`, `evaluate_s1024_r1`, and `evaluate_s4096_r1` runs.
Each run saves:

- `instance.json`: exact Hamiltonian and its fingerprint.
- `parameters.json`: gamma/beta vectors, depth, and matching instance fingerprint.
- `run.json`: settings, UTC dates, backend, versions, layout, circuit resources,
  optimizer status, local CPU/wall time, sampled process memory, and job IDs.
- `logical_circuit.qpy` and `executed_circuit.qpy`: circuits before and after
  hardware transpilation (identical logical circuits for ideal simulation).
- `jobs/0001.json`, etc.: submission ID saved before waiting, raw measurement
  counts, result metadata, and available IBM timing/usage metrics.
- `qaoa_convergence.csv`, `qaoa_convergence.png`, `qaoa_loss.png`: training or
  fixed-evaluation energies, standard errors, timings, and job IDs.

Analyze already saved results without executing circuits:

```bash
# Git Bash on Windows:
./.venv/Scripts/python.exe QAOA/analyze.py QAOA/results/capstone

# Linux/macOS:
./.venv/bin/python QAOA/analyze.py QAOA/results/capstone
```

This writes `analysis/summary.csv`, `shot_scaling.png`, `circuit_scaling.png`,
`classical_resources.png`, `time_to_best.csv`, and `time_to_best.png`.
The summary includes job IDs and available timing measurements; each raw job
JSON retains the full returned metrics.

The time-to-best table adds `best_energy_evaluation`, `time_to_best_seconds`,
`shots_to_best`, and `best_energy_job_id`. It finds the lowest `best_so_far` in
each completed run and takes the **first** row attaining it, using that row's
`elapsed_time`. Repeated occurrences of the same best energy do not move the
reported discovery time later. Existing saved results are sufficient; no new
circuit executions are needed.

`time_to_best.png` plots qubit count against time to best sampled energy, with
separate panels for training and fixed-parameter evaluation. Series distinguish
simulation/hardware, depth, and shots per job; repeated runs appear as individual
points. The y-axis is logarithmic when all times in that panel are positive.
Time begins after circuit construction/transpilation and includes waiting for
hardware and result processing. It has batch resolution, not per-shot resolution.
Evaluation-only runs have one batch and exclude upstream parameter-training time.
This measures each run's own best observed energy within its budget, not time to
a shared target energy or a proven ground state. Failed/running runs are skipped.

For an interrupted hardware job, retrieve its existing result rather than
submitting it again. In Python, with your account already configured:

```python
import os
from qiskit_ibm_runtime import QiskitRuntimeService

service = QiskitRuntimeService(instance=os.environ["IBM_QUANTUM_CRN"])
job = service.job("JOB_ID_FROM_THE_SAVED_JOB_JSON")
counts = job.result()[0].data.meas.get_counts()
metrics = job.metrics()
```

This retrieval does not submit a job. The sweep does not resume an interrupted
optimizer automatically; preserve the partial run and its IDs for analysis.

## Interpretation and limits

Energy is `sum(J_ij * z_i * z_j)` with each edge counted once. Lower is better.
The shot plot reports mean energy divided by `sum(abs(J))`; error bars are
sample standard errors, conditional on the fixed parameters. Best sampled
energy is reported separately and should not be mistaken for the mean.

Default data provide one seed-1 instance per size and one evaluation per shot
count. Sampling error bars do not measure optimizer variability, variation over
instances, or hardware drift. Twenty evaluations are a budget, not a guarantee
of convergence. Larger hardware-only runs are not evidence of quantum advantage.

Memory is maximum RSS observed at 20 ms intervals and can miss brief peaks.
Local CPU time includes imports, local simulation, classical processing, and
plotting. Wall time also includes remote waiting. Created-to-running latency
includes queueing **and service preparation**, and is labeled accordingly.
IBM quantum usage is reported QPU lock time, not pure gate execution time.
Missing remote measurements remain null; GPU use is explicitly false.
Hardware compilation uses optimization level 3 and the recorded transpiler seed.
Logical RZZ counts and hardware-native gate counts must be interpreted in their
respective bases. Simulation uses the ideal logical circuit without hardware
noise or routing; matching hardware runs save their physical layout and gates.

## Offline checks

Install `QAOA/requirements-dev.txt` and run:

```bash
python -m pytest QAOA/tests -p no:cacheprovider
bash -n QAOA/run_experiments.sh
```

The tests replace sampler execution with mock counts. They check dataset
parsing, bit ordering, uncertainty, parameter matching, job budgets, preflight,
metadata, and interrupted-job persistence without executing quantum circuits or
connecting to IBM.
