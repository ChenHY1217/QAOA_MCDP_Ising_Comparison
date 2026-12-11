# QAOA and MCPG comparison on weighted Ising grids

This repository compares the Quantum Approximate Optimization Algorithm (QAOA)
with Monte Carlo Policy Gradient (MCPG), with and without local search. It
contains the experiment code, six shared Ising instances, saved simulation and
IBM hardware measurements, analysis scripts, and report material.

Repository: <https://github.com/ChenHY1217/QAOA_MCPG_Ising_Comparison>.
Run all commands below from the repository root.

## 1. Code and saved results

| Path | Purpose |
| --- | --- |
| `dataset/data/*_crop_seed1.txt` | Shared weighted instances; header `n m`, then one-based `i j J_ij` edges |
| `QAOA/qaoa.py` | Hadamard initialization, RZZ cost gates, RX mixer, and measurements |
| `QAOA/main.py` | Single-instance execution, COBYLA, transpilation, job persistence, and resource monitoring |
| `QAOA/experiment_sweep.py` | Cross-platform simulation/hardware campaign planner and runner |
| `QAOA/run_experiments.sh` | Optional Bash wrapper selecting the repository virtual environment |
| `QAOA/ising.py` | Instance loading, bit ordering, energy evaluation, and uncertainty |
| `QAOA/analyze.py` | Tables and figures from existing QAOA results |
| `QAOA/tests/` | Offline tests using mocked sampler results |
| `MCPG/mcpg.py`, `model.py`, `sampling.py`, `dataloader.py` | Classical policy, sampling, local search, and solver |
| `MCPG/run_small.py` | All-six-instance MCPG runner |
| `MCPG/ising_small.yaml`, `ising_small_ls.yaml` | Report configurations without/with one local-search sweep |
| `QAOA/results/cci/` | **Recorded campaign used in the report:** matching simulation and hardware records |
| `QAOA/results/capstone/` | Earlier simulation campaign; also the runner's default destination |
| `MCPG/results/small-isingsmall-100/` | Recorded MCPG results without local search |
| `MCPG/results/small-isingsmall-ls1/` | Recorded MCPG results with local search |
| `comparison_results/` | Saved cross-method energy and timing comparisons |
| `QAOA/export_reproducibility.py` | Export recorded execution settings and all hardware job IDs offline |
| `QAOA/results/cci/reproducibility/hardware_jobs.csv` | Complete inventory of the 52 recorded hardware jobs |
| `report/` | Optional local LaTeX workspace, currently excluded by `.gitignore` and supplied separately |

## 2. Clone and create a Python environment

Use Python **3.12** for this setup. The recorded QAOA campaign used Python
3.12.2 on Linux `ppc64le`; the commands also support a local Windows or Linux
workstation with suitable package wheels.

```text
git clone https://github.com/ChenHY1217/QAOA_MCDP_Ising_Comparison.git QAOA_MCPG_Ising_Comparison
cd QAOA_MCPG_Ising_Comparison
```

For a submitted release, check out the exact commit or release identified in
the report before installing dependencies. A moving `main` branch alone does
not identify the submitted version.

**Windows PowerShell:**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If activation is unavailable, invoke `.\.venv\Scripts\python.exe` wherever the
instructions use `python`. Git Bash users can activate the same Windows
environment with `source .venv/Scripts/activate`.

**Linux/macOS Bash:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

**QAOA and report-analysis dependencies**, in the activated environment:

```text
python -m pip install --upgrade pip
python -m pip install -r QAOA/requirements.txt
```

**MCPG dependencies:** install a PyTorch build appropriate for the machine,
then install the remaining requirements. For a CPU-only Windows/Linux setup:

```text
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r MCPG/requirements.txt
```

On macOS, use `python -m pip install torch` before the second command. For other
architectures or CUDA builds, use the official
[PyTorch installation selector](https://pytorch.org/get-started/locally/).
The code uses PyG's data container and does not require its optional compiled
extensions; see the [PyG installation instructions](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).

Check imports before starting a sweep:

```text
python -c "import qiskit, qiskit_ibm_runtime, numpy, scipy, matplotlib, psutil; print('QAOA imports OK')"
python -c "import torch, torch_geometric, yaml, pandas; print('MCPG imports OK; CUDA available:', torch.cuda.is_available())"
python -m pip check
```

MCPG automatically uses CUDA if available. The report's saved runs used **CPU**.
To force CPU with a CUDA-enabled installation, set `CUDA_VISIBLE_DEVICES=-1`
before launching Python. Choose the command for your shell:

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
```

```bash
export CUDA_VISIBLE_DEVICES=-1
```

Freeze the environment used for a new campaign:

```text
python -m pip freeze > environment-freeze.txt
git rev-parse HEAD
```

Retain that freeze file, operating system/architecture, and final source commit
with the submission. Requirement files specify compatible ranges, rather than
an exact historical environment lock.

### Recorded software and execution settings

These values come from `QAOA/results/cci/**/run.json`, rather than the current
development environment:

| Setting | Recorded value |
| --- | --- |
| Execution date | December 9, 2026 (UTC) |
| Python / host | Python 3.12.2; Linux, `ppc64le` |
| Qiskit / IBM Runtime client | 2.5.2 / 0.49.0 |
| NumPy / SciPy / psutil | 2.5.3 / 1.18.0 / 7.2.2 |
| Matplotlib version | Unavailable in saved version metadata (`null`) |
| Backend / recorded backend version | `ibm_rensselaer` / 2.0.1 |
| Project job tag | `qaoa-ising-capstone-2026` |
| Runtime channel / primitive | `ibm_quantum_platform` / `SamplerV2`, job mode |
| QAOA depth / optimizer | `p=1` / COBYLA, at most 20 objective evaluations |
| Initial angles | All gamma values 0.5; all beta values 0.3 |
| Training / separate evaluation shots | 1,024 / 1,024 and 4,096 |
| Fixed-evaluation repetitions | One per shot count and platform |
| Transpilation | Optimization level 3; seed 42 |
| Sampler seeds | Training 123; separate evaluations 1123 and 1124 |
| Simulation | Ideal `StatevectorSampler`, without hardware routing or noise |
| Hardware options | Explicit shots and job tag; additional execution/mitigation options left `Unset` |
| MCPG | Adam; learning rate 0.25; 100 epochs; 5 chains x 4 repeats; 0 or 1 local-search sweep |

The service defaults behind `Unset` options were not frozen and should not be
reported as explicit settings such as zero repetition delay or disabled
server-side processing. Hardware sampler seeds do not control physical
measurement randomness. MCPG package versions and an RNG seed were not retained
in its metadata; reruns are stochastic and need not reproduce identical energies.

## 3. Reproduce analysis from saved measurements

After installing QAOA dependencies, these commands require **no IBM account,
new hardware jobs, or new quantum simulations**:

```text
python QAOA/analyze.py QAOA/results/cci
python QAOA/export_reproducibility.py
```

The first command refreshes `QAOA/results/cci/analysis/summary.csv`,
`time_to_best.csv`, and the circuit, classical-resource, shot, and time-to-best
plots. The second regenerates the hardware inventory, execution-settings JSON,
and LaTeX job tables from the 52 saved hardware jobs, under
`QAOA/results/cci/reproducibility/`. Both commands work without a `report/` folder.

If the separately supplied local report workspace is present, the optional
command `python report/shot_scaling/prepare_figures.py` validates all 20 separate
evaluation batches against raw counts and saved parameters and generates its
additional comparison figures. It is not required to run the experiment or
the core analysis from a repository checkout.

To regenerate MCPG figures, also install its dependencies:

```text
python MCPG/plot_compare.py --input-dir MCPG/results/small-isingsmall-100
python MCPG/plot_compare.py --input-dir MCPG/results/small-isingsmall-ls1
python plot_comparison.py
```

`plot_comparison.py` has three input-root constants near the top. They currently
point to the recorded MCPG directories and `QAOA/results/cci/hardware`. For a new
campaign, update those constants to its output directories before plotting.
Its current QAOA series uses 1,024-shot evaluation-only runs at 10--20 qubits
and full hardware training runs at 30--40 qubits. This mixed-phase series
describes those saved runs; it is not an equal-budget, end-to-end speed
comparison. The report's matched platform comparison instead uses fresh
fixed-parameter evaluations on both platforms.

Analysis commands write derived plots/CSVs. Original counts and run records
remain the inputs; rerun analysis when intending to refresh derived artifacts.

## 4. Experiment design and input instances

The objective is `E(s) = sum(J_ij * s_i * s_j)`, counting each edge once,
with `s_i` in `{-1,+1}` and zero local field. These are open-boundary grids
with the original real-valued dataset weights, not regenerated +/-1 couplings.

| Grid | Spins / problem qubits | Edges | Input under `dataset/data/` | Simulation | Hardware |
| --- | ---: | ---: | --- | :---: | :---: |
| 2 x 5 | 10 | 13 | `2x5_crop_seed1.txt` | Yes | Yes |
| 3 x 4 | 12 | 17 | `3x4_crop_seed1.txt` | Yes | Yes |
| 4 x 4 | 16 | 24 | `4x4_crop_seed1.txt` | Yes | Yes |
| 4 x 5 | 20 | 31 | `4x5_crop_seed1.txt` | Yes | Yes |
| 5 x 6 | 30 | 49 | `5x6_crop_seed1.txt` | No | Yes |
| 5 x 8 | 40 | 67 | `5x8_crop_seed1.txt` | No | Yes |

Each size has one seed-1 instance. IDs are converted from one-based nodes to
zero-based qubits. All problem qubits participate in nonzero interactions;
idle wires introduced by transpilation do not increase the problem size.

The sweep trains 10/12/16/20-qubit circuits once in ideal simulation, then
evaluates the saved angles at both shot counts in simulation and on hardware.
It trains 30- and 40-qubit circuits on hardware before their two separate final
evaluations. Training counts remain separate from evaluation counts.

## 5. Run a fresh QAOA simulation campaign

Use a new output root to retain recorded report results. These examples use
`QAOA/results/reproduction` consistently across both platforms.

First inspect the full plan. This does not execute circuits, contact IBM, or
require credentials:

```text
python QAOA/experiment_sweep.py all --output-root QAOA/results/reproduction --dry-run
```

An optional smoke run constructs and samples a 10-qubit circuit once:

```text
python QAOA/main.py --instance dataset/data/2x5_crop_seed1.txt --p 1 --shots 32 --simulate --evaluate-only --output-dir QAOA/results/readme_smoke
```

Choose an unused output directory for another smoke run. For the complete
10--20-qubit simulation requirement:

```text
python QAOA/experiment_sweep.py simulate --p 1 --shots 1024 4096 --maxiter 20 --repetitions 1 --seed 42 --sampler-seed 123 --output-root QAOA/results/reproduction
```

This runs at most 88 local sampler jobs and submits zero IBM jobs. The recorded
20-qubit statevector run used about 5.2 GiB of sampled process RSS; allow several
GiB of available RAM and additional headroom. These are sampled ideal
simulations, not Aer or noisy simulations.

## 6. Authenticate and run hardware

Hardware execution requires access to RPI's backend through the class-assigned
CRN. Set it in the shell that will run the sweep:

**PowerShell:**

```powershell
$env:IBM_QUANTUM_CRN = "crn:YOUR_CLASS_ASSIGNED_CRN"
```

**Bash:**

```bash
export IBM_QUANTUM_CRN='crn:YOUR_CLASS_ASSIGNED_CRN'
```

Use an existing IBM saved account, or save a named account once with a hidden
API-key prompt. This stores the account in the IBM client's account file,
outside the repository:

```text
python -c "import os; from getpass import getpass; from qiskit_ibm_runtime import QiskitRuntimeService; QiskitRuntimeService.save_account(channel='ibm_quantum_platform', token=getpass('IBM API key: '), instance=os.environ['IBM_QUANTUM_CRN'], name='qaoa-capstone')"
```

If that name exists, use the existing account or choose a new name. The
[IBM Runtime service documentation](https://quantum.cloud.ibm.com/docs/en/api/qiskit-ibm-runtime/0.49/qiskit-runtime-service)
describes account selection. The runner also accepts an API key through
`IBM_QUANTUM_TOKEN`; keep tokens out of command-line arguments, Git, and reports.

After simulation completes, submit the hardware phase:

```text
python QAOA/experiment_sweep.py hardware --p 1 --shots 1024 4096 --maxiter 20 --repetitions 1 --seed 42 --sampler-seed 123 --output-root QAOA/results/reproduction --backend ibm_rensselaer --job-tag qaoa-ising-capstone-2026 --account qaoa-capstone
```

Use the same settings and output root as simulation. The runner checks all four
simulation parameter dependencies before submitting any job. To execute both
phases in order, use `all` instead of `hardware` with the same arguments.
These commands submit real hardware jobs through the account.

For a fresh default campaign:

| Hardware work | Jobs | Shots |
| --- | ---: | ---: |
| Evaluate 10/12/16/20 qubits at both shot counts | 8 | 20,480 |
| Train 30 and 40 qubits at 1,024 shots | At most 40 | At most 40,960 |
| Evaluate 30 and 40 qubits at both shot counts | 4 | 10,240 |
| **Total** | **At most 52** | **At most 71,680** |

The recorded campaign used all 52 jobs and 71,680 shots. Its 14 hardware run
directories comprise 12 separate evaluations and two 20-job training runs.
`--repetitions` repeats evaluations, not training. The first `--shots` value
is the training count. Preview other settings and budgets before running:

```text
python QAOA/experiment_sweep.py all --p 2 --maxiter 50 --shots 1024 4096 --repetitions 3 --output-root QAOA/results/depth2 --dry-run
```

The optional Git Bash/Linux wrapper accepts the same arguments:

```bash
bash QAOA/run_experiments.sh all --output-root QAOA/results/reproduction --dry-run
```

### Completed, interrupted, or mismatched output

The sweep skips a completed run only when its settings, invocation paths,
instance fingerprint, and parameter fingerprint match. Moved historical folders
may not match their original absolute invocation paths; use analysis to inspect
them and a fresh output root for a rerun. Incomplete or changed outputs stop the
sweep instead of being overwritten.

Job IDs are saved before waiting. For interrupted hardware work, inspect and
retrieve those jobs before deciding whether to submit new work. The optimizer's
internal state is not checkpointed, so retrieval does not resume COBYLA at its
next iteration. Reaching the 20-evaluation budget completes the experiment but
is not evidence of optimizer convergence.

Transient JSON file-access errors are retried. If Windows/OneDrive still holds
a file open, preserve partial output and temporary JSON, resolve the lock, and
use a fresh destination for an intentionally restarted run.

## 7. Run MCPG on the same six instances

Install MCPG dependencies first. Explicitly supply `--data-dir`; the helper's
legacy default does not point to `dataset/data` in this repository.

**Without local search:**

```text
python MCPG/run_small.py --data-dir dataset/data --config MCPG/ising_small.yaml --output-dir MCPG/results/reproduction-no-ls
```

**With one local-search sweep:**

```text
python MCPG/run_small.py --data-dir dataset/data --config MCPG/ising_small_ls.yaml --output-dir MCPG/results/reproduction-ls1
```

Both use 100 epochs, initial learning rate 0.25, regularization weight 0,
sampling every epoch, reset interval 80, and 5 chains x 4 repeats. Their only
configuration difference is `num_ls=0` versus `num_ls=1`. MCPG uses Adam and
records its CPU/CUDA device. Use fresh output directories: unlike the QAOA
runner, the MCPG entry point can overwrite existing CSV and metadata files.

To run only the 40-spin instance:

```text
python MCPG/mcpg.py MCPG/ising_small_ls.yaml dataset/data/5x8_crop_seed1.txt --output-dir MCPG/results/reproduction-40-ls1
```

Each output has `mcpg_convergence.csv` with epoch, solver time, and best-so-far
energy, plus `mcpg_metadata.json` with configuration, device, data-load time,
solver wall time, and best energy. CPU time, peak memory, package versions,
and the final spin configuration are not saved by this entry point.

## 8. Result retrieval, saved evidence, and interpretation

Each completed QAOA run saves:

- `instance.json`: exact weighted Hamiltonian and fingerprint.
- `parameters.json`: selected angles, depth, and instance fingerprint.
- `run.json`: configuration, UTC dates, versions, backend, compilation settings,
  layout, circuit resources, optimizer status, local resources, and job IDs.
- `logical_circuit.qpy`, `executed_circuit.qpy`: circuits before/after compilation;
  the simulator executes the logical circuit directly.
- `jobs/0001.json`, etc.: job ID, requested shots, raw counts, result metadata,
  available service timing, and submission/completion dates.
- `qaoa_convergence.csv` and plots: mean/best energies, uncertainty, angles,
  batch timings, and job IDs.

The complete hardware inventory is
[`QAOA/results/cci/reproducibility/hardware_jobs.csv`](QAOA/results/cci/reproducibility/hardware_jobs.csv).
Its companion settings JSON and LaTeX tables are generated from saved records
and contain no API keys or account credentials. All hardware jobs use
`qaoa-ising-capstone-2026`. Hardware runs were recorded December 9, 2026,
between approximately 20:04 and 20:24 UTC on `ibm_rensselaer`.

To retrieve an existing job with the configured account, run this Python code.
It retrieves results without submitting a circuit:

```python
import os
from qiskit_ibm_runtime import QiskitRuntimeService

service = QiskitRuntimeService(
    channel="ibm_quantum_platform",
    instance=os.environ["IBM_QUANTUM_CRN"],
    name="qaoa-capstone",
)
job = service.job("dccr8oco4aoc73fgid1g")  # recorded 10-qubit, 1,024-shot evaluation
counts = job.result()[0].data.meas.get_counts()
metrics = job.metrics()
print("Retrieved shots:", sum(counts.values()))
```

Retrieval requires account access to the original instance; local saved counts
can be analyzed without it. Metrics may include `usage.qpu_charge_time_seconds`
and `circuits_execution_time_ns`; retain raw metrics when documenting them.

Interpret outputs with their measurement boundaries:

- Lower Ising energy is better. Mean and best sampled energy are different
  outcomes. Shot-plot bars are sampling standard errors at fixed angles.
- Normalized energy divides by `sum(abs(J))`; it is not an approximation ratio
  or certified optimality gap. No exact ground-state certificate is supplied.
- Time to best uses the first batch attaining that run's lowest observed energy.
  It starts after setup, has batch resolution, and is not time to a common
  target. Evaluation-only time excludes parameter training.
- Local CPU time accumulates work across threads and can exceed wall time.
  Memory is maximum process RSS sampled every 20 ms; brief peaks can be missed.
- Hardware client CPU/memory excludes the remote QPU/control system.
  Created-to-running latency includes queueing and service preparation.
  QPU charge time and circuit execution time have different accounting
  boundaries; subtracting wait time does not isolate pure QPU work.
- QAOA simulations and recorded MCPG runs use no GPU. MCPG CPU-time and memory
  measurements are unavailable, rather than zero. One instance/training run per
  size does not measure instance or optimizer variability or establish a speedup.

## 9. Offline code checks and a submission revision

```text
python -m pip install -r QAOA/requirements-dev.txt
python -m pytest QAOA/tests -p no:cacheprovider
python QAOA/experiment_sweep.py all --dry-run
```

Tests mock sampler results and check parsing, bit ordering, uncertainty,
parameter/instance matching, budgets, preflight checks, and persistence. They
neither connect to IBM nor establish hardware correctness. A real local simulator
run can be checked with the smoke command in Section 5.

For this documentation update, all 28 QAOA offline tests, QAOA imports,
`pip check`, the full-campaign dry run, the 10-qubit/32-shot local smoke run,
and the 52-job inventory validation passed. The review environment used Python
3.12.16 with Qiskit 2.6.3 and IBM Runtime 0.52.1. In this restricted Windows
environment, the tests needed a writable temporary `LOCALAPPDATA` directory for
Qiskit's plugin cache; normal execution needs a writable user cache as well.
No new IBM jobs were submitted. MCPG was not rerun during this documentation
review because PyTorch/PyG and its other extra dependencies were not installed;
the saved MCPG records are the evidence for its reported runs. A fresh full
dependency installation and TeX compilation were not revalidated here.

This documentation was prepared from base commit
`9a3fae311486cc2e40fad8c72f15a2e1d296367c`. Newly edited README/report files
that are intended for Git must be included in the final submitted commit or release.
The local `report/` workspace is currently ignored; its LaTeX files may instead
be supplied separately with the report. After committing and
publishing the intended submission, record its actual `git rev-parse HEAD` in
the report; the base commit does not contain uncommitted changes. The snippet
`report/reproducibility/code_and_reproducibility.tex` has a marked field for that
revision and a complete job appendix. Preserve third-party attribution in MCPG
source files.
