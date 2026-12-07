# QCOG Capstone: recursive QAOA for zero-field Ising models

## Setup
Python 3.11 recommended. Create a virtual environment (`python -m venv .venv`), activate (`source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\Activate.ps1` in PowerShell), then `python -m pip install -r requirements.txt` and `python -m pip check`. Never commit credentials or the virtual environment.

For the existing Conda environment (Python 3.12), run `conda activate QAOA_MCDP` and install from this directory with `python -s -m pip install -r requirements.txt`. The `-s` flag excludes user-wide packages so an incomplete installation outside the Conda environment cannot satisfy dependencies. Set `conda env config vars set -n QAOA_MCDP PYTHONNOUSERSITE=1`, then deactivate and reactivate the environment to exclude those packages during ordinary Python runs too. PyTorch's pip package is named `torch`. Verify with `python -c "import torch; print(torch.__version__, torch.__file__)"` and `python -m pip check`.

Use `requirements.txt` to resolve dependencies for a different Python version; `requirements-lock.txt` records the installed versions for this environment. Regenerate it with `python -s -m pip list --format=freeze --exclude pip > requirements-lock.txt` after dependency changes. This records version pins instead of Conda build-machine paths that `pip freeze` can emit. The repository-root lock file includes this lock so both installation entry points use the same versions.

## Objective and design
Minimize E = sum over unique edges J_ij s_i s_j, s_i in {-1,+1}. Verify MCPG's sign and scaling before comparing. Input is one-based weighted edge list, header n m. No external fields. QAOA depth p=1 only. Analytical pair correlations tune beta and gamma by coarse seeds and local COBYLA, not guaranteed globally optimal. Only current nonzero edges are considered for elimination. Each round selects up to batch disjoint pairs by absolute correlation; sign imposes equality or opposition. Contract edges, preserve constant energy offset, solve remaining core by enumeration, reverse constraints. All-zero residual is solved directly. The batched method is a heuristic variant; batch=1 is the single-elimination reference.

## Run locally
```
python generate_cases.py
python -m pytest -q
python rqaoa.py data/10x10_uniform_seed1.txt --batch 1 --output results/single100.json
python rqaoa.py data/10x10_uniform_seed1.txt --batch 5 --output results/batch100.json
python rqaoa.py data/2x5_crop_seed1.txt --cutoff 6 --mode aer --shots 1024 --output results/aer10.json
python rqaoa.py data/4x5_crop_seed1.txt --cutoff 6 --mode aer --shots 1024 --output results/aer20.json
```
Use cutoff 6 for matched small-to-large experiments; 12 for a separate 100-spin acceleration study. A cutoff >= initial n bypasses quantum computation. `--budget` controls local optimizer evaluations (plus coarse seed evaluations). `--seed` sets simulator and transpiler seeds. Use batch 1, 3, 5 and compare; shots 256, 1024, 4096; repeat seeds. Avoid Aer statevector runs above 20 spins. Analytical runs do not represent QPU experiments.

## Hardware (requires RPI access)

For the sequential CCI sweep across six sizes and six batch/shot settings, see
[EXPERIMENTS.md](EXPERIMENTS.md). Start with `bash RQAOA/run_experiments.sh --dry-run`.
The launcher saves per-run logs and results and updates a Markdown summary table.

Set environment variables IBM_QUANTUM_INSTANCE (assigned CRN), IBM_QUANTUM_BACKEND (actual authorized device), IBM_QUANTUM_JOB_TAG (consistent team tag). Configure your account securely using QiskitRuntimeService.save_account with your assigned credentials locally, never commit token. Confirm quota and backend before submission. Example after configuration:
```
python rqaoa.py data/5x8_crop_seed1.txt --mode hardware --cutoff 6 --batch 5 --shots 1024 --output results/hw40.json
python rqaoa.py data/10x10_uniform_seed1.txt --mode hardware --quantum-rounds 1 --batch 5 --cutoff 12 --output results/hybrid100.json
```
Omit --quantum-rounds for all rounds on hardware (one job per nontrivial round). The second example is hardware-assisted, not full hardware RQAOA. Start with a 10-qubit pilot; no hardware jobs have been submitted or validated. Confirm the actual backend supports 100 active logical qubits and inspect routing overhead. Use the same tag across jobs. Each result includes job IDs, counts, circuit metrics and available job metrics. Partial output is overwritten after each completed round; it is not a resume mechanism. Hardware job IDs are also printed and appended to an output-adjacent `.jobs.jsonl` ledger immediately after submission, before waiting for results. Backend-wide transpiled width is not active qubit count; logical size is reported separately. Extract queue and QPU usage from returned metrics when available, not from submit-to-result time alone. CPU time is process CPU; peak RSS units depend on OS (Linux KiB, macOS bytes, unavailable on Windows). No GPU used by analytical code. Record UTC dates and hardware calibration separately if unavailable in metrics.

## Dataset generation
`generate_cases.py` extracts top-left induced rectangles from the original 10x10 instance, preserving original weights and renumbering from 1. These are matched nested-ish subinstances, not independently sampled disorder realizations. For multiple trials use independent original datasets or different crop origins. Do not treat crops as statistically independent. Both algorithms must use exactly the same files.

## Results and remaining work
Bundled analytical results are actual local runs, not hardware measurements. Full standard QAOA baseline, MCPG adapter, plotting, timing repetitions, hardware access validation and final reporting remain to be completed. Compare original energy, exact gap where available, normalized energy per edge, wall time, CPU time, peak memory, shots and jobs. Avoid approximation ratios on signed energies. The exact residual optimum is not a certificate of global optimality. Analytical tuning on every round is a classical cost and must be included in timing. Qiskit paths were not tested in the authoring environment; tests validate analytical formulas and contraction independently with NumPy.
