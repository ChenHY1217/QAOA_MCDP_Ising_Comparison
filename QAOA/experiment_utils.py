"""Persistence and resource measurements shared by the capstone experiments."""

import hashlib
import json
import math
import os
import threading
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    """Atomically save JSON, tolerating short-lived Windows file locks.

    Keep the last complete destination intact and retain the temporary file if
    replacement ultimately fails. Sync clients and scanners can briefly hold a
    handle that prevents replacement even when the directory is writable.
    """
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    payload = json.dumps(value, indent=2, default=str, allow_nan=False) + "\n"
    temporary_ready = False
    attempts = 10
    for attempt in range(attempts):
        try:
            if not temporary_ready:
                temporary.write_text(payload, encoding="utf-8")
                temporary_ready = True
            os.replace(temporary, path)
            return
        except PermissionError as error:
            if attempt == attempts - 1:
                raise PermissionError(
                    f"Could not save {path} after {attempts} attempts. "
                    f"Check file locks or permissions; any temporary data is retained at {temporary}."
                ) from error
            # Retry access errors only; disk-full, invalid JSON, and other failures
            # should surface immediately rather than being mistaken for a lock.
            time.sleep(min(0.05 * 2**attempt, 1.0))


def instance_fingerprint(n, edges):
    canonical = sorted((min(i, j), max(i, j), float(w)) for i, j, w in edges)
    content = json.dumps({"n": n, "edges": canonical}, separators=(",", ":"))
    return hashlib.sha256(content.encode()).hexdigest()


def read_parameters(path, n, p, fingerprint):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if (data.get("n"), data.get("p"), data.get("instance_sha256")) != (n, p, fingerprint):
        raise ValueError("Parameter file does not match this instance, qubit count, or QAOA depth")
    values = []
    for name in ("gamma", "beta"):
        vector = data.get(name, [])
        if len(vector) != p:
            raise ValueError(f"Parameter file must contain {p} {name} values")
        vector = [float(value) for value in vector]
        if not all(math.isfinite(value) for value in vector):
            raise ValueError("Parameters must be finite")
        values.extend(vector)
    return values


def circuit_resources(circuit):
    return {
        "width_including_idle_physical_qubits": circuit.num_qubits,
        "depth": circuit.depth(),
        "gate_counts": dict(circuit.count_ops()),
        "two_qubit_gate_count": sum(
            len(instruction.qubits) == 2 and instruction.operation.name != "barrier"
            for instruction in circuit.data
        ),
    }


def software_versions():
    versions = {}
    for package in ("qiskit", "qiskit-ibm-runtime", "numpy", "scipy", "matplotlib", "psutil"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


class ResourceMonitor:
    """Sample this process's RSS; report the maximum observed, not system RAM use."""

    def __init__(self):
        import psutil

        self.process = psutil.Process()
        self.peak_rss = self.process.memory_info().rss
        self.wall_start = time.perf_counter()
        self.cpu_start = time.process_time()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()

    def _sample(self):
        while not self.stop_event.wait(0.02):
            self.peak_rss = max(self.peak_rss, self.process.memory_info().rss)

    def finish(self):
        self.stop_event.set()
        self.thread.join()
        self.peak_rss = max(self.peak_rss, self.process.memory_info().rss)
        return {
            "wall_seconds": time.perf_counter() - self.wall_start,
            "process_cpu_seconds": time.process_time() - self.cpu_start,
            "peak_sampled_rss_bytes": self.peak_rss,
            "memory_method": "maximum process RSS sampled every 20 ms; brief peaks may be missed",
            "gpu_used": False,
            "gpu_seconds": None,
        }


def runtime_timings(metrics):
    timestamps = metrics.get("timestamps", {})

    def difference(end, start):
        if not timestamps.get(end) or not timestamps.get(start):
            return None
        try:
            return (
                datetime.fromisoformat(str(timestamps[end]).replace("Z", "+00:00"))
                - datetime.fromisoformat(str(timestamps[start]).replace("Z", "+00:00"))
            ).total_seconds()
        except (TypeError, ValueError):
            return None

    return {
        # This includes service preparation; it is not a pure queue-time measurement.
        "queue_and_service_wait_seconds": difference("running", "created"),
        "remote_running_wall_seconds": difference("finished", "running"),
        # IBM usage is QPU lock time, not the sum of gate durations.
        "qpu_usage_seconds": metrics.get("usage", {}).get("quantum_seconds"),
    }
