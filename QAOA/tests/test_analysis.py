"""Timing extraction tests use saved-style rows, with no circuit execution."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze import best_energy_timing


def history_row(iteration, best, elapsed, shots=1024):
    return {"iteration": str(iteration), "best_so_far": str(best), "elapsed_time": str(elapsed),
            "shots": str(shots), "job_id": f"saved-job-{iteration}"}


def test_first_attainment_is_used_instead_of_last_row():
    history = [history_row(1, -2, 1), history_row(2, -5, 3),
               history_row(3, -5, 6), history_row(4, -5, 9)]
    assert best_energy_timing(history) == {
        "best_energy_evaluation": 2, "time_to_best_seconds": 3.0,
        "shots_to_best": 2048, "best_energy_job_id": "saved-job-2",
    }


def test_a_later_improvement_replaces_the_previous_record():
    history = [history_row(1, -2, 1, 256), history_row(2, -2, 3, 1024), history_row(3, -6, 7, 4096)]
    timing = best_energy_timing(history)
    assert timing["best_energy_evaluation"] == 3
    assert timing["time_to_best_seconds"] == 7
    assert timing["shots_to_best"] == 5376


def test_single_evaluation_and_zero_time_are_supported():
    timing = best_energy_timing([history_row(1, -5, 0, 4096)])
    assert timing["best_energy_evaluation"] == 1
    assert timing["time_to_best_seconds"] == 0
    assert timing["shots_to_best"] == 4096


@pytest.mark.parametrize("history", [[], [history_row(1, float("nan"), 1)],
                                    [history_row(1, -5, -1)], [history_row(1, -5, float("inf"))]])
def test_invalid_timing_data_is_not_plotted_as_a_measurement(history):
    with pytest.raises(ValueError):
        best_energy_timing(history)
