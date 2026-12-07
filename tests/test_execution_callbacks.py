import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest

from core.data_generator import generate_dataset
from core.execution import run
from core.kmeans import kmeans
from core.montecarlo import build_montecarlo_job, run_sequential as mc_sequential
from core.sequential import run_sequential

KEYS = ("mean_return", "loss_probability", "var", "worst_case_mean")
MODES = [("sequential", "dynamic"), ("multiprocessing", "dynamic"),
         ("multiprocessing", "static"), ("distributed", "dynamic")]


def _sleepy(task):
    time.sleep(0.3)
    return task


def _count(partials):
    return len(partials)


# ------------------------------------------------------------- run()
@pytest.mark.parametrize("mode, scheduling", MODES)
def test_callbacks_in_every_mode(mode, scheduling):
    tasks, fn, combine = build_montecarlo_job(400_000, chunk_size=50_000)
    expected = mc_sequential(400_000, chunk_size=50_000)
    records, progress = [], []
    result, final = run(tasks, fn, combine, mode, 2, scheduling,
                        task_callback=records.append,
                        progress_callback=progress.append)
    for key in KEYS:                       # callbacks do not change the result
        assert result[key] == expected[key]
    assert sorted(r["task_id"] for r in records) == list(range(len(tasks)))
    assert len(final) == len(tasks)
    assert progress == sorted(progress)
    assert progress[-1] == 100.0
    # worker ids are already 0..n-1 when the callback gets the record
    assert all(isinstance(r["worker_id"], int) and 0 <= r["worker_id"] < 2
               for r in records)


@pytest.mark.parametrize("mode, scheduling", [("sequential", "dynamic"),
                                              ("multiprocessing", "dynamic"),
                                              ("multiprocessing", "static")])
def test_stop_in_every_mode(mode, scheduling):
    started = time.time()
    seen = []
    result, records = run(list(range(12)), _sleepy, _count, mode, 2,
                          scheduling, task_callback=seen.append,
                          should_stop=lambda: len(seen) >= 1)
    assert result is None                  # None means "stopped"
    assert 1 <= len(records) < 12
    # Windows spawns worker processes slowly; stay below the full sequential time (3.6 s)
    assert time.time() - started < 3.0


def test_no_callbacks_still_works():
    tasks, fn, combine = build_montecarlo_job(100_000, chunk_size=50_000)
    for mode in ("sequential", "multiprocessing"):
        result, records = run(tasks, fn, combine, mode, 2)
        assert result["n_simulations"] == 100_000
        assert len(records) == len(tasks)


# ---------------------------------------------------- K-Means sequential
def _data(n=50_003):
    X, _, _ = generate_dataset(n_samples=n, n_clusters=3, random_state=42)
    return X


def test_plain_sequential_is_unchanged():
    X = _data()
    expected = kmeans(X, k=3, random_state=42)
    out = run_sequential(X, k=3, random_state=42)
    assert np.allclose(out["centers"], expected["centers"])
    assert out["n_iter"] == expected["n_iter"]
    assert out["task_records"] == []
    assert out["stopped"] is False


def test_sequential_through_run_matches_kmeans():
    X = _data()
    expected = kmeans(X, k=3, random_state=42)
    seen, progress = [], []
    out = run_sequential(X, k=3, random_state=42, chunk_size=10_000,
                         task_callback=seen.append,
                         progress_callback=progress.append)
    assert np.allclose(out["centers"], expected["centers"])
    assert out["n_iter"] == expected["n_iter"]
    assert out["converged"] and not out["stopped"]
    assert progress[-1] == 100.0

    records = out["task_records"]
    assert len(seen) == len(records) == out["n_iter"] * out["n_tasks_per_iteration"]
    for r in records:
        assert {"iteration", "n_points", "worker_id", "start_time",
                "end_time", "status"} <= set(r)
        assert r["worker_id"] == 0
    for it in range(out["n_iter"]):
        points = sum(r["n_points"] for r in records if r["iteration"] == it)
        assert points == len(X)            # every point once per iteration
    # times run from the start of the whole run
    first = [r["start_time"] for r in records if r["iteration"] == 0]
    last = [r["start_time"] for r in records
            if r["iteration"] == out["n_iter"] - 1]
    assert min(last) >= max(first)


def test_sequential_only_a_callback_uses_default_chunks():
    X = _data(25_000)
    seen = []
    out = run_sequential(X, k=3, random_state=42, task_callback=seen.append)
    assert out["chunk_size"] == 10_000
    assert out["n_tasks_per_iteration"] == 3


def test_sequential_stop():
    X = _data(50_000)
    seen = []
    out = run_sequential(X, k=3, random_state=42, chunk_size=10_000,
                         task_callback=seen.append,
                         should_stop=lambda: len(seen) >= 3)
    assert out["stopped"]
    assert out["n_iter"] < 5
    assert len(seen) < 10 * 5


def test_sequential_bad_arguments():
    X = _data(1_000)
    with pytest.raises(ValueError):
        run_sequential(X, k=3, chunk_size=0)
    with pytest.raises(ValueError):
        run_sequential(X, k=0, chunk_size=100)