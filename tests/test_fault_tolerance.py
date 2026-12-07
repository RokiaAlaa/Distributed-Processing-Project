import csv
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest

from core.dask_runner import create_cluster, run_dask
from core.data_generator import generate_dataset
from core.distributed import run_distributed
from core.kmeans import kmeans
from core.montecarlo import build_montecarlo_job, run_sequential
from fault_tolerance.fault_tolerance import (kmeans_scenario,
                                             montecarlo_scenario,
                                             results_match, save_evidence)

KEYS = ("mean_return", "loss_probability", "var", "worst_case_mean")


# ---------------------------------------------------------- dask runner
@pytest.mark.parametrize("scheduling", ["dynamic", "static"])
def test_dask_matches_sequential(scheduling):
    tasks, fn, combine = build_montecarlo_job(400_000, chunk_size=50_000)
    expected = run_sequential(400_000, chunk_size=50_000)
    result, records = run_dask(tasks, fn, combine, n_workers=2,
                               scheduling_type=scheduling)
    # same chunks + same combine order -> exactly equal, not just close
    for key in KEYS:
        assert result[key] == expected[key]
    assert len(records) == len(tasks)


def test_timing_records():
    tasks, fn, combine = build_montecarlo_job(200_000, chunk_size=50_000)
    _, records = run_dask(tasks, fn, combine, n_workers=2)
    fields = {"task_id", "chunk_id", "worker_id", "start_time", "end_time",
              "duration", "status"}
    assert [r["task_id"] for r in records] == list(range(len(tasks)))
    for r in records:
        assert fields <= set(r)
        assert r["start_time"] >= 0              # seconds from run start
        assert r["end_time"] >= r["start_time"]
        assert r["duration"] >= 0
        assert isinstance(r["worker_id"], int)
        assert r["status"] == "completed"


def test_static_spreads_tasks_evenly():
    # 8 tasks pinned round-robin on 2 workers -> 4 each
    tasks, fn, combine = build_montecarlo_job(400_000, chunk_size=50_000)
    _, records = run_dask(tasks, fn, combine, n_workers=2,
                          scheduling_type="static")
    counts = {}
    for r in records:
        counts[r["worker_id"]] = counts.get(r["worker_id"], 0) + 1
    assert sorted(counts.values()) == [4, 4]


def test_bad_arguments():
    tasks, fn, combine = build_montecarlo_job(100_000, chunk_size=50_000)
    with pytest.raises(ValueError):
        run_dask(tasks, fn, combine, scheduling_type="random")
    with pytest.raises(ValueError):
        run_dask(tasks, fn, combine, n_workers=0)
    with pytest.raises(ValueError):
        run_dask([], fn, combine)


# -------------------------------------------------------- results_match
def test_results_match():
    expected = {"a": 1.0, "n": 5, "centers": np.array([[1.0, 2.0]])}
    same = {"a": 1.0 + 1e-12, "n": 5, "centers": np.array([[1.0, 2.0]])}
    assert results_match(same, expected)
    assert not results_match({**same, "n": 6}, expected)
    assert not results_match({**same, "a": 1.1}, expected)
    assert not results_match({**same, "centers": np.array([[1.0, 2.5]])},
                             expected)


def test_needs_two_workers():
    with pytest.raises(ValueError):
        montecarlo_scenario(n_workers=1)


# ------------------------------------------------------- worker failure
def _check_failure(out):
    names = [e["event_type"] for e in out["events"]]
    assert names == ["worker_killed", "failure_detected", "recovered"]
    assert out["events"][-1]["recovery_status"] == "recovered"
    assert out["affected_tasks"]            # the victim really had work
    assert out["correct"]
    assert out["recovered"]
    # nothing was finished by the killed worker after the crash
    assert 0 not in out["rescheduled_on"]
    # no task lost, none counted twice
    ids = sorted(r["task_id"] for r in out["records"])
    assert ids == list(range(len(ids)))


def test_montecarlo_worker_failure():
    out = montecarlo_scenario(n_simulations=1_200_000, chunk_size=100_000,
                              n_workers=3, victim=0)
    _check_failure(out)
    # chunk streams are fixed, so the rerun gives the same numbers
    expected = run_sequential(1_200_000, 100_000)
    for key in KEYS:
        assert out["result"][key] == expected[key]


def test_kmeans_worker_failure():
    out = kmeans_scenario(n_points=100_000, chunk_size=10_000, n_workers=3,
                          victim=0)
    _check_failure(out)
    assert out["result"]["n_points"] == 100_000


def test_save_evidence(tmp_path):
    out = montecarlo_scenario(n_simulations=1_200_000, chunk_size=100_000,
                              n_workers=3)
    paths = save_evidence({"montecarlo": out}, folder=str(tmp_path))
    assert len(paths) == 2 and all(os.path.exists(p) for p in paths)
    with open(paths[1]) as f:
        row = next(csv.DictReader(f))
    assert row["problem"] == "montecarlo"
    assert row["recovered"] == "True"

# ------------------------------------------- progress, stop, K-Means on Dask
def _sleepy(task):
    time.sleep(0.3)
    return task


def _count(partials):
    return len(partials)


def test_callbacks():
    tasks, fn, combine = build_montecarlo_job(400_000, chunk_size=50_000)
    records, progress = [], []
    run_dask(tasks, fn, combine, n_workers=2, task_callback=records.append,
             progress_callback=progress.append)
    assert sorted(r["task_id"] for r in records) == list(range(len(tasks)))
    assert progress == sorted(progress)      # only goes up
    assert progress[-1] == 100.0


def test_stop_cancels_remaining_tasks():
    seen = []
    # Start the cluster before timing: starting worker processes is slow on
    # Windows and is not what this test checks. Only the run is timed.
    cluster, client = create_cluster(2)
    try:
        started = time.time()
        result, records = run_dask(list(range(12)), _sleepy, _count, n_workers=2,
                                   client=client, task_callback=seen.append,
                                   should_stop=lambda: len(seen) >= 1)
        elapsed = time.time() - started
    finally:
        client.close()
        cluster.close()
    assert result is None
    assert 1 <= len(records) < 12
    assert elapsed < 12 * 0.3 / 2    # did not wait for all tasks


def test_kmeans_on_dask_matches_sequential():
    X, _, _ = generate_dataset(n_samples=50_003, n_clusters=3, random_state=42)
    expected = kmeans(X, k=3, random_state=42)
    for scheduling in ("dynamic", "static"):
        out = run_distributed(X, k=3, n_workers=2, chunk_size=10_000,
                              scheduling_type=scheduling)
        assert np.allclose(out["centers"], expected["centers"])
        assert out["n_iter"] == expected["n_iter"]
        assert not out["stopped"]
        records = out["task_records"]
        assert len(records) == out["n_iter"] * out["n_tasks_per_iteration"]
        for r in records:
            assert {"iteration", "n_points", "worker_id", "start_time",
                    "end_time", "status"} <= set(r)
        # every point is processed once in every iteration
        for it in range(out["n_iter"]):
            points = sum(r["n_points"] for r in records if r["iteration"] == it)
            assert points == 50_003
        # times run from the start of the whole run, so iterations follow each other
        first = [r["start_time"] for r in records if r["iteration"] == 0]
        last = [r["start_time"] for r in records
                if r["iteration"] == out["n_iter"] - 1]
        assert min(last) >= max(first)


def test_kmeans_on_dask_callbacks_and_stop():
    X, _, _ = generate_dataset(n_samples=50_000, n_clusters=3, random_state=42)
    seen, progress = [], []
    out = run_distributed(X, k=3, n_workers=2, chunk_size=10_000,
                          task_callback=seen.append,
                          progress_callback=progress.append)
    assert len(seen) == len(out["task_records"])
    assert progress[-1] == 100.0

    seen = []
    out = run_distributed(X, k=3, n_workers=2, chunk_size=10_000,
                          task_callback=seen.append,
                          should_stop=lambda: len(seen) >= 3)
    assert out["stopped"]
    assert out["n_iter"] < 5