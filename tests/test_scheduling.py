import csv
import time
import numpy as np
import pytest

from core.data_generator import generate_dataset
from core.kmeans import kmeans, initialize_centroids
from monitoring.monitoring import (SNAPSHOT_KEYS, Monitor, run_monitored,
                                   save_task_records)
from scheduling.load_balancing import (GENERIC_STRATEGIES, analyze_imbalance,
                                       compare_before_after_generic,
                                       lpt_assign,
                                       run_with_load_balancing_generic,
                                       split_large_tasks)
from scheduling.scheduling import (assign_block, assign_round_robin,
                                   build_static_order, kmeans_job, make_tasks,
                                   makespan, montecarlo_job, run_scheduled,
                                   run_scheduled_generic, run_scheduled_kmeans,
                                   same_result, task_cost)

def _covers_once(tasks, n):
    seen = np.zeros(n, dtype=int)

    for t in tasks:
        seen[t.start:t.end] += 1

    return bool((seen == 1).all())

# ------------------------------------------------------------------
# 1) Check tasks coverage
# ------------------------------------------------------------------

def test_uneven_chunks_no_loss_no_duplicates():
    for n, c in [(10_007, 1000), (100, 100), (5, 100), (1_000_001, 50_000)]:
        assert _covers_once(make_tasks(n, c), n)
        assert _covers_once(make_tasks(n, c, workload_skew=1.5), n)

# ------------------------------------------------------------------
# 2) Check static scheduling
# ------------------------------------------------------------------

def test_static_plans_contain_every_task_once():
    tasks = make_tasks(10_007, 500, workload_skew=1.5)

    for fn in (assign_block, assign_round_robin, lpt_assign):
        for w in (1, 4, 50):
            plan = fn(tasks, w)
            assert sorted(t.task_id for p in plan for t in p) == [t.task_id for t in tasks]


def test_split_keeps_coverage():
    tasks = make_tasks(10_007, 3000, 1.5)
    split_tasks = split_large_tasks(tasks, 400)

    assert _covers_once(split_tasks, 10_007)


# ------------------------------------------------------------------
# 3) Compare sequential, static and dynamic K-Means
# ------------------------------------------------------------------

def test_static_dynamic_match_sequential_core():
    X, _, _ = generate_dataset(
        n_samples=6000, n_features=2, n_clusters=3, random_state=42
    )

    seq = kmeans(X, k=3, random_state=42)

    for policy in ("static", "dynamic"):
        r = run_scheduled(
            X, k=3, n_workers=2, chunk_size=700,
            random_state=42, scheduling=policy
        )

        assert r["n_iter"] == seq["n_iter"]
        assert np.allclose(r["centers"], seq["centers"], atol=1e-6)
        assert np.isclose(r["inertia"], seq["inertia"], rtol=1e-6)


# ------------------------------------------------------------------
# 4) Check different worker counts
# ------------------------------------------------------------------

def test_one_worker_and_more_workers_than_chunks():
    X, _, _ = generate_dataset(
        n_samples=3000, n_features=2, n_clusters=3, random_state=1
    )

    c0 = initialize_centroids(X, 3, 1)

    assert run_scheduled_kmeans(X, c0, "dynamic", 8, 3000)["n_iter"] > 0
    assert run_scheduled_kmeans(X, c0, "static", 1, 700)["n_iter"] > 0


# ------------------------------------------------------------------
# 5) Check task records
# ------------------------------------------------------------------

def test_task_records_fields():
    X, _, _ = generate_dataset(
        n_samples=3000, n_features=2, n_clusters=3, random_state=1
    )

    r = run_scheduled(X, k=3, n_workers=2, chunk_size=500, scheduling="dynamic")
    rec = r["task_records"][0]

    for key in ("task_id", "worker_id", "start_time", "end_time", "duration", "status"):
        assert key in rec

    assert analyze_imbalance(r["task_records"], 2)["imbalance_ratio"] >= 1.0


# ==================================================================
# 6) GENERIC scheduling (K-Means + Monte Carlo through core.execution.run)
# ==================================================================

def test_build_static_order_puts_tasks_on_their_worker():
    plan = [[0, 3, 4], [1, 2], []]
    order = build_static_order(plan, 3)

    for w, idxs in enumerate(plan):
        for idx in idxs:
            assert order.index(idx) % 3 == w

    assert sorted(i for i in order if i is not None) == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("scheduling, strategy", [
    ("dynamic", "round_robin"), ("static", "block"),
    ("static", "round_robin"), ("static", "lpt")])
def test_generic_scheduling_same_result_montecarlo(scheduling, strategy):
    tasks, fn, combine = montecarlo_job(300_000, 20_000, skew=2.0)
    expected = combine([fn(t) for t in tasks])

    result, records = run_scheduled_generic(
        tasks, fn, combine, "multiprocessing", 3, scheduling,
        static_strategy=strategy)

    assert same_result(result, expected)
    assert sorted(r["task_id"] for r in records) == list(range(len(tasks)))
    assert (sorted(r["chunk_id"] for r in records)
            == sorted(t["chunk_id"] for t in tasks))
    assert sum(r["n_points"] for r in records) == 300_000


@pytest.mark.parametrize("strategy", GENERIC_STRATEGIES)
def test_load_balancing_keeps_result_montecarlo(strategy):
    tasks, fn, combine = montecarlo_job(200_000, 10_000, skew=2.0)
    expected = combine([fn(t) for t in tasks])

    result, records = run_with_load_balancing_generic(
        tasks, fn, combine, strategy, "multiprocessing", 2)

    assert same_result(result, expected)
    assert len(records) == len(tasks)


def test_generic_scheduling_kmeans_one_iteration():
    X, _, _ = generate_dataset(
        n_samples=10_007, n_features=2, n_clusters=3, random_state=3)
    c0 = initialize_centroids(X, 3, 3)
    tasks, fn, combine = kmeans_job(X, c0, 900, skew=1.5)
    expected = combine([fn(t) for t in tasks])

    for scheduling in ("static", "dynamic"):
        result, _ = run_scheduled_generic(
            tasks, fn, combine, "multiprocessing", 2, scheduling)
        assert same_result(result, expected)
        assert int(result[1].sum()) == len(X)       # every point counted once


def test_more_workers_than_tasks_and_one_worker():
    tasks, fn, combine = montecarlo_job(60_000, 30_000)
    expected = combine([fn(t) for t in tasks])

    for workers in (1, 6):
        for scheduling in ("static", "dynamic"):
            result, records = run_scheduled_generic(
                tasks, fn, combine, "multiprocessing", workers, scheduling)
            assert same_result(result, expected)
            assert len(records) == len(tasks)


def test_task_cost_for_both_problems():
    assert task_cost({"chunk_id": 0, "n_sims": 500}) == 500
    assert task_cost((np.zeros((7, 2)), np.zeros((3, 2)))) == 7


def test_imbalance_works_on_generic_records():
    tasks, fn, combine = montecarlo_job(200_000, 10_000, skew=2.0)
    _, records = run_scheduled_generic(
        tasks, fn, combine, "multiprocessing", 2, "static")
    im = analyze_imbalance(records, 2)

    assert im["imbalance_ratio"] >= 1.0
    assert len(im["per_worker"]) == 2
    assert makespan(records) > 0


def test_compare_before_after_generic(tmp_path, monkeypatch):
    import scheduling.load_balancing as lb
    import scheduling.scheduling as sc
    import monitoring.monitoring as mm
    for module in (lb, sc, mm):
        monkeypatch.setattr(module, "RESULTS_CSV_DIR", tmp_path)

    job = montecarlo_job(200_000, 10_000, skew=2.0)
    res = compare_before_after_generic(
        job, "multiprocessing", 2, repetitions=1, problem="montecarlo",
        skew=2.0)

    assert res["same_result"]
    assert (tmp_path / "load_balancing_comparison_all.csv").exists()
    assert (tmp_path / "task_records_montecarlo_multiprocessing_after_lb.csv").exists()


def test_generic_scheduling_distributed():
    tasks, fn, combine = montecarlo_job(120_000, 20_000, skew=1.5)
    expected = combine([fn(t) for t in tasks])

    for scheduling in ("static", "dynamic"):
        result, records = run_scheduled_generic(
            tasks, fn, combine, "distributed", 2, scheduling)
        assert same_result(result, expected)
        assert sorted(r["task_id"] for r in records) == list(range(len(tasks)))


# ==================================================================
# 7) Monitoring
# ==================================================================

def test_monitor_snapshot_fields_and_counters():
    tasks, fn, combine = montecarlo_job(200_000, 50_000)
    result, records, mon = run_monitored(
        tasks, fn, combine, "multiprocessing", 2, "dynamic",
        problem="montecarlo")
    snap = mon.snapshot()

    for key in SNAPSHOT_KEYS:
        assert key in snap

    assert snap["completed_tasks"] == len(tasks)
    assert snap["failed_tasks"] == 0
    assert snap["progress_percent"] == 100.0
    assert snap["elapsed_time"] > 0
    assert mon.peak_ram_mb > 0
    assert len(mon.records) == len(tasks)
    assert len(mon.history) >= 2
    assert sum(w["n_tasks"] for w in mon.summary()["per_worker"]) == len(tasks)


def test_monitor_fault_events():
    mon = Monitor(n_workers=4)
    mon.start()
    mon.on_event({"event_type": "worker_killed", "worker_id": 1,
                  "timestamp": time.time(),
                  "affected_tasks": ["task-3", "task-4"],
                  "recovery_status": "pending"})
    snap = mon.snapshot()
    assert snap["active_workers"] == 3
    assert snap["failed_tasks"] == 2
    assert snap["recovery_status"] == "pending"

    mon.on_event({"event_type": "recovered", "worker_id": 1,
                  "timestamp": time.time(), "affected_tasks": ["task-3"],
                  "recovery_status": "recovered"})
    assert mon.snapshot()["recovery_status"] == "recovered"
    mon.stop()
    assert mon.snapshot()["active_workers"] == 0


def test_save_task_records_columns(tmp_path):
    rec = {"task_id": 0, "chunk_id": 0, "worker_id": 1, "start_time": 0.0,
           "end_time": 0.5, "duration": 0.5, "status": "completed"}
    path = save_task_records([rec], "x.csv", "montecarlo", "multiprocessing",
                             "dynamic", folder=tmp_path)

    with open(path) as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 1
    assert rows[0]["problem"] == "montecarlo"
    assert rows[0]["chunk_id"] == "0"
    assert rows[0]["worker_id"] == "1"


def test_analyze_imbalance_with_zero_durations():
    """Tasks shorter than the clock tick get duration 0 (seen on Windows)."""
    records = [{"task_id": i, "worker_id": i % 2, "start_time": 1.0,
                "end_time": 1.0, "duration": 0.0, "status": "completed"}
               for i in range(4)]
    assert analyze_imbalance(records, 2)["imbalance_ratio"] == 1.0
