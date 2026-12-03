import numpy as np

from core.data_generator import generate_dataset
from core.kmeans import kmeans, initialize_centroids
from scheduling.load_balancing import analyze_imbalance, lpt_assign, split_large_tasks
from scheduling.scheduling import (assign_block, assign_round_robin, make_tasks,
                                   run_scheduled, run_scheduled_kmeans)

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
