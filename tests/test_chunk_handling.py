"""Person 7: chunk handling edge cases.

Checks that no point / simulation is lost or counted twice when:
- the chunk size does not divide the data evenly,
- there is only one worker,
- there are more workers than chunks,
- the dataset is as small / as large as the project uses.

Run:  python -m pytest tests/test_chunk_handling.py -v
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest

from core.data_generator import generate_dataset
from core.execution import run
from core.montecarlo import (build_montecarlo_job, make_tasks,
                             run_sequential as mc_sequential, simulate_chunk)
from core.parallel import split_dataset
from core.sequential import run_sequential as km_sequential
from gui.backend import run_experiment

SEED = 42
MODES = ("sequential", "multiprocessing", "distributed")


def _count_task(task):
    """Tiny worker function: how many items does this chunk hold?"""
    return len(task["items"])


def _sum_combine(parts):
    return sum(parts)


def _kmeans_cfg(mode, n, chunk, workers=2, k=3):
    return {"problem": "kmeans", "execution_mode": mode, "dataset_size": n,
            "k": k, "n_workers": workers, "chunk_size": chunk,
            "scheduling_type": "dynamic", "random_seed": SEED}


def _mc_cfg(mode, n, chunk, workers=2):
    return {"problem": "montecarlo", "execution_mode": mode,
            "n_simulations": n, "n_assets": 3, "confidence_level": 0.95,
            "n_workers": workers, "chunk_size": chunk,
            "scheduling_type": "dynamic", "random_seed": SEED}


# --------------------------------------------------- splitting the K-Means data
@pytest.mark.parametrize("n,chunk", [(10_000, 2_500), (10_001, 2_500),
                                     (10_007, 1_000), (999, 1_000), (1, 5),
                                     (10, 10), (10, 3)])
def test_split_dataset_keeps_every_point_once(n, chunk):
    X = np.arange(n * 2, dtype=float).reshape(n, 2)
    chunks = split_dataset(X, chunk)
    assert sum(len(c) for c in chunks) == n
    np.testing.assert_array_equal(np.vstack(chunks), X)      # order and content
    assert all(len(c) == chunk for c in chunks[:-1])          # only the last differs
    assert 1 <= len(chunks[-1]) <= chunk


# ------------------------------------------------ splitting Monte Carlo work
@pytest.mark.parametrize("n,chunk", [(1_000_003, 100_000), (10_007, 1_000),
                                     (100_000, 100_000), (5, 100_000)])
def test_montecarlo_tasks_cover_all_simulations(n, chunk):
    tasks = make_tasks(n, chunk, seed=SEED)
    assert sum(t["n_sims"] for t in tasks) == n
    assert [t["chunk_id"] for t in tasks] == list(range(len(tasks)))
    assert all(t["n_sims"] == chunk for t in tasks[:-1])
    assert 1 <= tasks[-1]["n_sims"] <= chunk


def test_montecarlo_chunks_have_distinct_streams():
    a, b = make_tasks(20_000, 10_000, seed=SEED)
    assert not np.array_equal(simulate_chunk(a)["returns"],
                              simulate_chunk(b)["returns"])


def test_invalid_chunk_sizes_are_rejected():
    with pytest.raises(ValueError):
        make_tasks(1_000, 0)
    with pytest.raises(ValueError):
        make_tasks(0, 100)
    X, _, _ = generate_dataset(n_samples=100, n_clusters=3, random_state=SEED)
    with pytest.raises(ValueError):
        km_sequential(X, k=3, chunk_size=0)


# ------------------------------------- uneven chunks go through every mode
@pytest.mark.parametrize("mode", MODES)
def test_runner_processes_every_item_exactly_once_with_uneven_chunks(mode):
    sizes = [7, 7, 7, 7, 3]                                   # last chunk smaller
    tasks = [{"chunk_id": i, "items": list(range(s))} for i, s in enumerate(sizes)]
    result, records = run(tasks, _count_task, _sum_combine, mode, 2, "dynamic")
    assert result == sum(sizes)
    assert sorted(r["chunk_id"] for r in records) == list(range(len(sizes)))


@pytest.mark.parametrize("mode", MODES)
def test_kmeans_uneven_chunk_gives_same_result_as_even_chunk(mode):
    n = 5_003                                                  # not divisible by 1000
    X, _, _ = generate_dataset(n_samples=n, n_clusters=3, random_state=SEED)
    ref = km_sequential(X, k=3, random_state=SEED)
    out = run_experiment(_kmeans_cfg(mode, n, 1_000), X=X)
    assert out["summary"]["iterations"] == ref["n_iter"]
    assert out["summary"]["inertia"] == pytest.approx(ref["inertia"], rel=1e-6)
    # every point of every iteration was assigned: records hold n_points per task
    first_iter = [r for r in out["records"] if r.get("iteration") == 0]
    assert sum(r["n_points"] for r in first_iter) == n


@pytest.mark.parametrize("mode", MODES)
def test_montecarlo_uneven_chunk_counts_all_simulations(mode):
    n = 100_007                                                # last chunk = 7
    ref = mc_sequential(n, chunk_size=10_000, seed=SEED)
    out = run_experiment(_mc_cfg(mode, n, 10_000))
    assert out["summary"]["n_simulations"] == n
    assert out["summary"]["var"] == pytest.approx(ref["var"], rel=1e-12)


# ------------------------------------------------------------ worker counts
@pytest.mark.parametrize("mode", ["multiprocessing", "distributed"])
def test_one_worker(mode):
    ref = mc_sequential(60_000, chunk_size=20_000, seed=SEED)
    out = run_experiment(_mc_cfg(mode, 60_000, 20_000, workers=1))
    assert out["summary"]["mean_return"] == pytest.approx(ref["mean_return"], rel=1e-12)
    assert {r["worker_id"] for r in out["records"]} == {0}


@pytest.mark.parametrize("mode", ["multiprocessing", "distributed"])
@pytest.mark.parametrize("scheduling", ["static", "dynamic"])
def test_more_workers_than_chunks(mode, scheduling):
    """2 chunks, 4 workers: the extra workers just stay idle."""
    tasks, worker_fn, combine_fn = build_montecarlo_job(20_000, 10_000, SEED)
    assert len(tasks) == 2
    ref = mc_sequential(20_000, chunk_size=10_000, seed=SEED)
    result, records = run(tasks, worker_fn, combine_fn, mode, 4, scheduling)
    assert result["n_simulations"] == 20_000
    assert result["var"] == pytest.approx(ref["var"], rel=1e-12)
    assert len(records) == 2


@pytest.mark.parametrize("mode", ["multiprocessing", "distributed"])
def test_kmeans_more_workers_than_chunks(mode):
    X, _, _ = generate_dataset(n_samples=1_500, n_clusters=3, random_state=SEED)
    ref = km_sequential(X, k=3, random_state=SEED)
    out = run_experiment(_kmeans_cfg(mode, 1_500, 1_000, workers=4), X=X)   # 2 chunks
    assert out["summary"]["inertia"] == pytest.approx(ref["inertia"], rel=1e-6)


# ----------------------------------------------------- smallest / largest sizes
@pytest.mark.parametrize("mode", MODES)
def test_smallest_kmeans_dataset(mode):
    n = 10_000                                                 # smallest in the plan
    X, _, _ = generate_dataset(n_samples=n, n_clusters=3, random_state=SEED)
    ref = km_sequential(X, k=3, random_state=SEED)
    out = run_experiment(_kmeans_cfg(mode, n, 2_500), X=X)
    assert out["summary"]["inertia"] == pytest.approx(ref["inertia"], rel=1e-6)


def test_tiny_dataset_k_equals_number_of_points():
    X, _, _ = generate_dataset(n_samples=3, n_clusters=3, random_state=SEED)
    out = km_sequential(X, k=3, random_state=SEED, chunk_size=2)
    assert out["inertia"] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.slow
def test_largest_kmeans_dataset_sequential_chunking():
    """1,000,000 points: chunked sequential run == plain run (no point lost)."""
    X, _, _ = generate_dataset(n_samples=1_000_000, n_clusters=3, random_state=SEED)
    ref = km_sequential(X, k=3, random_state=SEED)
    out = km_sequential(X, k=3, random_state=SEED, chunk_size=50_000)
    assert out["n_iter"] == ref["n_iter"]
    assert out["inertia"] == pytest.approx(ref["inertia"], rel=1e-9)


@pytest.mark.slow
def test_largest_montecarlo_size_counts_every_simulation():
    """10,000,000 simulations: check the task split only (cheap, no simulation)."""
    tasks = make_tasks(10_000_000, 100_000, seed=SEED)
    assert len(tasks) == 100
    assert sum(t["n_sims"] for t in tasks) == 10_000_000
    odd = make_tasks(10_000_001, 100_000, seed=SEED)
    assert odd[-1]["n_sims"] == 1 and len(odd) == 101
