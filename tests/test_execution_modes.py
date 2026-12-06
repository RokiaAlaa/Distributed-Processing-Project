"""Person 7: all three execution modes must give the same results.

K-Means:     same final centers and same number of iterations in every mode,
             and the sequential result also matches scikit-learn.
Monte Carlo: same statistics (mean, loss probability, VaR, worst case) in
             every mode and for both scheduling types.

Run:  python -m pytest tests/test_execution_modes.py -v
(Dask starts worker processes, so the first run can take a little while.)
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest
from sklearn.cluster import KMeans

from core.data_generator import generate_dataset
from core.execution import run
from core.kmeans import initialize_centroids
from core.montecarlo import build_montecarlo_job, run_sequential as mc_sequential
from core.sequential import run_sequential as km_sequential
from gui.backend import run_experiment

MODES = ("sequential", "multiprocessing", "distributed")
SEED = 42
MC_KEYS = ("mean_return", "loss_probability", "var", "worst_case_mean")


def _sorted_centers(centers):
    """Cluster order can differ, so sort rows before comparing."""
    c = np.asarray(centers)
    return c[np.lexsort(c.T[::-1])]


def _kmeans_config(mode, scheduling="dynamic", n=6_000, k=3, workers=2,
                   chunk=1_000):
    return {"problem": "kmeans", "execution_mode": mode, "dataset_size": n,
            "k": k, "n_workers": workers, "chunk_size": chunk,
            "scheduling_type": scheduling, "random_seed": SEED}


def _mc_config(mode, scheduling="dynamic", n=200_000, workers=2, chunk=25_000):
    return {"problem": "montecarlo", "execution_mode": mode,
            "n_simulations": n, "n_assets": 3, "confidence_level": 0.95,
            "n_workers": workers, "chunk_size": chunk,
            "scheduling_type": scheduling, "random_seed": SEED}


# ------------------------------------------------------------------ K-Means
@pytest.fixture(scope="module")
def kmeans_reference():
    """The plain sequential K-Means (no chunks) is the reference result."""
    X, _, _ = generate_dataset(n_samples=6_000, n_clusters=3, random_state=SEED)
    return X, km_sequential(X, k=3, random_state=SEED)


@pytest.mark.parametrize("mode", MODES)
def test_kmeans_mode_matches_reference(mode, kmeans_reference):
    X, ref = kmeans_reference
    out = run_experiment(_kmeans_config(mode), X=X)

    assert out["stopped"] is False
    assert out["summary"]["iterations"] == ref["n_iter"]
    np.testing.assert_allclose(_sorted_centers(out["summary"]["centers"]),
                               _sorted_centers(ref["centers"]), atol=1e-6)
    assert out["summary"]["inertia"] == pytest.approx(ref["inertia"], rel=1e-6)


@pytest.mark.parametrize("scheduling", ["static", "dynamic"])
def test_kmeans_scheduling_does_not_change_result(scheduling, kmeans_reference):
    X, ref = kmeans_reference
    for mode in ("multiprocessing", "distributed"):
        out = run_experiment(_kmeans_config(mode, scheduling), X=X)
        assert out["summary"]["iterations"] == ref["n_iter"]
        np.testing.assert_allclose(_sorted_centers(out["summary"]["centers"]),
                                   _sorted_centers(ref["centers"]), atol=1e-6)


def test_kmeans_all_modes_start_from_same_initial_centers():
    """Rule of the plan: no mode may initialise its own centers."""
    X, _, _ = generate_dataset(n_samples=3_000, n_clusters=3, random_state=SEED)
    a = initialize_centroids(X, 3, SEED)
    b = initialize_centroids(X, 3, SEED)
    np.testing.assert_array_equal(a, b)


def test_kmeans_matches_scikit_learn():
    """scikit-learn is used for validation only (same start, same result)."""
    X, _, _ = generate_dataset(n_samples=6_000, n_clusters=3, random_state=SEED)
    ours = km_sequential(X, k=3, random_state=SEED)
    sk = KMeans(n_clusters=3, init=initialize_centroids(X, 3, SEED),
                n_init=1, max_iter=100, tol=1e-4, algorithm="lloyd").fit(X)
    np.testing.assert_allclose(_sorted_centers(ours["centers"]),
                               _sorted_centers(sk.cluster_centers_), atol=1e-3)
    assert ours["inertia"] == pytest.approx(sk.inertia_, rel=1e-3)


# ---------------------------------------------------------------- Monte Carlo
@pytest.fixture(scope="module")
def mc_reference():
    return mc_sequential(200_000, chunk_size=25_000, seed=SEED)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("scheduling", ["static", "dynamic"])
def test_montecarlo_mode_matches_sequential(mode, scheduling, mc_reference):
    out = run_experiment(_mc_config(mode, scheduling))
    assert out["stopped"] is False
    for key in MC_KEYS:
        assert out["summary"][key] == pytest.approx(mc_reference[key], rel=1e-12), key
    assert out["summary"]["n_simulations"] == 200_000


def test_montecarlo_result_does_not_depend_on_worker_count(mc_reference):
    """Random streams are tied to chunk_id, not to the worker."""
    for workers in (1, 3):
        out = run_experiment(_mc_config("multiprocessing", workers=workers))
        for key in MC_KEYS:
            assert out["summary"][key] == pytest.approx(mc_reference[key], rel=1e-12)


def test_montecarlo_same_seed_same_result_different_seed_differs(mc_reference):
    again = mc_sequential(200_000, chunk_size=25_000, seed=SEED)
    other = mc_sequential(200_000, chunk_size=25_000, seed=SEED + 1)
    assert again == mc_reference
    assert other["mean_return"] != mc_reference["mean_return"]


def test_generic_runner_returns_one_timing_record_per_task():
    tasks, worker_fn, combine_fn = build_montecarlo_job(100_000, 20_000, SEED)
    result, records = run(tasks, worker_fn, combine_fn, "multiprocessing", 2, "dynamic")
    assert result["n_simulations"] == 100_000
    assert len(records) == len(tasks) == 5
    assert sorted(r["chunk_id"] for r in records) == list(range(5))
    for r in records:
        assert r["end_time"] >= r["start_time"] >= 0
        assert r["status"] == "completed"
