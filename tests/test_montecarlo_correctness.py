import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest

from core.montecarlo import (build_montecarlo_job, combine_results, make_tasks,
                             run_sequential, simulate_chunk, theoretical_stats)


def test_uneven_chunks_no_simulation_lost():
    tasks = make_tasks(1_000_003, 100_000, seed=1)
    assert len(tasks) == 11
    assert tasks[-1]["n_sims"] == 3
    assert sum(t["n_sims"] for t in tasks) == 1_000_003
    assert [t["chunk_id"] for t in tasks] == list(range(11))


def test_every_simulation_counted_once():
    tasks = make_tasks(10_007, 1_000, seed=2)
    partials = [simulate_chunk(t) for t in tasks]
    assert sum(len(p["returns"]) for p in partials) == 10_007
    assert combine_results(partials)["n_simulations"] == 10_007


def test_duplicate_chunk_is_rejected():
    partials = [simulate_chunk(t) for t in make_tasks(2_000, 1_000, seed=3)]
    with pytest.raises(ValueError):
        combine_results(partials + [partials[0]])


def test_result_independent_of_completion_order():
    partials = [simulate_chunk(t) for t in make_tasks(50_000, 5_000, seed=4)]
    shuffled = partials[:]
    random.Random(0).shuffle(shuffled)
    assert combine_results(partials) == combine_results(shuffled)


def test_statistics_match_theory_1m():
    res = run_sequential(1_000_000, 100_000, seed=5)
    th = theoretical_stats(3, 0.95)
    assert abs(res["mean_return"] - th["mean_return"]) < 1e-3
    assert abs(res["loss_probability"] - th["loss_probability"]) < 3e-3
    assert abs(res["var"] - th["var"]) < 3e-3
    assert abs(res["worst_case_mean"] - th["worst_case_mean"]) < 6e-3


def test_var_is_percentile_of_all_results():
    partials = [simulate_chunk(t) for t in make_tasks(200_000, 50_000, seed=6)]
    all_returns = np.concatenate([p["returns"] for p in partials])
    res = combine_results(partials, 0.95)
    assert res["var"] == pytest.approx(-np.percentile(all_returns, 5))
    k = int(np.ceil(0.01 * len(all_returns)))
    assert res["worst_case_mean"] == pytest.approx(-np.sort(all_returns)[:k].mean())


def test_multiprocessing_equals_sequential():
    tasks, worker_fn, combine_fn = build_montecarlo_job(200_000, 20_000, seed=7)
    seq = combine_fn([worker_fn(t) for t in tasks])
    with ProcessPoolExecutor(max_workers=2) as ex:
        par = combine_fn(list(ex.map(worker_fn, tasks)))
    assert seq == par


def test_one_worker_same_as_many_workers():
    tasks, worker_fn, combine_fn = build_montecarlo_job(60_000, 10_000, seed=8)
    with ProcessPoolExecutor(max_workers=1) as ex1:
        r1 = combine_fn(list(ex1.map(worker_fn, tasks)))
    with ProcessPoolExecutor(max_workers=4) as ex4:  # more workers than chunks is ok too
        r4 = combine_fn(list(ex4.map(worker_fn, tasks)))
    assert r1 == r4


def test_smallest_sizes():
    assert run_sequential(1, 100_000, seed=9)["n_simulations"] == 1
    assert run_sequential(100, 100_000, seed=9)["n_simulations"] == 100


def test_more_assets():
    res = run_sequential(50_000, 10_000, seed=10, n_assets=6)
    assert res["n_simulations"] == 50_000


def test_less_than_three_assets_rejected():
    with pytest.raises(ValueError):
        make_tasks(1000, 100, seed=1, n_assets=2) and simulate_chunk(
            {"chunk_id": 0, "n_sims": 10, "seed": 1, "n_assets": 2})