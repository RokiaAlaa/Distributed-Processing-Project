import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

from core.montecarlo import make_tasks, simulate_chunk


def _task(chunk_id, seed=123, n=100_000):
    return {"chunk_id": chunk_id, "n_sims": n, "seed": seed, "n_assets": 3}


def test_same_chunk_same_numbers():
    a = simulate_chunk(_task(0))["returns"]
    b = simulate_chunk(_task(0))["returns"]
    assert np.array_equal(a, b)


def test_different_chunks_different_numbers():
    a = simulate_chunk(_task(0))["returns"]
    b = simulate_chunk(_task(1))["returns"]
    assert not np.array_equal(a, b)


def test_different_seed_different_numbers():
    a = simulate_chunk(_task(0, seed=1))["returns"]
    b = simulate_chunk(_task(0, seed=2))["returns"]
    assert not np.array_equal(a, b)


def test_chunks_are_uncorrelated():
    a = simulate_chunk(_task(0))["returns"]
    b = simulate_chunk(_task(1))["returns"]
    assert abs(np.corrcoef(a, b)[0, 1]) < 0.02


def test_chunk_alone_equals_chunk_in_full_run():
    """A chunk gives the same numbers no matter who/when runs it (needed for fault tolerance)."""
    tasks = make_tasks(500_000, 100_000, seed=123)
    full = [simulate_chunk(t) for t in tasks]
    alone = simulate_chunk(tasks[3])
    assert np.array_equal(full[3]["returns"], alone["returns"])


def test_spawn_key_equals_seedsequence_spawn():
    kids = np.random.SeedSequence(123).spawn(5)
    for i, kid in enumerate(kids):
        mine = np.random.SeedSequence(entropy=123, spawn_key=(i,))
        assert np.array_equal(kid.generate_state(4), mine.generate_state(4))


def test_same_seed_everywhere_is_the_bug_we_avoid():
    """If every worker used default_rng(seed), they would simulate identical scenarios."""
    a = np.random.default_rng(123).standard_normal(1000)
    b = np.random.default_rng(123).standard_normal(1000)
    assert np.array_equal(a, b)