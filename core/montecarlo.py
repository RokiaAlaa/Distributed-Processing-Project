"""Monte Carlo portfolio risk simulation (Person 3).

Design:
- The simulations are split into chunks (tasks).
- Each chunk has its OWN random stream, derived from (seed, chunk_id),
  so results do not depend on the number of workers or which worker runs a chunk.
- Each chunk returns its portfolio returns + partial sums. VaR and worst-case
  need a percentile of ALL results, so the raw returns are sent back and
  combined in the main process.
"""
import math
from functools import partial
from statistics import NormalDist

import numpy as np

DEFAULT_CONFIDENCE = 0.95
WORST_FRACTION = 0.01
DEFAULT_CHUNK_SIZE = 100_000
DEFAULT_SEED = 42


# ---------------------------------------------------------------- portfolio
def get_portfolio(n_assets=3):
    """Return (mu, sigma, corr, weights). Fixed values so all modes agree."""
    if n_assets < 3:
        raise ValueError("The portfolio needs at least 3 assets")
    if n_assets == 3:
        mu = np.array([0.08, 0.12, 0.05])
        sigma = np.array([0.15, 0.25, 0.10])
        corr = np.array([[1.0, 0.5, 0.2],
                         [0.5, 1.0, 0.3],
                         [0.2, 0.3, 1.0]])
    else:
        rng = np.random.default_rng(12345)  # fixed -> same portfolio every time
        mu = rng.uniform(0.04, 0.14, n_assets)
        sigma = rng.uniform(0.08, 0.30, n_assets)
        a = rng.normal(size=(n_assets, n_assets))
        c = a @ a.T
        d = np.sqrt(np.diag(c))
        corr = c / np.outer(d, d)
    weights = np.full(n_assets, 1.0 / n_assets)
    return mu, sigma, corr, weights


def theoretical_stats(n_assets=3, confidence_level=DEFAULT_CONFIDENCE):
    """Exact answers (portfolio return is normal) to measure the accuracy."""
    mu, sigma, corr, w = get_portfolio(n_assets)
    cov = corr * np.outer(sigma, sigma)
    m = float(w @ mu)
    s = float(math.sqrt(w @ cov @ w))
    nd = NormalDist()
    z_var = nd.inv_cdf(1 - confidence_level)
    z_w = nd.inv_cdf(WORST_FRACTION)
    return {
        "mean_return": m,
        "std": s,
        "loss_probability": nd.cdf(-m / s),
        "var": -(m + s * z_var),
        "worst_case_mean": -(m - s * nd.pdf(z_w) / WORST_FRACTION),
    }


# -------------------------------------------------------------------- tasks
def make_tasks(n_simulations, chunk_size=DEFAULT_CHUNK_SIZE,
               seed=DEFAULT_SEED, n_assets=3):
    """Split n_simulations into chunk tasks. The last chunk may be smaller."""
    if n_simulations <= 0 or chunk_size <= 0:
        raise ValueError("n_simulations and chunk_size must be positive")
    tasks, remaining, chunk_id = [], n_simulations, 0
    while remaining > 0:
        n = min(chunk_size, remaining)
        tasks.append({"chunk_id": chunk_id, "n_sims": n,
                      "seed": seed, "n_assets": n_assets})
        remaining -= n
        chunk_id += 1
    return tasks


# --------------------------------------------------------------- chunk func
def simulate_chunk(task):
    """Simulate one chunk. Top-level function (picklable for multiprocessing/Dask).

    Same as SeedSequence(seed).spawn(n_chunks)[chunk_id], but tied to chunk_id.
    """
    chunk_id, n = task["chunk_id"], task["n_sims"]
    ss = np.random.SeedSequence(entropy=task["seed"], spawn_key=(chunk_id,))
    rng = np.random.default_rng(ss)

    mu, sigma, corr, w = get_portfolio(task["n_assets"])
    chol = np.linalg.cholesky(corr)
    z = rng.standard_normal((n, len(mu)))
    asset_returns = mu + sigma * (z @ chol.T)   # correlated asset returns
    pr = asset_returns @ w                      # portfolio return per scenario

    return {
        "chunk_id": chunk_id,
        "n_sims": n,
        "sum": float(pr.sum()),
        "n_losses": int((pr < 0).sum()),
        "returns": pr,   # needed for exact VaR / worst-case
    }


# ------------------------------------------------------------------ combine
def combine_results(partials, confidence_level=DEFAULT_CONFIDENCE):
    """Combine chunk results into the final statistics.

    Sorting by chunk_id makes the result identical in every mode.
    Memory at 10M sims: 80 MB (float64) for returns + copies (~250-300 MB peak).
    """
    parts = sorted(partials, key=lambda p: p["chunk_id"])
    ids = [p["chunk_id"] for p in parts]
    if len(set(ids)) != len(ids):
        raise ValueError("A chunk was counted twice")

    n = sum(p["n_sims"] for p in parts)
    returns = np.concatenate([p["returns"] for p in parts])
    if len(returns) != n:
        raise ValueError("Simulations lost: expected %d, got %d" % (n, len(returns)))

    mean_return = sum(p["sum"] for p in parts) / n
    loss_probability = sum(p["n_losses"] for p in parts) / n
    var_return = np.percentile(returns, (1 - confidence_level) * 100)
    k = max(1, math.ceil(WORST_FRACTION * n))
    worst_mean = np.partition(returns, k - 1)[:k].mean()

    return {
        "problem": "montecarlo",
        "mean_return": float(mean_return),
        "loss_probability": float(loss_probability),
        "var": float(-var_return),                 # loss at confidence level (positive)
        "worst_case_mean": float(-worst_mean),     # average loss of worst 1% (positive)
        "n_simulations": int(n),
        "confidence_level": confidence_level,
    }


# ------------------------------------------- helpers for the generic runners
def build_montecarlo_job(n_simulations, chunk_size=DEFAULT_CHUNK_SIZE,
                         seed=DEFAULT_SEED, n_assets=3,
                         confidence_level=DEFAULT_CONFIDENCE):
    """Return (tasks, worker_fn, combine_fn) to pass to Person 1's runner:
    run(tasks, worker_fn, combine_fn, mode, n_workers, scheduling_type)"""
    tasks = make_tasks(n_simulations, chunk_size, seed, n_assets)
    combine_fn = partial(combine_results, confidence_level=confidence_level)
    return tasks, simulate_chunk, combine_fn


def run_sequential(n_simulations, chunk_size=DEFAULT_CHUNK_SIZE,
                   seed=DEFAULT_SEED, n_assets=3,
                   confidence_level=DEFAULT_CONFIDENCE):
    """Simple sequential reference (used by tests and the accuracy study)."""
    tasks, worker_fn, combine_fn = build_montecarlo_job(
        n_simulations, chunk_size, seed, n_assets, confidence_level)
    return combine_fn([worker_fn(t) for t in tasks])