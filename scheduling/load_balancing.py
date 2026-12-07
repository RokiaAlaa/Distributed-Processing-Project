"""
Detect workload imbalance and reduce it. Uses scheduling.run_scheduled_kmeans
(the shared execution core) -- no separate K-Means here.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from typing import Dict, List, Optional, Sequence

import numpy as np

from scheduling.scheduling import (COMPARISON_HEADER, RESULTS_CSV_DIR, Task,
                                   append_csv, make_tasks, measure_generic,
                                   run_scheduled_generic, run_scheduled_kmeans,
                                   same_result, save_task_records_csv,
                                   shared_dask_client, task_cost)

IMBALANCE_THRESHOLD = 1.2


# ------------------------------------------------------------------
# 1) Detect imbalance
# ------------------------------------------------------------------

def analyze_imbalance(task_records: List[dict], n_workers: int) -> dict:
    """Per-worker busy / idle time + overall imbalance indicators."""

    by_iter: Dict[int, List[dict]] = defaultdict(list)

    for r in task_records:
        by_iter[r.get("iteration", 0)].append(r)

    busy = np.zeros(n_workers)
    tasks_n = np.zeros(n_workers, dtype=int)
    points = np.zeros(n_workers, dtype=np.int64)
    span_total = 0.0

    for recs in by_iter.values():
        start = min(r["start_time"] for r in recs)
        end = max(r["end_time"] for r in recs)
        span_total += end - start

        for r in recs:
            w = r["worker_id"]
            busy[w] += r["duration"]
            tasks_n[w] += 1
            points[w] += r.get("n_points", 0)

    capacity = span_total * n_workers
    idle = max(capacity - busy.sum(), 0.0)

    # If every task is shorter than the clock tick (about 15 ms on Windows) all
    # durations are 0. Nothing can be called unbalanced then, so the ratio is 1.0.
    mean_busy = busy.mean()
    ratio = float(busy.max() / mean_busy) if mean_busy > 0 else 1.0

    per_worker = []

    for w in range(n_workers):
        per_worker.append({
            "worker_id": w,
            "busy_time": float(busy[w]),
            "n_tasks": int(tasks_n[w]),
            "n_points": int(points[w]),
            "utilization_percent": float(100 * busy[w] / span_total) if span_total else 0.0,
            "idle_time": float(max(span_total - busy[w], 0.0))
        })

    return {
        "per_worker": per_worker,
        "imbalance_ratio": ratio,
        "utilization_percent": float(100 * busy.sum() / capacity) if capacity else 0.0,
        "total_idle_time": float(idle),
        "slowest_worker": int(busy.argmax()),
        "fastest_worker": int(busy.argmin()),
        "is_imbalanced": bool(ratio > IMBALANCE_THRESHOLD)
    }

# ------------------------------------------------------------------
# 2) Strategies to reduce imbalance
# ------------------------------------------------------------------

def lpt_assign(tasks: Sequence[Task], n_workers: int) -> List[List[Task]]:
    """Static assignment: biggest task goes to the worker with the smallest load."""

    loads = [0] * n_workers
    plan: List[List[Task]] = [[] for _ in range(n_workers)]

    for t in sorted(tasks, key=lambda t: t.n_points, reverse=True):
        w = loads.index(min(loads))
        plan[w].append(t)
        loads[w] += t.n_points

    return plan


def split_large_tasks(tasks: Sequence[Task], max_points: int) -> List[Task]:
    """Split large tasks into smaller ones."""

    out = []

    for t in tasks:
        s = t.start

        while s < t.end:
            e = min(s + max_points, t.end)
            out.append(Task(len(out), s, e))
            s = e

    return out


def largest_first(tasks: Sequence[Task]) -> List[Task]:
    """Put the largest tasks first."""
    return sorted(tasks, key=lambda t: t.n_points, reverse=True)


STRATEGIES = ("lpt_static", "dynamic_largest_first", "dynamic_split")


def run_with_load_balancing(X, initial_centers, strategy: str = "dynamic_largest_first",
                            n_workers: int = 4, chunk_size: int = 10_000,
                            workload_skew: Optional[float] = None, **kw) -> dict:

    tasks = make_tasks(len(X), chunk_size, workload_skew)

    if strategy == "lpt_static":
        return run_scheduled_kmeans(
            X, initial_centers, "static", n_workers, chunk_size,
            static_strategy=lpt_assign, tasks=tasks, **kw
        )

    if strategy == "dynamic_largest_first":
        tasks = largest_first(tasks)

        return run_scheduled_kmeans(
            X, initial_centers, "dynamic", n_workers, chunk_size,
            tasks=tasks, **kw
        )

    if strategy == "dynamic_split":
        small = split_large_tasks(tasks, max(1, chunk_size // 2))
        small = largest_first(small)

        return run_scheduled_kmeans(
            X, initial_centers, "dynamic", n_workers, chunk_size,
            tasks=small, **kw
        )

    raise ValueError(f"strategy must be one of {STRATEGIES}")


# ------------------------------------------------------------------
# 3) Before / after comparison
# ------------------------------------------------------------------

def compare_before_after(X, initial_centers, n_workers: int = 4, chunk_size: int = 10_000,
                         workload_skew: Optional[float] = 1.5, repetitions: int = 3,
                         strategy: str = "dynamic_largest_first", save: bool = True, **kw) -> dict:

    res = {}

    for label in ("before", "after"):
        times = []
        last = None

        for _ in range(repetitions):

            if label == "before":
                last = run_scheduled_kmeans(
                    X, initial_centers, "static", n_workers, chunk_size,
                    workload_skew=workload_skew, **kw
                )
            else:
                last = run_with_load_balancing(
                    X, initial_centers, strategy, n_workers, chunk_size,
                    workload_skew, **kw
                )

            times.append(last["execution_time"])

        res[label] = {
            "times": times,
            "avg_time": float(np.mean(times)),
            "iterations": last["n_iter"],
            "inertia": last["inertia"],
            "imbalance": analyze_imbalance(last["task_records"], n_workers),
            "task_records": last["task_records"],
            "centers": last["centers"]
        }

        if save:
            save_task_records_csv(
                last["task_records"],
                f"task_records_{label}_load_balancing.csv"
            )

    res["strategy"] = strategy

    res["improvement_percent"] = (
        100 * (1 - res["after"]["avg_time"] / res["before"]["avg_time"])
    )

    res["centers_match"] = bool(
        np.allclose(
            res["before"]["centers"],
            res["after"]["centers"],
            atol=1e-6
        )
    )

    if save:
        RESULTS_CSV_DIR.mkdir(parents=True, exist_ok=True)

        path = RESULTS_CSV_DIR / "load_balancing_comparison.csv"
        new = not path.exists()

        with open(path, "a", newline="") as f:
            wr = csv.writer(f)

            if new:
                wr.writerow([
                    "dataset_size", "k", "n_workers", "chunk_size",
                    "workload_skew", "stage", "strategy", "avg_time",
                    "imbalance_ratio", "utilization_percent", "idle_time"
                ])

            for label in ("before", "after"):
                im = res[label]["imbalance"]

                wr.writerow([
                    len(X),
                    initial_centers.shape[0],
                    n_workers,
                    chunk_size,
                    workload_skew,
                    label,
                    "static_block" if label == "before" else strategy,
                    round(res[label]["avg_time"], 4),
                    round(im["imbalance_ratio"], 3),
                    round(im["utilization_percent"], 1),
                    round(im["total_idle_time"], 4)
                ])

    return res


# ------------------------------------------------------------------
# 4) GENERIC load balancing (K-Means and Monte Carlo, via core.execution.run)
# ------------------------------------------------------------------
# Splitting a Monte Carlo chunk would change its random stream (the stream is
# tied to chunk_id), so the generic version only re-orders / re-assigns tasks.

GENERIC_STRATEGIES = ("lpt_static", "dynamic_largest_first")


def strategy_kwargs(tasks, strategy):
    if strategy == "lpt_static":
        return {"scheduling": "static", "static_strategy": "lpt"}

    if strategy == "dynamic_largest_first":
        order = sorted(range(len(tasks)),
                       key=lambda i: task_cost(tasks[i]), reverse=True)
        return {"scheduling": "dynamic", "order": order}

    raise ValueError(f"strategy must be one of {GENERIC_STRATEGIES}")


def run_with_load_balancing_generic(tasks, worker_fn, combine_fn,
                                    strategy="dynamic_largest_first",
                                    mode="multiprocessing", n_workers=4, **kw):
    tasks = list(tasks)
    return run_scheduled_generic(tasks, worker_fn, combine_fn, mode, n_workers,
                                 **strategy_kwargs(tasks, strategy), **kw)


def compare_before_after_generic(job, mode="multiprocessing", n_workers=4,
                                 repetitions=3,
                                 strategy="dynamic_largest_first",
                                 problem="", skew=None, save=True) -> dict:
    """before = static block, after = the chosen strategy."""
    from monitoring.monitoring import save_task_records

    tasks = job[0]
    res = {}

    with shared_dask_client(mode, n_workers) as client:
        if mode == "distributed":                       # warm-up, not measured
            measure_generic(job, mode, n_workers, 1, client,
                            scheduling="dynamic")

        for label in ("before", "after"):
            if label == "before":
                sched = {"scheduling": "static", "static_strategy": "block"}
            else:
                sched = strategy_kwargs(tasks, strategy)

            m = measure_generic(job, mode, n_workers, repetitions, client,
                                **sched)
            m["imbalance"] = analyze_imbalance(m["records"], n_workers)
            res[label] = m

    res["strategy"] = strategy
    res["improvement_percent"] = 100 * (
        1 - res["after"]["avg_makespan"] / res["before"]["avg_makespan"])
    res["same_result"] = same_result(res["before"]["result"],
                                     res["after"]["result"])

    if save:
        rows = []

        for label in ("before", "after"):
            m, im = res[label], res[label]["imbalance"]
            rows.append([
                problem, mode, len(tasks), n_workers, skew, label,
                "static_block" if label == "before" else strategy,
                round(m["avg_wall"], 4), round(m["avg_makespan"], 4),
                round(im["imbalance_ratio"], 3),
                round(im["utilization_percent"], 1),
                round(im["total_idle_time"], 4)])
            save_task_records(
                m["records"],
                f"task_records_{problem}_{mode}_{label}_lb.csv",
                problem, mode, label)

        append_csv(RESULTS_CSV_DIR / "load_balancing_comparison_all.csv",
                   COMPARISON_HEADER, rows)

    return res
