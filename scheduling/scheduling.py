
# Static and Dynamic Task Scheduling for multicore K-Means.

from __future__ import annotations

import csv
import math
import multiprocessing as mp
import queue
import time

from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Union

import numpy as np

from core.execution import run
from core.kmeans import assign_clusters, initialize_centroids
from core.parallel import process_chunk as _core_process_chunk


# ============================================================
# Task helpers
# ============================================================

def partial_sums(chunk: np.ndarray, centers: np.ndarray):
    sums, counts, _ = _core_process_chunk((chunk, centers))
    return sums, counts


@dataclass(frozen=True)
class Task:
    task_id: int
    start: int
    end: int

    @property
    def n_points(self):
        return self.end - self.start


def make_tasks(
    n_points: int,
    chunk_size: int,
    workload_skew: Optional[float] = None
) -> List[Task]:

    if n_points <= 0 or chunk_size <= 0:
        raise ValueError("n_points and chunk_size must be > 0")

    n_chunks = math.ceil(n_points / chunk_size)

    if not workload_skew:
        tasks = []

        for i, start in enumerate(range(0, n_points, chunk_size)):
            end = min(start + chunk_size, n_points)
            tasks.append(Task(i, start, end))

        return tasks

    # Make chunks with different sizes
    weights = np.arange(1, n_chunks + 1, dtype=float) ** float(workload_skew)

    sizes = np.maximum(
        1,
        np.floor(n_points * weights / weights.sum()).astype(int)
    )

    sizes[-1] += n_points - sizes.sum()

    if sizes[-1] < 1:
        return make_tasks(n_points, chunk_size)

    tasks = []
    start = 0

    for i, size in enumerate(sizes):
        end = start + int(size)
        tasks.append(Task(i, start, end))
        start = end

    return tasks


# ============================================================
# Static task assignment
# ============================================================

StaticAssigner = Callable[[Sequence[Task], int], List[List[Task]]]


def assign_block(tasks: Sequence[Task], n_workers: int):
    per = math.ceil(len(tasks) / n_workers)

    return [
        list(tasks[w * per:(w + 1) * per])
        for w in range(n_workers)
    ]


def assign_round_robin(tasks: Sequence[Task], n_workers: int):
    return [
        list(tasks[w::n_workers])
        for w in range(n_workers)
    ]


# ============================================================
# Worker process
# ============================================================

def _worker_loop(worker_id: int, X: np.ndarray, in_q, out_q):

    out_q.put(("ready", worker_id))

    while True:
        msg = in_q.get()

        if msg is None:
            break

        it, task_id, start, end, centers = msg

        t_start = time.time()

        sums = None
        counts = None
        status = "completed"
        err = ""

        try:
            chunk = X[start:end]
            sums, counts = partial_sums(chunk, centers)

        except Exception as exc:
            status = "failed"
            err = repr(exc)

        t_end = time.time()

        out_q.put((
            "done",
            worker_id,
            it,
            task_id,
            t_start,
            t_end,
            status,
            sums,
            counts,
            end - start,
            err
        ))


# ============================================================
# Main scheduling function
# ============================================================

def run_scheduled_kmeans(
    X: np.ndarray,
    initial_centers: np.ndarray,
    scheduling: str = "dynamic",
    n_workers: int = 4,
    chunk_size: int = 10_000,
    max_iter: int = 100,
    tol: float = 1e-4,
    static_strategy: Union[str, StaticAssigner] = "block",
    workload_skew: Optional[float] = None,
    tasks: Optional[List[Task]] = None,
    task_callback: Optional[Callable[[dict], None]] = None,
    progress_callback: Optional[Callable[[float], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> dict:

    if scheduling not in ("static", "dynamic"):
        raise ValueError("scheduling must be 'static' or 'dynamic'")

    if n_workers <= 0:
        raise ValueError("n_workers must be > 0")

    X = np.ascontiguousarray(X, dtype=np.float64)
    centers = np.array(initial_centers, dtype=np.float64, copy=True)

    k, d = centers.shape

    if tasks is None:
        tasks = make_tasks(len(X), chunk_size, workload_skew)

    if not tasks or sum(t.n_points for t in tasks) != len(X):
        raise ValueError("tasks do not cover the dataset exactly once")

    plan = None

    if scheduling == "static":

        if callable(static_strategy):
            assigner = static_strategy

        elif static_strategy == "block":
            assigner = assign_block

        elif static_strategy == "round_robin":
            assigner = assign_round_robin

        else:
            raise ValueError(f"unknown static_strategy {static_strategy!r}")

        plan = assigner(tasks, n_workers)

    ctx = mp.get_context("spawn")

    t_boot = time.time()
    t_total = time.perf_counter()

    out_q = ctx.Queue()

    if scheduling == "dynamic":
        shared_q = ctx.Queue()
        in_qs = [shared_q] * n_workers
    else:
        in_qs = [ctx.Queue() for _ in range(n_workers)]

    procs = []

    for w in range(n_workers):
        p = ctx.Process(
            target=_worker_loop,
            args=(w, X, in_qs[w], out_q),
            daemon=True
        )
        procs.append(p)

    for p in procs:
        p.start()

    ready = 0

    while ready < n_workers:
        msg = out_q.get()

        if msg[0] == "ready":
            ready += 1

    startup_time = time.time() - t_boot

    records = []
    iterations = 0
    stopped = False
    converged = False

    t0 = time.time()

    try:
        for it in range(max_iter):

            if should_stop and should_stop():
                stopped = True
                break

            if scheduling == "dynamic":

                for t in tasks:
                    shared_q.put((
                        it, t.task_id, t.start, t.end, centers
                    ))

            else:
                for w, worker_tasks in enumerate(plan):
                    for t in worker_tasks:
                        in_qs[w].put((
                            it, t.task_id, t.start, t.end, centers
                        ))

            partial = {}

            while len(partial) < len(tasks):

                try:
                    msg = out_q.get(timeout=1.0)

                except queue.Empty:
                    if not all(p.is_alive() for p in procs):
                        raise RuntimeError(
                            "a worker process died during the run"
                        )
                    continue

                (
                    _, wid, _, tid, ts, te, status,
                    sums, counts, npts, err
                ) = msg

                rec = {
                    "iteration": it,
                    "task_id": tid,
                    "worker_id": wid,
                    "start_time": ts - t0,
                    "end_time": te - t0,
                    "duration": te - ts,
                    "n_points": npts,
                    "status": status
                }

                records.append(rec)

                if task_callback:
                    task_callback(rec)

                if status != "completed":
                    raise RuntimeError(f"task {tid} failed: {err}")

                partial[tid] = (sums, counts)

            sums = np.zeros((k, d))
            counts = np.zeros(k, dtype=np.int64)

            for tid in sorted(partial):
                sums += partial[tid][0]
                counts += partial[tid][1]

            new_centers = centers.copy()
            nz = counts > 0

            new_centers[nz] = sums[nz] / counts[nz][:, None]

            shift = float(
                np.max(np.linalg.norm(new_centers - centers, axis=1))
            )

            centers = new_centers
            iterations = it + 1

            if progress_callback:
                progress_callback(
                    min(100.0, 100.0 * iterations / max_iter)
                )

            if shift <= tol:
                converged = True
                break

        elapsed = time.time() - t0

    finally:
        for q in in_qs:
            try:
                q.put(None)
            except Exception:
                pass

        for p in procs:
            p.join(timeout=5)

            if p.is_alive():
                p.terminate()
                p.join()

    if progress_callback and not stopped:
        progress_callback(100.0)

    inertia = float(np.sum(assign_clusters(X, centers)[1]))

    total_time = time.perf_counter() - t_total

    return {
        "execution_mode": f"Multiprocessing ({scheduling})",
        "execution_time_seconds": total_time,
        "n_samples": X.shape[0],
        "n_features": X.shape[1],
        "n_clusters": k,
        "n_workers": n_workers,
        "chunk_size": chunk_size,
        "n_tasks_per_iteration": len(tasks),
        "labels": None,
        "centers": centers,
        "inertia": inertia,
        "n_iter": iterations,
        "converged": converged,
        "worker_times": [r["duration"] for r in records],
        "scheduling": scheduling,
        "static_strategy": (
            static_strategy
            if isinstance(static_strategy, str)
            else getattr(static_strategy, "__name__", "custom")
        ) if scheduling == "static" else None,
        "execution_time": elapsed,
        "startup_time": startup_time,
        "stopped": stopped,
        "workload_skew": workload_skew,
        "task_records": records,
    }


# ============================================================
# Simple wrapper
# ============================================================

def run_scheduled(
    X,
    k=3,
    n_workers=4,
    chunk_size=2500,
    max_iter=100,
    tol=1e-4,
    random_state=42,
    scheduling="dynamic",
    **kw
) -> dict:

    X = np.asarray(X, dtype=float)

    c0 = initialize_centroids(X, k, random_state)

    return run_scheduled_kmeans(
        X,
        c0,
        scheduling=scheduling,
        n_workers=n_workers,
        chunk_size=chunk_size,
        max_iter=max_iter,
        tol=tol,
        **kw
    )


# ============================================================
# Save task records
# ============================================================

RESULTS_CSV_DIR = (
    Path(__file__).resolve().parents[1] / "results" / "csv"
)


def save_task_records_csv(records: List[dict], filename: str) -> Path:

    RESULTS_CSV_DIR.mkdir(parents=True, exist_ok=True)

    path = RESULTS_CSV_DIR / filename

    cols = [
        "iteration",
        "task_id",
        "worker_id",
        "start_time",
        "end_time",
        "duration",
        "n_points",
        "status"
    ]

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()

        for record in records:
            writer.writerow({
                col: record[col] for col in cols
            })

    return path


# ============================================================
# Compare static and dynamic scheduling
# ============================================================

def compare_static_dynamic(
    X: np.ndarray,
    initial_centers: np.ndarray,
    n_workers: int = 4,
    chunk_size: int = 10_000,
    repetitions: int = 3,
    workload_skew: Optional[float] = None,
    max_iter: int = 100,
    tol: float = 1e-4,
    save: bool = True,
) -> dict:

    from scheduling.load_balancing import analyze_imbalance

    summary = {}
    last = {}

    for policy in ("static", "dynamic"):

        times = []
        runs = []

        for _ in range(repetitions):
            result = run_scheduled_kmeans(
                X,
                initial_centers,
                scheduling=policy,
                n_workers=n_workers,
                chunk_size=chunk_size,
                workload_skew=workload_skew,
                max_iter=max_iter,
                tol=tol
            )

            times.append(result["execution_time"])
            runs.append(result)

        result = runs[-1]

        summary[policy] = {
            "times": times,
            "avg_time": float(np.mean(times)),
            "iterations": result["n_iter"],
            "inertia": result["inertia"],
            "imbalance": analyze_imbalance(
                result["task_records"], n_workers
            )
        }

        last[policy] = result

        if save:
            save_task_records_csv(
                result["task_records"],
                f"task_records_{policy}.csv"
            )

    summary["centers_match"] = bool(
        np.allclose(
            last["static"]["centers"],
            last["dynamic"]["centers"],
            atol=1e-6
        )
    )

    summary["same_iterations"] = (
        last["static"]["n_iter"] == last["dynamic"]["n_iter"]
    )

    summary["dynamic_speedup_over_static"] = (
        summary["static"]["avg_time"] /
        summary["dynamic"]["avg_time"]
    )

    summary["task_records"] = {
        policy: last[policy]["task_records"]
        for policy in last
    }

    if save:
        _save_summary_csv(
            summary,
            n_workers,
            chunk_size,
            workload_skew,
            len(X),
            initial_centers.shape[0]
        )

    return summary


# ============================================================
# Save comparison summary
# ============================================================

def _save_summary_csv(
    s,
    n_workers,
    chunk_size,
    skew,
    n,
    k
) -> None:

    RESULTS_CSV_DIR.mkdir(parents=True, exist_ok=True)

    path = RESULTS_CSV_DIR / "scheduling_comparison.csv"
    new = not path.exists()

    with open(path, "a", newline="") as f:
        writer = csv.writer(f)

        if new:
            writer.writerow([
                "dataset_size",
                "k",
                "n_workers",
                "chunk_size",
                "workload_skew",
                "policy",
                "avg_time",
                "iterations",
                "imbalance_ratio",
                "utilization_percent",
                "idle_time"
            ])

        for policy in ("static", "dynamic"):

            im = s[policy]["imbalance"]

            writer.writerow([
                n,
                k,
                n_workers,
                chunk_size,
                skew,
                policy,
                round(s[policy]["avg_time"], 4),
                s[policy]["iterations"],
                round(im["imbalance_ratio"], 3),
                round(im["utilization_percent"], 1),
                round(im["total_idle_time"], 4)
            ])


# ============================================================
# GENERIC scheduling on top of core.execution.run()
# Works for K-Means and Monte Carlo, in multiprocessing and Dask.
# ============================================================

def task_cost(task) -> float:
    """Estimated cost of one task (bigger = slower)."""
    if isinstance(task, dict):
        for key in ("n_sims", "n_points", "size", "cost"):
            if key in task:
                return float(task[key])
        return 1.0
    if isinstance(task, (tuple, list)) and task and hasattr(task[0], "__len__"):
        return float(len(task[0]))          # K-Means task = (chunk, centers)
    if hasattr(task, "n_points"):
        return float(task.n_points)
    return 1.0


def montecarlo_job(n_simulations, chunk_size, skew=None, seed=42,
                   n_assets=3, confidence_level=0.95):
    """(tasks, worker_fn, combine_fn) for Monte Carlo. skew -> uneven chunks."""
    from core.montecarlo import (build_montecarlo_job, combine_results,
                                 simulate_chunk)
    if not skew:
        return build_montecarlo_job(n_simulations, chunk_size, seed,
                                    n_assets, confidence_level)
    tasks = [{"chunk_id": i, "n_sims": t.n_points, "seed": seed,
              "n_assets": n_assets}
             for i, t in enumerate(make_tasks(n_simulations, chunk_size, skew))]
    return tasks, simulate_chunk, partial(combine_results,
                                          confidence_level=confidence_level)


def kmeans_job(X, initial_centers, chunk_size, skew=None):
    """(tasks, worker_fn, combine_fn) for ONE K-Means iteration (partial sums)."""
    from core.sequential import _chunk_task, _combine
    X = np.ascontiguousarray(X, dtype=np.float64)
    centers = np.asarray(initial_centers, dtype=np.float64)
    tasks = [(X[t.start:t.end], centers)
             for t in make_tasks(len(X), chunk_size, skew)]
    return tasks, _chunk_task, _combine


def plan_indices(tasks, n_workers, strategy="round_robin"):
    """Static plan as task indexes: plan[w] = indexes given to worker w."""
    fake = [Task(i, 0, max(1, int(round(task_cost(t)))))
            for i, t in enumerate(tasks)]

    if callable(strategy):
        assigner = strategy
    elif strategy == "block":
        assigner = assign_block
    elif strategy == "round_robin":
        assigner = assign_round_robin
    elif strategy == "lpt":
        from scheduling.load_balancing import lpt_assign
        assigner = lpt_assign
    else:
        raise ValueError(f"unknown static strategy {strategy!r}")

    return [[t.task_id for t in worker] for worker in assigner(fake, n_workers)]


def build_static_order(plan, n_workers):
    """Turn a plan into a task list for the runners' static rule.

    The runners send task number p to worker p % n_workers. So slot
    r * n_workers + w holds the r-th task of worker w. None = padding.
    """
    rounds = max((len(p) for p in plan), default=0)
    order = []
    for r in range(rounds):
        for w in range(n_workers):
            order.append(plan[w][r] if r < len(plan[w]) else None)
    while order and order[-1] is None:
        order.pop()
    return order


def _padded_worker(worker_fn, item):
    return None if item is None else worker_fn(item)


def run_scheduled_generic(tasks, worker_fn, combine_fn, mode="multiprocessing",
                          n_workers=4, scheduling="dynamic",
                          static_strategy="round_robin", order=None,
                          task_callback=None, **run_kw):
    """run() with a chosen static plan or dynamic order. Returns (result, records).

    static_strategy: "block", "round_robin", "lpt" or a function.
    order: dynamic only, list of task indexes in the order they are submitted
           (for example the biggest task first).
    Records use the ORIGINAL task numbers and have iteration and n_points.
    """
    if scheduling not in ("static", "dynamic"):
        raise ValueError("scheduling must be 'static' or 'dynamic'")

    tasks = list(tasks)
    n = len(tasks)

    if n == 0:
        raise ValueError("tasks is empty")

    if scheduling == "static":
        slots = build_static_order(
            plan_indices(tasks, n_workers, static_strategy), n_workers)
    else:
        slots = list(order) if order is not None else list(range(n))

    if sorted(i for i in slots if i is not None) != list(range(n)):
        raise ValueError("every task must be scheduled exactly once")

    padded = [None if i is None else tasks[i] for i in slots]
    chunk_ids = [t.get("chunk_id", i) if isinstance(t, dict) else i
                 for i, t in enumerate(tasks)]

    def fix(record):
        idx = slots[record["task_id"]]
        if idx is None:
            return None
        rec = dict(record)
        rec.update(task_id=idx, chunk_id=chunk_ids[idx], iteration=0,
                   n_points=int(task_cost(tasks[idx])))
        return rec

    def on_task(record):
        rec = fix(record)
        if rec is not None and task_callback is not None:
            task_callback(rec)

    def combine(partials):
        real = sorted(((i, p) for i, p in zip(slots, partials)
                       if i is not None), key=lambda x: x[0])
        return combine_fn([p for _, p in real])

    result, records = run(
        padded, partial(_padded_worker, worker_fn), combine, mode, n_workers,
        scheduling, task_callback=on_task, **run_kw)

    fixed = [fix(r) for r in records]
    return result, sorted((r for r in fixed if r is not None),
                          key=lambda r: r["task_id"])


def makespan(records):
    """Time from the first task start to the last task end (no start-up cost)."""
    if not records:
        return 0.0
    return (max(r["end_time"] for r in records)
            - min(r["start_time"] for r in records))


def same_result(a, b, tol=1e-9):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(
            same_result(a[k], b[k], tol) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(
            same_result(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, (np.ndarray, float, int)):
        return bool(np.allclose(a, b, rtol=tol, atol=tol))
    return a == b


def append_csv(path, header, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()

    with open(path, "a", newline="") as f:
        writer = csv.writer(f)

        if new:
            writer.writerow(header)

        writer.writerows(rows)


@contextmanager
def shared_dask_client(mode, n_workers):
    """One Dask cluster for all repetitions (None for the other modes)."""
    if mode != "distributed":
        yield None
        return

    from core.dask_runner import create_cluster
    cluster, client = create_cluster(n_workers)

    try:
        yield client
    finally:
        client.close()
        cluster.close()


def measure_generic(job, mode, n_workers, repetitions=3, client=None, **sched):
    """Repeat one scheduling setting. sched = scheduling=..., order=..., ..."""
    tasks, worker_fn, combine_fn = job
    walls, spans, result, records = [], [], None, []

    for _ in range(repetitions):
        t0 = time.perf_counter()
        result, records = run_scheduled_generic(
            tasks, worker_fn, combine_fn, mode, n_workers,
            client=client, **sched)
        walls.append(time.perf_counter() - t0)
        spans.append(makespan(records))

    return {"wall_times": walls, "avg_wall": float(np.mean(walls)),
            "avg_makespan": float(np.mean(spans)),
            "result": result, "records": records}


COMPARISON_HEADER = [
    "problem", "mode", "n_tasks", "n_workers", "workload_skew", "policy",
    "strategy", "avg_wall_time", "avg_makespan", "imbalance_ratio",
    "utilization_percent", "idle_time",
]


def compare_static_dynamic_generic(job, mode="multiprocessing", n_workers=4,
                                   repetitions=3, static_strategy="block",
                                   problem="", skew=None, save=True) -> dict:
    """Static vs dynamic for any job (montecarlo_job / kmeans_job)."""
    from monitoring.monitoring import save_task_records
    from scheduling.load_balancing import analyze_imbalance

    out = {}

    with shared_dask_client(mode, n_workers) as client:
        if mode == "distributed":                       # warm-up, not measured
            measure_generic(job, mode, n_workers, 1, client,
                            scheduling="dynamic")

        for policy in ("static", "dynamic"):
            m = measure_generic(job, mode, n_workers, repetitions, client,
                                scheduling=policy,
                                static_strategy=static_strategy)
            m["imbalance"] = analyze_imbalance(m["records"], n_workers)
            out[policy] = m

    out["same_result"] = same_result(out["static"]["result"],
                                     out["dynamic"]["result"])
    out["dynamic_speedup_over_static"] = (
        out["static"]["avg_makespan"] / out["dynamic"]["avg_makespan"])

    if save:
        rows = []

        for policy in ("static", "dynamic"):
            m, im = out[policy], out[policy]["imbalance"]
            rows.append([
                problem, mode, len(job[0]), n_workers, skew, policy,
                static_strategy if policy == "static" else "-",
                round(m["avg_wall"], 4), round(m["avg_makespan"], 4),
                round(im["imbalance_ratio"], 3),
                round(im["utilization_percent"], 1),
                round(im["total_idle_time"], 4)])
            save_task_records(m["records"],
                              f"task_records_{problem}_{mode}_{policy}.csv",
                              problem, mode, policy)

        append_csv(RESULTS_CSV_DIR / "scheduling_comparison_all.csv",
                   COMPARISON_HEADER, rows)

    return out
