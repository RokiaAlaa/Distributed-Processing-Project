
# Static and Dynamic Task Scheduling for multicore K-Means.

from __future__ import annotations

import csv
import math
import multiprocessing as mp
import queue
import time

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Union

import numpy as np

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
