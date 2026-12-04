"""Dask Distributed runner (Person 5).

Same generic call as the other runners:
    run_dask(tasks, worker_fn, combine_fn, n_workers, scheduling_type)
returns (combined_result, timing_records).

Timing record: task_id, chunk_id, worker_id (int, 0..n-1), start_time and
end_time (seconds from the start of the run), duration, status ("completed").

- scheduling_type="dynamic": Dask's default behaviour. All tasks are submitted
  and a worker that becomes free takes the next waiting task.
- scheduling_type="static": every task is pinned to one worker BEFORE the run
  starts (round-robin) and cannot move to another worker.
"""
import time

from dask.distributed import Client, LocalCluster, get_worker

from core.execution import timed_task


def _timed_task(worker_fn, task, task_id, run_start):
    """Run one task on a Dask worker (same timing wrapper as the other modes)."""
    return timed_task(worker_fn, task, task_id, run_start,
                      worker_id=int(get_worker().name))


def create_cluster(n_workers):
    """Local Dask cluster: n_workers processes, one thread each."""
    cluster = LocalCluster(
        n_workers=n_workers,
        threads_per_worker=1,
        processes=True,
        dashboard_address=None,
    )
    client = Client(cluster)
    client.wait_for_workers(n_workers)
    return cluster, client


def run_dask(tasks, worker_fn, combine_fn, n_workers=4,
             scheduling_type="dynamic", client=None):
    """Run the tasks on Dask workers and combine the partial results.

    client: optional existing Client. K-Means calls the runner once per
    iteration, so it should create the cluster once (create_cluster) and pass
    the client here, instead of starting a new cluster every iteration.
    """
    if scheduling_type not in ("static", "dynamic"):
        raise ValueError("scheduling_type must be 'static' or 'dynamic'")
    if n_workers < 1:
        raise ValueError("n_workers must be at least 1")
    tasks = list(tasks)
    if not tasks:
        raise ValueError("tasks is empty")

    own_cluster = client is None
    cluster = None
    if own_cluster:
        cluster, client = create_cluster(n_workers)

    try:
        run_start = time.time()
        futures = []
        if scheduling_type == "static":
            addresses = sorted(client.scheduler_info()["workers"])
            for i, task in enumerate(tasks):
                target = addresses[i % len(addresses)]   # fixed before the run
                futures.append(client.submit(
                    _timed_task, worker_fn, task, i, run_start,
                    workers=[target], allow_other_workers=False, pure=False))
        else:
            for i, task in enumerate(tasks):
                futures.append(client.submit(
                    _timed_task, worker_fn, task, i, run_start, pure=False))

        outputs = client.gather(futures)          # same order as tasks
    finally:
        if own_cluster:
            client.close()
            cluster.close()

    partials = [out[0] for out in outputs]
    records = [out[1] for out in outputs]
    return combine_fn(partials), records


if __name__ == "__main__":
    # Quick check: Dask Monte Carlo must match the sequential result.
    from core.montecarlo import build_montecarlo_job, run_sequential

    tasks, worker_fn, combine_fn = build_montecarlo_job(
        n_simulations=1_000_000, chunk_size=100_000)
    expected = run_sequential(n_simulations=1_000_000, chunk_size=100_000)

    for mode in ("dynamic", "static"):
        t0 = time.perf_counter()
        result, records = run_dask(tasks, worker_fn, combine_fn,
                                   n_workers=4, scheduling_type=mode)
        elapsed = time.perf_counter() - t0
        same = all(result[k] == expected[k]
                   for k in ("mean_return", "loss_probability", "var", "worst_case_mean"))
        workers = sorted({r["worker_id"] for r in records})
        print(mode, "| time %.2fs" % elapsed, "| tasks", len(records),
              "| workers used", workers, "| same as sequential:", same)