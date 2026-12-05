"""Dask Distributed runner (Person 5).

Same generic call as the other runners:
    run_dask(tasks, worker_fn, combine_fn, n_workers, scheduling_type)
returns (combined_result, timing_records).

Optional, for the GUI (all called from the thread that calls run_dask):
    task_callback(record)      after every finished task
    progress_callback(percent) after every finished task, 0..100
    should_stop()              checked about every 0.1 s; if it returns True the
                               tasks that did not start are cancelled and
                               (None, records_so_far) is returned

Timing record: task_id, chunk_id, worker_id (int, 0..n-1), start_time and
end_time (seconds from the start of the run), duration, status ("completed").

- scheduling_type="dynamic": Dask's default behaviour. All tasks are submitted
  and a worker that becomes free takes the next waiting task.
- scheduling_type="static": every task is pinned to one worker BEFORE the run
  starts (round-robin) and cannot move to another worker.
"""
import time

from dask.distributed import Client, LocalCluster, get_worker, wait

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
             scheduling_type="dynamic", client=None, task_callback=None,
             progress_callback=None, should_stop=None):
    """Run the tasks on Dask workers and combine the partial results.

    client: optional existing Client. K-Means calls the runner once per
    iteration, so it should create the cluster once (create_cluster) and pass
    the client here, instead of starting a new cluster every iteration.

    If should_stop() returns True the run is stopped: the result is None and
    the records are only those of the tasks that finished.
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

        index = {f.key: i for i, f in enumerate(futures)}
        partials = [None] * len(futures)
        records = []
        pending = set(futures)
        stopped = False

        while pending:
            if should_stop is not None and should_stop():
                client.cancel(futures)
                stopped = True
                break
            try:
                done, pending = wait(pending, timeout=0.1,
                                     return_when="FIRST_COMPLETED")
            except TimeoutError:
                continue                  # nothing finished yet, check stop again
            for future in done:
                result, record = future.result()
                partials[index[future.key]] = result
                records.append(record)
                if task_callback is not None:
                    task_callback(record)
                if progress_callback is not None:
                    progress_callback(100.0 * len(records) / len(futures))
    except BaseException:
        client.cancel(futures)
        raise
    finally:
        if own_cluster:
            client.close()
            cluster.close()

    records.sort(key=lambda r: r["task_id"])
    if stopped:
        return None, records
    return combine_fn(partials), records       # partials are in task order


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