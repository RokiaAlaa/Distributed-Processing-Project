"""Generic runner for the three execution modes (Person 1).

One call for K-Means and Monte Carlo:

    run(tasks, worker_fn, combine_fn, mode, n_workers, scheduling_type)
        -> (combined_result, task_timing_records)

- tasks:      list of tasks, worker_fn gets one task and returns a partial result
- worker_fn:  top-level function (it has to be picklable)
- combine_fn: gets the list of partial results in task order, returns the result
- mode:       "sequential", "multiprocessing" or "distributed" (Dask)
- scheduling_type: "static" (tasks are pinned to workers before the run,
                   round-robin) or "dynamic" (a free worker takes the next task)

Timing record: task_id, chunk_id, worker_id (int, 0..n-1), start_time and
end_time (seconds from the start of the run), duration, status ("completed").
If a task raises an error the whole run raises it, no partial result is returned.

Optional, for the GUI (all modes). They are called from the process and thread
that called run(), never from the workers:
    task_callback(record)       after every finished task
    progress_callback(percent)  after every finished task, 0..100
    should_stop()               checked about every 0.1 s. If it returns True,
                                the tasks that did not start are cancelled
                                (a task that is already running finishes) and
                                run() returns (None, records_of_finished_tasks).
                                So "result is None" means "stopped".

On Windows, the code that calls run() must be under
`if __name__ == "__main__":` (multiprocessing and Dask start new processes).
"""
import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

MODES = ("sequential", "multiprocessing", "distributed")
SCHEDULING_TYPES = ("static", "dynamic")


def timed_task(worker_fn, task, task_id, run_start, worker_id=None):
    """Run one task and record when and where it ran.

    This is the only timing wrapper: the Dask runner uses it too.
    worker_id=None means "use the process id", run() changes it to 0..n-1.
    """
    start = time.time()
    result = worker_fn(task)
    end = time.time()
    record = {
        "task_id": task_id,
        "chunk_id": task.get("chunk_id", task_id) if isinstance(task, dict) else task_id,
        "worker_id": os.getpid() if worker_id is None else worker_id,
        "start_time": start - run_start,
        "end_time": end - run_start,
        "duration": end - start,
        "status": "completed",
    }
    return result, record


def _check_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("%s must be a positive integer" % name)


def _run_sequential(tasks, worker_fn, run_start, task_callback,
                    progress_callback, should_stop):
    # everything runs in this process, so there is only worker 0
    outputs = [None] * len(tasks)
    for i, task in enumerate(tasks):
        if should_stop is not None and should_stop():
            return outputs, True
        outputs[i] = timed_task(worker_fn, task, i, run_start, 0)
        if task_callback is not None:
            task_callback(outputs[i][1])
        if progress_callback is not None:
            progress_callback(100.0 * (i + 1) / len(tasks))
    return outputs, False


def _collect(futures, process_ids, task_callback, progress_callback,
             should_stop):
    """Wait for pool futures. Returns (outputs in task order, stopped).

    process_ids: dict that turns process ids into 0..n-1 as the first result of
    each process arrives, or None when the tasks already carry a worker id.
    """
    outputs = [None] * len(futures)
    index = {f: i for i, f in enumerate(futures)}
    pending = set(futures)
    finished = 0
    try:
        while pending:
            if should_stop is not None and should_stop():
                return outputs, True
            done, pending = wait(pending, timeout=0.1,
                                 return_when=FIRST_COMPLETED)
            for future in done:
                result, record = future.result()
                if process_ids is not None:
                    pid = record["worker_id"]
                    record["worker_id"] = process_ids.setdefault(
                        pid, len(process_ids))
                outputs[index[future]] = (result, record)
                finished += 1
                if task_callback is not None:
                    task_callback(record)
                if progress_callback is not None:
                    progress_callback(100.0 * finished / len(futures))
        return outputs, False
    finally:
        for future in futures:
            future.cancel()           # only tasks that did not start


def _run_multiprocessing(tasks, worker_fn, n_workers, scheduling_type,
                         run_start, task_callback, progress_callback,
                         should_stop):
    if scheduling_type == "dynamic":
        # one pool: a free process takes the next waiting task
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = [pool.submit(timed_task, worker_fn, t, i, run_start)
                       for i, t in enumerate(tasks)]
            return _collect(futures, {}, task_callback, progress_callback,
                            should_stop)

    # static: one single-process pool per worker, task i always goes to
    # worker i % n_workers (the same rule as the Dask runner)
    pools = [ProcessPoolExecutor(max_workers=1) for _ in range(n_workers)]
    try:
        futures = [pools[i % n_workers].submit(
                       timed_task, worker_fn, t, i, run_start, i % n_workers)
                   for i, t in enumerate(tasks)]
        return _collect(futures, None, task_callback, progress_callback,
                        should_stop)
    finally:
        for pool in pools:
            pool.shutdown()


def run(tasks, worker_fn, combine_fn, mode="sequential", n_workers=4,
        scheduling_type="dynamic", client=None, task_callback=None,
        progress_callback=None, should_stop=None):
    """Run every task in the chosen mode and combine the partial results.

    client: only for mode="distributed". An existing Dask client, so K-Means
    can keep one cluster for all its iterations (see core/dask_runner.py).
    task_callback, progress_callback, should_stop: see the top of this file.
    """
    mode = str(mode).strip().lower()
    if mode not in MODES:
        raise ValueError("mode must be one of %s" % (MODES,))
    if scheduling_type not in SCHEDULING_TYPES:
        raise ValueError("scheduling_type must be 'static' or 'dynamic'")
    if not callable(worker_fn) or not callable(combine_fn):
        raise ValueError("worker_fn and combine_fn must be callable")
    _check_int(n_workers, "n_workers")
    tasks = list(tasks)
    if not tasks:
        raise ValueError("tasks is empty")

    if mode == "distributed":
        from core.dask_runner import run_dask      # imported here: it imports us
        return run_dask(tasks, worker_fn, combine_fn, n_workers,
                        scheduling_type, client=client,
                        task_callback=task_callback,
                        progress_callback=progress_callback,
                        should_stop=should_stop)

    run_start = time.time()
    if mode == "sequential":
        outputs, stopped = _run_sequential(
            tasks, worker_fn, run_start, task_callback, progress_callback,
            should_stop)
    else:
        outputs, stopped = _run_multiprocessing(
            tasks, worker_fn, n_workers, scheduling_type, run_start,
            task_callback, progress_callback, should_stop)

    records = [o[1] for o in outputs if o is not None]
    if stopped:
        return None, records
    return combine_fn([o[0] for o in outputs]), records


if __name__ == "__main__":
    # Quick check: all modes must give the same Monte Carlo result.
    from core.montecarlo import build_montecarlo_job, run_sequential

    tasks, worker_fn, combine_fn = build_montecarlo_job(
        n_simulations=1_000_000, chunk_size=100_000)
    expected = run_sequential(n_simulations=1_000_000, chunk_size=100_000)

    for mode in MODES:
        for scheduling in SCHEDULING_TYPES:
            t0 = time.perf_counter()
            result, records = run(tasks, worker_fn, combine_fn, mode, 4,
                                  scheduling)
            elapsed = time.perf_counter() - t0
            same = all(result[k] == expected[k]
                       for k in ("mean_return", "loss_probability", "var",
                                 "worst_case_mean"))
            workers = sorted({r["worker_id"] for r in records})
            print("%-15s %-8s | time %.2fs | tasks %d | workers %s | same: %s"
                  % (mode, scheduling, elapsed, len(records), workers, same))