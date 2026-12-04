"""Dask worker failure and recovery (Person 5).

Scenario: start a distributed run, kill one worker while it is busy, detect
the failure, let Dask reschedule the unfinished tasks on the remaining
workers, then check that the final result is still correct.

Events (dicts) follow the shared fault-event format:
    event_type, worker_id (int, same as in the task records), timestamp,
    affected_tasks, recovery_status

What is recovered: every task. Each task carries its own data and (for Monte
Carlo) its own random stream, so Dask can simply run it again on another
worker and get the same numbers. Results that were already finished on the
dead worker are lost with it and are recomputed too.

Limitations:
- Static scheduling does not recover: tasks pinned to the dead worker have
  nowhere to go and never finish. The scenario only works with dynamic.
- Dask gives up on a task (KilledWorker) if it is lost 3 times in a row.
- A task that was running on the dead worker starts again from the beginning.
- Needs at least 2 workers, one has to survive.
- The delay in run_fault_scenario is for the demo only.
- Only worker failure is covered, not the scheduler or the client dying.
"""
import csv
import os
import time
from functools import partial

import numpy as np
import psutil

from core.dask_runner import _timed_task, create_cluster


def _slow(worker_fn, delay, task):
    # demo only: makes each task long enough to kill a worker mid-run
    time.sleep(delay)
    return worker_fn(task)


def results_match(result, expected, tol=1e-9):
    """True if every value in expected is also in result (exact for ints)."""
    for key, exp in expected.items():
        got = result[key]
        if isinstance(exp, (int, float, np.ndarray, np.floating, np.integer)):
            if not np.allclose(got, exp, rtol=tol, atol=tol):
                return False
        elif got != exp:
            return False
    return True


def run_fault_scenario(tasks, worker_fn, combine_fn, expected, n_workers=4,
                       victim=0, kill_after_tasks=3, delay=0.3, on_event=None):
    """Run the tasks on Dask, kill worker `victim`, and check the result."""
    if n_workers < 2:
        raise ValueError("need at least 2 workers (one has to survive)")
    tasks = list(tasks)
    events = []

    def emit(event_type, worker_id, affected, status):
        ev = {"event_type": event_type, "worker_id": worker_id,
              "timestamp": time.time(), "affected_tasks": affected,
              "recovery_status": status}
        events.append(ev)
        if on_event:
            on_event(ev)

    cluster, client = create_cluster(n_workers)
    try:
        slow_fn = partial(_slow, worker_fn, delay)
        run_start = time.time()
        futures = [client.submit(_timed_task, slow_fn, t, i, run_start,
                                 key="task-%d" % i, pure=False)
                   for i, t in enumerate(tasks)]

        workers = client.scheduler_info()["workers"]
        addr = [a for a, w in workers.items() if w["name"] == victim][0]
        victim_id = victim

        # wait until some tasks are done and the victim is busy
        deadline = time.time() + 60
        while time.time() < deadline:
            done = sum(f.status == "finished" for f in futures)
            busy = client.processing().get(addr, ())
            if done >= kill_after_tasks and len(busy) > 0:
                break
            time.sleep(0.02)
        else:
            raise RuntimeError("victim worker never became busy")

        affected = sorted(busy, key=lambda k: int(k.split("-")[1]))
        pid = client.run(os.getpid, workers=[addr])[addr]

        # no restart by the nanny, then a hard kill like a real crash
        cluster.workers[victim].close_gracefully()
        psutil.Process(pid).kill()
        emit("worker_killed", victim_id, affected, "pending")

        # detect: the scheduler no longer lists the worker
        deadline = time.time() + 30
        while addr in client.scheduler_info()["workers"]:
            if time.time() > deadline:
                raise RuntimeError("failure was not detected")
            time.sleep(0.05)
        emit("failure_detected", victim_id, affected, "rescheduling")

        # Dask reruns the lost tasks on the other workers
        outputs = client.gather(futures)
    finally:
        client.close()
        cluster.close()

    records = [o[1] for o in outputs]
    result = combine_fn([o[0] for o in outputs])
    correct = results_match(result, expected)

    moved = {r["worker_id"] for r in records
             if "task-%d" % r["task_id"] in affected}
    still_on_victim = [r["task_id"] for r in records
                       if r["worker_id"] == victim_id]
    recovered = correct and victim_id not in moved and not still_on_victim \
        and len(records) == len(tasks)
    emit("recovered" if recovered else "recovery_failed", victim_id, affected,
         "recovered" if recovered else "failed")

    return {"result": result, "records": records, "events": events,
            "affected_tasks": affected, "rescheduled_on": sorted(moved),
            "correct": correct, "recovered": recovered}


# ---------------------------------------------------------- the two problems
def montecarlo_scenario(n_simulations=2_000_000, chunk_size=100_000, **kw):
    from core.montecarlo import build_montecarlo_job, run_sequential
    tasks, worker_fn, combine_fn = build_montecarlo_job(n_simulations, chunk_size)
    expected = run_sequential(n_simulations, chunk_size)
    return run_fault_scenario(tasks, worker_fn, combine_fn, expected, **kw)


def kmeans_scenario(n_points=200_000, k=3, chunk_size=10_000, **kw):
    # one K-Means iteration: every chunk returns partial sums and counts
    from core.data_generator import generate_dataset
    from core.kmeans import initialize_centroids
    from core.parallel import process_chunk

    X, _, _ = generate_dataset(n_samples=n_points, n_clusters=k, random_state=42)
    centroids = initialize_centroids(X, k, random_state=42)
    tasks = [(X[i:i + chunk_size], centroids)
             for i in range(0, len(X), chunk_size)]

    def combine(partials):
        sums = sum(p[0] for p in partials)
        counts = sum(p[1] for p in partials)
        return {"centers": sums / counts[:, None], "n_points": int(counts.sum())}

    expected = combine([process_chunk(t) for t in tasks])
    return run_fault_scenario(tasks, process_chunk, combine, expected, **kw)


def save_evidence(outputs, folder=None):
    """Save the events and a summary of each scenario to results/csv/.

    outputs: {"montecarlo": out1, "kmeans": out2}, out = run_fault_scenario(...)
    """
    if folder is None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        folder = os.path.join(root, "results", "csv")
    os.makedirs(folder, exist_ok=True)

    event_rows, summary_rows = [], []
    for problem, out in outputs.items():
        for ev in out["events"]:
            event_rows.append({
                "problem": problem,
                "event_type": ev["event_type"],
                "worker_id": ev["worker_id"],
                "timestamp": round(ev["timestamp"], 3),
                "affected_tasks": " ".join(ev["affected_tasks"]),
                "recovery_status": ev["recovery_status"],
            })
        t = {e["event_type"]: e["timestamp"] for e in out["events"]}
        summary_rows.append({
            "problem": problem,
            "killed_worker": out["events"][0]["worker_id"],
            "n_tasks": len(out["records"]),
            "affected_tasks": " ".join(out["affected_tasks"]),
            "rerun_on": " ".join(str(w) for w in out["rescheduled_on"]),
            "detection_seconds": round(t["failure_detected"] - t["worker_killed"], 3),
            "recovery_seconds": round(
                events_end(t) - t["worker_killed"], 3),
            "result_correct": out["correct"],
            "recovered": out["recovered"],
        })

    paths = []
    for name, rows in (("fault_tolerance_events.csv", event_rows),
                       ("fault_tolerance_summary.csv", summary_rows)):
        path = os.path.join(folder, name)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        paths.append(path)
    return paths


def events_end(t):
    # the last event is either "recovered" or "recovery_failed"
    return t.get("recovered", t.get("recovery_failed"))


def _print(name, out):
    print("\n==", name, "==")
    for ev in out["events"]:
        print("  %-16s %-9s %s" % (ev["event_type"], ev["worker_id"],
                                   ev["recovery_status"]))
    print("  affected tasks:", out["affected_tasks"])
    print("  rerun on:", out["rescheduled_on"])
    print("  result correct:", out["correct"], "| recovered:", out["recovered"])


if __name__ == "__main__":
    runs = {"montecarlo": montecarlo_scenario(), "kmeans": kmeans_scenario()}
    _print("Monte Carlo", runs["montecarlo"])
    _print("K-Means", runs["kmeans"])
    for path in save_evidence(runs):
        print("saved", path)