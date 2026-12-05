from __future__ import annotations

import csv
import json
import os
import threading
import time
from pathlib import Path

import psutil

RESULTS_CSV_DIR = Path(__file__).resolve().parents[1] / "results" / "csv"
MB = 1024 * 1024

SNAPSHOT_KEYS = (
    "timestamp", "elapsed_time", "cpu_percent", "ram_percent", "ram_used_mb",
    "run_ram_mb", "peak_ram_mb", "active_workers", "completed_tasks",
    "failed_tasks", "progress_percent", "recovery_status",
)

RECORD_COLUMNS = [
    "problem", "mode", "scheduling", "iteration", "task_id", "chunk_id",
    "worker_id", "start_time", "end_time", "duration", "n_points", "status",
]


def process_tree_rss_mb(pid=None):
    """RAM (MB) of this process + all its children."""
    try:
        main = psutil.Process(pid or os.getpid())
        total = main.memory_info().rss

        children = main.children(recursive=True)

        for child in children:
            try:
                total += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

        return total / MB

    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return 0.0


def save_task_records(records, filename, problem="", mode="", scheduling="",
                      folder=None):
    """Save task timing records to a CSV file."""
    if folder:
        folder = Path(folder)
    else:
        folder = RESULTS_CSV_DIR

    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=RECORD_COLUMNS,
            extrasaction="ignore",
            restval=""
        )

        writer.writeheader()

        for record in records:
            row = {
                "problem": problem,
                "mode": mode,
                "scheduling": scheduling,
                "iteration": 0
            }

            row.update(record)
            writer.writerow(row)

    return path


class Monitor:
    """Collects live numbers while a run is going on."""

    def __init__(self, n_workers=1, total_tasks=None, problem="", mode="",
                 scheduling="", interval=0.2, history_limit=20000):

        self.n_workers = int(n_workers)
        self.total_tasks = total_tasks
        self.problem = problem
        self.mode = mode
        self.scheduling = scheduling
        self.interval = interval
        self.history_limit = history_limit

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread = None

        self._reset()

    def _reset(self):
        self._records = []
        self._events = []
        self._dead = set()
        self._affected = set()

        self._progress = 0.0
        self._t0 = None
        self._t_end = None
        self._cpu = 0.0
        self._run_ram = 0.0

        self.peak_ram_mb = 0.0
        self.history = []

    # lifecycle

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return self

        self._reset()
        self._stop_evt.clear()

        psutil.cpu_percent(None)

        self._t0 = time.time()

        self._sample()

        self._thread = threading.Thread(
            target=self._loop,
            daemon=True
        )

        self._thread.start()

        return self

    def stop(self):
        self._stop_evt.set()

        if self._thread is not None:
            self._thread.join(timeout=2)

        with self._lock:
            if self._t0 is not None and self._t_end is None:
                self._t_end = time.time()

        self._sample()

        return self.snapshot()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    def _loop(self):
        while not self._stop_evt.wait(self.interval):
            self._sample()

    def _sample(self):
        cpu = psutil.cpu_percent(None)
        ram = process_tree_rss_mb()

        with self._lock:
            self._cpu = cpu
            self._run_ram = ram

            if ram > self.peak_ram_mb:
                self.peak_ram_mb = ram

            if len(self.history) < self.history_limit:
                self.history.append(self._build())

    # callbacks

    def on_task(self, record):
        """Called after every finished task."""
        with self._lock:
            self._records.append(dict(record))

    def on_progress(self, percent):
        """Update the current progress percentage."""
        with self._lock:
            self._progress = float(percent)

    def on_event(self, event):
        """Receive fault events from Person 5."""
        with self._lock:
            self._events.append(dict(event))

            if event.get("event_type") in (
                "worker_killed",
                "failure_detected"
            ):
                self._dead.add(event.get("worker_id"))

                affected_tasks = event.get("affected_tasks") or ()
                self._affected.update(affected_tasks)

    def callbacks(self):
        return {
            "task_callback": self.on_task,
            "progress_callback": self.on_progress
        }

    # readings

    def _build(self):
        """Build the current monitoring snapshot."""
        now = time.time()

        running = self._t0 is not None and self._t_end is None

        if self._t_end:
            end = self._t_end
        else:
            end = now

        if self._t0:
            elapsed = end - self._t0
        else:
            elapsed = 0.0

        ok = 0

        for r in self._records:
            if r.get("status", "completed") == "completed":
                ok += 1

        bad = len(self._records) - ok

        vm = psutil.virtual_memory()

        last = None
        if self._events:
            last = self._events[-1]

        if running:
            active_workers = self.n_workers - len(self._dead)
            active_workers = max(active_workers, 0)
        else:
            active_workers = 0

        recovery_status = None
        if last:
            recovery_status = last.get("recovery_status")

        return {
            "timestamp": now,
            "elapsed_time": elapsed,
            "cpu_percent": self._cpu,
            "ram_percent": vm.percent,
            "ram_used_mb": vm.used / MB,
            "run_ram_mb": self._run_ram,
            "peak_ram_mb": self.peak_ram_mb,
            "active_workers": active_workers,
            "completed_tasks": ok,
            "failed_tasks": bad + len(self._affected),
            "progress_percent": self._progress,
            "recovery_status": recovery_status
        }

    def snapshot(self):
        """Current numbers for the Live Monitor."""
        with self._lock:
            return self._build()

    @property
    def records(self):
        with self._lock:
            return list(self._records)

    @property
    def events(self):
        with self._lock:
            return list(self._events)

    def summary(self):
        snap = self.snapshot()

        records = self.records
        events = self.events

        per = {}

        for r in records:
            w = r.get("worker_id", 0)

            if w not in per:
                per[w] = {
                    "worker_id": w,
                    "n_tasks": 0,
                    "busy_time": 0.0
                }

            per[w]["n_tasks"] += 1
            per[w]["busy_time"] += float(r.get("duration", 0.0))

        durations = []

        for r in records:
            durations.append(float(r.get("duration", 0.0)))

        if durations:
            avg_task_time = sum(durations) / len(durations)
            max_task_time = max(durations)
        else:
            avg_task_time = 0.0
            max_task_time = 0.0

        per_worker = []

        for w in sorted(per, key=str):
            per_worker.append(per[w])

        return {
            "problem": self.problem,
            "mode": self.mode,
            "scheduling": self.scheduling,
            "total_time": snap["elapsed_time"],
            "peak_ram_mb": snap["peak_ram_mb"],
            "completed_tasks": snap["completed_tasks"],
            "failed_tasks": snap["failed_tasks"],
            "avg_task_time": avg_task_time,
            "max_task_time": max_task_time,
            "per_worker": per_worker,
            "events": events
        }

    # saving

    def save_records(self, filename, folder=None):
        return save_task_records(
            self.records,
            filename,
            self.problem,
            self.mode,
            self.scheduling,
            folder
        )

    def save_sample_output(self, filename="sample_monitoring_output.json",
                           folder=None, max_snapshots=40):

        if folder:
            folder = Path(folder)
        else:
            folder = RESULTS_CSV_DIR

        folder.mkdir(parents=True, exist_ok=True)

        step = max(1, len(self.history) // max_snapshots)

        data = {
            "snapshots": self.history[::step],
            "summary": self.summary()
        }

        path = folder / filename

        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)

        return path


def _chain(*fns):
    fns = [f for f in fns if f is not None]

    def call(x):
        for f in fns:
            f(x)

    return call


def run_monitored(tasks, worker_fn, combine_fn, mode="multiprocessing",
                  n_workers=4, scheduling_type="dynamic", problem="",
                  interval=0.2, task_callback=None, progress_callback=None,
                  **run_kw):
    """run() + a Monitor. Returns (result, records, monitor)."""
    from core.execution import run

    workers = n_workers

    if mode == "sequential":
        workers = 1

    mon = Monitor(
        workers,
        len(tasks),
        problem,
        mode,
        scheduling_type,
        interval
    )

    mon.start()

    try:
        result, records = run(
            tasks,
            worker_fn,
            combine_fn,
            mode,
            n_workers,
            scheduling_type,
            task_callback=_chain(mon.on_task, task_callback),
            progress_callback=_chain(mon.on_progress, progress_callback),
            **run_kw
        )

    finally:
        mon.stop()

    return result, records, mon


if __name__ == "__main__":
    # python -m monitoring.monitoring (from the project root)
    from core.montecarlo import build_montecarlo_job

    tasks, fn, combine = build_montecarlo_job(
        2_000_000,
        chunk_size=100_000
    )

    result, records, mon = run_monitored(
        tasks,
        fn,
        combine,
        "multiprocessing",
        4,
        "dynamic",
        problem="montecarlo"
    )

    for s in mon.history[::max(1, len(mon.history) // 8)]:
        print(
            "t=%.2fs cpu=%.0f%% ram=%.0fMB tasks=%d progress=%.0f%%" % (
                s["elapsed_time"],
                s["cpu_percent"],
                s["run_ram_mb"],
                s["completed_tasks"],
                s["progress_percent"]
            )
        )

    print("peak RAM: %.0f MB" % mon.peak_ram_mb)

    print(mon.save_sample_output())

    print(mon.save_records(
        "task_records_montecarlo_multiprocessing.csv"
    ))
```
