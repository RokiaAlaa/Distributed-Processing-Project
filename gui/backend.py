"""Single entry point between the GUI and the computational modules."""
import time

from core.data_generator import generate_dataset


def run_experiment(config, X=None, on_task=None, on_progress=None,
                   should_stop=None):
    """Run one experiment. Blocking: call it from a background thread."""
    callbacks = {"task_callback": on_task,
                 "progress_callback": on_progress,
                 "should_stop": should_stop}
    if config["problem"] == "kmeans":
        return _run_kmeans(config, X, callbacks)
    return _run_montecarlo(config, callbacks)


def _run_kmeans(cfg, X, callbacks):
    if X is None:
        X, _, _ = generate_dataset(
            n_samples=cfg["dataset_size"], n_clusters=cfg["k"],
            random_state=cfg["random_seed"])

    common = {"k": cfg["k"], "random_state": cfg["random_seed"],
              "chunk_size": cfg["chunk_size"], **callbacks}
    mode = cfg["execution_mode"]

    if mode == "sequential":
        from core.sequential import run_sequential
        out = run_sequential(X, **common)
    elif mode == "multiprocessing":
        from scheduling.scheduling import run_scheduled
        out = run_scheduled(
            X, n_workers=cfg["n_workers"],
            scheduling=cfg["scheduling_type"], **common)
    else:
        from core.distributed import run_distributed
        out = run_distributed(
            X, n_workers=cfg["n_workers"],
            scheduling_type=cfg["scheduling_type"], **common)

    return {
        "problem": "kmeans",
        "mode": mode,
        "execution_time": out["execution_time_seconds"],
        "summary": {"centers": out["centers"], "inertia": out["inertia"],
                    "iterations": out["n_iter"]},
        "records": out["task_records"],
        "stopped": out["stopped"],
    }


def _run_montecarlo(cfg, callbacks):
    from core.execution import run
    from core.montecarlo import build_montecarlo_job

    tasks, worker_fn, combine_fn = build_montecarlo_job(
        cfg["n_simulations"], cfg["chunk_size"], cfg["random_seed"],
        cfg["n_assets"], cfg["confidence_level"])

    start = time.perf_counter()
    result, records = run(
        tasks, worker_fn, combine_fn, cfg["execution_mode"],
        cfg["n_workers"], cfg["scheduling_type"], **callbacks)

    return {
        "problem": "montecarlo",
        "mode": cfg["execution_mode"],
        "execution_time": time.perf_counter() - start,
        "summary": result,              # None if stopped
        "records": records,
        "stopped": result is None,
    }