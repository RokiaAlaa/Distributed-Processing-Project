"""Single entry point between the GUI and the computational modules."""
import time

from core.data_generator import generate_dataset


def run_experiment(config, X=None, on_task=None, on_progress=None,
                   should_stop=None):
    """Run one experiment. Blocking: call it from a background thread."""
    if config["problem"] == "kmeans":
        return _run_kmeans(config, X, on_task, on_progress, should_stop)
    return _run_montecarlo(config)


def _run_kmeans(cfg, X, on_task, on_progress, should_stop):
    if X is None:
        X, _, _ = generate_dataset(
            n_samples=cfg["dataset_size"], n_clusters=cfg["k"],
            random_state=cfg["random_seed"])

    common = {"k": cfg["k"], "random_state": cfg["random_seed"]}
    parallel = {"n_workers": cfg["n_workers"], "chunk_size": cfg["chunk_size"]}
    mode = cfg["execution_mode"]

    if mode == "sequential":
        from core.sequential import run_sequential
        out = run_sequential(X, **common)
    elif mode == "multiprocessing":
        from scheduling.scheduling import run_scheduled
        out = run_scheduled(
            X, scheduling=cfg["scheduling_type"], task_callback=on_task,
            progress_callback=on_progress, should_stop=should_stop,
            **common, **parallel)
    else:
        from core.distributed import run_distributed
        out = run_distributed(X, **common, **parallel)

    return {
        "problem": "kmeans",
        "mode": mode,
        "execution_time": out["execution_time_seconds"],
        "summary": {"centers": out["centers"], "inertia": out["inertia"],
                    "iterations": out["n_iter"]},
        "records": out.get("task_records", []),
        "stopped": out.get("stopped", False),
    }


def _run_montecarlo(cfg):
    from core.execution import run
    from core.montecarlo import build_montecarlo_job

    tasks, worker_fn, combine_fn = build_montecarlo_job(
        cfg["n_simulations"], cfg["chunk_size"], cfg["random_seed"],
        cfg["n_assets"], cfg["confidence_level"])

    start = time.perf_counter()
    result, records = run(tasks, worker_fn, combine_fn,
                          cfg["execution_mode"], cfg["n_workers"],
                          cfg["scheduling_type"])

    return {
        "problem": "montecarlo",
        "mode": cfg["execution_mode"],
        "execution_time": time.perf_counter() - start,
        "summary": result,
        "records": records,
        "stopped": False,
    }


if __name__ == "__main__":
    base = {"n_workers": 2, "chunk_size": 10_000, "scheduling_type": "dynamic",
            "random_seed": 42, "k": 3, "dataset_size": 50_000,
            "n_simulations": 100_000, "n_assets": 3, "confidence_level": 0.95}

    for problem in ("kmeans", "montecarlo"):
        for mode in ("sequential", "multiprocessing", "distributed"):
            out = run_experiment(
                {**base, "problem": problem, "execution_mode": mode})
            print(problem, mode, round(out["execution_time"], 2), "s")