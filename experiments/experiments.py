import os
import time
import numpy as np
import pandas as pd
import psutil
import threading
from core.montecarlo import build_montecarlo_job


class PeakMemoryMonitor:

    def __init__(self, interval=0.01):
        self.interval = interval
        self.peak_mb = 0
        self.stop_event = threading.Event()
        self.thread = None

    def get_memory_usage(self):
        try:
            process = psutil.Process(os.getpid())
            processes = [process] + process.children(recursive=True)

            total_memory = 0

            for p in processes:
                try:
                    total_memory += p.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass

            return total_memory / (1024 * 1024)

        except psutil.NoSuchProcess:
            return 0

    def monitor(self):
        while not self.stop_event.is_set():
            current_memory = self.get_memory_usage()
            self.peak_mb = max(self.peak_mb, current_memory)
            self.stop_event.wait(self.interval)

    def __enter__(self):
        self.peak_mb = self.get_memory_usage()

        self.thread = threading.Thread(target=self.monitor)
        self.thread.start()

        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop_event.set()
        self.thread.join()

        self.peak_mb = max(
            self.peak_mb,
            self.get_memory_usage()
        )


from core.data_generator import generate_dataset
from core.kmeans import (
    initialize_centroids,
    assign_clusters,
    update_centroids
)
from core.parallel import process_chunk
from core.execution import run


MODES = ["sequential", "multiprocessing", "distributed"]


def split_dataset(X, chunk_size):
    """Split dataset into smaller chunks."""

    return [
        X[i:i + chunk_size]
        for i in range(0, len(X), chunk_size)
    ]


def kmeans_worker(task):
    """Process one K-Means chunk."""

    return process_chunk(task)


def combine_kmeans_results(partials):
    """Combine partial sums and counts from all chunks."""

    k = partials[0][0].shape[0]
    n_features = partials[0][0].shape[1]

    total_sums = np.zeros((k, n_features))
    total_counts = np.zeros(k, dtype=int)

    for partial_sums, partial_counts, worker_time in partials:
        total_sums += partial_sums
        total_counts += partial_counts

    return total_sums, total_counts


def run_kmeans_experiment(
    X,
    k=3,
    mode="sequential",
    n_workers=4,
    chunk_size=2500,
    max_iter=100,
    tol=1e-4,
    random_state=42
):
    """Run K-Means and measure execution time and peak RAM."""

    start_time = time.perf_counter()
    timeline_offset = 0.0
    all_records = []
    converged = False

    with PeakMemoryMonitor() as memory_monitor:

        centroids = initialize_centroids(X, k, random_state)
        chunks = split_dataset(X, chunk_size)

        for iteration in range(max_iter):

            tasks = [(chunk, centroids) for chunk in chunks]

            iteration_start = time.perf_counter()

            partial_result, records = run(
                tasks=tasks,
                worker_fn=kmeans_worker,
                combine_fn=combine_kmeans_results,
                mode=mode,
                n_workers=n_workers
            )

            iteration_elapsed = time.perf_counter() - iteration_start

            if partial_result is None:
                raise RuntimeError(
                    "Experiment was stopped before completion."
                )

            total_sums, total_counts = partial_result

            new_centroids = centroids.copy()

            for cluster in range(k):

                if total_counts[cluster] > 0:
                    new_centroids[cluster] = (
                        total_sums[cluster] / total_counts[cluster]
                    )

            for record in records:

                record["iteration"] = iteration + 1
                record["n_points"] = len(X)
                record["problem"] = "K-Means"
                record["mode"] = mode

                record["start_time"] += timeline_offset
                record["end_time"] += timeline_offset

            all_records.extend(records)

            timeline_offset += iteration_elapsed

            movement = np.linalg.norm(
                new_centroids - centroids,
                axis=1
            )

            centroids = new_centroids

            if np.max(movement) <= tol:
                converged = True
                break

        labels, minimum_distances = assign_clusters(
            X,
            centroids
        )

        inertia = float(np.sum(minimum_distances))

    execution_time = time.perf_counter() - start_time
    peak_ram_mb = memory_monitor.peak_mb

    for record in all_records:
        record["peak_ram_mb"] = peak_ram_mb

    return {
        "problem": "K-Means",
        "mode": mode,
        "n_samples": len(X),
        "k": k,
        "n_workers": 1 if mode == "sequential" else n_workers,
        "chunk_size": chunk_size,
        "execution_time_seconds": execution_time,
        "peak_ram_mb": peak_ram_mb,
        "inertia": inertia,
        "n_iter": iteration + 1,
        "converged": converged,
        "task_records": all_records
    }


def run_kmeans_k_experiments(
    k_values=(3, 5, 8),
    n_samples=10000,
    repeats=3,
    worker_counts=(2, 4, 8),
    chunk_size=2500
):
    """Compare K-Means performance using different K values."""

    X, _, _ = generate_dataset(
        n_samples=n_samples,
        n_features=2,
        n_clusters=max(k_values),
        random_state=42
    )

    results = []
    all_task_records = []

    modes = ["sequential", "multiprocessing", "distributed"]

    for k in k_values:
        print(f"\nTesting K = {k}")

        for mode in modes:

            workers_to_test = (
                [1] if mode == "sequential"
                else worker_counts
            )

            for workers in workers_to_test:

                for repeat in range(1, repeats + 1):

                    print(
                        f"K={k} | Mode={mode} | "
                        f"Workers={workers} | Repeat={repeat}"
                    )

                    result = run_kmeans_experiment(
                        X=X,
                        k=k,
                        mode=mode,
                        n_workers=workers,
                        chunk_size=chunk_size
                    )

                    result_row = result.copy()
                    task_records = result_row.pop("task_records")

                    result_row["repeat"] = repeat
                    results.append(result_row)

                    for record in task_records:
                        record["k"] = k
                        record["repeat"] = repeat
                        all_task_records.append(record)

    results_df = pd.DataFrame(results)

    summary_df = (
        results_df.groupby(
            ["k", "mode", "n_workers"],
            as_index=False
        )
        .agg(
            average_execution_time=(
                "execution_time_seconds", "mean"
            ),
            average_peak_ram_mb=("peak_ram_mb", "mean"),
            average_inertia=("inertia", "mean"),
            average_iterations=("n_iter", "mean")
        )
    )

    for k in k_values:

        sequential_time = summary_df.loc[
            (summary_df["k"] == k) &
            (summary_df["mode"] == "sequential"),
            "average_execution_time"
        ].iloc[0]

        mask = summary_df["k"] == k

        summary_df.loc[mask, "speedup"] = (
            sequential_time /
            summary_df.loc[mask, "average_execution_time"]
        )

        summary_df.loc[mask, "efficiency"] = (
            summary_df.loc[mask, "speedup"] /
            summary_df.loc[mask, "n_workers"]
        )

    os.makedirs("results/csv", exist_ok=True)

    results_df.to_csv(
        "results/csv/kmeans_k_comparison_results.csv",
        index=False
    )

    summary_df.to_csv(
        "results/csv/kmeans_k_comparison_summary.csv",
        index=False
    )

    pd.DataFrame(all_task_records).to_csv(
        "results/csv/kmeans_k_comparison_task_records.csv",
        index=False
    )

    print("\nK-Means K comparison completed!")
    print("Results saved in results/csv/")

    print(summary_df.to_string(index=False))

    return results_df, summary_df


def run_repeated_experiments(
    X,
    k=3,
    n_workers=4,
    chunk_size=2500,
    repeats=3
):

    all_results = []
    all_records = []

    modes = ["sequential", "multiprocessing", "distributed"]

    for repeat in range(1, repeats + 1):

        print(f"\n========== Repeat {repeat}/{repeats} ==========")

        for mode in modes:

            print(f"Running {mode}...")

            result = run_kmeans_experiment(
                X=X,
                k=k,
                mode=mode,
                n_workers=n_workers,
                chunk_size=chunk_size
            )

            row = {
                "problem": "K-Means",
                "mode": mode,
                "repeat": repeat,
                "n_samples": len(X),
                "k": k,
                "n_workers": 1 if mode == "sequential" else n_workers,
                "chunk_size": chunk_size,
                "execution_time_seconds": result["execution_time_seconds"],
                "inertia": result["inertia"],
                "n_iter": result["n_iter"],
                "converged": result["converged"],
                "peak_ram_mb": result["peak_ram_mb"]
            }

            all_results.append(row)

            for record in result["task_records"]:
                record["repeat"] = repeat
                all_records.append(record)

            print(
                f"Execution time: "
                f"{result['execution_time_seconds']:.4f} seconds"
            )

    results_df = pd.DataFrame(all_results)

    summary_df = (
        results_df
        .groupby(
            ["problem", "mode", "n_samples", "k",
             "n_workers", "chunk_size"],
            as_index=False
        )
        .agg(
            average_execution_time=("execution_time_seconds", "mean"),
            average_inertia=("inertia", "mean"),
            average_iterations=("n_iter", "mean"),
            average_peak_ram_mb=("peak_ram_mb", "mean")
        )
    )

    sequential_time = summary_df.loc[
        summary_df["mode"] == "sequential",
        "average_execution_time"
    ].iloc[0]

    summary_df["speedup"] = (
        sequential_time / summary_df["average_execution_time"]
    )

    summary_df["efficiency"] = (
        summary_df["speedup"] / summary_df["n_workers"]
    )

    os.makedirs("results/csv", exist_ok=True)

    results_df.to_csv(
        "results/csv/kmeans_repeated_results.csv",
        index=False
    )

    summary_df.to_csv(
        "results/csv/kmeans_summary.csv",
        index=False
    )

    records_df = pd.DataFrame(all_records)

    records_df.to_csv(
        "results/csv/kmeans_task_records.csv",
        index=False
    )

    print("\n========== AVERAGE RESULTS ==========")
    print(summary_df.to_string(index=False))

    print("\nCSV files saved successfully!")

    return results_df, summary_df, records_df


def test_kmeans_modes():

    print("Generating dataset...")

    X, labels, centers = generate_dataset(
        n_samples=10000,
        n_features=2,
        n_clusters=3,
        random_state=42
    )

    results = []

    for mode in MODES:

        print(f"\nRunning {mode}...")

        result = run_kmeans_experiment(
            X,
            k=3,
            mode=mode,
            n_workers=4,
            chunk_size=2500
        )

        results.append(result)

        print(
            "Execution time:",
            round(result["execution_time_seconds"], 4),
            "seconds"
        )

        print("Inertia:", round(result["inertia"], 4))
        print("Iterations:", result["n_iter"])
        print("Converged:", result["converged"])
        print("Peak RAM:", round(result["peak_ram_mb"], 2), "MB")
        print("Task records:", len(result["task_records"]))

    return results


def run_kmeans_size_experiments(
    dataset_sizes=(10_000, 100_000, 1_000_000),
    repeats=3,
    k=3,
    worker_counts=(2, 4, 8),
    chunk_size=2500
):

    all_results = []
    all_records = []

    for size in dataset_sizes:

        print(f"\n{'=' * 55}")
        print(f"DATASET SIZE: {size:,}")
        print(f"{'=' * 55}")

        X, labels, centers = generate_dataset(
            n_samples=size,
            n_features=2,
            n_clusters=3,
            random_state=42
        )

        for repeat in range(1, repeats + 1):

            print(f"\nRepeat {repeat}/{repeats}")

            # Run sequential only once
            modes_to_run = [
                ("sequential", 1)
            ]

            # Test different worker counts
            for workers in worker_counts:
                modes_to_run.append(("multiprocessing", workers))
                modes_to_run.append(("distributed", workers))

            for mode, workers in modes_to_run:

                print(f"Running {mode} with {workers} workers...")

                result = run_kmeans_experiment(
                    X=X,
                    k=k,
                    mode=mode,
                    n_workers=workers,
                    chunk_size=chunk_size
                )

                all_results.append({
                    "problem": "K-Means",
                    "dataset_size": size,
                    "mode": mode,
                    "repeat": repeat,
                    "k": k,
                    "n_workers": workers,
                    "chunk_size": chunk_size,
                    "execution_time_seconds":
                        result["execution_time_seconds"],
                    "inertia": result["inertia"],
                    "n_iter": result["n_iter"],
                    "converged": result["converged"],
                    "peak_ram_mb": result["peak_ram_mb"]
                })

                for record in result["task_records"]:
                    record["repeat"] = repeat
                    record["dataset_size"] = size
                    all_records.append(record)

                print(
                    f"Time: {result['execution_time_seconds']:.4f}s"
                )

        del X

    results_df = pd.DataFrame(all_results)

    summary_df = (
        results_df
        .groupby(
            ["problem", "dataset_size", "mode", "k",
             "n_workers", "chunk_size"],
            as_index=False
        )
        .agg(
            average_execution_time=("execution_time_seconds", "mean"),
            average_inertia=("inertia", "mean"),
            average_iterations=("n_iter", "mean"),
            average_peak_ram_mb=("peak_ram_mb", "mean")
        )
    )

    summary_df["speedup"] = summary_df.apply(
        lambda row: (
            summary_df[
                (summary_df["dataset_size"] == row["dataset_size"]) &
                (summary_df["mode"] == "sequential")
            ]["average_execution_time"].iloc[0]
            / row["average_execution_time"]
        ),
        axis=1
    )

    summary_df["efficiency"] = (
        summary_df["speedup"] / summary_df["n_workers"]
    )

    os.makedirs("results/csv", exist_ok=True)

    results_df.to_csv(
        "results/csv/kmeans_dataset_size_results.csv",
        index=False
    )

    summary_df.to_csv(
        "results/csv/kmeans_dataset_size_summary.csv",
        index=False
    )

    pd.DataFrame(all_records).to_csv(
        "results/csv/kmeans_dataset_size_task_records.csv",
        index=False
    )

    print("\n========== DATASET SIZE SUMMARY ==========")
    print(summary_df.to_string(index=False))

    print("\nDataset size experiments completed!")
    print("CSV files saved in results/csv/")

    return results_df, summary_df, pd.DataFrame(all_records)

def run_montecarlo_experiment(
    n_simulations,
    mode="sequential",
    n_workers=4,
    chunk_size=100_000
):

    start_time = time.perf_counter()

    with PeakMemoryMonitor() as memory_monitor:

        tasks, worker_fn, combine_fn = build_montecarlo_job(
            n_simulations=n_simulations,
            chunk_size=chunk_size,
            seed=42
        )

        result, records = run(
            tasks=tasks,
            worker_fn=worker_fn,
            combine_fn=combine_fn,
            mode=mode,
            n_workers=n_workers
        )

    execution_time = time.perf_counter() - start_time

    if result is None:
        raise RuntimeError("Monte Carlo experiment was stopped.")

    peak_ram_mb = memory_monitor.peak_mb

    for record in records:
        record["peak_ram_mb"] = peak_ram_mb

    return {
        "problem": "Monte Carlo",
        "mode": mode,
        "n_simulations": n_simulations,
        "n_workers": 1 if mode == "sequential" else n_workers,
        "chunk_size": chunk_size,
        "execution_time_seconds": execution_time,
        "peak_ram_mb": peak_ram_mb,
        "mean_return": result["mean_return"],
        "loss_probability": result["loss_probability"],
        "var": result["var"],
        "worst_case_mean": result["worst_case_mean"],
        "task_records": records
    }


def test_montecarlo_modes():

    n_simulations = 100_000

    for mode in MODES:

        print(f"\nRunning Monte Carlo - {mode}...")

        result = run_montecarlo_experiment(
            n_simulations=n_simulations,
            mode=mode,
            n_workers=4,
            chunk_size=10_000
        )

        print(
            "Execution Time:",
            round(result["execution_time_seconds"], 4)
        )

        print("Mean Return:", result["mean_return"])
        print("Loss Probability:", result["loss_probability"])
        print("VaR:", result["var"])
        print("Peak RAM:", round(result["peak_ram_mb"], 2), "MB")
        print("Task Records:", len(result["task_records"]))


def run_montecarlo_size_experiments(
    simulation_sizes=(100_000, 1_000_000, 10_000_000),
    repeats=3,
    worker_counts=(2, 4, 8),
    chunk_size=100_000
):
    all_results = []
    all_records = []

    for size in simulation_sizes:

        print(f"\n{'=' * 50}")
        print(f"MONTE CARLO: {size:,} simulations")
        print(f"{'=' * 50}")

        for repeat in range(1, repeats + 1):

            print(f"\nRepeat {repeat}/{repeats}")

            # 1. Sequential: one worker only
            print("Running Sequential...")

            result = run_montecarlo_experiment(
                n_simulations=size,
                mode="sequential",
                n_workers=1,
                chunk_size=chunk_size
            )

            all_results.append({
                "problem": "Monte Carlo",
                "n_simulations": size,
                "mode": "sequential",
                "repeat": repeat,
                "n_workers": 1,
                "chunk_size": chunk_size,
                "execution_time_seconds": result["execution_time_seconds"],
                "mean_return": result["mean_return"],
                "loss_probability": result["loss_probability"],
                "var": result["var"],
                "worst_case_mean": result["worst_case_mean"],
                "peak_ram_mb": result["peak_ram_mb"]
            })

            for record in result["task_records"]:
                record["repeat"] = repeat
                record["n_simulations"] = size
                record["problem"] = "Monte Carlo"
                record["mode"] = "sequential"
                all_records.append(record)

            print(
                f"Sequential Time: "
                f"{result['execution_time_seconds']:.4f} seconds"
            )

            # 2. Multiprocessing and Distributed
            for mode in ["multiprocessing", "distributed"]:

                for workers in worker_counts:

                    print(f"\nRunning {mode} with {workers} workers...")

                    result = run_montecarlo_experiment(
                        n_simulations=size,
                        mode=mode,
                        n_workers=workers,
                        chunk_size=chunk_size
                    )

                    all_results.append({
                        "problem": "Monte Carlo",
                        "n_simulations": size,
                        "mode": mode,
                        "repeat": repeat,
                        "n_workers": workers,
                        "chunk_size": chunk_size,
                        "execution_time_seconds":
                            result["execution_time_seconds"],
                        "mean_return": result["mean_return"],
                        "loss_probability": result["loss_probability"],
                        "var": result["var"],
                        "worst_case_mean": result["worst_case_mean"],
                        "peak_ram_mb": result["peak_ram_mb"]
                    })

                    for record in result["task_records"]:
                        record["repeat"] = repeat
                        record["n_simulations"] = size
                        record["problem"] = "Monte Carlo"
                        record["mode"] = mode
                        record["n_workers"] = workers
                        all_records.append(record)

                    print(
                        f"Execution Time: "
                        f"{result['execution_time_seconds']:.4f} seconds"
                    )

    # Convert results to DataFrame
    results_df = pd.DataFrame(all_results)

    # Calculate average results
    summary_df = (
        results_df
        .groupby(
            ["problem", "n_simulations", "mode",
             "n_workers", "chunk_size"],
            as_index=False
        )
        .agg(
            average_execution_time=("execution_time_seconds", "mean"),
            average_mean_return=("mean_return", "mean"),
            average_loss_probability=("loss_probability", "mean"),
            average_var=("var", "mean"),
            average_peak_ram_mb=("peak_ram_mb", "mean")
        )
    )

    # Calculate Speedup
    summary_df["speedup"] = summary_df.apply(
        lambda row: (
            summary_df[
                (summary_df["n_simulations"] == row["n_simulations"]) &
                (summary_df["mode"] == "sequential")
            ]["average_execution_time"].iloc[0]
            / row["average_execution_time"]
        ),
        axis=1
    )

    # Calculate Efficiency
    summary_df["efficiency"] = (
        summary_df["speedup"] / summary_df["n_workers"]
    )

    # Save CSV files
    os.makedirs("results/csv", exist_ok=True)

    results_df.to_csv(
        "results/csv/montecarlo_results.csv",
        index=False
    )

    summary_df.to_csv(
        "results/csv/montecarlo_summary.csv",
        index=False
    )

    records_df = pd.DataFrame(all_records)

    records_df.to_csv(
        "results/csv/montecarlo_task_records.csv",
        index=False
    )

    print("\n========== MONTE CARLO SUMMARY ==========")
    print(summary_df.to_string(index=False))

    print("\nMonte Carlo experiments completed!")
    print("CSV files saved in results/csv/")

    return results_df, summary_df, records_df


def run_chunk_size_experiments(
    chunk_sizes=(100, 1000, 10000, 50000),
    repeats=3,
    kmeans_size=10000,
    montecarlo_size=1000000,
    n_workers=4
):

    all_results = []
    all_records = []

    print("Generating K-Means dataset...")

    X, _, _ = generate_dataset(
        n_samples=kmeans_size,
        n_features=2,
        n_clusters=3,
        random_state=42
    )

    for problem in ["K-Means", "Monte Carlo"]:

        print(f"\n{'=' * 50}")
        print(f"CHUNK SIZE EXPERIMENTS: {problem}")
        print(f"{'=' * 50}")

        for chunk_size in chunk_sizes:

            for repeat in range(1, repeats + 1):

                for mode in MODES:

                    print(
                        f"{problem} | Chunk: {chunk_size} | "
                        f"Repeat: {repeat} | Mode: {mode}"
                    )

                    if problem == "K-Means":

                        result = run_kmeans_experiment(
                            X=X,
                            k=3,
                            mode=mode,
                            n_workers=n_workers,
                            chunk_size=chunk_size
                        )

                    else:

                        result = run_montecarlo_experiment(
                            n_simulations=montecarlo_size,
                            mode=mode,
                            n_workers=n_workers,
                            chunk_size=chunk_size
                        )

                    row = {
                        "problem": problem,
                        "mode": mode,
                        "repeat": repeat,
                        "n_workers": result["n_workers"],
                        "chunk_size": chunk_size,
                        "execution_time_seconds":
                            result["execution_time_seconds"],
                        "peak_ram_mb": result["peak_ram_mb"]
                    }

                    all_results.append(row)

                    for record in result["task_records"]:
                        record["problem"] = problem
                        record["mode"] = mode
                        record["repeat"] = repeat
                        record["chunk_size"] = chunk_size
                        all_records.append(record)

                    print(
                        f"Execution Time: "
                        f"{result['execution_time_seconds']:.4f}s"
                    )

    results_df = pd.DataFrame(all_results)

    summary_df = (
        results_df
        .groupby(
            ["problem", "mode", "n_workers", "chunk_size"],
            as_index=False
        )
        .agg(
            average_execution_time=(
                "execution_time_seconds", "mean"
            ),
            average_peak_ram_mb=("peak_ram_mb", "mean")
        )
    )

    summary_df["speedup"] = summary_df.apply(
        lambda row: (
            summary_df[
                (summary_df["problem"] == row["problem"]) &
                (summary_df["chunk_size"] == row["chunk_size"]) &
                (summary_df["mode"] == "sequential")
            ]["average_execution_time"].iloc[0]
            / row["average_execution_time"]
        ),
        axis=1
    )

    summary_df["efficiency"] = (
        summary_df["speedup"] / summary_df["n_workers"]
    )

    os.makedirs("results/csv", exist_ok=True)

    results_df.to_csv(
        "results/csv/chunk_size_results.csv",
        index=False
    )

    summary_df.to_csv(
        "results/csv/chunk_size_summary.csv",
        index=False
    )

    records_df = pd.DataFrame(all_records)

    records_df.to_csv(
        "results/csv/chunk_size_task_records.csv",
        index=False
    )

    print("\n========== CHUNK SIZE SUMMARY ==========")
    print(summary_df.to_string(index=False))

    print("\nChunk size experiments completed!")
    print("CSV files saved in results/csv/")

    return results_df, summary_df, records_df


if __name__ == "__main__":
    run_montecarlo_size_experiments()