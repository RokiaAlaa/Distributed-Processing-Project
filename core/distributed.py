import time
import numpy as np

from core.dask_runner import create_cluster, run_dask
from core.kmeans import initialize_centroids, assign_clusters


def process_chunk_dask(X_chunk, centroids):
    """
    Process one dataset chunk on a Dask worker.

    Each worker:
    1. Assigns points to their nearest centroid.
    2. Calculates partial sums.
    3. Calculates the number of points per cluster.
    4. Returns its results to the main process.
    """

    start_time = time.perf_counter()

    k = len(centroids)
    n_features = X_chunk.shape[1]

    # Calculate squared Euclidean distances
    distances = (
         np.sum(X_chunk ** 2, axis=1)[:, np.newaxis]
       + np.sum(centroids ** 2, axis=1)[np.newaxis, :]
       - 2 * X_chunk @ centroids.T
                )

    distances = np.maximum(distances, 0)

    # Assign each point to its nearest centroid
    labels = np.argmin(distances, axis=1)

    # Calculate partial sums and counts
    partial_sums = np.zeros((k, n_features))

    for feature in range(n_features):
        partial_sums[:, feature] = np.bincount(
            labels,
            weights=X_chunk[:, feature],
            minlength=k
        )

    partial_counts = np.bincount(
        labels,
        minlength=k
    )

    execution_time = time.perf_counter() - start_time

    return {
        "partial_sums": partial_sums,
        "partial_counts": partial_counts,
        "execution_time": execution_time
    }


def _chunk_task(task):
    """One run_dask task: task = (chunk, centroids)."""
    chunk, centroids = task
    return process_chunk_dask(chunk, centroids)


def _combine(partials):
    """Add the partial sums and counts of all chunks (partials are in task order)."""
    total_sums = np.zeros_like(partials[0]["partial_sums"])
    total_counts = np.zeros(len(total_sums))
    times = []
    for part in partials:
        total_sums += part["partial_sums"]
        total_counts += part["partial_counts"]
        times.append(part["execution_time"])
    return total_sums, total_counts, times


def _check_int(value, name, minimum=1):
    if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)):
        raise ValueError("%s must be an integer." % name)
    if value < minimum:
        raise ValueError("%s must be positive." % name)


def run_distributed(
    X,
    k=3,
    n_workers=4,
    chunk_size=2500,
    max_iter=100,
    tol=1e-4,
    random_state=42,
    scheduling_type="dynamic",
    task_callback=None,
    progress_callback=None,
    should_stop=None
):
    """
    Run manual K-Means using Dask Distributed.

    Every iteration goes through run_dask (core/dask_runner.py) on one
    cluster that is kept for all iterations.

    scheduling_type: "static" or "dynamic".
    task_callback(record): called after every finished task.
    progress_callback(percent): called while the run goes on, ends with 100.
    should_stop(): if it returns True the run stops and "stopped" is True
                   (centers are those of the last finished iteration).

    Task records have the fields of the shared timing record plus
    "iteration" and "n_points"; start_time and end_time are seconds from the
    start of the whole run.
    """

    X = np.asarray(X, dtype=float)

    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D dataset.")

    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values.")

    if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)):
        raise ValueError("k must be an integer.")

    if not 1 <= k <= X.shape[0]:
        raise ValueError("Invalid number of clusters.")

    _check_int(n_workers, "n_workers")
    _check_int(chunk_size, "chunk_size")
    _check_int(max_iter, "max_iter")

    if not np.isscalar(tol) or not np.isfinite(tol) or tol < 0:
        raise ValueError("tol must be non-negative and finite.")

    if scheduling_type not in ("static", "dynamic"):
        raise ValueError("scheduling_type must be 'static' or 'dynamic'.")

    start_time = time.perf_counter()
    run_start = time.time()

    # Initialize centroids using our manual K-Means implementation
    centroids = initialize_centroids(
        X,
        k,
        random_state=random_state
    )

    # Divide the dataset into chunks
    chunks = [
        X[i:i + chunk_size]
        for i in range(0, len(X), chunk_size)
    ]

    task_records = []
    worker_times = []
    converged = False
    stopped = False
    n_iter = 0

    cluster, client = create_cluster(n_workers)

    try:
        for iteration in range(max_iter):

            if should_stop is not None and should_stop():
                stopped = True
                break

            # run_dask times the tasks from its own start, so shift them to
            # the start of the whole run
            offset = time.time() - run_start

            def on_task(record, iteration=iteration, offset=offset):
                record = dict(record)
                record["iteration"] = iteration
                record["n_points"] = len(chunks[record["task_id"]])
                record["start_time"] += offset
                record["end_time"] += offset
                task_records.append(record)
                if task_callback is not None:
                    task_callback(record)

            def on_progress(percent, iteration=iteration):
                if progress_callback is not None:
                    done = iteration + percent / 100.0
                    progress_callback(min(99.0, 100.0 * done / max_iter))

            tasks = [(chunk, centroids) for chunk in chunks]

            result, _ = run_dask(
                tasks, _chunk_task, _combine, n_workers, scheduling_type,
                client=client, task_callback=on_task,
                progress_callback=on_progress, should_stop=should_stop
            )

            if result is None:
                stopped = True
                break

            total_sums, total_counts, times = result
            worker_times.extend(times)

            # Update centroids
            new_centroids = centroids.copy()

            for cluster_id in range(k):

                if total_counts[cluster_id] > 0:

                    new_centroids[cluster_id] = (
                        total_sums[cluster_id]
                        / total_counts[cluster_id]
                    )

            # Check convergence
            movement = np.linalg.norm(
                new_centroids - centroids,
                axis=1
            )

            centroids = new_centroids
            n_iter = iteration + 1

            if np.max(movement) <= tol:
                converged = True
                break

        actual_workers = len(client.scheduler_info()["workers"])

    finally:
        client.close()
        cluster.close()

    # Calculate final assignments and inertia
    labels, minimum_distances = assign_clusters(X, centroids)
    inertia = float(np.sum(minimum_distances))

    if progress_callback is not None and not stopped:
        progress_callback(100.0)

    execution_time = time.perf_counter() - start_time

    return {
        "execution_mode": "Dask Distributed",
        "execution_time_seconds": execution_time,
        "n_samples": X.shape[0],
        "n_features": X.shape[1],
        "n_clusters": k,
        "labels": labels,
        "centers": centroids,
        "inertia": inertia,
        "n_iter": n_iter,
        "converged": converged,
        "n_workers": actual_workers,
        "chunk_size": chunk_size,
        "n_tasks_per_iteration": len(chunks),
        "worker_times": worker_times,
        "scheduling": scheduling_type,
        "stopped": stopped,
        "task_records": task_records
    }


# Test the distributed implementation
if __name__ == "__main__":

    from core.data_generator import generate_dataset

    X, true_labels, true_centers = generate_dataset(
        n_samples=10000,
        n_features=2,
        n_clusters=3,
        random_state=42
    )

    print("Starting Dask Distributed K-Means...")

    result = run_distributed(
        X,
        k=3,
        n_workers=4,
        chunk_size=2500
    )

    print("\nDASK DISTRIBUTED RESULTS")
    print("-----------------------")

    print("Execution time:",
          result["execution_time_seconds"], "seconds")

    print("Number of workers:",
          result["n_workers"])

    print("Number of tasks per iteration:",
          result["n_tasks_per_iteration"])

    print("Iterations:",
          result["n_iter"])

    print("Converged:",
          result["converged"])

    print("Inertia:",
          result["inertia"])

    print("Task records:",
          len(result["task_records"]))

    print("\nDask test completed.")