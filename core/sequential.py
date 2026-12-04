import time
import numpy as np

from core.execution import run
from core.kmeans import kmeans, initialize_centroids, assign_clusters
from core.parallel import process_chunk


def _chunk_task(task):
    """One run() task: task = (chunk, centroids)."""
    return process_chunk(task)


def _combine(partials):
    """Add the partial sums and counts of all chunks (partials are in task order)."""
    total_sums = np.zeros_like(partials[0][0])
    total_counts = np.zeros(len(total_sums), dtype=np.int64)
    for sums, counts, _ in partials:
        total_sums += sums
        total_counts += counts
    return total_sums, total_counts


def _run_with_runner(X, k, max_iter, tol, random_state, chunk_size,
                     task_callback, progress_callback, should_stop):
    """K-Means where every iteration goes through run() (mode "sequential").

    Same steps as core/distributed.py: the same chunks, centers and updates.
    """
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D dataset.")

    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite numbers.")

    if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)):
        raise ValueError("k must be an integer.")

    if k < 1 or k > len(X):
        raise ValueError("k must be between 1 and the number of points.")

    if (not isinstance(chunk_size, (int, np.integer))
            or isinstance(chunk_size, (bool, np.bool_)) or chunk_size < 1):
        raise ValueError("chunk_size must be a positive integer.")

    if (not isinstance(max_iter, (int, np.integer))
            or isinstance(max_iter, (bool, np.bool_)) or max_iter < 1):
        raise ValueError("max_iter must be a positive integer.")

    if tol < 0 or not np.isfinite(tol):
        raise ValueError("tol must be a finite non-negative number.")

    run_start = time.time()
    centroids = initialize_centroids(X, k, random_state)
    chunks = [X[i:i + chunk_size] for i in range(0, len(X), chunk_size)]

    task_records = []
    converged = False
    stopped = False
    n_iter = 0

    for iteration in range(max_iter):

        if should_stop is not None and should_stop():
            stopped = True
            break

        # run() times the tasks from its own start, so shift them to the
        # start of the whole run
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

        result, _ = run(tasks, _chunk_task, _combine, "sequential", 1,
                        "dynamic", task_callback=on_task,
                        progress_callback=on_progress,
                        should_stop=should_stop)

        if result is None:
            stopped = True
            break

        total_sums, total_counts = result

        # Empty clusters keep their previous centroid
        new_centroids = centroids.copy()
        used = total_counts > 0
        new_centroids[used] = total_sums[used] / total_counts[used][:, np.newaxis]

        movement = np.max(np.linalg.norm(new_centroids - centroids, axis=1))
        centroids = new_centroids
        n_iter = iteration + 1

        if movement <= tol:
            converged = True
            break

    labels, minimum_distances = assign_clusters(X, centroids)

    if progress_callback is not None and not stopped:
        progress_callback(100.0)

    return {
        "labels": labels,
        "centers": centroids,
        "inertia": float(np.sum(minimum_distances)),
        "n_iter": n_iter,
        "converged": converged,
        "stopped": stopped,
        "task_records": task_records,
        "chunk_size": chunk_size,
        "n_tasks_per_iteration": len(chunks),
    }


def run_sequential(
    X,
    k=3,
    max_iter=100,
    tol=1e-4,
    random_state=42,
    chunk_size=None,
    task_callback=None,
    progress_callback=None,
    should_stop=None
):
    """
    Execute K-Means sequentially using one process.

    Without chunk_size and callbacks this is the plain manual K-Means, the
    baseline for the speedup (no chunks, no task records).

    With chunk_size or any callback, every iteration goes through run()
    (core/execution.py) with mode "sequential": the data is split in chunks
    (10,000 points if only a callback is given) and the result has
    task_records (with "iteration" and "n_points") and "stopped".
    task_callback(record) and progress_callback(percent, 0..100) are called
    from this thread. If should_stop() returns True the run stops and
    "stopped" is True (centers are those of the last finished iteration).

    Returns:
        A dictionary containing clustering results
        and performance measurements.
    """

    X = np.asarray(X, dtype=float)

    # Start measuring execution time
    start_time = time.perf_counter()

    if (chunk_size is None and task_callback is None
            and progress_callback is None and should_stop is None):

        # Run our manually implemented K-Means algorithm
        result = kmeans(
            X,
            k=k,
            max_iter=max_iter,
            tol=tol,
            random_state=random_state
        )
        result["stopped"] = False
        result["task_records"] = []

    else:
        result = _run_with_runner(
            X, k, max_iter, tol, random_state,
            10_000 if chunk_size is None else chunk_size,
            task_callback, progress_callback, should_stop
        )

    # Stop measuring execution time
    end_time = time.perf_counter()

    execution_time = end_time - start_time

    # Prepare the results
    sequential_results = {
        "execution_mode": "Sequential",
        "execution_time_seconds": execution_time,
        "n_samples": X.shape[0],
        "n_features": X.shape[1],
        "n_clusters": k,
        "labels": result["labels"],
        "centers": result["centers"],
        "inertia": result["inertia"],
        "n_iter": result["n_iter"],
        "converged": result["converged"],
        "stopped": result["stopped"],
        "task_records": result["task_records"],
        "chunk_size": result.get("chunk_size"),
        "n_tasks_per_iteration": result.get("n_tasks_per_iteration")
    }

    return sequential_results


# Test sequential execution
if __name__ == "__main__":

    from core.data_generator import generate_dataset

    print("Generating dataset...")

    X, true_labels, true_centers = generate_dataset(
        n_samples=10000,
        n_features=2,
        n_clusters=3,
        random_state=42
    )

    print("Running sequential K-Means...")

    results = run_sequential(
        X,
        k=3,
        max_iter=100,
        random_state=42
    )

    print("\nSEQUENTIAL EXECUTION RESULTS")
    print("--------------------------------")

    print("Execution mode:", results["execution_mode"])
    print("Number of points:", results["n_samples"])
    print("Number of clusters:", results["n_clusters"])

    print("Execution time:",
          results["execution_time_seconds"], "seconds")

    print("Iterations:", results["n_iter"])
    print("Converged:", results["converged"])
    print("Inertia:", results["inertia"])

    print("\nCluster centers:")
    print(results["centers"])