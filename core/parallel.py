import time
import os
import numpy as np

from concurrent.futures import ProcessPoolExecutor


def process_chunk(args):
    """
    Process one chunk of the dataset.

    Each worker:
    1. Assigns points to their nearest centroid.
    2. Calculates partial sums.
    3. Calculates partial counts.
    """

    X_chunk, centroids = args

    start_time = time.perf_counter()

    # Calculate squared Euclidean distances
    distances = (
        np.sum(X_chunk ** 2, axis=1)[:, np.newaxis]
        + np.sum(centroids ** 2, axis=1)[np.newaxis, :]
        - 2 * X_chunk @ centroids.T
    )

    distances = np.maximum(distances, 0)

    # Assign each point to its nearest cluster
    labels = np.argmin(distances, axis=1)

    k = len(centroids)
    n_features = X_chunk.shape[1]

    # Calculate partial sums and counts
    partial_sums = np.zeros((k, n_features))
    partial_counts = np.bincount(labels, minlength=k)

    np.add.at(partial_sums, labels, X_chunk)

    worker_time = time.perf_counter() - start_time

    return partial_sums, partial_counts, worker_time


def split_dataset(X, chunk_size):
    """Divide the dataset into chunks."""

    return [
        X[i:i + chunk_size]
        for i in range(0, len(X), chunk_size)
    ]


def run_parallel(
    X,
    k=3,
    n_workers=4,
    chunk_size=2500,
    max_iter=100,
    tol=1e-4,
    random_state=42
):
    """
    Run manual K-Means using multiprocessing.

    Workers calculate partial sums and counts.
    The main process combines them to update centroids.
    """

    X = np.asarray(X, dtype=float)

    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D dataset.")

    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite numbers.")

    if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)):
        raise ValueError("k must be an integer.")

    if k < 1 or k > len(X):
        raise ValueError("Invalid number of clusters.")

    if not isinstance(n_workers, (int, np.integer)) or isinstance(n_workers, (bool, np.bool_)):
        raise ValueError("n_workers must be an integer.")

    if n_workers < 1:
        raise ValueError("n_workers must be at least 1.")

    if not isinstance(chunk_size, (int, np.integer)) or isinstance(chunk_size, (bool, np.bool_)):
        raise ValueError("chunk_size must be an integer.")

    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1.")

    if not isinstance(max_iter, (int, np.integer)) or isinstance(max_iter, (bool, np.bool_)):
        raise ValueError("max_iter must be an integer.")

    if max_iter < 1:
        raise ValueError("max_iter must be at least 1.")

    if tol < 0 or not np.isfinite(tol):
        raise ValueError("tol must be non-negative and finite.")

    
    # Start measuring execution time
    start_time = time.perf_counter()

    # Import the same initialization function as manual K-Means
    from kmeans.algorithm import initialize_centroids

    # Initialize the centroids
    centroids = initialize_centroids(
        X, k, random_state
    )

    # Divide the dataset into chunks
    chunks = split_dataset(X, chunk_size)

    converged = False
    worker_times = []

    # Create the worker pool once and reuse it
    with ProcessPoolExecutor(max_workers=n_workers) as executor:

        for iteration in range(max_iter):

            # Send chunks to workers
            tasks = [
                (chunk, centroids)
                for chunk in chunks
            ]

            partial_results = list(
                executor.map(process_chunk, tasks)
            )

            # Combine partial sums and counts
            total_sums = np.zeros(
                (k, X.shape[1])
            )

            total_counts = np.zeros(k, dtype=int)

            for sums, counts, worker_time in partial_results:

                total_sums += sums
                total_counts += counts
                worker_times.append(worker_time)

            # Update centroids in the main process
            new_centroids = centroids.copy()

            for cluster in range(k):

                if total_counts[cluster] > 0:

                    new_centroids[cluster] = (
                        total_sums[cluster]
                        / total_counts[cluster]
                    )

            # Check convergence
            movement = np.linalg.norm(
                new_centroids - centroids,
                axis=1
            )

            max_movement = np.max(movement)

            centroids = new_centroids

            if max_movement <= tol:
                converged = True
                break

    # Calculate final assignments and inertia
    from kmeans.algorithm import assign_clusters

    labels, minimum_distances = assign_clusters(
        X, centroids
    )

    inertia = float(np.sum(minimum_distances))

    # Finish measuring execution time
    execution_time = time.perf_counter() - start_time


    return {
        "execution_mode": "Multiprocessing",
        "execution_time_seconds": execution_time,
        "n_samples": X.shape[0],
        "n_features": X.shape[1],
        "n_clusters": k,
        "n_workers": n_workers,
        "chunk_size": chunk_size,
        "n_tasks_per_iteration": len(chunks),
        "labels": labels,
        "centers": centroids,
        "inertia": inertia,
        "n_iter": iteration + 1,
        "converged": converged,
        "worker_times": worker_times
    }


# Windows requires the main guard for multiprocessing
if __name__ == "__main__":

    from kmeans.data_generator import generate_dataset

    print("Generating dataset...")

    X, true_labels, true_centers = generate_dataset(
        n_samples=10000,
        n_features=2,
        n_clusters=3,
        random_state=42
    )

    print("Starting multiprocessing K-Means...")

    results = run_parallel(
        X,
        k=3,
        n_workers=4,
        chunk_size=2500,
        max_iter=100,
        random_state=42
    )

    print("\nMULTIPROCESSING RESULTS")
    print("--------------------------------")

    print("Execution mode:", results["execution_mode"])
    print("Number of points:", results["n_samples"])
    print("Number of workers:", results["n_workers"])
    print("Chunk size:", results["chunk_size"])
    print("Tasks per iteration:", results["n_tasks_per_iteration"])

    print("Execution time:",
          results["execution_time_seconds"], "seconds")

    print("Iterations:", results["n_iter"])
    print("Converged:", results["converged"])
    print("Inertia:", results["inertia"])

    print("\nCluster centers:")
    print(results["centers"])
