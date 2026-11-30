import time
import numpy as np

from dask.distributed import Client, LocalCluster
from kmeans.algorithm import initialize_centroids, assign_clusters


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


def run_distributed(
    X,
    k=3,
    n_workers=4,
    chunk_size=2500,
    max_iter=100,
    tol=1e-4,
    random_state=42
):
    """
    Run manual K-Means using Dask Distributed.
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

    if not isinstance(n_workers, (int, np.integer)) or isinstance(n_workers, (bool, np.bool_)):
        raise ValueError("n_workers must be an integer.")

    if n_workers < 1:
        raise ValueError("n_workers must be positive.")

    if not isinstance(chunk_size, (int, np.integer)) or isinstance(chunk_size, (bool, np.bool_)):
        raise ValueError("chunk_size must be an integer.")

    if chunk_size < 1:
        raise ValueError("chunk_size must be positive.")

    if not isinstance(max_iter, (int, np.integer)) or isinstance(max_iter, (bool, np.bool_)):
        raise ValueError("max_iter must be an integer.")

    if max_iter < 1:
        raise ValueError("max_iter must be positive.")

    if not np.isscalar(tol) or not np.isfinite(tol) or tol < 0:
        raise ValueError("tol must be non-negative and finite.")

    start_time = time.perf_counter()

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

    worker_times = []
    converged = False
    n_iter = 0

    cluster = LocalCluster(
        n_workers=n_workers,
        threads_per_worker=1,
        processes=True,
        dashboard_address=None
    )

    try:
        with Client(cluster) as client:

            # Distribute dataset chunks across Dask workers
            chunk_futures = client.scatter(chunks)

            for iteration in range(max_iter):

                # Submit one task for each chunk
                futures = [
                    client.submit(
                        process_chunk_dask,
                        chunk_future,
                        centroids
                    )
                    for chunk_future in chunk_futures
                ]

                # Collect partial calculations
                partial_results = client.gather(futures)

                total_sums = np.zeros((k, X.shape[1]))
                total_counts = np.zeros(k)

                for result in partial_results:

                    total_sums += result["partial_sums"]
                    total_counts += result["partial_counts"]

                    worker_times.append(
                        result["execution_time"]
                    )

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

           
                      
                 # Calculate final assignments and inertia
            labels, minimum_distances = assign_clusters(
                X, centroids
            )

            inertia = float(np.sum(minimum_distances))

            actual_workers = len(
                client.scheduler_info()["workers"]
            )

            inertia = float(np.sum(minimum_distances))

            actual_workers = len(
                client.scheduler_info()["workers"]
            )

    finally:
        cluster.close()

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
        "worker_times": worker_times
    }


# Test the distributed implementation
if __name__ == "__main__":

    from kmeans.data_generator import generate_dataset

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

    print("\nDask test completed.")
