
import time
import numpy as np

from kmeans.algorithm import kmeans


def run_sequential(
    X,
    k=3,
    max_iter=100,
    tol=1e-4,
    random_state=42
):
    """
    Execute K-Means sequentially using one process.

    Returns:
        A dictionary containing clustering results
        and performance measurements.
    """

    X = np.asarray(X, dtype=float)

    # Start measuring execution time
    start_time = time.perf_counter()

    # Run our manually implemented K-Means algorithm
    result = kmeans(
        X,
        k=k,
        max_iter=max_iter,
        tol=tol,
        random_state=random_state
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
        "converged": result["converged"]
    }

    return sequential_results


# Test sequential execution
if __name__ == "__main__":

    from kmeans.data_generator import generate_dataset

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
