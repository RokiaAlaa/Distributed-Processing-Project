
from kmeans.data_generator import generate_dataset
from kmeans.sequential import run_sequential
from kmeans.parallel import run_parallel
from kmeans.distributed import run_distributed

from sklearn.metrics import adjusted_rand_score


def main():

    # ---------------------------------------
    # 1. Generate one shared dataset
    # ---------------------------------------

    X, true_labels, true_centers = generate_dataset(
        n_samples=10000,
        n_features=2,
        n_clusters=3,
        random_state=42
    )

    K = 3
    WORKERS = 4
    CHUNK_SIZE = 2500

    print("DATASET INFORMATION")
    print("-------------------")
    print("Samples:", X.shape[0])
    print("Features:", X.shape[1])
    print("Clusters:", K)

    # ---------------------------------------
    # 2. Run sequential K-Means
    # ---------------------------------------

    print("\nRunning Sequential K-Means...")

    sequential_result = run_sequential(
        X,
        k=K,
        max_iter=100,
        tol=1e-4,
        random_state=42
    )

    # ---------------------------------------
    # 3. Run multiprocessing K-Means
    # ---------------------------------------

    print("\nRunning Multiprocessing K-Means...")

    parallel_result = run_parallel(
        X,
        k=K,
        n_workers=WORKERS,
        chunk_size=CHUNK_SIZE,
        max_iter=100,
        tol=1e-4,
        random_state=42
    )

    # ---------------------------------------
    # 4. Run Dask Distributed K-Means
    # ---------------------------------------

    print("\nRunning Dask Distributed K-Means...")

    distributed_result = run_distributed(
        X,
        k=K,
        n_workers=WORKERS,
        chunk_size=CHUNK_SIZE,
        max_iter=100,
        tol=1e-4,
        random_state=42
    )

    # ---------------------------------------
    # 5. Compare execution times
    # ---------------------------------------

    results = [
        sequential_result,
        parallel_result,
        distributed_result
    ]

    sequential_time = (
        sequential_result["execution_time_seconds"]
    )

    print("\nEXECUTION TIME COMPARISON")
    print("-------------------------")

    for result in results:

        mode = result["execution_mode"]
        elapsed = result["execution_time_seconds"]

        print("\n", mode)
        print("Execution time:", elapsed, "seconds")
        print("Iterations:", result["n_iter"])
        print("Converged:", result["converged"])
        print("Inertia:", result["inertia"])

        if elapsed > 0:
            print("Speedup:", sequential_time / elapsed)

    # ---------------------------------------
    # 6. Compare clustering agreement
    # ---------------------------------------

    print("\nCLUSTERING AGREEMENT")
    print("--------------------")

    print(
        "Sequential vs Multiprocessing ARI:",
        adjusted_rand_score(
            sequential_result["labels"],
            parallel_result["labels"]
        )
    )

    print(
        "Sequential vs Dask ARI:",
        adjusted_rand_score(
            sequential_result["labels"],
            distributed_result["labels"]
        )
    )

    print(
        "Multiprocessing vs Dask ARI:",
        adjusted_rand_score(
            parallel_result["labels"],
            distributed_result["labels"]
        )
    )

    # ---------------------------------------
    # 7. Calculate parallel efficiency
    # ---------------------------------------

    print("\nPARALLEL EFFICIENCY")
    print("-------------------")

    for result in [parallel_result, distributed_result]:

        elapsed = result["execution_time_seconds"]
        workers = result["n_workers"]

        speedup = sequential_time / elapsed
        efficiency = speedup / workers

        print("\n", result["execution_mode"])
        print("Speedup:", speedup)
        print("Efficiency:", efficiency * 100, "%")

    print("\nALL COMPARISON TESTS COMPLETED!")


# Important for Windows multiprocessing
if __name__ == "__main__":
    main()
