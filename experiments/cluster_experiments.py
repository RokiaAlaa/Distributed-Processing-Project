
import csv
import os

from kmeans.data_generator import generate_dataset
from kmeans.sequential import run_sequential
from kmeans.parallel import run_parallel
from kmeans.distributed import run_distributed

from sklearn.metrics import adjusted_rand_score


# ---------------------------------------
# EXPERIMENT CONFIGURATION
# ---------------------------------------

# Start with a small test.
# After it succeeds, we will change these
# values to the full experiment settings.

DATASET_SIZES = [100000]
CLUSTER_COUNTS = [2, 3, 4, 5]
N_WORKERS = 4
CHUNK_SIZE = 2500

MAX_ITER = 100
TOL = 1e-4
RANDOM_STATE = 42


def run_cluster_experiments():

    results_folder = "results"
    os.makedirs(results_folder, exist_ok=True)

    csv_path = os.path.join(
        results_folder,
       "kmeans_cluster_count_experiments.csv"
    )

    fieldnames = [
        "execution_mode",
        "dataset_size",
        "number_of_clusters",
        "n_workers",
        "chunk_size",
        "execution_time_seconds",
        "speedup",
        "parallel_efficiency_percent",
        "inertia",
        "iterations",
        "converged",
        "ari_vs_sequential"
    ]

    total_experiments = (
        len(DATASET_SIZES)
        * len(CLUSTER_COUNTS)
        * 3
    )

    completed = 0

    print("STARTING K-MEANS EXPERIMENTS")
    print("============================")
    print("Total experiments:", total_experiments)

    with open(csv_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        file.flush()

        for size in DATASET_SIZES:

            print(f"\nGenerating {size:,} data points...")

            # Generate one shared dataset for all K values.
            X, true_labels, true_centers = generate_dataset(
                n_samples=size,
                n_features=2,
                n_clusters=5,
                random_state=RANDOM_STATE
            )

            for k in CLUSTER_COUNTS:

                print("\n--------------------------------")
                print(f"Dataset size: {size:,}")
                print(f"Number of clusters: {k}")
                print("--------------------------------")

                # ---------------------------------------
                # 1. Sequential
                # ---------------------------------------

                print("\nRunning Sequential K-Means...")

                sequential = run_sequential(
                    X,
                    k=k,
                    max_iter=MAX_ITER,
                    tol=TOL,
                    random_state=RANDOM_STATE
                )

                sequential_time = (
                    sequential["execution_time_seconds"]
                )

                sequential_row = {
                    "execution_mode": "Sequential",
                    "dataset_size": size,
                    "number_of_clusters": k,
                    "n_workers": 1,
                    "chunk_size": "",
                    "execution_time_seconds": sequential_time,
                    "speedup": 1.0,
                    "parallel_efficiency_percent": "",
                    "inertia": sequential["inertia"],
                    "iterations": sequential["n_iter"],
                    "converged": sequential["converged"],
                    "ari_vs_sequential": 1.0
                }

                writer.writerow(sequential_row)
                file.flush()
                completed += 1

                print("Sequential time:",
                      round(sequential_time, 4), "seconds")

                # ---------------------------------------
                # 2. Multiprocessing
                # ---------------------------------------

                print("\nRunning Multiprocessing K-Means...")

                parallel = run_parallel(
                    X,
                    k=k,
                    n_workers=N_WORKERS,
                    chunk_size=CHUNK_SIZE,
                    max_iter=MAX_ITER,
                    tol=TOL,
                    random_state=RANDOM_STATE
                )

                parallel_time = (
                    parallel["execution_time_seconds"]
                )

                parallel_speedup = (
                    sequential_time / parallel_time
                )

                parallel_efficiency = (
                    parallel_speedup / parallel["n_workers"]
                ) * 100

                parallel_ari = adjusted_rand_score(
                    sequential["labels"],
                    parallel["labels"]
                )

                parallel_row = {
                    "execution_mode": "Multiprocessing",
                    "dataset_size": size,
                    "number_of_clusters": k,
                    "n_workers": parallel["n_workers"],
                    "chunk_size": CHUNK_SIZE,
                    "execution_time_seconds": parallel_time,
                    "speedup": parallel_speedup,
                    "parallel_efficiency_percent": parallel_efficiency,
                    "inertia": parallel["inertia"],
                    "iterations": parallel["n_iter"],
                    "converged": parallel["converged"],
                    "ari_vs_sequential": parallel_ari
                }

                writer.writerow(parallel_row)
                file.flush()
                completed += 1

                print("Multiprocessing time:",
                      round(parallel_time, 4), "seconds")

                # ---------------------------------------
                # 3. Dask Distributed
                # ---------------------------------------

                print("\nRunning Dask Distributed K-Means...")

                distributed = run_distributed(
                    X,
                    k=k,
                    n_workers=N_WORKERS,
                    chunk_size=CHUNK_SIZE,
                    max_iter=MAX_ITER,
                    tol=TOL,
                    random_state=RANDOM_STATE
                )

                distributed_time = (
                    distributed["execution_time_seconds"]
                )

                distributed_speedup = (
                    sequential_time / distributed_time
                )

                distributed_efficiency = (
                    distributed_speedup / distributed["n_workers"]
                ) * 100

                distributed_ari = adjusted_rand_score(
                    sequential["labels"],
                    distributed["labels"]
                )

                distributed_row = {
                    "execution_mode": "Dask Distributed",
                    "dataset_size": size,
                    "number_of_clusters": k,
                    "n_workers": distributed["n_workers"],
                    "chunk_size": CHUNK_SIZE,
                    "execution_time_seconds": distributed_time,
                    "speedup": distributed_speedup,
                    "parallel_efficiency_percent": distributed_efficiency,
                    "inertia": distributed["inertia"],
                    "iterations": distributed["n_iter"],
                    "converged": distributed["converged"],
                    "ari_vs_sequential": distributed_ari
                }

                writer.writerow(distributed_row)
                file.flush()
                completed += 1

                print("Dask time:",
                      round(distributed_time, 4), "seconds")

                print("\nClustering agreement:")
                print("Multiprocessing ARI:", parallel_ari)
                print("Dask ARI:", distributed_ari)

                print("\nCompleted:",
                      completed, "/", total_experiments)

    print("\n============================")
    print("ALL EXPERIMENTS COMPLETED!")
    print("Total experiments:", completed)
    print("CSV saved at:", csv_path)


if __name__ == "__main__":
    run_cluster_experiments()
