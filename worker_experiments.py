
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

DATASET_SIZE = 100000
K = 3

WORKER_COUNTS = [1, 2, 4]
CHUNK_SIZE = 2500

MAX_ITER = 100
TOL = 1e-4
RANDOM_STATE = 42


def run_worker_experiments():

    os.makedirs("results", exist_ok=True)

    csv_path = os.path.join(
        "results",
        "kmeans_worker_experiments.csv"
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

    print("Generating dataset...")

    X, true_labels, true_centers = generate_dataset(
        n_samples=DATASET_SIZE,
        n_features=2,
        n_clusters=5,
        random_state=RANDOM_STATE
    )

    print("Running Sequential K-Means...")

    sequential = run_sequential(
        X,
        k=K,
        max_iter=MAX_ITER,
        tol=TOL,
        random_state=RANDOM_STATE
    )

    sequential_time = sequential["execution_time_seconds"]

    print("Sequential time:", sequential_time)

    with open(csv_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        # Save sequential reference
        writer.writerow({
            "execution_mode": "Sequential",
            "dataset_size": DATASET_SIZE,
            "number_of_clusters": K,
            "n_workers": 1,
            "chunk_size": "",
            "execution_time_seconds": sequential_time,
            "speedup": 1.0,
            "parallel_efficiency_percent": "",
            "inertia": sequential["inertia"],
            "iterations": sequential["n_iter"],
            "converged": sequential["converged"],
            "ari_vs_sequential": 1.0
        })

        file.flush()

        total = len(WORKER_COUNTS) * 2
        completed = 0

        for workers in WORKER_COUNTS:

            # ---------------------------------------
            # Multiprocessing
            # ---------------------------------------

            print(f"\nMultiprocessing with {workers} workers...")

            parallel = run_parallel(
                X,
                k=K,
                n_workers=workers,
                chunk_size=CHUNK_SIZE,
                max_iter=MAX_ITER,
                tol=TOL,
                random_state=RANDOM_STATE
            )

            parallel_time = parallel["execution_time_seconds"]

            parallel_speedup = sequential_time / parallel_time

            parallel_efficiency = (
                parallel_speedup / parallel["n_workers"]
            ) * 100

            parallel_ari = adjusted_rand_score(
                sequential["labels"],
                parallel["labels"]
            )

            writer.writerow({
                "execution_mode": "Multiprocessing",
                "dataset_size": DATASET_SIZE,
                "number_of_clusters": K,
                "n_workers": parallel["n_workers"],
                "chunk_size": CHUNK_SIZE,
                "execution_time_seconds": parallel_time,
                "speedup": parallel_speedup,
                "parallel_efficiency_percent": parallel_efficiency,
                "inertia": parallel["inertia"],
                "iterations": parallel["n_iter"],
                "converged": parallel["converged"],
                "ari_vs_sequential": parallel_ari
            })

            file.flush()
            completed += 1

            print("Time:", parallel_time)
            print("ARI:", parallel_ari)

            # ---------------------------------------
            # Dask Distributed
            # ---------------------------------------

            print(f"\nDask with {workers} workers...")

            distributed = run_distributed(
                X,
                k=K,
                n_workers=workers,
                chunk_size=CHUNK_SIZE,
                max_iter=MAX_ITER,
                tol=TOL,
                random_state=RANDOM_STATE
            )

            distributed_time = distributed["execution_time_seconds"]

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

            writer.writerow({
                "execution_mode": "Dask Distributed",
                "dataset_size": DATASET_SIZE,
                "number_of_clusters": K,
                "n_workers": distributed["n_workers"],
                "chunk_size": CHUNK_SIZE,
                "execution_time_seconds": distributed_time,
                "speedup": distributed_speedup,
                "parallel_efficiency_percent": distributed_efficiency,
                "inertia": distributed["inertia"],
                "iterations": distributed["n_iter"],
                "converged": distributed["converged"],
                "ari_vs_sequential": distributed_ari
            })

            file.flush()
            completed += 1

            print("Time:", distributed_time)
            print("ARI:", distributed_ari)

            print("\nCompleted:", completed, "/", total)

    print("\nALL WORKER EXPERIMENTS COMPLETED!")
    print("CSV saved at:", csv_path)


if __name__ == "__main__":
    run_worker_experiments()
