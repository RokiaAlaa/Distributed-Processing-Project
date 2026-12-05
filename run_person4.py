"""
Run Person 4 experiments (scheduling + load balancing).
Run from the project root:
       python run_person4.py
Results are saved in results/csv/.
"""

from core.data_generator import generate_dataset
from core.kmeans import initialize_centroids
from scheduling.scheduling import compare_static_dynamic
from scheduling.load_balancing import compare_before_after


def run_kmeans_experiments():
    N, K, WORKERS, CHUNK = 1_000_000, 3, 2, 10_000

    X, _, _ = generate_dataset(
        n_samples=N, n_features=2, n_clusters=K, random_state=42
    )
    c0 = initialize_centroids(X, K, 42)

    print("=== Static vs Dynamic (equal chunks) ===")

    r = compare_static_dynamic(X, c0, WORKERS, CHUNK, repetitions=3)

    for p in ("static", "dynamic"):
        print(
            p,
            f"{r[p]['avg_time']:.3f}s",
            "imbalance:",
            round(r[p]["imbalance"]["imbalance_ratio"], 2)
        )

    print("same centers:", r["centers_match"])

    print("=== Static vs Dynamic (uneven chunks) ===")

    r = compare_static_dynamic(
        X, c0, WORKERS, CHUNK, repetitions=3, workload_skew=2.0
    )

    for p in ("static", "dynamic"):
        print(
            p,
            f"{r[p]['avg_time']:.3f}s",
            "imbalance:",
            round(r[p]["imbalance"]["imbalance_ratio"], 2)
        )

    print("=== Load balancing: before / after ===")

    b = compare_before_after(
        X, c0, WORKERS, CHUNK,
        workload_skew=2.0,
        repetitions=3,
        strategy="dynamic_largest_first"
    )

    print(
        "before:",
        f"{b['before']['avg_time']:.3f}s",
        "imbalance:",
        round(b["before"]["imbalance"]["imbalance_ratio"], 2)
    )

    print(
        "after: ",
        f"{b['after']['avg_time']:.3f}s",
        "imbalance:",
        round(b["after"]["imbalance"]["imbalance_ratio"], 2)
    )

    print(
        "improvement %:",
        round(b["improvement_percent"], 1),
        "| same centers:",
        b["centers_match"]
    )


def run_generic_experiments(n_workers=4, mc_sims=8_000_000, mc_chunk=50_000,
                            km_points=1_000_000, km_chunk=10_000):
    """Static vs dynamic and load balancing: Monte Carlo + K-Means,
    multiprocessing + Dask (all through core.execution.run)."""
    import os
    from scheduling.scheduling import (compare_static_dynamic_generic,
                                       kmeans_job, montecarlo_job)
    from scheduling.load_balancing import compare_before_after_generic

    n_workers = max(2, min(n_workers, os.cpu_count() or 2))

    X, _, _ = generate_dataset(
        n_samples=km_points, n_features=2, n_clusters=3, random_state=42
    )
    c0 = initialize_centroids(X, 3, 42)

    jobs = {
        ("montecarlo", None): montecarlo_job(mc_sims, mc_chunk),
        ("montecarlo", 2.0): montecarlo_job(mc_sims, mc_chunk, skew=2.0),
        ("kmeans", None): kmeans_job(X, c0, km_chunk),
        ("kmeans", 2.0): kmeans_job(X, c0, km_chunk, skew=2.0),
    }

    for mode in ("multiprocessing", "distributed"):
        for (problem, skew), job in jobs.items():
            tag = f"{problem} | {mode} | skew={skew}"

            r = compare_static_dynamic_generic(
                job, mode, n_workers, repetitions=3,
                problem=problem, skew=skew
            )
            print(f"=== static vs dynamic | {tag}")

            for p in ("static", "dynamic"):
                print(" ", p,
                      f"makespan {r[p]['avg_makespan']:.3f}s",
                      f"wall {r[p]['avg_wall']:.3f}s",
                      "imbalance", round(r[p]["imbalance"]["imbalance_ratio"], 2))

            print("  same result:", r["same_result"])

            if skew:                      # load balancing only on uneven tasks
                b = compare_before_after_generic(
                    job, mode, n_workers, repetitions=3,
                    problem=problem, skew=skew
                )
                print(f"=== load balancing | {tag}")
                print("  before:", f"{b['before']['avg_makespan']:.3f}s",
                      "imbalance",
                      round(b["before"]["imbalance"]["imbalance_ratio"], 2))
                print("  after: ", f"{b['after']['avg_makespan']:.3f}s",
                      "imbalance",
                      round(b["after"]["imbalance"]["imbalance_ratio"], 2))
                print("  improvement %:", round(b["improvement_percent"], 1),
                      "| same result:", b["same_result"])


def main():
    run_kmeans_experiments()      # the original multiprocessing K-Means study
    run_generic_experiments()     # both problems, multiprocessing + Dask


if __name__ == "__main__":
    main()
