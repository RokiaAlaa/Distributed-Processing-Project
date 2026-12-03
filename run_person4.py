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


def main():
    N, K, WORKERS, CHUNK = 1_000_000, 3, 4, 10_000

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


if __name__ == "__main__":
    main()
