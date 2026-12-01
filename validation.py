
import numpy as np

from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from kmeans.data_generator import generate_dataset
from kmeans.algorithm import kmeans, initialize_centroids


def validate_kmeans(
    n_samples=10000,
    k=3,
    random_state=42
):
    """
    Compare our manually implemented K-Means
    with Scikit-learn K-Means.

    Scikit-learn is used only for validation.
    """

    print("Generating dataset...")

    X, true_labels, true_centers = generate_dataset(
        n_samples=n_samples,
        n_features=2,
        n_clusters=k,
        random_state=random_state
    )

    # Run our manual K-Means
    print("Running manual K-Means...")

    manual_result = kmeans(
        X,
        k=k,
        max_iter=100,
        random_state=random_state
    )

    # Use the same initial centers for a fair comparison
    initial_centers = initialize_centroids(
        X,
        k,
        random_state
    )

    # Run Scikit-learn only as a validation reference
    print("Running Scikit-learn K-Means...")

    sklearn_model = KMeans(
        n_clusters=k,
        init=initial_centers,
        n_init=1,
        max_iter=100,
        random_state=random_state
    )

    sklearn_labels = sklearn_model.fit_predict(X)

    # Compare cluster assignments.
    # ARI handles different cluster label numbering.
    manual_vs_sklearn_ari = adjusted_rand_score(
        manual_result["labels"],
        sklearn_labels
    )

    # Compare both algorithms with the original
    # generated cluster assignments.
    manual_quality = adjusted_rand_score(
        true_labels,
        manual_result["labels"]
    )

    sklearn_quality = adjusted_rand_score(
        true_labels,
        sklearn_labels
    )

    print("\n========== VALIDATION RESULTS ==========")

    print("\nMANUAL K-MEANS")
    print("Inertia:", manual_result["inertia"])
    print("Iterations:", manual_result["n_iter"])
    print("Converged:", manual_result["converged"])
    print("ARI against original labels:", manual_quality)

    print("\nSCIKIT-LEARN K-MEANS")
    print("Inertia:", sklearn_model.inertia_)
    print("Iterations:", sklearn_model.n_iter_)
    print("ARI against original labels:", sklearn_quality)

    print("\nCOMPARISON")
    print(
        "Agreement between manual and Scikit-learn:",
        manual_vs_sklearn_ari
    )

    print("\nVALIDATION COMPLETED!")


if __name__ == "__main__":

    validate_kmeans(
        n_samples=10000,
        k=3,
        random_state=42
    )
