import numpy as np


def generate_dataset(
    n_samples=10000,
    n_features=2,
    n_clusters=3,
    random_state=42,
    cluster_std=1.0
):
    """
    Generate a synthetic dataset for K-Means clustering.

    Parameters:
        n_samples: Number of data points.
        n_features: Number of dimensions per point.
        n_clusters: Number of clusters.
        random_state: Seed for reproducibility.
        cluster_std: Spread of points around each center.

    Returns:
        X: Generated numerical data.
        labels: Original cluster assignment of each point.
        centers: Actual centers used to generate the data.
    """

    if n_samples < 1:
        raise ValueError("n_samples must be positive.")

    if n_features < 1:
        raise ValueError("n_features must be positive.")

    if n_clusters < 1 or n_clusters > n_samples:
        raise ValueError("Invalid number of clusters.")

    if cluster_std <= 0:
        raise ValueError("cluster_std must be positive.")

    # Create a random number generator
    rng = np.random.default_rng(random_state)

    # Generate the actual cluster centers
    centers = rng.uniform(
        low=-10,
        high=10,
        size=(n_clusters, n_features)
    )

    # Assign each data point to a random cluster
    labels = rng.integers(
        low=0,
        high=n_clusters,
        size=n_samples
    )

    # Generate points around their assigned centers
    noise = rng.normal(
        loc=0,
        scale=cluster_std,
        size=(n_samples, n_features)
    )

    X = centers[labels] + noise

    return X, labels, centers


# Test the dataset generator
if __name__ == "__main__":

    X, labels, centers = generate_dataset(
        n_samples=10000,
        n_features=2,
        n_clusters=3,
        random_state=42
    )

    print("DATASET GENERATED SUCCESSFULLY!")
    print("--------------------------------")

    print("Number of data points:", X.shape[0])
    print("Number of features:", X.shape[1])
    print("Number of clusters:", len(centers))

    print("Dataset shape:", X.shape)
    print("Labels shape:", labels.shape)

    print("\nActual cluster centers:")
    print(centers)
