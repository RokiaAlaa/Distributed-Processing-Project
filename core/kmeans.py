import numpy as np


def initialize_centroids(X, k, random_state=42):
    """
    Select k initial centroids from the dataset.

    This is our manual centroid initialization.
    """

    rng = np.random.default_rng(random_state)

    indices = rng.choice(
        len(X),
        size=k,
        replace=False
    )

    return X[indices].copy()


def assign_clusters(X, centroids):
    """
    Assign every point to its nearest centroid.

    Uses squared Euclidean distance to avoid
    unnecessary square root calculations.
    """

    distances = (
        np.sum(X ** 2, axis=1)[:, np.newaxis]
        + np.sum(centroids ** 2, axis=1)[np.newaxis, :]
        - 2 * X @ centroids.T
    )

    distances = np.maximum(distances, 0)

    labels = np.argmin(distances, axis=1)

    minimum_distances = np.min(distances, axis=1)

    return labels, minimum_distances


def update_centroids(X, labels, old_centroids, k):
    """
    Calculate new centroids using the mean
    coordinates of the assigned points.

    Empty clusters retain their previous centroid.
    """

    n_features = X.shape[1]

    new_centroids = np.zeros(
        (k, n_features),
        dtype=float
    )

    counts = np.bincount(labels, minlength=k)

    np.add.at(new_centroids, labels, X)

    for cluster in range(k):

        if counts[cluster] > 0:
            new_centroids[cluster] /= counts[cluster]

        else:
            new_centroids[cluster] = old_centroids[cluster]

    return new_centroids


def kmeans(
    X,
    k=3,
    max_iter=100,
    tol=1e-4,
    random_state=42
):
    """
    Manual K-Means clustering algorithm.

    Parameters:
        X: Numerical dataset.
        k: Number of clusters.
        max_iter: Maximum number of iterations.
        tol: Convergence tolerance.
        random_state: Random seed.

    Returns:
        Dictionary containing labels, centroids,
        inertia, iteration count, and convergence status.
    """

    X = np.asarray(X, dtype=float)

    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D dataset.")

    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite numbers.")

    if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)):
        raise ValueError("k must be an integer.")

    if k < 1 or k > len(X):
        raise ValueError("k must be between 1 and the number of points.")

    if not isinstance(max_iter, (int, np.integer)) or isinstance(max_iter, (bool, np.bool_)):
        raise ValueError("max_iter must be an integer.")

    if max_iter < 1:
        raise ValueError("max_iter must be at least 1.")

    if tol < 0 or not np.isfinite(tol):
        raise ValueError("tol must be a finite non-negative number.")

    # Step 1: Initialize centroids
    centroids = initialize_centroids(
        X,
        k,
        random_state
    )

    converged = False

    # Step 2: Repeat the clustering process
    for iteration in range(max_iter):

        # Assign points to the nearest centroid
        labels, _ = assign_clusters(X, centroids)

        # Calculate new centroids
        new_centroids = update_centroids(
            X,
            labels,
            centroids,
            k
        )

        # Measure how much the centroids moved
        movement = np.linalg.norm(
            new_centroids - centroids,
            axis=1
        )

        max_movement = np.max(movement)

        centroids = new_centroids

        # Step 3: Check convergence
        if max_movement <= tol:
            converged = True
            break

    # Calculate final assignments using final centroids
    labels, minimum_distances = assign_clusters(
        X,
        centroids
    )

    # Calculate the sum of squared distances
    inertia = float(np.sum(minimum_distances))

    return {
        "labels": labels,
        "centers": centroids,
        "inertia": inertia,
        "n_iter": iteration + 1,
        "converged": converged
    }
