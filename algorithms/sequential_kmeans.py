import numpy as np
import time


def sequential_kmeans(
    data,
    k,
    initial_centroids=None,
    max_iterations=100,
    tolerance=0.0001
):

    start_time = time.perf_counter()

    
    if initial_centroids is None:

        random_indices = np.random.choice(
            len(data), k, replace=False
        )

        centroids = data[random_indices].copy()

    else:

        centroids = np.array(
            initial_centroids, dtype=float, copy=True
        )

    for iteration in range(max_iterations):

        
        distances = np.linalg.norm(
            data[:, np.newaxis] - centroids,
            axis=2
        )

        
        labels = np.argmin(distances, axis=1)

        
        new_centroids = centroids.copy()

        for i in range(k):

            mask = labels == i

            if np.any(mask):
                new_centroids[i] = data[mask].mean(axis=0)

        
        movement = np.linalg.norm(
            new_centroids - centroids
        )

        centroids = new_centroids

        if movement < tolerance:
            break

    
    distances = np.linalg.norm(
        data[:, np.newaxis] - centroids,
        axis=2
    )

    labels = np.argmin(distances, axis=1)

    execution_time = time.perf_counter() - start_time

    return {
        "centroids": centroids,
        "labels": labels,
        "iterations": iteration + 1,
        "execution_time": execution_time
    }