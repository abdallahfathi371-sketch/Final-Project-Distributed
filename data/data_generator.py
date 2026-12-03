import numpy as np


def generate_data(n_samples=10000, n_clusters=4, random_state=42):

    rng = np.random.default_rng(random_state)

    
    centers = rng.uniform(0, 100, size=(n_clusters, 2))

    
    counts = np.full(n_clusters, n_samples // n_clusters)
    counts[:n_samples % n_clusters] += 1

    
    data = np.vstack([
        rng.normal(
            loc=centers[i],
            scale=5,
            size=(counts[i], 2)
        )
        for i in range(n_clusters)
    ])

    
    rng.shuffle(data)

    return data