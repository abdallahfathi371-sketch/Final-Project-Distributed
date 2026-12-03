"""
Correctness tests for K-Means across the three modes
and against scikit-learn (same initial centers).
"""

import numpy as np
from sklearn.cluster import KMeans as SklearnKMeans

from data.data_generator import generate_data
from algorithms.sequential_kmeans import sequential_kmeans
from algorithms.parallel_kmeans import parallel_kmeans
try:
    import dask.distributed  # noqa: F401
    from algorithms.dask_kmeans import dask_kmeans
    HAS_DASK = True
except ImportError:
    dask_kmeans = None
    HAS_DASK = False


def test_same_initial_centroids():
    np.random.seed(42)
    data = generate_data(n_samples=2000, n_clusters=3, random_state=42)
    k = 3

    # Fixed initial centers
    rng = np.random.default_rng(123)
    init = data[rng.choice(len(data), k, replace=False)]

    seq = sequential_kmeans(data, k, initial_centroids=init)
    par = parallel_kmeans(data, k, workers=2, chunk_size=500, initial_centroids=init)
    dsk = dask_kmeans(data, k, workers=2, chunk_size=500, initial_centroids=init) if HAS_DASK else None

    # Final centers must be almost identical
    np.testing.assert_allclose(seq["centroids"], par["centroids"], rtol=1e-5, atol=1e-5)
    if dsk is not None:
        np.testing.assert_allclose(seq["centroids"], dsk["centroids"], rtol=1e-5, atol=1e-5)

    # Same number of iterations
    assert seq["iterations"] == par["iterations"]
    if dsk is not None:
        assert seq["iterations"] == dsk["iterations"]

    print("✓ Same initial centroids → identical results across modes")


def test_match_sklearn():
    np.random.seed(42)
    data = generate_data(n_samples=1500, n_clusters=4, random_state=7)
    k = 4

    rng = np.random.default_rng(99)
    init = data[rng.choice(len(data), k, replace=False)]

    seq = sequential_kmeans(data, k, initial_centroids=init, max_iterations=50, tolerance=1e-4)

    sk = SklearnKMeans(
        n_clusters=k,
        init=init,
        n_init=1,
        max_iter=50,
        tol=1e-4,
        algorithm="lloyd",
        random_state=None
    )
    sk.fit(data)

    # Centers should be very close
    # (order of clusters may differ → we sort by first coordinate)
    seq_c = seq["centroids"][np.argsort(seq["centroids"][:, 0])]
    sk_c = sk.cluster_centers_[np.argsort(sk.cluster_centers_[:, 0])]

    np.testing.assert_allclose(seq_c, sk_c, rtol=1e-2, atol=0.05)
    print("✓ Matches scikit-learn KMeans (same init)")


def test_uneven_chunks():
    data = generate_data(n_samples=1003, n_clusters=3, random_state=1)  # not divisible
    k = 3
    init = data[:k].copy()

    seq = sequential_kmeans(data, k, initial_centroids=init)
    par = parallel_kmeans(data, k, workers=4, chunk_size=200, initial_centroids=init)
    dsk = dask_kmeans(data, k, workers=4, chunk_size=200, initial_centroids=init) if HAS_DASK else None

    np.testing.assert_allclose(seq["centroids"], par["centroids"], rtol=1e-5, atol=1e-5)
    if dsk is not None:
        np.testing.assert_allclose(seq["centroids"], dsk["centroids"], rtol=1e-5, atol=1e-5)
        assert len(dsk["labels"]) == len(data)
    assert len(par["labels"]) == len(data)
    print("✓ Uneven chunk size handled correctly (no data loss)")


if __name__ == "__main__":
    test_same_initial_centroids()
    test_match_sklearn()
    test_uneven_chunks()
    print("\nAll K-Means correctness tests passed.")


def test_more_workers_than_chunks():
    data = generate_data(n_samples=101, n_clusters=2, random_state=5)
    init = data[:2].copy()
    seq = sequential_kmeans(data, 2, initial_centroids=init)
    par = parallel_kmeans(data, 2, workers=8, chunk_size=1000, initial_centroids=init)
    np.testing.assert_allclose(seq["centroids"], par["centroids"], rtol=1e-5, atol=1e-5)
    assert len(par["labels"]) == len(data)
