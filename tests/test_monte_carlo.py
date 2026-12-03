"""
Correctness tests for Monte Carlo Pi estimation across the three modes.
Random streams are tied to chunk_id → identical results across modes.
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algorithms.sequential_monte_carlo import sequential_monte_carlo
from algorithms.parallel_monte_carlo import parallel_monte_carlo

try:
    import dask.distributed  # noqa: F401
    from algorithms.dask_monte_carlo import dask_monte_carlo
    HAS_DASK = True
except ImportError:
    HAS_DASK = False
    print("Warning: Dask not available – skipping Dask tests")


def test_identical_results():
    n_samples = 500_000
    seed = 123
    chunk_size = 50_000

    seq = sequential_monte_carlo(n_samples=n_samples, seed=seed, chunk_size=chunk_size)
    par = parallel_monte_carlo(n_samples=n_samples, workers=4, chunk_size=chunk_size, seed=seed)

    print(f"Sequential  pi = {seq['pi_estimate']:.10f}  inside = {seq['n_inside']}")
    print(f"Parallel    pi = {par['pi_estimate']:.10f}  inside = {par['n_inside']}")

    assert seq["n_inside"] == par["n_inside"]
    assert seq["n_samples"] == par["n_samples"]
    assert abs(seq["pi_estimate"] - par["pi_estimate"]) < 1e-12

    if HAS_DASK:
        dsk = dask_monte_carlo(n_samples=n_samples, workers=2, chunk_size=chunk_size, seed=seed)
        print(f"Dask        pi = {dsk['pi_estimate']:.10f}  inside = {dsk['n_inside']}")
        assert seq["n_inside"] == dsk["n_inside"]
        assert abs(seq["pi_estimate"] - dsk["pi_estimate"]) < 1e-12

    print("✓ All available modes produce identical results")


def test_uneven_chunks():
    n_samples = 100_003
    seed = 7
    chunk_size = 30_000

    seq = sequential_monte_carlo(n_samples=n_samples, seed=seed, chunk_size=chunk_size)
    par = parallel_monte_carlo(n_samples=n_samples, workers=3, chunk_size=chunk_size, seed=seed)

    assert par["n_samples"] == n_samples
    assert seq["n_inside"] == par["n_inside"]
    print("✓ Uneven chunks handled correctly (no data loss)")


def test_statistical_sanity():
    res = sequential_monte_carlo(n_samples=2_000_000, seed=42, chunk_size=100_000)
    error = abs(res["pi_estimate"] - math.pi)
    print(f"Estimate = {res['pi_estimate']:.6f}, |error| = {error:.6f}")
    assert error < 0.01
    print("✓ Statistical sanity check passed")


if __name__ == "__main__":
    test_identical_results()
    test_uneven_chunks()
    test_statistical_sanity()
    print("\nAll Monte Carlo tests passed.")
