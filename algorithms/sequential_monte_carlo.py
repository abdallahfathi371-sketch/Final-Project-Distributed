"""
Sequential Monte Carlo - Estimate Pi using random points.
Uses the same chunked seeding strategy as the parallel versions
so that results are bit-identical across all three modes.
"""

import numpy as np
import time


def sequential_monte_carlo(
    n_samples: int = 1_000_000,
    seed: int = 42,
    chunk_size: int = 100_000,
):
    """
    Estimate Pi. Random streams are tied to chunk_id so the result
    matches the parallel and Dask implementations exactly.
    """
    start = time.perf_counter()

    total_inside = 0
    remaining = n_samples
    chunk_id = 0

    while remaining > 0:
        n = min(chunk_size, remaining)
        rng = np.random.default_rng(seed + chunk_id)
        x = rng.random(n)
        y = rng.random(n)
        total_inside += int(np.count_nonzero((x**2 + y**2) <= 1.0))
        remaining -= n
        chunk_id += 1

    pi_estimate = 4.0 * total_inside / n_samples
    elapsed = time.perf_counter() - start

    return {
        "pi_estimate": float(pi_estimate),
        "n_inside": int(total_inside),
        "n_samples": int(n_samples),
        "execution_time": elapsed,
        "chunks": chunk_id,
        "mode": "Sequential",
    }


if __name__ == "__main__":
    res = sequential_monte_carlo(2_000_000, chunk_size=200_000)
    print(res)
