"""
Multi-core Monte Carlo (ProcessPoolExecutor) - Estimate Pi.
Each chunk gets its own independent random stream (seed = base_seed + chunk_id)
so results are reproducible and identical to sequential when total samples match.
"""

import numpy as np
import time, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import math


def _chunk_worker(args):
    """Worker that processes one chunk with its own seed."""
    chunk_id, n_points, base_seed = args
    rng = np.random.default_rng(base_seed + chunk_id)
    x = rng.random(n_points)
    y = rng.random(n_points)
    n_inside = np.count_nonzero((x**2 + y**2) <= 1.0)
    return n_inside, n_points


def parallel_monte_carlo(
    n_samples: int = 1_000_000,
    workers: int = 4,
    chunk_size: int = 100_000,
    seed: int = 42,
):
    """
    Parallel Monte Carlo Pi estimation.
    Random streams are tied to chunks (not to workers) for reproducibility.
    """
    start = time.perf_counter()

    if workers < 1:
        raise ValueError("workers must be >= 1")
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")

    # Build list of chunks: (chunk_id, n_points_in_chunk, base_seed)
    chunks = []
    remaining = n_samples
    chunk_id = 0
    while remaining > 0:
        n = min(chunk_size, remaining)
        chunks.append((chunk_id, n, seed))
        remaining -= n
        chunk_id += 1

    total_inside = 0
    total_points = 0

    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as executor:
        futures = [executor.submit(_chunk_worker, c) for c in chunks]
        for fut in as_completed(futures):
            n_in, n_pts = fut.result()
            total_inside += n_in
            total_points += n_pts

    pi_estimate = 4.0 * total_inside / total_points if total_points else 0.0
    elapsed = time.perf_counter() - start

    return {
        "pi_estimate": float(pi_estimate),
        "n_inside": int(total_inside),
        "n_samples": int(total_points),
        "execution_time": elapsed,
        "workers": workers,
        "chunks": len(chunks),
        "mode": "Multiprocessing",
    }


if __name__ == "__main__":
    res = parallel_monte_carlo(2_000_000, workers=4, chunk_size=200_000)
    print(res)
