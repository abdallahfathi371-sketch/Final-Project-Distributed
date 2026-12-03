"""
Dask Distributed Monte Carlo - Estimate Pi.
Each chunk uses an independent random stream (seed = base_seed + chunk_id)
so the final estimate is deterministic given the same total samples and seed.
"""
import os

import numpy as np
import time


def _chunk_worker(chunk_id: int, n_points: int, base_seed: int):
    """Pure function executed on a Dask worker."""
    rng = np.random.default_rng(base_seed + chunk_id)
    x = rng.random(n_points)
    y = rng.random(n_points)
    n_inside = int(np.count_nonzero((x**2 + y**2) <= 1.0))
    return n_inside, n_points


def dask_monte_carlo(
    n_samples: int = 1_000_000,
    workers: int = 4,
    chunk_size: int = 100_000,
    seed: int = 42,
):
    """
    Distributed Monte Carlo Pi estimation using Dask.
    """
    try:
        from dask.distributed import Client, LocalCluster
    except ImportError as error:
        raise RuntimeError("Install dask[distributed] to use Dask Monte Carlo") from error

    start = time.perf_counter()

    if workers < 1:
        raise ValueError("workers must be >= 1")
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")

    # Prepare chunks
    chunks = []
    remaining = n_samples
    chunk_id = 0
    while remaining > 0:
        n = min(chunk_size, remaining)
        chunks.append((chunk_id, n, seed))
        remaining -= n
        chunk_id += 1

    cluster = LocalCluster(
        n_workers=workers,
        threads_per_worker=1,
        processes=True,
        dashboard_address=os.environ.get("DASK_DASHBOARD_ADDRESS", ":0"), host="127.0.0.1", silence_logs="ERROR", memory_limit=0,

    )
    client = Client(cluster, timeout="30s")
    print(f"DASHBOARD_URL={client.dashboard_link}", flush=True)

    try:
        futures = [
            client.submit(_chunk_worker, cid, npts, base, pure=False)
            for cid, npts, base in chunks
        ]
        results = client.gather(futures)

        total_inside = sum(r[0] for r in results)
        total_points = sum(r[1] for r in results)

        pi_estimate = 4.0 * total_inside / total_points if total_points else 0.0
        elapsed = time.perf_counter() - start

        return {
            "pi_estimate": float(pi_estimate),
            "n_inside": int(total_inside),
            "n_samples": int(total_points),
            "execution_time": elapsed,
            "workers": workers,
            "chunks": len(chunks),
            "mode": "Dask",
        }
    finally:
        client.close()
        cluster.close()
        print("DASHBOARD_STOPPED", flush=True)


if __name__ == "__main__":
    res = dask_monte_carlo(1_000_000, workers=2, chunk_size=100_000)
    print(res)
