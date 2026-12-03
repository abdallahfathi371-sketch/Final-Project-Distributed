import os
import numpy as np
import time


# ==========================================

# ==========================================

def process_chunk(data_chunk, centroids):

    from dask.distributed import get_worker
    worker_id = get_worker().address
    start_time = time.perf_counter()
    wall_start = time.time()

    distances = np.linalg.norm(
        data_chunk[:, np.newaxis] - centroids,
        axis=2
    )

    labels = np.argmin(distances, axis=1)

    sums = np.zeros_like(centroids)
    counts = np.zeros(len(centroids), dtype=int)

    for i in range(len(centroids)):

        mask = labels == i

        sums[i] = data_chunk[mask].sum(axis=0)
        counts[i] = np.sum(mask)

    task_time = time.perf_counter() - start_time

    return {
        "sums": sums,
        "counts": counts,
        "task_time": task_time,
        "start_time": wall_start,
        "end_time": time.time(),
        "worker_id": worker_id,
        "status": "Success"
    }


# ==========================================

# ==========================================

def assign_labels(data, centroids):

    distances = np.linalg.norm(
        data[:, np.newaxis] - centroids,
        axis=2
    )

    return np.argmin(distances, axis=1)


# ==========================================
# Dask K-Means
# ==========================================

def dask_kmeans(
    data,
    k,
    workers=4,
    chunk_size=10000,
    initial_centroids=None,
    max_iterations=100,
    tolerance=0.0001
):

    try:
        from dask.distributed import Client, LocalCluster
    except ImportError as error:
        raise RuntimeError("Install dask[distributed] to use Dask K-Means") from error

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

    chunk_creation_start = time.perf_counter()
    chunks = [
        data[i:i + chunk_size]
        for i in range(0, len(data), chunk_size)
    ]
    total_task_creation_time = time.perf_counter() - chunk_creation_start

    total_completed_tasks = 0
    total_failed_tasks = 0
    total_task_time = 0
    total_communication_time = 0
    total_task_submission_time = 0
    total_result_collection_time = 0
    task_timeline = []

    cluster = LocalCluster(
        n_workers=workers,
        threads_per_worker=1,
        processes=True,
        dashboard_address=os.environ.get("DASK_DASHBOARD_ADDRESS", ":0"), host="127.0.0.1", silence_logs="ERROR", memory_limit=0
    )

    client = Client(cluster, timeout="30s")
    print(f"DASHBOARD_URL={client.dashboard_link}", flush=True)

    try:

        for iteration in range(max_iterations):

            # Task-list / chunk references are already prepared; count submission separately.
            preparation_start = time.perf_counter()

            futures = [
                client.submit(
                    process_chunk,
                    chunk,
                    centroids,
                    pure=False
                )
                for chunk in chunks
            ]

            submission_time = (
                time.perf_counter() - preparation_start
            )
            total_task_submission_time += submission_time

            
            gathering_start = time.perf_counter()

            try:

                partial_results = client.gather(futures)

                gathering_time = (
                    time.perf_counter() - gathering_start
                )

                total_result_collection_time += gathering_time
                # Estimate orchestration cost by subtracting the busiest worker's
                # accumulated compute time from submission + gather wall time.
                worker_busy_times = {}
                for item in partial_results:
                    worker_busy_times[item.get("worker_id", "unknown")] = (
                        worker_busy_times.get(item.get("worker_id", "unknown"), 0.0)
                        + item.get("task_time", 0.0)
                    )
                busiest_worker_time = max(worker_busy_times.values(), default=0.0)
                total_communication_time += max(
                    0.0, submission_time + gathering_time - busiest_worker_time
                )

            except Exception:

                total_failed_tasks += len(chunks)
                raise

            
            total_sums = np.zeros_like(centroids)
            total_counts = np.zeros(k, dtype=int)

            for result in partial_results:

                if result["status"] == "Success":

                    total_sums += result["sums"]
                    total_counts += result["counts"]

                    total_completed_tasks += 1
                    total_task_time += result["task_time"]
                    task_timeline.append({"task_index": len(task_timeline), "worker_id": result["worker_id"], "start_time": result["start_time"], "end_time": result["end_time"], "task_time": result["task_time"], "iteration": iteration + 1})

                else:

                    total_failed_tasks += 1

            
            new_centroids = centroids.copy()

            for i in range(k):

                if total_counts[i] > 0:

                    new_centroids[i] = (
                        total_sums[i] / total_counts[i]
                    )

            movement = np.linalg.norm(
                new_centroids - centroids
            )

            centroids = new_centroids

            if movement < tolerance:
                break

        labels = assign_labels(data, centroids)

        execution_time = time.perf_counter() - start_time

        return {
            "centroids": centroids,
            "labels": labels,
            "iterations": iteration + 1,
            "execution_time": execution_time,
            "workers": workers,
            "chunks": len(chunks),
            "completed_tasks": total_completed_tasks,
            "failed_tasks": total_failed_tasks,
            "total_task_time": total_task_time,
            "average_task_time": (
                total_task_time / total_completed_tasks
                if total_completed_tasks > 0 else 0
            ),
            "communication_overhead": total_communication_time,
            "task_creation_time": total_task_creation_time,
            "task_submission_time": total_task_submission_time,
            "result_collection_time": total_result_collection_time,
            "task_timeline": task_timeline
        }

    finally:

        client.close()
        cluster.close()
        print("DASHBOARD_STOPPED", flush=True)
