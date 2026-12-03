import numpy as np
import time
import multiprocessing
import os


# ==========================================

# ==========================================

def process_chunk(args):

    task_index, data_chunk, centroids, simulate_failure = args

    start_time = time.perf_counter()
    wall_start = time.time()

    try:

        
        if simulate_failure:
            raise RuntimeError("Simulated Task Failure")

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

        return {
            "task_index": task_index,
            "sums": sums,
            "counts": counts,
            "task_time": time.perf_counter() - start_time,
            "start_time": wall_start,
            "end_time": time.time(),
            "worker_id": os.getpid(),
            "status": "Success",
            "error": None
        }

    except Exception as error:

        return {
            "task_index": task_index,
            "status": "Failed",
            "error": str(error),
            "worker_id": os.getpid()
        }


# ==========================================
# Static Scheduling
# ==========================================

def process_static_batch(batch):

    return [
        process_chunk(task)
        for task in batch
    ]


# ==========================================

# ==========================================

def assign_labels(data, centroids):

    distances = np.linalg.norm(
        data[:, np.newaxis] - centroids,
        axis=2
    )

    return np.argmin(distances, axis=1)


# ==========================================

# ==========================================

def run_task_batch(pool, tasks, scheduling, workers):

    if scheduling == "static":

        number_of_batches = min(
            workers,
            len(tasks)
        )

        indices = np.array_split(
            np.arange(len(tasks)),
            number_of_batches
        )

        batches = [
            [tasks[i] for i in batch_indices]
            for batch_indices in indices
        ]

        batch_results = pool.map(
            process_static_batch,
            batches
        )

        return [
            result
            for batch in batch_results
            for result in batch
        ]

    else:

        return list(
            pool.imap_unordered(
                process_chunk,
                tasks,
                chunksize=1
            )
        )


# ==========================================
# Fault Tolerance
# ==========================================

def execute_tasks_with_retry(
    pool,
    tasks,
    scheduling,
    workers,
    max_retries,
    simulate_failure_task
):

    successful_results = []

    retry_count = 0
    failed_tasks = 0

    worker_times = {}
    worker_task_counts = {}
    task_timeline = []

    pending_tasks = []

    for task_index, task in enumerate(tasks):

        data_chunk, centroids = task

        pending_tasks.append(
            (
                task_index,
                data_chunk,
                centroids,
                task_index == simulate_failure_task
            )
        )

    
    for attempt in range(max_retries + 1):

        if not pending_tasks:
            break

        batch_results = run_task_batch(
            pool,
            pending_tasks,
            scheduling,
            workers
        )

        failed_tasks_to_retry = []

        task_lookup = {
            task[0]: task
            for task in pending_tasks
        }

        for result in batch_results:

            if result["status"] == "Success":

                successful_results.append(result)
                task_timeline.append({k: result[k] for k in ("task_index", "worker_id", "start_time", "end_time", "task_time")})

                worker_id = str(result["worker_id"])

                worker_times[worker_id] = (
                    worker_times.get(worker_id, 0)
                    + result["task_time"]
                )

                worker_task_counts[worker_id] = (
                    worker_task_counts.get(worker_id, 0) + 1
                )

            else:

                if attempt < max_retries:

                    original_task = task_lookup[
                        result["task_index"]
                    ]

                    failed_tasks_to_retry.append(
                        (
                            original_task[0],
                            original_task[1],
                            original_task[2],
                            False
                        )
                    )

                    retry_count += 1

                else:

                    failed_tasks += 1

        pending_tasks = failed_tasks_to_retry

    return {
        "results": successful_results,
        "completed_tasks": len(successful_results),
        "failed_tasks": failed_tasks,
        "retry_count": retry_count,
        "worker_times": worker_times,
        "worker_task_counts": worker_task_counts,
        "task_timeline": task_timeline
    }


# ==========================================
# Multiprocessing K-Means
# ==========================================

def parallel_kmeans(
    data,
    k,
    workers=4,
    chunk_size=10000,
    initial_centroids=None,
    max_iterations=100,
    tolerance=0.0001,
    scheduling="static",
    max_retries=2,
    simulate_failure_task=None
):

    if scheduling not in ["static", "dynamic"]:
        raise ValueError(
            "Scheduling must be static or dynamic"
        )

    if workers < 1:
        raise ValueError("Workers must be at least 1")

    if chunk_size < 1:
        raise ValueError("Chunk size must be positive")

    if max_retries < 0:
        raise ValueError("Max retries cannot be negative")

    if (
        simulate_failure_task is not None
        and simulate_failure_task < 0
    ):
        raise ValueError("Invalid failure task index")

    start_time = time.perf_counter()

    # Initialize centroids
    if initial_centroids is None:

        random_indices = np.random.choice(
            len(data),
            k,
            replace=False
        )

        centroids = data[random_indices].copy()

    else:

        centroids = np.array(
            initial_centroids,
            dtype=float,
            copy=True
        )

    # Divide dataset into chunks
    chunks = [
        data[i:i + chunk_size]
        for i in range(0, len(data), chunk_size)
    ]

    if (
        simulate_failure_task is not None
        and simulate_failure_task >= len(chunks)
    ):
        raise ValueError(
            "Failure task index exceeds number of chunks"
        )

    total_completed_tasks = 0
    total_failed_tasks = 0
    total_retry_count = 0

    total_task_time = 0
    total_communication_time = 0
    total_task_creation_time = 0
    total_task_dispatch_collection_time = 0

    worker_times = {}
    worker_task_counts = {}
    task_timeline = []

    with multiprocessing.get_context("spawn").Pool(processes=workers) as pool:

        for iteration in range(max_iterations):

            preparation_start = time.perf_counter()

            tasks = [
                (chunk, centroids)
                for chunk in chunks
            ]

            preparation_time = (
                time.perf_counter() - preparation_start
            )

            total_task_creation_time += preparation_time
            communication_start = time.perf_counter()

            task_execution = execute_tasks_with_retry(
                pool=pool,
                tasks=tasks,
                scheduling=scheduling,
                workers=workers,
                max_retries=max_retries,
                simulate_failure_task=(
                    simulate_failure_task
                    if iteration == 0
                    else None
                )
            )

            communication_time = (
                time.perf_counter() - communication_start
            )

            total_task_dispatch_collection_time += communication_time
            # Estimate non-compute orchestration time by subtracting the busiest
            # worker's accumulated task time from the dispatch/collection wall time.
            # This is an estimate, not a packet-level network measurement.
            busiest_worker_time = max(task_execution["worker_times"].values(), default=0.0)
            total_communication_time += max(0.0, communication_time - busiest_worker_time)

            partial_results = task_execution["results"]

            total_completed_tasks += (
                task_execution["completed_tasks"]
            )

            total_failed_tasks += (
                task_execution["failed_tasks"]
            )

            total_retry_count += (
                task_execution["retry_count"]
            )
            for event in task_execution.get("task_timeline", []):
                task_timeline.append({**event, "iteration": iteration + 1})

            for worker_id, task_time in (
                task_execution["worker_times"].items()
            ):

                worker_times[worker_id] = (
                    worker_times.get(worker_id, 0)
                    + task_time
                )

            for worker_id, task_count in (
                task_execution["worker_task_counts"].items()
            ):

                worker_task_counts[worker_id] = (
                    worker_task_counts.get(worker_id, 0)
                    + task_count
                )

            if task_execution["failed_tasks"] > 0:

                raise RuntimeError(
                    "Some tasks failed after all retry attempts"
                )

            total_sums = np.zeros_like(centroids)
            total_counts = np.zeros(k, dtype=int)

            for result in partial_results:

                total_sums += result["sums"]
                total_counts += result["counts"]

                total_task_time += result["task_time"]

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
        "scheduling": scheduling,
        "completed_tasks": total_completed_tasks,
        "failed_tasks": total_failed_tasks,
        "retry_count": total_retry_count,
        "total_task_time": total_task_time,
        "average_task_time": (
            total_task_time / total_completed_tasks
            if total_completed_tasks > 0 else 0
        ),
        "communication_overhead": total_communication_time,
        "task_creation_time": total_task_creation_time,
        "task_dispatch_collection_time": total_task_dispatch_collection_time,
        "worker_times": worker_times,
        "worker_task_counts": worker_task_counts,
        "task_timeline": task_timeline
    }