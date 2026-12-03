
import time
import multiprocessing as mp
import os
import math
from concurrent.futures import ProcessPoolExecutor


# Execute one computational task.
def process_task(task):

    task_id, workload = task

    result = 0

    for i in range(workload):
        result += i * i

    return {
        "task_id": task_id,
        "result": result,
        "worker_id": os.getpid()
    }


# Process a group of tasks assigned to one worker.
def process_chunk(chunk):

    chunk_results = []

    for task in chunk:
        chunk_results.append(process_task(task))

    return chunk_results


# Divide tasks according to the selected chunk size.
def create_chunks(tasks, chunk_size):

    return [
        tasks[i:i + chunk_size]
        for i in range(0, len(tasks), chunk_size)
    ]


# Run the experiment using a specific chunk size.
def run_chunk_experiment(tasks, workers, chunk_size):

    start_time = time.perf_counter()

    chunks = create_chunks(tasks, chunk_size)

    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as executor:

        futures = [
            executor.submit(process_chunk, chunk)
            for chunk in chunks
        ]

        results = []

        for future in futures:
            results.extend(future.result())

    execution_time = time.perf_counter() - start_time

    # Throughput Formula:
    # Throughput = Number of completed tasks / Execution Time

    throughput = (
        len(results) / execution_time
        if execution_time > 0
        else 0
    )

    expected_ids = [task_id for task_id, _ in tasks]
    actual_ids = [item["task_id"] for item in results]
    if sorted(actual_ids) != sorted(expected_ids) or len(actual_ids) != len(set(actual_ids)):
        raise RuntimeError("Chunk optimization lost or duplicated tasks")

    return {
        "chunk_size": chunk_size,
        "execution_time": execution_time,
        "throughput": throughput,
        "completed_tasks": len(results),
        "worker_count": len({item["worker_id"] for item in results}),
        "worker_ids": sorted({item["worker_id"] for item in results}),
        "correctness_pass": True,
        "results": results
    }


if __name__ == "__main__":

    # Create tasks with different computational workloads.
    tasks = [
        (1, 1000000),
        (2, 3000000),
        (3, 500000),
        (4, 4000000),
        (5, 1500000),
        (6, 2500000),
        (7, 800000),
        (8, 3500000),
        (9, 2000000),
        (10, 4500000),
        (11, 1200000),
        (12, 3200000)
    ]

    workers = 3

    # Test different chunk sizes.
    chunk_sizes = [1, 2, 3, 4, 6]

    experiment_results = []

    print("\n===== CHUNK SIZE OPTIMIZATION =====")

    for chunk_size in chunk_sizes:

        result = run_chunk_experiment(
            tasks,
            workers,
            chunk_size
        )

        experiment_results.append(result)

        print("\nChunk Size:", chunk_size)

        print(
            "Execution Time:",
            round(result["execution_time"], 4),
            "seconds"
        )

        print(
            "Throughput:",
            round(result["throughput"], 2),
            "tasks/second"
        )

        print(
            "Completed Tasks:",
            result["completed_tasks"]
        )

    # Find the fastest chunk size in this experiment.
    best_result = min(
        experiment_results,
        key=lambda item: item["execution_time"]
    )

    print("\n===== BEST CHUNK SIZE =====")

    print("Best Chunk Size:", best_result["chunk_size"])

    print(
        "Best Execution Time:",
        round(best_result["execution_time"], 4),
        "seconds"
    )
