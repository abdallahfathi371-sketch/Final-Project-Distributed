
import time
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed


# Process one task.
def process_task(task):

    task_id, workload = task

    start_time = time.perf_counter()

    result = 0

    # Perform computational work.
    for i in range(workload):
        result += i * i

    execution_time = time.perf_counter() - start_time

    return {
        "task_id": task_id,
        "result": result,
        "execution_time": execution_time,
        "worker_id": os.getpid()
    }


# Process a complete chunk of tasks.
# This function is outside static_scheduling
# to support Windows multiprocessing.
def process_chunk(chunk):

    return [
        process_task(task)
        for task in chunk
    ]


# STATIC SCHEDULING
def static_scheduling(tasks, workers):

    start_time = time.perf_counter()

    # Divide tasks into fixed chunks.
    chunk_size = (len(tasks) + workers - 1) // workers

    chunks = [
        tasks[i:i + chunk_size]
        for i in range(0, len(tasks), chunk_size)
    ]

    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as executor:

        futures = [
            executor.submit(process_chunk, chunk)
            for chunk in chunks
        ]

        results = []

        for future in futures:
            results.extend(future.result())

    total_time = time.perf_counter() - start_time

    return results, total_time


# DYNAMIC SCHEDULING
def dynamic_scheduling(tasks, workers):

    start_time = time.perf_counter()

    results = []

    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as executor:

        # Submit tasks independently.
        futures = [
            executor.submit(process_task, task)
            for task in tasks
        ]

        # Collect tasks whenever a worker finishes.
        for future in as_completed(futures):
            results.append(future.result())

    total_time = time.perf_counter() - start_time

    return results, total_time


if __name__ == "__main__":

    tasks = [
        (1, 1000000),
        (2, 3000000),
        (3, 500000),
        (4, 4000000),
        (5, 1500000),
        (6, 2500000),
        (7, 800000),
        (8, 3500000)
    ]

    workers = 2

    print("\n===== STATIC SCHEDULING =====")

    static_results, static_time = static_scheduling(
        tasks, workers
    )

    for result in sorted(static_results, key=lambda x: x["task_id"]):
        print(result)

    print("Static Total Time:", round(static_time, 4), "seconds")

    print("\n===== DYNAMIC SCHEDULING =====")

    dynamic_results, dynamic_time = dynamic_scheduling(
        tasks, workers
    )

    for result in sorted(dynamic_results, key=lambda x: x["task_id"]):
        print(result)

    print("Dynamic Total Time:", round(dynamic_time, 4), "seconds")

    print("\n===== SCHEDULING COMPARISON =====")

    if static_time < dynamic_time:
        print("Static Scheduling was faster.")

    elif dynamic_time < static_time:
        print("Dynamic Scheduling was faster.")

    else:
        print("Both methods had similar execution times.")
