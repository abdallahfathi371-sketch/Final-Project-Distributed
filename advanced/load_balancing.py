
import time
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED


# Execute one task and return information about the worker.
def execute_task(task):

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
        "worker_id": os.getpid(),
        "execution_time": execution_time
    }


# Dynamic Load Balancing.
def load_balancing(tasks, workers):

    start_time = time.perf_counter()

    results = []
    worker_stats = {}

    # Create a pool of worker processes.
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as executor:

        pending = set()
        task_iterator = iter(tasks)

        # Initially submit one task per available worker.
        for _ in range(workers):

            task = next(task_iterator, None)

            if task is not None:
                pending.add(executor.submit(execute_task, task))

        # Submit a new task whenever a previous task finishes.
        while pending:

            completed, pending = wait(
                pending,
                return_when=FIRST_COMPLETED
            )

            for future in completed:

                result = future.result()
                results.append(result)

                worker_id = result["worker_id"]

                # Create statistics for each worker.
                if worker_id not in worker_stats:
                    worker_stats[worker_id] = {
                        "tasks_completed": 0,
                        "total_execution_time": 0
                    }

                worker_stats[worker_id]["tasks_completed"] += 1

                worker_stats[worker_id]["total_execution_time"] += (
                    result["execution_time"]
                )

                # Send another task after a task finishes.
                next_task = next(task_iterator, None)

                if next_task is not None:
                    pending.add(
                        executor.submit(execute_task, next_task)
                    )

    total_time = time.perf_counter() - start_time

    return results, worker_stats, total_time


if __name__ == "__main__":

    # Different workloads simulate tasks with different processing times.
    tasks = [
        (1, 4000000),
        (2, 1000000),
        (3, 3000000),
        (4, 500000),
        (5, 5000000),
        (6, 1500000),
        (7, 3500000),
        (8, 800000),
        (9, 2500000),
        (10, 4500000)
    ]

    workers = 3

    print("\n===== LOAD BALANCING =====")

    results, worker_stats, total_time = load_balancing(
        tasks,
        workers
    )

    print("\nCompleted Tasks:")

    for result in sorted(results, key=lambda x: x["task_id"]):
        print(
            "Task:", result["task_id"],
            "| Worker:", result["worker_id"],
            "| Time:", round(result["execution_time"], 4), "seconds"
        )

    print("\n===== WORKER STATISTICS =====")

    for worker_id, stats in worker_stats.items():

        print("\nWorker ID:", worker_id)

        print("Tasks Completed:", stats["tasks_completed"])

        print(
            "Total Execution Time:",
            round(stats["total_execution_time"], 4),
            "seconds"
        )

    print("\nTotal Execution Time:", round(total_time, 4), "seconds")

    print("\nNumber of Active Workers:", len(worker_stats))
