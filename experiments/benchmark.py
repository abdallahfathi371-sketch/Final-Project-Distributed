import time
import threading
import uuid
from datetime import datetime
from pathlib import Path

import psutil
import numpy as np
import pandas as pd

from data.data_generator import generate_data
from algorithms.sequential_kmeans import sequential_kmeans
from algorithms.parallel_kmeans import parallel_kmeans
from algorithms.dask_kmeans import dask_kmeans


# ==========================================
# Default Configuration
# ==========================================

DATASET_SIZES = [10000, 100000, 1000000]
WORKER_OPTIONS = [1, 2, 4]
CHUNK_OPTIONS = [1000, 10000, 50000]

DEFAULT_K = 4
DEFAULT_SEED = 42
DEFAULT_MAX_RETRIES = 2

RESULTS_FOLDER = (
    Path(__file__).resolve().parent.parent / "results"
)

RESULTS_FILE = RESULTS_FOLDER / "benchmark_results.csv"


# ==========================================
# Resource Monitoring
# ==========================================

class ResourceMonitor:

    def __init__(self):

        self.main_process = psutil.Process()

        self.stop_event = threading.Event()
        self.thread = None

        self.max_memory = 0
        self.cpu_samples = 0
        self.sample_count = 0

    def get_processes(self):

        processes = [self.main_process]

        try:
            processes += self.main_process.children(
                recursive=True
            )
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

        return processes

    def monitor(self):

        while not self.stop_event.is_set():

            total_memory = 0
            total_cpu = 0

            for process in self.get_processes():

                try:
                    total_memory += process.memory_info().rss
                    total_cpu += process.cpu_percent(interval=None)

                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass

            memory_mb = total_memory / (1024 ** 2)

            self.max_memory = max(
                self.max_memory,
                memory_mb
            )

            self.cpu_samples += total_cpu
            self.sample_count += 1

            self.stop_event.wait(0.1)

    def start(self):

        for process in self.get_processes():

            try:
                process.cpu_percent(interval=None)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

        self.thread = threading.Thread(
            target=self.monitor,
            daemon=True
        )

        self.thread.start()

    def stop(self):

        self.stop_event.set()

        if self.thread is not None:
            self.thread.join()

        return {
            "memory_mb": self.max_memory,
            "cpu_percent": (
                self.cpu_samples / self.sample_count
                if self.sample_count else 0
            )
        }


# ==========================================
# Inertia Calculation
# ==========================================

def calculate_inertia(data, labels, centroids):

    inertia = 0

    for i in range(len(centroids)):

        points = data[labels == i]

        if len(points) > 0:

            distances = np.sum(
                (points - centroids[i]) ** 2,
                axis=1
            )

            inertia += np.sum(distances)

    return float(inertia)


# ==========================================
# Save Results
# ==========================================

def save_result(row):

    RESULTS_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    df = pd.DataFrame([row])

    df.to_csv(
        RESULTS_FILE,
        mode="a",
        header=not RESULTS_FILE.exists(),
        index=False
    )


# ==========================================
# Run One Algorithm
# ==========================================

def execute_algorithm(
    algorithm,
    data,
    k,
    workers,
    chunk_size,
    initial_centroids,
    scheduling="static",
    max_retries=DEFAULT_MAX_RETRIES,
    simulate_failure_task=None
):

    if algorithm == "Sequential":

        return sequential_kmeans(
            data,
            k,
            initial_centroids=initial_centroids
        )

    elif algorithm == "Multiprocessing":

        return parallel_kmeans(
            data,
            k,
            workers=workers,
            chunk_size=chunk_size,
            initial_centroids=initial_centroids,
            scheduling=scheduling,
            max_retries=max_retries,
            simulate_failure_task=simulate_failure_task
        )

    elif algorithm == "Dask":

        return dask_kmeans(
            data,
            k,
            workers=workers,
            chunk_size=chunk_size,
            initial_centroids=initial_centroids
        )

    else:

        raise ValueError(
            "Algorithm must be Sequential, Multiprocessing, or Dask."
        )


# ==========================================
# Run One Experiment
# ==========================================

def run_experiment(
    algorithm,
    dataset_size,
    workers=4,
    chunk_size=10000,
    k=DEFAULT_K,
    random_seed=DEFAULT_SEED,
    baseline_time=None,
    scheduling="static",
    max_retries=DEFAULT_MAX_RETRIES,
    simulate_failure_task=None
):

    valid_algorithms = [
        "Sequential",
        "Multiprocessing",
        "Dask"
    ]

    if algorithm not in valid_algorithms:
        raise ValueError("Invalid algorithm name.")

    if dataset_size not in DATASET_SIZES:
        raise ValueError("Invalid dataset size.")

    if workers not in WORKER_OPTIONS:
        raise ValueError("Workers must be 1, 2, or 4.")

    if chunk_size not in CHUNK_OPTIONS:
        raise ValueError("Invalid chunk size.")

    if scheduling not in ["static", "dynamic"]:
        raise ValueError("Invalid scheduling method.")

    if max_retries < 0:
        raise ValueError("Max retries cannot be negative.")

    if algorithm == "Sequential":

        workers = 1
        chunk_size = dataset_size
        scheduling = "N/A"

        if simulate_failure_task is not None:
            raise ValueError(
                "Failure simulation is only available for Multiprocessing."
            )

    elif algorithm == "Dask":

        scheduling = "Dask Default"

        if simulate_failure_task is not None:
            raise ValueError(
                "Failure simulation is only available for Multiprocessing."
            )

    if k < 1 or k > dataset_size:
        raise ValueError("K must be between 1 and dataset size.")

    print("\n" + "=" * 55)
    print("Starting Experiment")
    print("=" * 55)

    print("Algorithm:", algorithm)
    print("Scheduling:", scheduling)
    print("Dataset Size:", dataset_size)
    print("Workers:", workers)
    print("Chunk Size:", chunk_size)
    print("K:", k)
    print("Max Retries:", max_retries)
    print("Simulated Failure Task:", simulate_failure_task)

    # Generate dataset
    data = generate_data(
        n_samples=dataset_size,
        n_clusters=k,
        random_state=random_seed
    )

    # Generate common initial centroids
    rng = np.random.default_rng(random_seed)

    initial_indices = rng.choice(
        len(data),
        k,
        replace=False
    )

    initial_centroids = data[initial_indices].copy()

    # Monitor resources
    monitor = ResourceMonitor()
    monitor.start()

    start_time = time.perf_counter()

    result = None
    status = "Success"
    error_message = ""

    try:

        result = execute_algorithm(
            algorithm=algorithm,
            data=data,
            k=k,
            workers=workers,
            chunk_size=chunk_size,
            initial_centroids=initial_centroids,
            scheduling=scheduling if algorithm == "Multiprocessing" else "static",
            max_retries=max_retries,
            simulate_failure_task=simulate_failure_task
        )

    except Exception as error:

        status = "Failed"
        error_message = str(error)

    execution_time = time.perf_counter() - start_time

    resources = monitor.stop()

    cpu_count = psutil.cpu_count(logical=True) or 1

    cpu_utilization = (
        resources["cpu_percent"] / cpu_count
    )

    worker_utilization = None

    if algorithm != "Sequential":

        # Active worker-time / available worker-time: a task-time based proxy.
        # It is not a direct per-process CPU sensor measurement.
        worker_utilization = (
            (result.get("total_task_time", 0.0) / (workers * execution_time) * 100)
            if result is not None and execution_time > 0 else 0.0
        )

    # Default metrics
    iterations = None
    inertia = None
    completed_tasks = None
    failed_tasks = None
    retry_count = None
    average_task_time = None
    communication_time = None
    task_creation_time = None
    task_submission_time = None
    result_collection_time = None
    task_dispatch_collection_time = None

    speedup = None
    efficiency = None

    worker_times = {}
    worker_task_counts = {}

    if result is not None:

        iterations = result["iterations"]

        inertia = calculate_inertia(
            data,
            result["labels"],
            result["centroids"]
        )

        if algorithm != "Sequential":

            completed_tasks = result["completed_tasks"]
            failed_tasks = result["failed_tasks"]

            average_task_time = result["average_task_time"]

            communication_time = result["communication_overhead"]
            task_creation_time = result.get("task_creation_time", 0.0)
            task_submission_time = result.get("task_submission_time")
            result_collection_time = result.get("result_collection_time")
            task_dispatch_collection_time = result.get("task_dispatch_collection_time")

        if algorithm == "Multiprocessing":

            retry_count = result.get("retry_count", 0)

            worker_times = result.get(
                "worker_times", {}
            )

            worker_task_counts = result.get(
                "worker_task_counts", {}
            )

        if baseline_time is not None and execution_time > 0:

            speedup = baseline_time / execution_time

            efficiency = (
                speedup / workers
            ) * 100

    throughput = (
        dataset_size / execution_time
        if execution_time > 0 else 0
    )

    row = {
        "Run ID": str(uuid.uuid4())[:8],
        "Date": datetime.now().isoformat(timespec="seconds"),
        "Dataset Size": dataset_size,
        "Algorithm": algorithm,
        "Scheduling": scheduling,
        "Workers": workers,
        "Chunk Size": chunk_size,
        "K": k,
        "Random Seed": random_seed,
        "Execution Time": execution_time,
        "Iterations": iterations,
        "Inertia (WCSS)": inertia,
        "Speedup vs Sequential": speedup,
        "Parallel Efficiency (%)": efficiency,
        "CPU Utilization (%)": cpu_utilization,
        "Worker Utilization (%)": worker_utilization,
        "Memory Consumption (MB)": resources["memory_mb"],
        "Completed Tasks": completed_tasks,
        "Failed Tasks": failed_tasks,
        "Retry Count": retry_count,
        "Average Task Time (sec)": average_task_time,
        "Communication / Orchestration Estimate (sec)": communication_time,
        "Task Creation Time (sec)": task_creation_time,
        "Task Submission Time (sec)": task_submission_time,
        "Result Collection Time (sec)": result_collection_time,
        "Task Dispatch Collection Time (sec)": task_dispatch_collection_time,
        "Communication Measurement Note": "Submission/gather orchestration estimate; not pure network transfer time",
        "Worker Times": str(worker_times),
        "Worker Task Counts": str(worker_task_counts),
        "Throughput (points/sec)": throughput,
        "Status": status,
        "Error": error_message
    }

    save_result(row)

    print("\nExperiment Finished!")
    print("Status:", status)
    print("Execution Time:", execution_time)
    print("Inertia:", inertia)
    print("Retry Count:", retry_count)

    if algorithm == "Multiprocessing":

        print("\nWorker Times:")
        print(worker_times)

        print("\nWorker Task Counts:")
        print(worker_task_counts)

    if error_message:
        print("Error:", error_message)

    print("\nResults saved to:", RESULTS_FILE)

    return row


# ==========================================
# Run One Algorithm on All Dataset Sizes
# ==========================================

def run_algorithm_experiments(
    algorithm,
    workers=4,
    chunk_size=10000,
    k=DEFAULT_K,
    scheduling="static"
):

    results = []

    for size in DATASET_SIZES:

        row = run_experiment(
            algorithm=algorithm,
            dataset_size=size,
            workers=workers,
            chunk_size=chunk_size,
            k=k,
            scheduling=scheduling
        )

        results.append(row)

    return pd.DataFrame(results)


# ==========================================
# Compare Algorithms on One Dataset Size
# ==========================================

def run_dataset_experiments(
    dataset_size,
    workers=4,
    chunk_size=10000,
    k=DEFAULT_K,
    scheduling="static"
):

    results = []

    baseline = run_experiment(
        algorithm="Sequential",
        dataset_size=dataset_size,
        k=k
    )

    results.append(baseline)

    baseline_time = (
        baseline["Execution Time"]
        if baseline["Status"] == "Success"
        else None
    )

    for algorithm in ["Multiprocessing", "Dask"]:

        row = run_experiment(
            algorithm=algorithm,
            dataset_size=dataset_size,
            workers=workers,
            chunk_size=chunk_size,
            k=k,
            baseline_time=baseline_time,
            scheduling=(
                scheduling
                if algorithm == "Multiprocessing"
                else "static"
            )
        )

        results.append(row)

    return pd.DataFrame(results)


# ==========================================
# Run Full Benchmark
# ==========================================

def run_full_benchmark():

    results = []

    for size in DATASET_SIZES:

        print("\nFull Benchmark:", size)

        baseline = run_experiment(
            algorithm="Sequential",
            dataset_size=size
        )

        results.append(baseline)

        baseline_time = (
            baseline["Execution Time"]
            if baseline["Status"] == "Success"
            else None
        )

        for algorithm in ["Multiprocessing", "Dask"]:

            for workers in WORKER_OPTIONS:

                row = run_experiment(
                    algorithm=algorithm,
                    dataset_size=size,
                    workers=workers,
                    chunk_size=CHUNK_OPTIONS[1],
                    baseline_time=baseline_time
                )

                results.append(row)

    return pd.DataFrame(results)


# ==========================================
# Example Run
# ==========================================

if __name__ == "__main__":

    run_experiment(
        algorithm="Multiprocessing",
        dataset_size=10000,
        workers=2,
        chunk_size=1000,
        scheduling="dynamic",
        simulate_failure_task=0
    )