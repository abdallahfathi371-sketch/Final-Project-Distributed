"""Advanced workload engine with measurable static/dynamic scheduling.

The same deterministic tasks are used by all execution backends. Worker timeline
records include wall-clock start/end timestamps so the chart can show real overlap.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Iterable


def _work(task_id: int, workload: int, fail_once: bool = False):
    started_wall = time.time()
    started = time.perf_counter()
    if fail_once:
        raise RuntimeError(f"Injected one-time failure for task {task_id}")
    result = sum(i * i for i in range(workload))
    ended = time.perf_counter()
    return {
        "task_id": task_id, "workload": workload, "result": result,
        "worker_id": f"pid:{os.getpid()}",
        "task_time_s": ended - started,
        "start_time": started_wall, "end_time": started_wall + (ended - started),
        "status": "Success",
    }


def _work_batch(batch):
    return [_work(task_id, workload, fail_once) for task_id, workload, fail_once in batch]


def _chunks(items, size):
    if size < 1:
        raise ValueError("chunk_size must be >= 1")
    return [items[i:i + size] for i in range(0, len(items), size)]


def _verify_results(results, tasks):
    expected = {task_id: sum(i * i for i in range(workload)) for task_id, workload in tasks}
    actual = {r["task_id"]: r["result"] for r in results}
    return len(actual) == len(expected) and actual == expected


def _static_groups(units, workers):
    """Contiguous, preassigned groups; each group is submitted as one batch."""
    count = max(1, (len(units) + workers - 1) // workers)
    return _chunks(units, count)


def run_advanced(operation: str, mode: str, tasks: Iterable[tuple[int, int]], workers: int = 2,
                 chunk_size: int = 4, scheduling: str = "dynamic"):
    if operation not in {"scheduling", "load_balancing", "chunk_optimization", "fault_tolerance"}:
        raise ValueError(f"Unsupported advanced operation: {operation}")
    if mode not in {"sequential", "multicore", "dask"}:
        raise ValueError("mode must be sequential, multicore or dask")
    if workers < 1 or chunk_size < 1:
        raise ValueError("workers and chunk_size must be positive")
    if scheduling not in {"static", "dynamic"}:
        raise ValueError("scheduling must be static or dynamic")

    task_list = [(int(t), int(w)) for t, w in tasks]
    if not task_list or any(w < 1 for _, w in task_list):
        raise ValueError("At least one task with a positive workload is required")

    if operation == "chunk_optimization":
        work_units = [(i, chunk) for i, chunk in enumerate(_chunks(task_list, chunk_size))]
    else:
        work_units = [(i, [task]) for i, task in enumerate(task_list)]

    fail_task_id = task_list[len(task_list) // 2][0] if operation == "fault_tolerance" else None
    def payload_for(unit):
        _, members = unit
        return [(tid, workload, tid == fail_task_id) for tid, workload in members]
    def retry_payload(unit):
        return [(tid, workload, False) for tid, workload, _ in payload_for(unit)]

    started_all = time.perf_counter()
    retries = 0
    results = []
    timeline = []
    worker_task_counts = {}
    worker_times = {}

    def record(batch):
        for item in batch:
            results.append(item)
            wid = str(item["worker_id"])
            worker_task_counts[wid] = worker_task_counts.get(wid, 0) + 1
            worker_times[wid] = worker_times.get(wid, 0.0) + item["task_time_s"]
            timeline.append({k: item[k] for k in ("task_id", "worker_id", "task_time_s", "start_time", "end_time")})

    if mode == "sequential":
        for unit in work_units:
            try:
                batch = _work_batch(payload_for(unit))
            except RuntimeError:
                if operation != "fault_tolerance":
                    raise
                retries += 1
                batch = _work_batch(retry_payload(unit))
            record(batch)

    elif mode == "multicore":
        import multiprocessing as mp
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as executor:
            if scheduling == "dynamic":
                future_map = {executor.submit(_work_batch, payload_for(unit)): unit for unit in work_units}
                for future in as_completed(future_map):
                    unit = future_map[future]
                    try:
                        batch = future.result()
                    except RuntimeError:
                        if operation != "fault_tolerance":
                            raise
                        retries += 1
                        batch = _work_batch(retry_payload(unit))
                    record(batch)
            else:
                groups = _static_groups(work_units, workers)
                future_map = {executor.submit(_work_batch, [p for unit in group for p in payload_for(unit)]): group
                              for group in groups}
                for future in as_completed(future_map):
                    group = future_map[future]
                    try:
                        batch = future.result()
                    except RuntimeError:
                        if operation != "fault_tolerance":
                            raise
                        retries += 1
                        batch = _work_batch([p for unit in group for p in retry_payload(unit)])
                    record(batch)

    else:
        try:
            from dask.distributed import Client, LocalCluster, as_completed as dask_as_completed
        except ImportError as exc:
            raise RuntimeError("Dask is not installed. Run: python -m pip install 'dask[distributed]'") from exc
        cluster = LocalCluster(n_workers=workers, threads_per_worker=1, processes=True,
                               dashboard_address=os.environ.get("DASK_DASHBOARD_ADDRESS", ":0"),
                               host="127.0.0.1", silence_logs="ERROR", memory_limit=0)
        client = Client(cluster, timeout="30s")
        print(f"DASHBOARD_URL={client.dashboard_link}", flush=True)
        try:
            if scheduling == "dynamic":
                future_map = {client.submit(_work_batch, payload_for(unit), pure=False): unit for unit in work_units}
                for future in dask_as_completed(list(future_map)):
                    unit = future_map[future]
                    try:
                        batch = future.result()
                    except Exception:
                        if operation != "fault_tolerance":
                            raise
                        retries += 1
                        batch = client.submit(_work_batch, retry_payload(unit), pure=False).result()
                    record(batch)
            else:
                groups = _static_groups(work_units, workers)
                addresses = list(client.scheduler_info()["workers"])
                future_map = {}
                for index, group in enumerate(groups):
                    packed = [p for unit in group for p in payload_for(unit)]
                    future = client.submit(_work_batch, packed, workers=[addresses[index % len(addresses)]],
                                           allow_other_workers=True, pure=False)
                    future_map[future] = group
                for future in dask_as_completed(list(future_map)):
                    group = future_map[future]
                    try:
                        batch = future.result()
                    except Exception:
                        if operation != "fault_tolerance":
                            raise
                        retries += 1
                        packed = [p for unit in group for p in retry_payload(unit)]
                        batch = client.submit(_work_batch, packed, pure=False).result()
                    record(batch)
        finally:
            client.close()
            cluster.close()
            print("DASHBOARD_STOPPED", flush=True)

    elapsed = time.perf_counter() - started_all
    results.sort(key=lambda r: r["task_id"])
    timeline.sort(key=lambda r: r["start_time"])
    correct = _verify_results(results, task_list)
    if not correct:
        raise AssertionError("Advanced workload result verification failed")

    active_slots = max(1, workers if mode != "sequential" else 1)
    worker_busy = sum(worker_times.values())
    utilization = min(100.0, worker_busy / (active_slots * elapsed) * 100.0) if elapsed else 0.0
    worker_busy_values = list(worker_times.values())
    mean_busy = sum(worker_busy_values) / len(worker_busy_values) if worker_busy_values else 0.0
    imbalance_pct = ((max(worker_busy_values) - mean_busy) / mean_busy * 100.0) if mean_busy else 0.0

    return {
        "operation": operation, "mode": mode, "execution_time_s": elapsed,
        "completed_tasks": len(results), "failed_tasks": 0, "retry_count": retries,
        "correctness_pass": correct, "worker_count_actual": len(worker_task_counts),
        "worker_task_counts": worker_task_counts, "worker_times_s": worker_times,
        "task_time_total_s": worker_busy, "worker_utilization_estimate_pct": utilization,
        "worker_imbalance_pct": imbalance_pct, "timeline": timeline,
        "chunk_size": chunk_size, "scheduling": scheduling,
    }
