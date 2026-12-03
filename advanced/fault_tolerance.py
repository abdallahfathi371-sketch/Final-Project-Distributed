"""Dask worker-loss recovery demonstration using LocalCluster worker restart.

A selected worker is restarted while tasks are executing. Tasks have retry
allowance and are eligible to run on the surviving/restarted worker. This is a
controlled worker interruption, not an OS-level forced process kill.
"""
from __future__ import annotations
import time
from datetime import datetime
from dask.distributed import Client, LocalCluster, get_worker


def execute_task(task_id: int, workload: int) -> dict:
    worker = get_worker()
    worker_id = worker.address
    time.sleep(2.5)  # keep work in flight long enough to interrupt a worker
    result = sum(i * i for i in range(workload))
    return {"task_id": task_id, "result": result, "worker_id": worker_id, "status": "Completed"}


def run_fault_tolerance() -> None:
    cluster = LocalCluster(n_workers=2, threads_per_worker=1, processes=True,
                           dashboard_address=":0", host="127.0.0.1",
                           silence_logs="ERROR", memory_limit=0)
    client = Client(cluster, timeout="30s")

    def log(event: str, detail: str = "") -> None:
        print(f"[{datetime.now().isoformat(timespec='seconds')}] {event}: {detail}", flush=True)

    tasks = [(i, 300_000 + i * 25_000) for i in range(1, 9)]
    try:
        workers = list(client.scheduler_info()["workers"])
        if len(workers) < 2:
            raise RuntimeError("The recovery demo requires two active Dask workers.")
        interrupted = workers[0]
        log("CLUSTER_READY", f"active_workers={len(workers)}")
        print(f"DASHBOARD_URL={client.dashboard_link}", flush=True)
        print("Starting tasks with retries enabled; one worker will be restarted while work is in flight.", flush=True)

        futures = [client.submit(execute_task, task_id, workload,
                                 workers=[interrupted], allow_other_workers=True,
                                 retries=3, pure=False)
                   for task_id, workload in tasks]

        in_flight = False
        for _ in range(200):
            processing = client.processing()
            if processing.get(interrupted):
                in_flight = True
                log("TASKS_IN_FLIGHT", f"worker={interrupted}; count={len(processing[interrupted])}")
                break
            time.sleep(0.05)
        if not in_flight:
            raise RuntimeError("No task became active on the selected worker; recovery test aborted safely.")

        log("WORKER_FAILURE_DETECTED", f"restarting worker={interrupted}")
        log("WORKER_RESTART_REQUESTED", interrupted)
        # Restarting a worker interrupts its running tasks. Dask retries/reschedules
        # eligible tasks because each future was submitted with retries=3.
        client.restart_workers(workers=[interrupted], timeout=45, raise_for_error=True)
        current_workers = list(client.scheduler_info()["workers"])
        log("WORKER_RESTARTED", f"active_workers={len(current_workers)}")
        log("TASKS_RESCHEDULED", "waiting for retried futures to finish on available workers")

        results = client.gather(futures, errors="raise")
        good = 0
        for (task_id, workload), result in zip(tasks, results):
            expected = workload * (workload - 1) * (2 * workload - 1) // 6
            correct = result["result"] == expected
            good += int(correct)
            print(f"Task {task_id}: {'PASS' if correct else 'FAIL'} | final_worker={result['worker_id']}", flush=True)
        log("RECOVERY_SUMMARY", f"correct={good}/{len(tasks)}")
        if good != len(tasks):
            raise RuntimeError(f"Recovery verification failed: {good}/{len(tasks)} tasks correct.")
        print("SUCCESS: all outputs remained correct after worker interruption and restart.", flush=True)
    finally:
        client.close()
        cluster.close()


if __name__ == "__main__":
    run_fault_tolerance()
