import os
import time
import numpy as np
from algorithms.portfolio_monte_carlo import make_chunks,simulate_chunk,summarize_returns

def run(n_sims=100_000,workers=2,seed=42,chunk_size=100_000,scheduling='dynamic'):
    try: from dask.distributed import Client,LocalCluster
    except ImportError as e: raise RuntimeError('Install dask[distributed] to use Dask mode') from e
    start=time.perf_counter(); chunk_start=time.perf_counter(); chunks=make_chunks(n_sims,chunk_size); task_creation=time.perf_counter()-chunk_start
    cluster=LocalCluster(n_workers=workers,threads_per_worker=1,processes=True,dashboard_address=os.environ.get("DASK_DASHBOARD_ADDRESS", ":0"), host="127.0.0.1", silence_logs="ERROR", memory_limit=0); client=Client(cluster, timeout="30s"); print(f"DASHBOARD_URL={client.dashboard_link}", flush=True)
    try:
        args=[(cid,n,seed) for cid,n in chunks]
        if scheduling=='static':
            addresses=list(client.scheduler_info()['workers']); futures=[client.submit(simulate_chunk,*a,with_meta=True,workers=[addresses[i%len(addresses)]],pure=False) for i,a in enumerate(args)]
        elif scheduling=='dynamic': futures=[client.submit(simulate_chunk,*a,with_meta=True,pure=False) for a in args]
        else: raise ValueError('scheduling must be static or dynamic')
        results=client.gather(futures); elapsed=time.perf_counter()-start
        out=summarize_returns(np.concatenate([r['returns'] for r in results])); task_time=sum(r['task_time'] for r in results)
        busy={}
        for r in results: busy[r['worker_id']]=busy.get(r['worker_id'],0.0)+r['task_time']
        communication=max(0.0,elapsed-max(busy.values(),default=0.0))
        timeline=[{k:r[k] for k in ['task_id','worker_id','start_time','end_time','task_time']} for r in results]
        out.update(mode='dask',workers=workers,chunk_size=chunk_size,scheduling=scheduling,execution_time=elapsed,
                   completed_tasks=len(results),failed_tasks=0,task_time_total=task_time,task_timeline=timeline,task_creation_time=task_creation,communication_overhead_estimate_s=communication,
                   worker_utilization_estimate_pct=task_time/(workers*elapsed)*100 if elapsed>0 else 0)
        return out
    finally:
        client.close()
        cluster.close()
        print("DASHBOARD_STOPPED", flush=True)
