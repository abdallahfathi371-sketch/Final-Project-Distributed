import time, numpy as np
from algorithms.portfolio_monte_carlo import make_chunks,simulate_chunk,summarize_returns

def run(n_sims=100_000,seed=42,chunk_size=100_000):
    start=time.perf_counter(); chunk_start=time.perf_counter(); chunks=make_chunks(n_sims,chunk_size); task_creation=time.perf_counter()-chunk_start
    results=[simulate_chunk(cid,n,seed,with_meta=True) for cid,n in chunks]
    out=summarize_returns(np.concatenate([r['returns'] for r in results])); timeline=[{k:r[k] for k in ['task_id','worker_id','start_time','end_time','task_time']} for r in results]
    out.update(mode='sequential',workers=1,chunk_size=chunk_size,execution_time=time.perf_counter()-start,
               completed_tasks=len(results),failed_tasks=0,task_time_total=sum(r['task_time'] for r in results),
               task_timeline=timeline,task_creation_time=task_creation,communication_overhead_estimate_s=0.0,worker_utilization_estimate_pct=(sum(r['task_time'] for r in results)/(time.perf_counter()-start)*100 if time.perf_counter()>start else 0))
    return out
