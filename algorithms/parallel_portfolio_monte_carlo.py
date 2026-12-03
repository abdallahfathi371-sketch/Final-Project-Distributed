import time, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from algorithms.portfolio_monte_carlo import make_chunks,simulate_chunk,summarize_returns

def _worker(args): return simulate_chunk(*args,with_meta=True)
def _batch(batch): return [_worker(a) for a in batch]
def run(n_sims=100_000,workers=2,seed=42,chunk_size=100_000,scheduling='dynamic'):
    if workers<1: raise ValueError('workers must be >= 1')
    start=time.perf_counter(); chunk_start=time.perf_counter(); chunks=make_chunks(n_sims,chunk_size); args=[(cid,n,seed) for cid,n in chunks]; task_creation=time.perf_counter()-chunk_start
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as ex:
        if scheduling=='static':
            batches=[args[i::workers] for i in range(workers)]; futures=[ex.submit(_batch,b) for b in batches if b]
            results=[r for f in futures for r in f.result()]
        elif scheduling=='dynamic':
            futures=[ex.submit(_worker,a) for a in args]; results=[f.result() for f in as_completed(futures)]
        else: raise ValueError('scheduling must be static or dynamic')
    elapsed=time.perf_counter()-start; out=summarize_returns(np.concatenate([r['returns'] for r in results]))
    task_time=sum(r['task_time'] for r in results)
    busy={}
    for r in results: busy[r['worker_id']]=busy.get(r['worker_id'],0.0)+r['task_time']
    communication=max(0.0,elapsed-max(busy.values(),default=0.0))
    timeline=[{k:r[k] for k in ['task_id','worker_id','start_time','end_time','task_time']} for r in results]
    out.update(mode='multicore',workers=workers,chunk_size=chunk_size,scheduling=scheduling,execution_time=elapsed,
               completed_tasks=len(results),failed_tasks=0,task_time_total=task_time,task_timeline=timeline,task_creation_time=task_creation,communication_overhead_estimate_s=communication,
               worker_utilization_estimate_pct=task_time/(workers*elapsed)*100 if elapsed>0 else 0)
    return out
