import os
"""Run one selected problem/algorithm/mode from the desktop GUI."""
import multiprocessing as mp
import argparse, time, json, hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import pandas as pd
import numpy as np
from data.data_generator import generate_data
from experiments.benchmark import ResourceMonitor
from algorithms.graph_engine import run_graph
from run_graph_benchmark import make_graph
from algorithms.sequential_portfolio_monte_carlo import run as portfolio_seq
from algorithms.parallel_portfolio_monte_carlo import run as portfolio_multi
from algorithms.dask_portfolio_monte_carlo import run as portfolio_dask
ROOT=Path(__file__).resolve().parent

def load_numeric_csv(path):
    frame=pd.read_csv(path)
    # Detect headerless numeric CSVs and preserve their first data row.
    try:
        [float(str(c)) for c in frame.columns]
        frame=pd.read_csv(path,header=None)
    except (TypeError,ValueError):
        pass
    numeric=frame.select_dtypes(include=[np.number])
    if numeric.shape[1] < 1: raise ValueError('CSV must contain at least one numeric column')
    values=numeric.dropna().to_numpy(dtype=float)
    if len(values)==0: raise ValueError('CSV contains no complete numeric rows')
    return values

def load_graph_file(path):
    import json
    p=Path(path)
    if p.suffix.lower()=='.json':
        raw=json.loads(p.read_text(encoding='utf-8'))
        return {str(k):list(map(str,v)) for k,v in raw.items()}
    frame=pd.read_csv(p)
    if {'source','target'}.issubset({str(c).lower() for c in frame.columns}):
        cols={str(c).lower():c for c in frame.columns}; src_col,dst_col=cols['source'],cols['target']
        pairs=frame[[src_col,dst_col]].dropna().itertuples(index=False,name=None)
    else:
        # Headerless edge-list files are common; reread without treating row 1 as headers.
        frame=pd.read_csv(p,header=None)
        if frame.shape[1]<2: raise ValueError('Edge-list CSV needs at least two columns (source,target)')
        pairs=frame.iloc[:,:2].dropna().itertuples(index=False,name=None)
    graph={}
    for u,v in pairs:
        u,v=str(u),str(v); graph.setdefault(u,[]).append(v); graph.setdefault(v,[]).append(u)
    return graph

def _loaded_return_chunk(args):
    arr=args
    from algorithms.portfolio_monte_carlo import WEIGHTS
    return arr[:,:3] @ WEIGHTS

def run_loaded_portfolio(path,mode,workers,chunk,scheduling):
    from algorithms.portfolio_monte_carlo import summarize_returns
    arr=load_numeric_csv(path)
    if arr.shape[1]<3: raise ValueError('Portfolio CSV needs at least 3 numeric asset-return columns')
    chunks=[arr[i:i+chunk,:3] for i in range(0,len(arr),chunk)]
    start=time.perf_counter()
    if mode=='sequential': parts=[_loaded_return_chunk(c) for c in chunks]
    elif mode=='multicore':
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            if scheduling=='static':
                batches=[chunks[i::workers] for i in range(workers)]
                futures=[ex.submit(_loaded_batch,b) for b in batches if b]
                parts=[r for f in futures for r in f.result()]
            else:
                futures=[ex.submit(_loaded_return_chunk,c) for c in chunks]
                parts=[f.result() for f in as_completed(futures)]
    else:
        try: from dask.distributed import Client,LocalCluster
        except ImportError as e: raise RuntimeError('Install dask[distributed] to use Dask mode') from e
        cluster=LocalCluster(n_workers=workers,threads_per_worker=1,processes=True,dashboard_address=os.environ.get("DASK_DASHBOARD_ADDRESS", ":0"), host="127.0.0.1", silence_logs="ERROR", memory_limit=0); client=Client(cluster, timeout="30s"); print(f"DASHBOARD_URL={client.dashboard_link}", flush=True)
        try:
            futures=[client.submit(_loaded_return_chunk,c,pure=False) for c in chunks]; parts=client.gather(futures)
        finally:
            client.close()
            cluster.close()
            print("DASHBOARD_STOPPED", flush=True)
    result=summarize_returns(np.concatenate(parts)); result.update(execution_time=time.perf_counter()-start,completed_tasks=len(chunks),failed_tasks=0)
    return result

def _loaded_batch(batch): return [_loaded_return_chunk(c) for c in batch]

def run_kmeans(mode,n,workers,chunk,seed,k,scheduling,data_file=None):
    data=load_numeric_csv(data_file) if data_file else generate_data(n_samples=n,n_clusters=k,random_state=seed)
    if data.shape[1]<1: raise ValueError('K-Means dataset has no numeric features')
    n=len(data); k=min(k,n)
    rng=np.random.default_rng(seed); init=data[rng.choice(len(data),k,replace=False)].copy()
    if mode=='sequential':
        from algorithms.sequential_kmeans import sequential_kmeans
        r=sequential_kmeans(data,k,init)
    elif mode=='multicore':
        from algorithms.parallel_kmeans import parallel_kmeans
        r=parallel_kmeans(data,k,workers,chunk,init,scheduling=scheduling)
    else:
        from algorithms.dask_kmeans import dask_kmeans
        r=dask_kmeans(data,k,workers,chunk,init)
    labels=r['labels']; cent=r['centroids']; inertia=float(sum(np.sum((data[labels==i]-cent[i])**2) for i in range(k)))
    return {'execution_time_s':r['execution_time'],'iterations':r['iterations'],'inertia':inertia,'completed_tasks':r.get('completed_tasks',0),'failed_tasks':r.get('failed_tasks',0),'communication_overhead_estimate_s':r.get('communication_overhead',0.0),'task_time_total_s':r.get('total_task_time',0.0),'worker_utilization_estimate_pct':r.get('worker_utilization_estimate_pct',0.0),'task_timeline':r.get('task_timeline',[])}

def run_one(problem,algorithm,mode,size,workers,chunk,seed,k,scheduling,data_file=None):
    if problem=='K-Means': return run_kmeans(mode,size,workers,chunk,seed,k,scheduling,data_file)
    if problem=='Portfolio Monte Carlo':
        if data_file: r=run_loaded_portfolio(data_file,mode,workers,chunk,scheduling)
        else:
            fn={'sequential':portfolio_seq,'multicore':portfolio_multi,'dask':portfolio_dask}[mode]
            r=fn(size,workers=workers,seed=seed,chunk_size=chunk,scheduling=scheduling) if mode!='sequential' else fn(size,seed=seed,chunk_size=chunk)
        return {k:r[k] for k in ['execution_time','average_return','average_portfolio_value','probability_of_loss','var','worst_1pct_average_return','simulations','completed_tasks','failed_tasks','task_time_total','task_creation_time','communication_overhead_estimate_s','worker_utilization_estimate_pct','task_timeline'] if k in r} | {'execution_time_s':r['execution_time']}
    if problem=='Graph Processing':
        n=size; graph=load_graph_file(data_file) if data_file else make_graph(n=n,degree=max(2,min(12,k*2)),seed=seed)
        sources=list(graph)[:min(20,n)]; target=sources[-1]
        # Respect the chunk size selected by the user for every graph algorithm.
        # BFS/shortest-path sources are grouped into tasks by run_graph().
        effective_chunk = chunk
        r=run_graph(graph,algorithm.lower(),mode,sources,target,workers,effective_chunk,scheduling)
        def normalize(value):
            if isinstance(value, dict): return {str(k): normalize(v) for k,v in sorted(value.items(), key=lambda item: str(item[0]))}
            if isinstance(value, (list, tuple)): return [normalize(v) for v in value]
            if isinstance(value, float): return round(value, 6)
            return value
        canonical=json.dumps(normalize(r['result']),sort_keys=True,default=str,separators=(',',':'))
        signature=hashlib.sha256(canonical.encode('utf-8')).hexdigest()
        return {'execution_time_s':r['execution_time'],'completed_tasks':r['completed_tasks'],'failed_tasks':r['failed_tasks'],'iterations':r['iterations'],'result_signature':signature,'effective_chunk_size':effective_chunk}
    raise ValueError('Unknown problem')

def main():
    try: mp.set_start_method('spawn', force=True)
    except RuntimeError: pass
    ap=argparse.ArgumentParser(); ap.add_argument('--problem',choices=['K-Means','Graph Processing','Portfolio Monte Carlo'],required=True)
    ap.add_argument('--algorithm',default='BFS'); ap.add_argument('--mode',choices=['sequential','multicore','dask'],required=True)
    ap.add_argument('--size',type=int,required=True); ap.add_argument('--workers',type=int,default=2); ap.add_argument('--chunk',type=int,default=1000)
    ap.add_argument('--seed',type=int,default=42); ap.add_argument('--k',type=int,default=4); ap.add_argument('--scheduling',choices=['static','dynamic'],default='dynamic')
    ap.add_argument('--repeats',type=int,default=3); ap.add_argument('--data-file',default=None); args=ap.parse_args()
    outdir=ROOT/'results'; outdir.mkdir(exist_ok=True); rows=[]
    for rep in range(1,args.repeats+1):
        print(f'PROGRESS {rep}/{args.repeats} | {args.problem} | {args.algorithm} | {args.mode}',flush=True)
        try:
            monitor=ResourceMonitor(); monitor.start()
            try: r=run_one(args.problem,args.algorithm,args.mode,args.size,args.workers,args.chunk,args.seed+rep-1,args.k,args.scheduling,args.data_file)
            finally: resources=monitor.stop()
            row={'problem':args.problem,'algorithm':args.algorithm,'mode':args.mode,'size':args.size,'workers':1 if args.mode=='sequential' else args.workers,'chunk_size':args.chunk,'k':args.k,'scheduling':args.scheduling,'seed':args.seed+rep-1,'repeat':rep,'status':'Success','peak_memory_mb':resources['memory_mb'],'cpu_usage_sample_avg_pct':resources['cpu_percent'],**r}
            print('RESULT '+json.dumps(row,default=str),flush=True)
            print('MONITOR '+json.dumps({'mode':args.mode,'algorithm':args.algorithm,'workers':row.get('workers',args.workers),'completed_tasks':row.get('completed_tasks',0),'failed_tasks':row.get('failed_tasks',0)}),flush=True)
        except Exception as e:
            row={'problem':args.problem,'algorithm':args.algorithm,'mode':args.mode,'size':args.size,'workers':args.workers,'chunk_size':args.chunk,'k':args.k,'scheduling':args.scheduling,'seed':args.seed+rep-1,'repeat':rep,'status':'Failed','error':repr(e)}
            print('ERROR '+repr(e),flush=True)
            print('MONITOR '+json.dumps({'mode':args.mode,'algorithm':args.algorithm,'workers':args.workers,'completed_tasks':0,'failed_tasks':1}),flush=True)
        rows.append(row)
    df=pd.DataFrame(rows); file=outdir/'gui_experiments.csv'
    if file.exists():
        try: df=pd.concat([pd.read_csv(file),df],ignore_index=True)
        except Exception: pass
    df.to_csv(file,index=False)
    print('SAVED '+str(file),flush=True)
if __name__=='__main__': main()
