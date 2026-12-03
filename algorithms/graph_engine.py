"""Instrumented graph algorithms for sequential, multiprocessing and Dask modes.

Graphs use adjacency dictionaries. BFS/shortest-path and degree centrality are
intended for undirected graphs; PageRank accepts directed adjacency lists.
"""
from __future__ import annotations
import os
import math, time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed


def _bfs_task(payload):
    graph, source, task_id = payload
    started=time.perf_counter(); wall_start=time.time(); worker=f"pid:{os.getpid()}"
    dist={n: math.inf for n in graph}; parent={n:None for n in graph}
    if source not in graph: raise ValueError(f"Unknown source node: {source}")
    q=deque([source]); dist[source]=0; order=[]
    while q:
        u=q.popleft(); order.append(u)
        for v in graph[u]:
            if v not in graph: raise ValueError(f"Unknown neighbor {v!r} of {u!r}")
            if math.isinf(dist[v]): dist[v]=dist[u]+1; parent[v]=u; q.append(v)
    return {'task_id':task_id,'source':source,'distances':dist,'parents':parent,
            'traversal_order':order,'worker_id':worker,
            'start_time':wall_start,'end_time':time.time(),'task_time':time.perf_counter()-started}


def _bfs_batch_task(payload):
    graph, sources, task_id = payload
    started=time.perf_counter(); wall_start=time.time(); worker=f"pid:{os.getpid()}"
    results=[]
    for source in sources:
        r=_bfs_task((graph,source,f"{task_id}:{source}"))
        results.append({'source':source,'distances':r['distances'],'parents':r['parents'],'traversal_order':r['traversal_order']})
    return {'task_id':task_id,'results':results,'worker_id':worker,'start_time':wall_start,'end_time':time.time(),'task_time':time.perf_counter()-started}

def _degree_task(payload):
    graph, nodes, n, task_id = payload
    started=time.perf_counter(); wall_start=time.time(); worker=f"pid:{os.getpid()}"; out={}
    for u in nodes:
        # Undirected simple-graph degree: unique neighbors.
        out[u]=len(set(graph[u]))/(n-1) if n>1 else 0.0
    return {'task_id':task_id,'values':out,'worker_id':worker,
            'start_time':wall_start,'end_time':time.time(),'task_time':time.perf_counter()-started}


def _pagerank_task(payload):
    graph, nodes, ranks, task_id = payload
    started=time.perf_counter(); wall_start=time.time(); worker=f"pid:{os.getpid()}"
    contributions={}; dangling=0.0
    for u in nodes:
        nbrs=graph[u]; degree=len(nbrs)
        if degree==0: dangling += ranks[u]
        else:
            share=ranks[u]/degree
            for v in nbrs: contributions[v]=contributions.get(v,0.0)+share
    return {'task_id':task_id,'contributions':contributions,'dangling':dangling,
            'worker_id':worker,'start_time':wall_start,'end_time':time.time(),'task_time':time.perf_counter()-started}


def _chunks(items, chunk_size):
    if chunk_size < 1: raise ValueError('chunk_size must be >= 1')
    return [items[i:i+chunk_size] for i in range(0,len(items),chunk_size)]


def _run_tasks(payloads, mode, workers, scheduling):
    """Return results and task timeline records. Static preassigns batches;
    dynamic submits individual chunks and consumes completion order.
    Dask's dynamic mode leaves tasks unpinned for scheduler balancing.
    """
    if mode=='sequential':
        results=[]
        for payload in payloads: results.append(_dispatch(payload))
        return results
    if mode=='multicore':
        with ProcessPoolExecutor(max_workers=workers) as ex:
            if scheduling=='static':
                batches=[payloads[i::workers] for i in range(workers)]
                futs=[ex.submit(_dispatch_batch,b) for b in batches if b]
                return [r for f in futs for r in f.result()]
            futs=[ex.submit(_dispatch,p) for p in payloads]
            return [f.result() for f in as_completed(futs)]
    if mode=='dask':
        try: from dask.distributed import Client, LocalCluster
        except ImportError as e: raise RuntimeError('Install dask[distributed] to use Dask mode') from e
        cluster=LocalCluster(n_workers=workers,threads_per_worker=1,processes=True,dashboard_address=os.environ.get("DASK_DASHBOARD_ADDRESS", ":0"), host="127.0.0.1", silence_logs="ERROR", memory_limit=0)
        client=Client(cluster, timeout="30s"); print(f"DASHBOARD_URL={client.dashboard_link}", flush=True)
        try:
            if scheduling=='static':
                addresses=list(client.scheduler_info()['workers'])
                futures=[]
                for i,p in enumerate(payloads):
                    futures.append(client.submit(_dispatch,p,workers=[addresses[i%len(addresses)]],pure=False))
            else:
                futures=[client.submit(_dispatch,p,pure=False) for p in payloads]
            return client.gather(futures)
        finally:
            # Give Dask time to close client communications and stop workers
            # cleanly before the scheduler disappears (avoids shutdown races).
            try:
                client.close(timeout=10)
            finally:
                cluster.close(timeout=10)
                print("DASHBOARD_STOPPED", flush=True)
    raise ValueError('mode must be sequential, multicore or dask')


def _dispatch(payload):
    kind=payload[0]
    if kind=='bfs': return _bfs_task(payload[1:])
    if kind=='bfs_batch': return _bfs_batch_task(payload[1:])
    if kind=='degree': return _degree_task(payload[1:])
    if kind=='pagerank': return _pagerank_task(payload[1:])
    raise ValueError(kind)


def _dispatch_batch(batch): return [_dispatch(p) for p in batch]


def _timeline(rows, mode):
    # Worker wall-clock timestamps are comparable because all LocalCluster workers
    # run on the same host; task_time is measured locally by each worker.
    return [{'task_id':r['task_id'],'worker_id':r['worker_id'],
             'task_time':r['task_time'],'start_time':r['start_time'],'end_time':r['end_time'],'mode':mode} for r in rows]


def _run_tasks_on_runtime(payloads, mode, workers, scheduling, runtime):
    """Dispatch one PageRank iteration through an already-open backend."""
    if mode == 'sequential':
        return [_dispatch(p) for p in payloads]
    if mode == 'multicore':
        executor = runtime
        if scheduling == 'static':
            batches = [payloads[i::workers] for i in range(workers)]
            futures = [executor.submit(_dispatch_batch, b) for b in batches if b]
            return [r for f in futures for r in f.result()]
        futures = [executor.submit(_dispatch, p) for p in payloads]
        return [f.result() for f in as_completed(futures)]
    client = runtime
    if scheduling == 'static':
        addresses = list(client.scheduler_info()['workers'])
        futures = [client.submit(_dispatch, p, workers=[addresses[i % len(addresses)]], pure=False)
                   for i, p in enumerate(payloads)]
    else:
        futures = [client.submit(_dispatch, p, pure=False) for p in payloads]
    return client.gather(futures)


def _record_dispatch(raw, mode, wall_time):
    """Return orchestration estimate and sum of worker task durations."""
    task_time=sum(r.get('task_time',0.0) for r in raw)
    busy={}
    for r in raw:
        wid=r.get('worker_id','unknown'); busy[wid]=busy.get(wid,0.0)+r.get('task_time',0.0)
    busiest=max(busy.values(),default=0.0)
    overhead=max(0.0,wall_time-busiest) if mode!='sequential' else 0.0
    return overhead,task_time


def run_graph(graph, algorithm, mode='sequential', sources=None, target=None,
              workers=2, chunk_size=100, scheduling='dynamic', damping=.85,
              max_iterations=100, tolerance=1e-6):
    if mode not in {'sequential','multicore','dask'}: raise ValueError('Invalid execution mode')
    if workers<1: raise ValueError('workers must be >= 1')
    if scheduling not in {'static','dynamic'}: raise ValueError('scheduling must be static or dynamic')
    if algorithm not in {'bfs','shortest_path','pagerank','degree_centrality'}: raise ValueError('Unknown graph algorithm')
    nodes=list(graph); n=len(nodes)
    for u,neighbors in graph.items():
        for v in neighbors:
            if v not in graph: raise ValueError(f'Unknown neighbor {v!r} of {u!r}')
    start=time.perf_counter(); timeline=[]; iterations=0; communication_overhead=0.0; task_time_total=0.0
    if algorithm in {'bfs','shortest_path'}:
        src=list(sources or nodes[:1]); chunks=_chunks(src,max(1,chunk_size))
        payloads=[('bfs_batch',graph,chunk,f'bfs-batch-{i}') for i,chunk in enumerate(chunks)]
        dispatch_start=time.perf_counter(); raw=_run_tasks(payloads,mode,workers,scheduling); dispatch_wall=time.perf_counter()-dispatch_start
        overhead,task_time=_record_dispatch(raw,mode,dispatch_wall); communication_overhead+=overhead; task_time_total+=task_time
        bfs={item['source']:{'distances':item['distances'],'parents':item['parents'],'traversal_order':item['traversal_order']} for task in raw for item in task['results']}
        timeline=_timeline(raw,mode)
        paths={}
        if algorithm=='shortest_path':
            if target not in graph: raise ValueError(f'Unknown target node: {target}')
            for source,r in bfs.items():
                d=r['distances'].get(target,math.inf)
                if math.isinf(d): path=None
                else:
                    path=[]; cur=target
                    while cur is not None: path.append(cur); cur=r['parents'][cur]
                    path.reverse()
                paths[source]={'path':path,'distance':d}
        result=bfs if algorithm=='bfs' else paths
    elif algorithm=='degree_centrality':
        chunks=_chunks(nodes,chunk_size); payloads=[('degree',graph,c,n,f'degree-{i}') for i,c in enumerate(chunks)]
        dispatch_start=time.perf_counter(); raw=_run_tasks(payloads,mode,workers,scheduling); dispatch_wall=time.perf_counter()-dispatch_start
        overhead,task_time=_record_dispatch(raw,mode,dispatch_wall); communication_overhead+=overhead; task_time_total+=task_time
        result={}
        for r in raw: result.update(r['values'])
        timeline=_timeline(raw,mode)
    else:
        if not 0<damping<1: raise ValueError('damping must be between 0 and 1')
        if not n: result={}
        else:
            ranks={u:1/n for u in nodes}; chunks=_chunks(nodes,chunk_size)
            # Keep the process pool / Dask cluster alive across iterations. PageRank
            # exchanges updated ranks each iteration, but should not restart workers.
            runtime=None; cluster=None; client=None
            try:
                if mode=='multicore':
                    runtime=ProcessPoolExecutor(max_workers=workers)
                elif mode=='dask':
                    try: from dask.distributed import Client, LocalCluster
                    except ImportError as e: raise RuntimeError('Install dask[distributed] to use Dask mode') from e
                    cluster=LocalCluster(n_workers=workers,threads_per_worker=1,processes=True,dashboard_address=os.environ.get("DASK_DASHBOARD_ADDRESS", ":0"), host="127.0.0.1", silence_logs="ERROR", memory_limit=0)
                    client=Client(cluster, timeout="30s"); print(f"DASHBOARD_URL={client.dashboard_link}", flush=True); runtime=client
                for iteration in range(max_iterations):
                    payloads=[('pagerank',graph,c,ranks,f'pagerank-{iteration}-{i}') for i,c in enumerate(chunks)]
                    dispatch_start=time.perf_counter(); raw=_run_tasks_on_runtime(payloads,mode,workers,scheduling,runtime); dispatch_wall=time.perf_counter()-dispatch_start
                    overhead,task_time=_record_dispatch(raw,mode,dispatch_wall); communication_overhead+=overhead; task_time_total+=task_time
                    contrib={u:0.0 for u in nodes}; dangling=0.0
                    for r in raw:
                        dangling += r['dangling']
                        for v,x in r['contributions'].items(): contrib[v]+=x
                    new={u:(1-damping)/n+damping*(contrib[u]+dangling/n) for u in nodes}
                    diff=sum(abs(new[u]-ranks[u]) for u in nodes); ranks=new
                    timeline.extend(_timeline(raw,mode)); iterations=iteration+1
                    if diff<tolerance: break
            finally:
                if mode=='multicore' and runtime is not None: runtime.shutdown()
                if client is not None:
                    try:
                        client.close(timeout=10)
                    finally:
                        if cluster is not None:
                            cluster.close(timeout=10)
                            print("DASHBOARD_STOPPED", flush=True)
                elif cluster is not None:
                    cluster.close(timeout=10)
            result=ranks
    elapsed=time.perf_counter()-start
    effective_workers=1 if mode=='sequential' else workers
    return {'algorithm':algorithm,'mode':mode,'result':result,'execution_time':elapsed,
            'workers':effective_workers,'chunk_size':chunk_size,
            'scheduling':scheduling,'iterations':iterations,'timeline':timeline,
            'completed_tasks':len(timeline),'failed_tasks':0,
            'task_time_total':task_time_total,
            'communication_overhead_estimate_s':communication_overhead,
            'worker_utilization_estimate_pct':(task_time_total/(effective_workers*elapsed)*100 if elapsed>0 else 0.0)}
