"""Repeated graph benchmark for BFS, shortest path, PageRank and degree centrality."""
import multiprocessing as mp
import argparse, json, platform, uuid, math
from datetime import datetime
from pathlib import Path
import pandas as pd
import psutil, threading
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from algorithms.graph_engine import run_graph
ROOT=Path(__file__).resolve().parent

def make_graph(n=1000, degree=8, seed=42, directed=False):
    import random
    if n < 1: raise ValueError('nodes must be positive')
    rng=random.Random(seed); g={i:set() for i in range(n)}
    if n>1:
        for i in range(n):
            j=(i+1)%n; g[i].add(j)
            if not directed: g[j].add(i)
    target=max(0,min(n-1,degree))
    for i in range(n):
        attempts=0
        while len(g[i])<target and attempts < max(100,n*2):
            j=rng.randrange(n); attempts+=1
            if j!=i:
                g[i].add(j)
                if not directed: g[j].add(i)
    return {u:sorted(v) for u,v in g.items()}

class ResourceSampler:
    def __init__(self):
        self.root=psutil.Process(); self.stop_event=threading.Event(); self.peak_mb=0.0; self.cpu_samples=[]; self.thread=None
    def _sample(self):
        while not self.stop_event.is_set():
            mem=0.0; cpu=0.0
            try: processes=[self.root]+self.root.children(recursive=True)
            except (psutil.NoSuchProcess,psutil.AccessDenied): processes=[]
            for proc in processes:
                try: mem+=proc.memory_info().rss; cpu+=proc.cpu_percent(None)
                except (psutil.NoSuchProcess,psutil.AccessDenied): pass
            self.peak_mb=max(self.peak_mb,mem/(1024**2)); self.cpu_samples.append(cpu); self.stop_event.wait(.1)
    def start(self):
        for proc in [self.root]+self.root.children(recursive=True):
            try: proc.cpu_percent(None)
            except Exception: pass
        self.thread=threading.Thread(target=self._sample,daemon=True); self.thread.start()
    def stop(self):
        self.stop_event.set()
        if self.thread: self.thread.join()
        return {'peak_memory_mb':self.peak_mb,'cpu_usage_sample_avg_pct':sum(self.cpu_samples)/len(self.cpu_samples) if self.cpu_samples else 0.0}

def measured_graph_run(*args,**kwargs):
    sampler=ResourceSampler(); sampler.start()
    try: result=run_graph(*args,**kwargs)
    finally: resources=sampler.stop()
    return result,resources


def results_equal(a, b, tol=1e-6):
    """Recursive parity check; PageRank floats use an absolute tolerance."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(results_equal(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(results_equal(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isinf(a) or math.isinf(b): return a == b
        return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=tol)
    return a == b

def main():
    try: mp.set_start_method('spawn', force=True)
    except RuntimeError: pass
    ap=argparse.ArgumentParser()
    ap.add_argument('--nodes',type=int,default=1000); ap.add_argument('--degree',type=int,default=8)
    ap.add_argument('--workers',type=int,default=2); ap.add_argument('--worker-counts',default='1,2,4',help='worker counts compared in the full graph benchmark'); ap.add_argument('--chunk',type=int,default=100)
    ap.add_argument('--chunk-sizes',default='10,25,50',help='comma-separated chunk sizes for the chunk-size study')
    ap.add_argument('--repeats',type=int,default=3); ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--scheduling',choices=['static','dynamic'],default='dynamic'); ap.add_argument('--data-file',default=None)
    args=ap.parse_args(); chunk_sizes=sorted(set([int(x) for x in args.chunk_sizes.split(',') if x.strip()] + [args.chunk])); worker_counts=sorted(set(int(x) for x in args.worker_counts.split(',') if x.strip()))
    if not chunk_sizes or min(chunk_sizes)<1: ap.error('--chunk-sizes must contain positive integers')
    if not worker_counts or min(worker_counts)<1: ap.error('--worker-counts must contain positive integers')
    
    if args.data_file:
        from run_experiment_gui import load_graph_file
        graph=load_graph_file(args.data_file)
    else: graph=make_graph(args.nodes,args.degree,args.seed)
    actual_nodes=len(graph); actual_mean_degree=(sum(map(len,graph.values()))/actual_nodes if actual_nodes else 0.0); actual_edges=sum(map(len,graph.values()))//2
    if not actual_nodes: ap.error('The selected graph is empty')
    sources=list(graph)[:min(100,len(graph))]; target=sources[-1]
    run_id=datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]
    out=ROOT/'results'/'graph_sessions'/run_id; out.mkdir(parents=True,exist_ok=False)
    rows=[]; timelines=[]; algos=['bfs','shortest_path','pagerank','degree_centrality']; total_runs=len(algos)*args.repeats*(1+2*len(chunk_sizes)*len(worker_counts)); completed_runs=0
    for algo in algos:
      for rep in range(1,args.repeats+1):
        reference_result = None
        # Sequential reference is measured once per algorithm/repetition.
        try:
          r,resources=measured_graph_run(graph,algo,'sequential',sources,target,1,args.chunk,args.scheduling)
          reference_result = r['result']
          rows.append({'algorithm':algo,'mode':'sequential','repeat':rep,'nodes':actual_nodes,'edge_count':actual_edges,'mean_degree':actual_mean_degree,'workers':1,'chunk_size':args.chunk,'scheduling':'N/A','execution_time_s':r['execution_time'],'completed_tasks':r['completed_tasks'],'failed_tasks':r['failed_tasks'],'iterations':r['iterations'],'communication_overhead_estimate_s':r['communication_overhead_estimate_s'],'task_time_total_s':r['task_time_total'],'worker_utilization_estimate_pct':r['worker_utilization_estimate_pct'],'correctness_pass':True,'peak_memory_mb':resources['peak_memory_mb'],'cpu_usage_sample_avg_pct':resources['cpu_usage_sample_avg_pct'],'status':'Success'})
        except Exception as e:
          rows.append({'algorithm':algo,'mode':'sequential','repeat':rep,'nodes':actual_nodes,'workers':1,'chunk_size':args.chunk,'status':'Failed','error':str(e)})
        completed_runs+=1; print(f'PROGRESS {completed_runs}/{total_runs} | {algo} | sequential',flush=True)
        for mode in ['multicore','dask']:
          for worker_count in worker_counts:
           for chunk in chunk_sizes:
            try:
              r,resources=measured_graph_run(graph,algo,mode,sources,target,worker_count,chunk,args.scheduling)
              parity = reference_result is not None and results_equal(reference_result, r['result'])
              rows.append({'algorithm':algo,'mode':mode,'repeat':rep,'nodes':actual_nodes,'edge_count':actual_edges,'mean_degree':actual_mean_degree,'workers':worker_count,'chunk_size':chunk,'scheduling':args.scheduling,'execution_time_s':r['execution_time'],'completed_tasks':r['completed_tasks'],'failed_tasks':r['failed_tasks'],'iterations':r['iterations'],'communication_overhead_estimate_s':r['communication_overhead_estimate_s'],'task_time_total_s':r['task_time_total'],'worker_utilization_estimate_pct':r['worker_utilization_estimate_pct'],'correctness_pass':parity,'peak_memory_mb':resources['peak_memory_mb'],'cpu_usage_sample_avg_pct':resources['cpu_usage_sample_avg_pct'],'status':'Success'})
              if not parity:
                print(f'CORRECTNESS WARNING: {algo} {mode} results differ from sequential reference', flush=True)
              for t in r['timeline']:
                timelines.append({'algorithm':algo,'mode':mode,'repeat':rep,'chunk_size':chunk,'worker_count':worker_count,**t})
              print(f"{algo:18s} {mode:10s} chunk={chunk:<6} run={rep}: {r['execution_time']:.4f}s",flush=True)
              print('MONITOR '+json.dumps({'mode':mode,'algorithm':algo,'workers':worker_count,'completed_tasks':r['completed_tasks'],'failed_tasks':r['failed_tasks']}),flush=True)
            except Exception as e:
              rows.append({'algorithm':algo,'mode':mode,'repeat':rep,'nodes':actual_nodes,'workers':worker_count,'chunk_size':chunk,'scheduling':args.scheduling,'status':'Failed','error':str(e)})
              print('FAILED',algo,mode,'chunk',chunk,repr(e),flush=True)
              print('MONITOR '+json.dumps({'mode':mode,'algorithm':algo,'workers':worker_count,'completed_tasks':0,'failed_tasks':1}),flush=True)
            completed_runs+=1; print(f'PROGRESS {completed_runs}/{total_runs} | {algo} | {mode} workers={worker_count} chunk={chunk}',flush=True)
    df=pd.DataFrame(rows); tl=pd.DataFrame(timelines)
    df.to_csv(out/'graph_runs.csv',index=False); tl.to_csv(out/'worker_timeline.csv',index=False)
    successful=df[df.status=='Success'].copy()
    avg=successful.groupby(['algorithm','mode','workers','chunk_size'],as_index=False).agg(
      execution_time_s=('execution_time_s','mean'), peak_memory_mb=('peak_memory_mb','mean'),
      cpu_usage_sample_avg_pct=('cpu_usage_sample_avg_pct','mean'),
      communication_overhead_estimate_s=('communication_overhead_estimate_s','mean'),
      task_time_total_s=('task_time_total_s','mean'),
      worker_utilization_estimate_pct=('worker_utilization_estimate_pct','mean'),
      correctness_pass=('correctness_pass','all'))
    avg.to_csv(out/'graph_averages.csv',index=False)
    # Save explicit speedup/efficiency and scalability metrics against sequential.
    metric_rows=[]
    for algo in algos:
      ad=avg[avg.algorithm==algo]
      seq=ad[ad['mode']=='sequential']
      if seq.empty: continue
      baseline=float(seq.iloc[0].execution_time_s)
      for _,rr in ad[ad['mode']!='sequential'].iterrows():
        speedup=baseline/float(rr.execution_time_s) if rr.execution_time_s else 0.0
        metric_rows.append({'algorithm':algo,'mode':rr['mode'],'workers':int(rr.workers),'chunk_size':int(rr.chunk_size),
          'sequential_time_s':baseline,'parallel_time_s':float(rr.execution_time_s),'speedup':speedup,
          'efficiency':speedup/max(1,int(rr.workers)),'correctness_pass':bool(rr.correctness_pass)})
    pd.DataFrame(metric_rows).to_csv(out/'graph_speedup_efficiency.csv',index=False)
    # 1) Three-mode execution-time comparison at the configured reference chunk.
    ref=avg[(avg['mode']=='sequential') | (avg['chunk_size']==args.chunk)]
    fig,axs=plt.subplots(2,2,figsize=(12,8))
    for ax,algo in zip(axs.flat,algos):
      d=ref[ref['algorithm']==algo]
      for mode in ['sequential','multicore','dask']:
        q=d[d['mode']==mode]
        if not q.empty:
          if mode=='sequential': ax.bar(mode,q.execution_time_s.mean(),label=mode)
          else:
            q=q.sort_values('workers'); ax.plot(q.workers,q.execution_time_s,marker='o',label=mode)
      ax.set_title(algo); ax.set_ylabel('Seconds')
    fig.tight_layout(); fig.savefig(out/'chart1_execution_time.png',dpi=150); plt.close(fig)
    # 2) Speedup and efficiency by worker count.
    fig,axs=plt.subplots(2,2,figsize=(12,8))
    for ax,algo in zip(axs.flat,algos):
      d=ref[ref['algorithm']==algo]; base=d[d['mode']=='sequential'].execution_time_s
      if len(base):
        par=d[d['mode']!='sequential']
        for mode in ['multicore','dask']:
          q=par[par['mode']==mode].sort_values('workers')
          if not q.empty:
            sp=float(base.iloc[0])/q.execution_time_s
            ax.plot(q.workers,sp,marker='o',label=f'{mode} speedup')
            ax.plot(q.workers,sp/q.workers,marker='s',linestyle='--',label=f'{mode} efficiency')
      ax.set_title(algo); ax.set_xlabel('Workers'); ax.legend(fontsize=7); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(out/'chart2_speedup_efficiency.png',dpi=150); plt.close(fig)
    # 3) Chunk-size impact for each parallel backend and algorithm.
    fig,axs=plt.subplots(2,2,figsize=(12,8))
    for ax,algo in zip(axs.flat,algos):
      d=avg[(avg['algorithm']==algo)&(avg['mode']!='sequential')]
      for mode in ['multicore','dask']:
        for wc in sorted(d['workers'].unique()):
          q=d[(d['mode']==mode)&(d['workers']==wc)].sort_values('chunk_size')
          if not q.empty: ax.plot(q.chunk_size,q.execution_time_s,marker='o',label=f'{mode} w={wc}')
      ax.set_title(algo); ax.set_xlabel('Chunk size'); ax.set_ylabel('Mean seconds'); ax.legend()
    fig.tight_layout(); fig.savefig(out/'chart3_chunk_size.png',dpi=150); plt.close(fig)
    # 4) Worker timeline as a Gantt-like plot using wall-clock task start/end times.
    fig,ax=plt.subplots(figsize=(13,7))
    if not tl.empty:
      q=tl[(tl['repeat']==1)&(tl['chunk_size']==args.chunk)&(tl['worker_count']==max(worker_counts))].copy()
      if not q.empty:
        q['worker_label']=q['mode']+' '+q['worker_id'].astype(str)
        worker_labels=list(q.worker_label.unique()); ymap={v:i for i,v in enumerate(worker_labels)}
        t0=q.start_time.min()
        for _,row in q.iterrows():
          y=ymap[row.worker_label]; left=row.start_time-t0; width=max(.001,row.end_time-row.start_time)
          ax.barh(y,width,left=left,height=.55)
          ax.text(left+width/2,y,str(row.task_id),ha='center',va='center',fontsize=6)
        ax.set_yticks(range(len(worker_labels))); ax.set_yticklabels(worker_labels,fontsize=7)
        ax.set_xlabel('Seconds since first task start (task ID labels inside bars)')
    ax.set_title('Worker task timeline — first repetition, reference chunk')
    fig.tight_layout(); fig.savefig(out/'chart4_worker_timeline.png',dpi=150); plt.close(fig)
    env={'run_id':run_id,'timestamp':datetime.now().isoformat(),'python':platform.python_version(),'nodes':actual_nodes,'edge_count':actual_edges,'mean_degree':actual_mean_degree,'workers':worker_counts,'chunk_sizes':chunk_sizes,'repeats':args.repeats,'scheduling':args.scheduling,'correctness_checked_against_sequential':True}
    (out/'environment.json').write_text(json.dumps(env,indent=2),encoding='utf-8')
    print('\nGraph benchmark saved:',out)
if __name__=='__main__': main()
