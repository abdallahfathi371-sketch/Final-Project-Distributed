"""Study graph density by varying average degree on a fixed node count."""
import multiprocessing as mp
import argparse, uuid, json
from pathlib import Path
from datetime import datetime
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_graph_benchmark import make_graph, measured_graph_run
ROOT=Path(__file__).resolve().parent

def main():
    try: mp.set_start_method('spawn', force=True)
    except RuntimeError: pass
    ap=argparse.ArgumentParser(); ap.add_argument('--nodes',type=int,default=1000); ap.add_argument('--degrees',default='4,8,16'); ap.add_argument('--workers',type=int,default=2); ap.add_argument('--chunk',type=int,default=100); ap.add_argument('--repeats',type=int,default=3); ap.add_argument('--seed',type=int,default=42); ap.add_argument('--scheduling',choices=['static','dynamic'],default='dynamic'); a=ap.parse_args()
    degree_values=list(map(int,a.degrees.split(','))); total_runs=len(degree_values)*4*3*a.repeats; completed_runs=0
    sid=datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]; out=ROOT/'results'/'graph_density_sessions'/sid; out.mkdir(parents=True,exist_ok=True); rows=[]
    for degree in degree_values:
      graph=make_graph(a.nodes,degree,a.seed); sources=list(graph)[:min(100,len(graph))]; target=sources[-1]
      for algo in ['bfs','shortest_path','pagerank','degree_centrality']:
       for mode in ['sequential','multicore','dask']:
        for rep in range(1,a.repeats+1):
         r=None
         try:
          r,resources=measured_graph_run(graph,algo,mode,sources,target,a.workers,a.chunk,a.scheduling)
          rows.append({'nodes':a.nodes,'target_average_degree':degree,'edge_count':sum(map(len,graph.values()))//2,'algorithm':algo,'mode':mode,'workers':1 if mode=='sequential' else a.workers,'repeat':rep,'execution_time_s':r['execution_time'],'communication_overhead_estimate_s':r['communication_overhead_estimate_s'],'task_time_total_s':r['task_time_total'],'worker_utilization_estimate_pct':r['worker_utilization_estimate_pct'],'peak_memory_mb':resources['peak_memory_mb'],'cpu_usage_sample_avg_pct':resources['cpu_usage_sample_avg_pct'],'status':'Success'})
         except Exception as e: rows.append({'nodes':a.nodes,'target_average_degree':degree,'algorithm':algo,'mode':mode,'workers':a.workers,'repeat':rep,'status':'Failed','error':repr(e)})
         print(f'degree={degree} {algo} {mode} repeat={rep}',flush=True)
         completed_runs+=1; print(f'PROGRESS {completed_runs}/{total_runs} | graph density={degree} {algo} {mode}',flush=True)
         print('MONITOR '+json.dumps({'mode':mode,'workers':1 if mode=='sequential' else a.workers,'completed_tasks':r.get('completed_tasks',0) if r else 0,'failed_tasks':0 if r else 1}),flush=True)
    df=pd.DataFrame(rows); df.to_csv(out/'density_runs.csv',index=False)
    ok=df[df.status=='Success']; avg=ok.groupby(['target_average_degree','algorithm','mode'],as_index=False).execution_time_s.mean(); avg.to_csv(out/'density_averages.csv',index=False)
    fig,axs=plt.subplots(2,2,figsize=(12,8))
    for ax,algo in zip(axs.flat,['bfs','shortest_path','pagerank','degree_centrality']):
      d=avg[avg.algorithm==algo]
      for mode in ['sequential','multicore','dask']:
        q=d[d['mode']==mode].sort_values('target_average_degree')
        if not q.empty: ax.plot(q.target_average_degree,q.execution_time_s,marker='o',label=mode)
      ax.set_title(algo); ax.set_xlabel('Target average degree'); ax.set_ylabel('Mean seconds'); ax.legend()
    fig.tight_layout(); fig.savefig(out/'graph_density_effect.png',dpi=150); plt.close(fig); print('Saved graph density study:',out)
if __name__=='__main__': main()
