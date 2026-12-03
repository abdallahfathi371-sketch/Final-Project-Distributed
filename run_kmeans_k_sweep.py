"""Run K-Means for three K values and required dataset sizes in all modes."""
import argparse, json, uuid
from pathlib import Path
from datetime import datetime
import numpy as np, pandas as pd
from data.data_generator import generate_data
from algorithms.sequential_kmeans import sequential_kmeans
from algorithms.parallel_kmeans import parallel_kmeans
from algorithms.dask_kmeans import dask_kmeans
from experiments.benchmark import ResourceMonitor
ROOT=Path(__file__).resolve().parent

def inertia(data,labels,centers): return float(sum(np.sum((data[labels==i]-centers[i])**2) for i in range(len(centers))))
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--sizes',default='10000,100000,1000000'); ap.add_argument('--k-values',default='2,4,6'); ap.add_argument('--workers',type=int,default=4); ap.add_argument('--chunk-size',type=int,default=10000); ap.add_argument('--repeats',type=int,default=3); ap.add_argument('--seed',type=int,default=42); ap.add_argument('--scheduling',choices=['static','dynamic'],default='dynamic'); a=ap.parse_args(); sizes=list(map(int,a.sizes.split(','))); kvals=list(map(int,a.k_values.split(','))); total_runs=len(sizes)*len(kvals)*a.repeats*3; completed_runs=0
    sid=datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]; out=ROOT/'results'/'kmeans_k_sessions'/sid; out.mkdir(parents=True,exist_ok=True); rows=[]
    for n in sizes:
      for k in kvals:
       for rep in range(1,a.repeats+1):
        seed=a.seed+rep-1; data=generate_data(n_samples=n,n_clusters=k,random_state=seed); rng=np.random.default_rng(seed); init=data[rng.choice(len(data),k,replace=False)].copy()
        baseline=None
        for mode in ['sequential','multicore','dask']:
         try:
          monitor=ResourceMonitor(); monitor.start()
          try:
           if mode=='sequential': r=sequential_kmeans(data,k,initial_centroids=init)
           elif mode=='multicore': r=parallel_kmeans(data,k,a.workers,a.chunk_size,init,scheduling=a.scheduling)
           else: r=dask_kmeans(data,k,a.workers,a.chunk_size,init)
          finally: resources=monitor.stop()
          score=inertia(data,r['labels'],r['centroids'])
          if mode=='sequential': baseline=(r['centroids'],r['iterations'],score)
          same=(np.allclose(r['centroids'],baseline[0],atol=1e-5,rtol=1e-5) and r['iterations']==baseline[1]) if baseline else True
          rows.append({'dataset_size':n,'k':k,'repeat':rep,'mode':mode,'workers':1 if mode=='sequential' else a.workers,'chunk_size':a.chunk_size,'execution_time_s':r['execution_time'],'iterations':r['iterations'],'inertia':score,'peak_memory_mb':resources['memory_mb'],'cpu_usage_sample_avg_pct':resources['cpu_percent'],'same_as_sequential':same,'status':'Success'})
          print(f'N={n:,} K={k} {mode}: {r["execution_time"]:.3f}s same={same}',flush=True)
          print('MONITOR '+json.dumps({'mode':mode,'workers':1 if mode=='sequential' else a.workers,'completed_tasks':r.get('completed_tasks',0),'failed_tasks':r.get('failed_tasks',0)}),flush=True)
         except Exception as e:
          rows.append({'dataset_size':n,'k':k,'repeat':rep,'mode':mode,'workers':a.workers,'chunk_size':a.chunk_size,'status':'Failed','error':repr(e),'same_as_sequential':False}); print('FAILED',n,k,mode,repr(e),flush=True)
          print('MONITOR '+json.dumps({'mode':mode,'workers':a.workers,'completed_tasks':0,'failed_tasks':1}),flush=True)
         completed_runs+=1; print(f'PROGRESS {completed_runs}/{total_runs} | K-Means N={n} K={k} {mode}',flush=True)
    df=pd.DataFrame(rows); df.to_csv(out/'kmeans_k_sweep.csv',index=False)
    avg=df[df.status=='Success'].groupby(['dataset_size','k','mode','workers'],as_index=False).agg(mean_time_s=('execution_time_s','mean'),mean_inertia=('inertia','mean'),mean_iterations=('iterations','mean'),all_correct=('same_as_sequential','all'))
    avg.to_csv(out/'kmeans_k_averages.csv',index=False); print('Saved K-Means K sweep:',out)
if __name__=='__main__': main()
