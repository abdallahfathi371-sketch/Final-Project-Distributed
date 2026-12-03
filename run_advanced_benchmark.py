"""Repeatable advanced benchmark: scheduling, load balancing, chunks and retries."""
from __future__ import annotations
import argparse, json, platform, uuid
from datetime import datetime
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from advanced.advanced_engine import run_advanced
ROOT = Path(__file__).resolve().parent

def make_tasks(count, workload_scale, seed):
    return [(i, workload_scale * (1 + ((i * 17 + seed) % 5))) for i in range(count)]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--operation',choices=['all','scheduling','load_balancing','chunk_optimization','fault_tolerance'],default='all')
    ap.add_argument('--tasks',type=int,default=24); ap.add_argument('--workload-scale',type=int,default=30000)
    ap.add_argument('--workers',type=int,default=2); ap.add_argument('--chunk-sizes',default='1,4,8')
    ap.add_argument('--repeats',type=int,default=3); ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--scheduling',choices=['static','dynamic','both'],default='both')
    a=ap.parse_args()
    if min(a.tasks,a.workers,a.repeats,a.workload_scale)<1: ap.error('all numeric settings must be positive')
    chunks=sorted(set(int(x) for x in a.chunk_sizes.split(',') if x.strip()))
    if not chunks or min(chunks)<1: ap.error('--chunk-sizes must contain positive integers')
    ops=['scheduling','load_balancing','chunk_optimization','fault_tolerance'] if a.operation=='all' else [a.operation]
    policies=['static','dynamic'] if a.scheduling=='both' else [a.scheduling]
    modes=['sequential','multicore','dask']
    run_id=datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]
    out=ROOT/'results'/'advanced_sessions'/run_id; out.mkdir(parents=True,exist_ok=False)
    plans=[]
    for op in ops:
        for chunk in (chunks if op=='chunk_optimization' else [chunks[0]]):
            for policy in (policies if op in ('scheduling','load_balancing') else ['dynamic']):
                for rep in range(1,a.repeats+1):
                    for mode in modes: plans.append((op,chunk,policy,rep,mode))
    rows=[]; timeline=[]
    for done,(op,chunk,policy,rep,mode) in enumerate(plans,1):
        try:
            result=run_advanced(op,mode,make_tasks(a.tasks,a.workload_scale,a.seed+rep-1),a.workers,chunk,policy)
            rows.append({'operation':op,'mode':mode,'repeat':rep,'tasks':a.tasks,'workers':1 if mode=='sequential' else a.workers,
                         'chunk_size':chunk,'scheduling':policy,'status':'Success',
                         **{k:v for k,v in result.items() if k not in ('timeline','worker_task_counts','worker_times_s')}})
            timeline.extend({'operation':op,'mode':mode,'repeat':rep,'chunk_size':chunk,'scheduling':policy,**x} for x in result['timeline'])
            print(f"{op:20s} {mode:10s} policy={policy:7s} chunk={chunk:<4} repeat={rep} time={result['execution_time_s']:.4f}s correct={result['correctness_pass']}",flush=True)
            print('MONITOR '+json.dumps({'mode':mode,'algorithm':op,'scheduling':policy,'workers':a.workers,'completed_tasks':result['completed_tasks'],'failed_tasks':result['failed_tasks'],'retry_count':result['retry_count']}),flush=True)
        except Exception as exc:
            rows.append({'operation':op,'mode':mode,'repeat':rep,'tasks':a.tasks,'workers':a.workers,'chunk_size':chunk,'scheduling':policy,'status':'Failed','correctness_pass':False,'error':repr(exc)})
            print(f'FAILED {op} {mode} policy={policy}: {exc!r}',flush=True)
            print('MONITOR '+json.dumps({'mode':mode,'algorithm':op,'workers':a.workers,'completed_tasks':0,'failed_tasks':1}),flush=True)
        print(f'PROGRESS {done}/{len(plans)} | {op} | {mode} | {policy}',flush=True)
    raw=pd.DataFrame(rows); raw.to_csv(out/'advanced_runs.csv',index=False)
    tl=pd.DataFrame(timeline); tl.to_csv(out/'advanced_worker_timeline.csv',index=False)
    ok=raw[raw.status=='Success']
    avg=ok.groupby(['operation','mode','workers','chunk_size','scheduling'],as_index=False).agg(
        execution_time_s=('execution_time_s','mean'),completed_tasks=('completed_tasks','mean'),retry_count=('retry_count','mean'),
        worker_utilization_estimate_pct=('worker_utilization_estimate_pct','mean'),worker_imbalance_pct=('worker_imbalance_pct','mean'),correctness_pass=('correctness_pass','all'))
    avg.to_csv(out/'advanced_averages.csv',index=False)
    comparisons=[]
    subset=avg[avg.operation.isin(['scheduling','load_balancing'])]
    for (op,mode,chunk),g in subset.groupby(['operation','mode','chunk_size']):
        d={r.scheduling:r for r in g.itertuples()}
        if 'static' in d and 'dynamic' in d:
            st=float(d['static'].execution_time_s); dy=float(d['dynamic'].execution_time_s)
            comparisons.append({'operation':op,'mode':mode,'chunk_size':chunk,'static_time_s':st,'dynamic_time_s':dy,
              'dynamic_vs_static_improvement_pct':(st-dy)/st*100 if st else 0,
              'static_imbalance_pct':d['static'].worker_imbalance_pct,'dynamic_imbalance_pct':d['dynamic'].worker_imbalance_pct})
    pd.DataFrame(comparisons).to_csv(out/'scheduling_load_balance_comparison.csv',index=False)
    metrics=[]
    for (op,chunk,policy),g in avg.groupby(['operation','chunk_size','scheduling']):
        base=g[g['mode']=='sequential']
        if base.empty: continue
        seq=float(base.iloc[0].execution_time_s)
        for _,r in g[g['mode']!='sequential'].iterrows():
            s=seq/float(r.execution_time_s) if r.execution_time_s else 0
            metrics.append({'operation':op,'mode':r['mode'],'workers':int(r.workers),'chunk_size':int(chunk),'scheduling':policy,'speedup':s,'efficiency':s/max(1,int(r.workers))})
    met=pd.DataFrame(metrics); met.to_csv(out/'advanced_speedup_efficiency.csv',index=False)
    # Advanced execution time chart
    fig,axes=plt.subplots(2,2,figsize=(13,8)); axes=axes.ravel()
    for ax,op in zip(axes,ops):
        g=avg[avg.operation==op]
        for (mode,policy),z in g.groupby(['mode','scheduling']):
            z=z.sort_values('chunk_size'); ax.plot(z.chunk_size,z.execution_time_s,marker='o',label=f'{mode}/{policy}')
        ax.set_title(op.replace('_',' ').title()); ax.set_xlabel('Chunk size'); ax.set_ylabel('Mean seconds'); ax.grid(alpha=.25); ax.legend(fontsize=7)
    for ax in axes[len(ops):]: ax.set_visible(False)
    fig.tight_layout(); fig.savefig(out/'chart1_advanced_execution.png',dpi=160); plt.close(fig)
    if not met.empty:
        fig,axs=plt.subplots(1,2,figsize=(13,4.8))
        for (mode,policy),g in met.groupby(['mode','scheduling']):
            if mode=='sequential': continue
            axs[0].plot(g.operation,g.speedup,marker='o',label=f'{mode}/{policy}'); axs[1].plot(g.operation,g.efficiency,marker='s',label=f'{mode}/{policy}')
        axs[0].axhline(1,color='gray',ls='--'); axs[0].set_title('Speedup'); axs[1].axhline(1,color='gray',ls='--'); axs[1].set_title('Efficiency')
        for ax in axs: ax.tick_params(axis='x',rotation=25); ax.grid(alpha=.25); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(out/'chart2_advanced_speedup.png',dpi=160); plt.close(fig)
    if not tl.empty:
        nonseq=tl[tl['mode']!='sequential'].copy()
        counts=nonseq.groupby(['operation','mode','scheduling','worker_id']).size().reset_index(name='tasks')
        counts['label']=counts.operation+' / '+counts['mode']+' / '+counts.scheduling+' / '+counts.worker_id.astype(str)
        fig,ax=plt.subplots(figsize=(13,6)); ax.barh(counts.label,counts.tasks); ax.set_xlabel('Completed tasks'); ax.set_title('Worker Task Distribution'); ax.grid(axis='x',alpha=.25); ax.tick_params(axis='y',labelsize=6); fig.tight_layout(); fig.savefig(out/'chart3_worker_distribution.png',dpi=160); plt.close(fig)
        if not nonseq.empty:
            nonseq=nonseq.sort_values('start_time').reset_index(drop=True); origin=float(nonseq.start_time.min())
            labels=[f"{r.operation}/{r['mode']}/{r.scheduling}/{r.worker_id}/task {r.task_id}" for _,r in nonseq.iterrows()]
            fig,ax=plt.subplots(figsize=(14,max(5,min(12,len(nonseq)*.18))))
            for y,r in nonseq.iterrows(): ax.barh(y,max(.0001,float(r.end_time-r.start_time)),left=float(r.start_time-origin),height=.72)
            ax.set_yticks(range(len(nonseq))); ax.set_yticklabels(labels,fontsize=6); ax.set_xlabel('Seconds since first task started'); ax.set_title('Worker Timeline — Actual Task Start / End'); ax.grid(axis='x',alpha=.25); fig.tight_layout(); fig.savefig(out/'chart4_advanced_worker_timeline.png',dpi=160); plt.close(fig)
    env={'run_id':run_id,'timestamp':datetime.now().isoformat(),'python':platform.python_version(),'operations':ops,'modes':modes,'tasks':a.tasks,'workload_scale':a.workload_scale,'workers':a.workers,'chunk_sizes':chunks,'repeats':a.repeats,'scheduling_policies':policies}
    (out/'environment.json').write_text(json.dumps(env,indent=2),encoding='utf-8')
    print('ADVANCED_SESSION_SAVED='+str(out),flush=True)
if __name__=='__main__': main()
