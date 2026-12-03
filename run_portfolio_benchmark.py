"""Required portfolio Monte Carlo experiments: 100k, 1m, 10m; three modes."""
import argparse, json, uuid, platform
from pathlib import Path
from datetime import datetime
import pandas as pd
from algorithms.sequential_portfolio_monte_carlo import run as sequential
from algorithms.parallel_portfolio_monte_carlo import run as multicore
from algorithms.dask_portfolio_monte_carlo import run as distributed
from experiments.benchmark import ResourceMonitor
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--sizes',default='100000,1000000,10000000'); ap.add_argument('--workers',default='1,2,4')
    ap.add_argument('--repeats',type=int,default=3); ap.add_argument('--chunk-size',type=int,default=100000); ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--scheduling',choices=['static','dynamic'],default='dynamic'); args=ap.parse_args()
    sizes=[int(x) for x in args.sizes.split(',')]; workers=[int(x) for x in args.workers.split(',')]
    sid=datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]; out=ROOT/'results'/'portfolio_sessions'/sid; out.mkdir(parents=True,exist_ok=True)
    rows=[]; timeline_rows=[]; total_runs=len(sizes)*args.repeats*(1+2*len(workers)); completed_runs=0
    for n in sizes:
      for rep in range(1,args.repeats+1):
        seed=args.seed+rep-1; monitor=ResourceMonitor(); monitor.start()
        try: base=sequential(n,seed,args.chunk_size)
        finally: base_resources=monitor.stop()
        for ev in base.get('task_timeline',[]): timeline_rows.append({'size':n,'mode':'sequential','workers':1,'repeat':rep,**ev})
        rows.append({'size':n,**base,'mode':'sequential','workers':1,'repeat':rep,'seed':seed,'chunk_size':args.chunk_size,'scheduling':'N/A','peak_memory_mb':base_resources['memory_mb'],'cpu_usage_sample_avg_pct':base_resources['cpu_percent'],'correct_vs_sequential':True,'status':'Success'})
        completed_runs+=1; print(f'PROGRESS {completed_runs}/{total_runs} | portfolio sequential N={n}',flush=True)
        print('MONITOR '+json.dumps({'mode':'sequential','algorithm':'Portfolio Monte Carlo','workers':1,'completed_tasks':base.get('completed_tasks',0),'failed_tasks':0}),flush=True)
        for mode,fn in [('multicore',multicore),('dask',distributed)]:
          for w in workers:
            try:
              monitor=ResourceMonitor(); monitor.start()
              try: r=fn(n,workers=w,seed=seed,chunk_size=args.chunk_size,scheduling=args.scheduling)
              finally: resources=monitor.stop()
              for ev in r.get('task_timeline',[]): timeline_rows.append({'size':n,'mode':mode,'workers':w,'repeat':rep,**ev})
              keys=['average_return','probability_of_loss','var','worst_1pct_average_return']
              correct=all(abs(r[k]-base[k])<1e-12 for k in keys)
              rows.append({'size':n,'mode':mode,'workers':w,'repeat':rep,'seed':seed,'chunk_size':args.chunk_size,'scheduling':args.scheduling,**r,'peak_memory_mb':resources['memory_mb'],'cpu_usage_sample_avg_pct':resources['cpu_percent'],'correct_vs_sequential':correct,'status':'Success'})
              print(f"{n:,} {mode} workers={w} repeat={rep}: {r['execution_time']:.3f}s | correct={correct}",flush=True)
              print('MONITOR '+json.dumps({'mode':mode,'algorithm':'Portfolio Monte Carlo','workers':w,'completed_tasks':r.get('completed_tasks',0),'failed_tasks':r.get('failed_tasks',0)}),flush=True)
            except Exception as e:
              rows.append({'size':n,'mode':mode,'workers':w,'repeat':rep,'seed':seed,'chunk_size':args.chunk_size,'scheduling':args.scheduling,'status':'Failed','error':repr(e),'correct_vs_sequential':False})
              print('FAILED',n,mode,w,repr(e),flush=True)
              print('MONITOR '+json.dumps({'mode':mode,'algorithm':'Portfolio Monte Carlo','workers':w,'completed_tasks':0,'failed_tasks':1}),flush=True)
            completed_runs+=1; print(f'PROGRESS {completed_runs}/{total_runs} | portfolio {mode} N={n} workers={w}',flush=True)
    df=pd.DataFrame(rows); df.to_csv(out/'portfolio_runs.csv',index=False)
    pd.DataFrame(timeline_rows).to_csv(out/'worker_timeline.csv',index=False)
    success=df[df.get('status',pd.Series('Success',index=df.index))!='Failed']
    avg=success.groupby(['size','mode','workers'],as_index=False).agg(mean_time_s=('execution_time','mean'),mean_return=('average_return','mean'),loss_probability=('probability_of_loss','mean'),var95=('var','mean'),var95_amount=('var_amount','mean'),worst_1pct=('worst_1pct_average_return','mean'),successful_runs=('repeat','count'),all_correct=('correct_vs_sequential','all'))
    base_times=avg[avg['mode']=='sequential'].set_index('size')['mean_time_s'].to_dict()
    avg['speedup']=[base_times.get(r['size'],float('nan'))/r['mean_time_s'] if r['mean_time_s'] else float('nan') for _,r in avg.iterrows()]
    avg['efficiency']=[r['speedup']/max(int(r['workers']),1) for _,r in avg.iterrows()]
    reference=avg[(avg['mode']=='sequential')&(avg['size']==max(sizes))]
    if not reference.empty:
        for col,ref_col in [('mean_return','abs_error_mean_return'),('loss_probability','abs_error_loss_probability'),('var95','abs_error_var95'),('worst_1pct','abs_error_worst_1pct')]:
            ref_value=float(reference.iloc[0][col]); avg[ref_col]=(avg[col]-ref_value).abs()
    avg.to_csv(out/'portfolio_averages.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,5))
    for mode in ['sequential','multicore','dask']:
        q=avg[avg['mode']==mode].groupby('size')['mean_time_s'].mean().sort_index()
        if not q.empty: ax.plot(q.index,q.values,marker='o',label=mode)
    ax.set_xscale('log'); ax.set_xlabel('Number of simulations'); ax.set_ylabel('Mean execution time (s)'); ax.set_title('Portfolio Monte Carlo execution time'); ax.legend(); fig.tight_layout(); fig.savefig(out/'portfolio_execution_time.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    if 'abs_error_var95' in avg.columns:
        for mode in ['sequential','multicore','dask']:
            q=avg[avg['mode']==mode].groupby('size')['abs_error_var95'].mean().sort_index()
            if not q.empty: ax.plot(q.index,q.values,marker='o',label=mode)
    ax.set_xscale('log'); ax.set_xlabel('Number of simulations'); ax.set_ylabel('Absolute difference from largest-N VaR estimate'); ax.set_title('VaR estimate convergence (largest sample as reference)'); ax.legend(); fig.tight_layout(); fig.savefig(out/'portfolio_accuracy.png',dpi=150); plt.close(fig)
    tl=pd.DataFrame(timeline_rows)
    if not tl.empty:
        q=tl[(tl['repeat']==1)&(tl['size']==max(sizes))].copy(); q['worker_label']=q['mode']+' '+q['worker_id'].astype(str)
        labels=list(q.worker_label.unique()); ymap={v:i for i,v in enumerate(labels)}; t0=q.start_time.min(); fig,ax=plt.subplots(figsize=(12,6))
        for _,ev in q.iterrows():
            y=ymap[ev.worker_label]; left=ev.start_time-t0; width=max(.001,ev.end_time-ev.start_time); ax.barh(y,width,left=left,height=.55); ax.text(left+width/2,y,str(ev.task_id),ha='center',va='center',fontsize=6)
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels,fontsize=7); ax.set_xlabel('Seconds since first task start'); ax.set_title('Portfolio Monte Carlo worker timeline'); fig.tight_layout(); fig.savefig(out/'portfolio_worker_timeline.png',dpi=150); plt.close(fig)
    env={'session':sid,'timestamp':datetime.now().isoformat(),'python':platform.python_version(),'sizes':sizes,'workers':workers,'repeats':args.repeats,'chunk_size':args.chunk_size,'scheduling':args.scheduling}
    (out/'environment.json').write_text(json.dumps(env,indent=2),encoding='utf-8')
    print('Saved portfolio benchmark:',out)
if __name__=='__main__': main()
