"""Run a repeated three-mode comparison and save a self-contained session folder."""
import argparse, json, platform, uuid
from datetime import datetime
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
import psutil, pandas as pd
from data.data_generator import generate_data
from experiments.benchmark import run_experiment

ROOT = Path(__file__).resolve().parent

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', type=int, choices=[10000,100000,1000000], required=True)
    ap.add_argument('--workers', type=int, choices=[1,2,4], required=True)
    ap.add_argument('--chunk', type=int, choices=[1000,10000,50000], required=True)
    ap.add_argument('--repeats', type=int, choices=[1,3,5], default=3)
    args = ap.parse_args()
    run_id = datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6]
    out = ROOT/'results'/'sessions'/run_id
    out.mkdir(parents=True, exist_ok=False)
    rows=[]
    for i in range(args.repeats):
        print(f'\n========== REPEAT {i+1}/{args.repeats} ==========')
        baseline = run_experiment('Sequential', args.dataset, k=4, random_seed=42+i)
        rows.append(baseline)
        baseline_time = baseline['Execution Time'] if baseline['Status']=='Success' else None
        for algorithm in ['Multiprocessing','Dask']:
            rows.append(run_experiment(algorithm, args.dataset, workers=args.workers,
                                       chunk_size=args.chunk, k=4, random_seed=42+i,
                                       baseline_time=baseline_time))
    runs=pd.DataFrame(rows)
    runs.to_csv(out/'runs.csv', index=False)
    successful=runs[runs['Status']=='Success']
    avg=(successful.groupby(['Dataset Size','Algorithm','Workers'], as_index=False)
         .agg(**{'Mean Execution Time (s)':('Execution Time','mean'),
                 'Std Execution Time (s)':('Execution Time','std'),
                 'Mean Peak RSS (MB)':('Memory Consumption (MB)','mean'),
                 'Successful Runs':('Run ID','count')}))
    baseline=avg[avg['Algorithm']=='Sequential'].set_index('Dataset Size')['Mean Execution Time (s)']
    avg['Speedup S(n)']=[baseline.get(r['Dataset Size'],float('nan'))/r['Mean Execution Time (s)'] if r['Mean Execution Time (s)']>0 else float('nan') for _,r in avg.iterrows()]
    avg['Efficiency E(n)']=[r['Speedup S(n)']/max(int(r['Workers']),1) for _,r in avg.iterrows()]
    avg.to_csv(out/'averages.csv', index=False)
    data=generate_data(n_samples=args.dataset,n_clusters=4,random_state=42)
    pd.DataFrame(data).to_csv(out/'portfolio.csv',index=False,header=False)
    libs={}
    for name in ['numpy','pandas','matplotlib','dask','distributed','scikit-learn','psutil','networkx','pytest']:
        try: libs[name]=version(name)
        except PackageNotFoundError: libs[name]='Not installed'
    env={'run_id':run_id,'timestamp':datetime.now().isoformat(timespec='seconds'),
         'platform':platform.platform(),'python_version':platform.python_version(),
         'processor':platform.processor() or 'Not reported by operating system',
         'physical_cores':psutil.cpu_count(logical=False),'logical_cores':psutil.cpu_count(logical=True),
         'ram_total_gb':round(psutil.virtual_memory().total/(1024**3),2),'libraries':libs}
    (out/'environment.json').write_text(json.dumps(env,indent=2),encoding='utf-8')
    print(f'\nSession saved: {out}')
    print('Review runs.csv and averages.csv; failed configurations are not included in the averages.')

if __name__=='__main__': main()
