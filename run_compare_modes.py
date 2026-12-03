"""Run the selected workload with Sequential, Multi-core and Dask on identical inputs.

Each repetition reuses the same random seed across modes. Missing Dask is recorded
as a failed Dask row while the other two modes still complete and are saved.
"""
from __future__ import annotations
import argparse, json, math, platform, uuid
from datetime import datetime
from pathlib import Path
import pandas as pd
import psutil

from run_experiment_gui import run_one
from experiments.benchmark import ResourceMonitor

ROOT = Path(__file__).resolve().parent
MODES = ("sequential", "multicore", "dask")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--problem', choices=['K-Means', 'Graph Processing', 'Portfolio Monte Carlo'], required=True)
    ap.add_argument('--algorithm', default='BFS')
    ap.add_argument('--size', type=int, required=True)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--chunk', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--k', type=int, default=4)
    ap.add_argument('--scheduling', choices=['static', 'dynamic'], default='dynamic')
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--data-file', default=None)
    args = ap.parse_args()
    if min(args.size, args.workers, args.chunk, args.repeats, args.k) < 1:
        ap.error('size, workers, chunk, repetitions and K must be positive')

    run_id = datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6]
    out = ROOT / 'results' / 'compare_sessions' / run_id
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    total = args.repeats * len(MODES)
    print(f'COMPARE_CONFIG {json.dumps(vars(args), default=str)}', flush=True)

    for repeat in range(1, args.repeats + 1):
        # Same seed and same workload on all three backends in this repetition.
        seed = args.seed + repeat - 1
        for mode in MODES:
            completed = len(rows) + 1
            print(f'PROGRESS {completed}/{total} | {args.algorithm} | {mode} | repeat={repeat}', flush=True)
            monitor = ResourceMonitor()
            try:
                monitor.start()
                result = run_one(args.problem, args.algorithm, mode, args.size,
                                 args.workers, args.chunk, seed, args.k,
                                 args.scheduling, args.data_file)
                resources = monitor.stop()
                row = {
                    'problem': args.problem, 'algorithm': args.algorithm, 'k': args.k,
                    'mode': mode, 'size': args.size,
                    'workers': 1 if mode == 'sequential' else args.workers,
                    'chunk_size': args.chunk, 'effective_chunk_size': result.get('effective_chunk_size', args.chunk), 'scheduling': args.scheduling,
                    'seed': seed, 'repeat': repeat, 'status': 'Success',
                    'execution_time_s': result.get('execution_time_s', result.get('execution_time')),
                    'peak_memory_mb': resources.get('memory_mb'),
                    'cpu_usage_sample_avg_pct': resources.get('cpu_percent'),
                    'completed_tasks': result.get('completed_tasks', 0),
                    'failed_tasks': result.get('failed_tasks', 0),
                    'iterations': result.get('iterations', 0),
                    'inertia': result.get('inertia'),
                    'average_return': result.get('average_return'),
                    'probability_of_loss': result.get('probability_of_loss'),
                    'var': result.get('var'),
                    'result_signature': result.get('result_signature'),
                }
                print('RESULT ' + json.dumps(row, default=str), flush=True)
                print('MONITOR ' + json.dumps({'mode': mode, 'algorithm': args.algorithm,
                      'workers': row['workers'], 'completed_tasks': row['completed_tasks'],
                      'failed_tasks': row['failed_tasks']}), flush=True)
            except Exception as exc:
                try:
                    resources = monitor.stop()
                except Exception:
                    resources = {}
                row = {
                    'problem': args.problem, 'algorithm': args.algorithm, 'k': args.k,
                    'mode': mode, 'size': args.size,
                    'workers': 1 if mode == 'sequential' else args.workers,
                    'chunk_size': args.chunk,
                    'effective_chunk_size': args.chunk,
                    'scheduling': args.scheduling,
                    'seed': seed, 'repeat': repeat, 'status': 'Failed',
                    'error': f'{type(exc).__name__}: {exc}',
                    'execution_time_s': None,
                    'peak_memory_mb': resources.get('memory_mb'),
                    'cpu_usage_sample_avg_pct': resources.get('cpu_percent'),
                    'completed_tasks': 0, 'failed_tasks': 1,
                }
                print(f"MODE_FAILED {mode}: {row['error']}", flush=True)
                print('MONITOR ' + json.dumps({'mode': mode, 'algorithm': args.algorithm,
                      'workers': row['workers'], 'completed_tasks': 0, 'failed_tasks': 1}), flush=True)
            rows.append(row)

    df = pd.DataFrame(rows)
    df['comparison_session'] = run_id
    # Per-repeat speedup is measured against the sequential run with the same seed.
    df['speedup'] = float('nan')
    df['efficiency'] = float('nan')
    df['correctness_pass'] = None
    for repeat in range(1, args.repeats + 1):
        group = df[df['repeat'] == repeat]
        baseline = group[(group['mode'] == 'sequential') & (group['status'] == 'Success')]
        if baseline.empty:
            continue
        base_time = float(baseline.iloc[0].execution_time_s)
        base_inertia = baseline.iloc[0].get('inertia')
        base_signature = baseline.iloc[0].get('result_signature')
        base_metrics = baseline.iloc[0]
        for idx, row in group.iterrows():
            if row['status'] != 'Success':
                continue
            t = float(row.execution_time_s)
            df.loc[idx, 'speedup'] = base_time / t if t > 0 else float('nan')
            df.loc[idx, 'efficiency'] = (base_time / t) / max(1, int(row.workers)) if t > 0 else float('nan')
            if args.problem == 'K-Means' and pd.notna(base_inertia) and pd.notna(row.get('inertia')):
                ok = math.isclose(float(base_inertia), float(row['inertia']), rel_tol=1e-5, abs_tol=1e-6)
            elif args.problem == 'Graph Processing':
                ok = bool(base_signature) and row.get('result_signature') == base_signature
            elif args.problem == 'Portfolio Monte Carlo':
                metric_names = ['average_return', 'probability_of_loss', 'var']
                ok = all(pd.notna(base_metrics.get(m)) and pd.notna(row.get(m)) and
                         math.isclose(float(base_metrics[m]), float(row[m]), rel_tol=1e-7, abs_tol=1e-9)
                         for m in metric_names)
            else:
                ok = True
            df.loc[idx, 'correctness_pass'] = bool(ok)

    df.to_csv(out / 'comparison_runs.csv', index=False)
    successful = df[df['status'] == 'Success'].copy()
    if not successful.empty:
        summary = successful.groupby('mode', as_index=False).agg(
            mean_execution_time_s=('execution_time_s', 'mean'),
            std_execution_time_s=('execution_time_s', 'std'),
            mean_peak_memory_mb=('peak_memory_mb', 'mean'),
            mean_cpu_pct=('cpu_usage_sample_avg_pct', 'mean'),
            successful_repetitions=('repeat', 'count'))
        summary.to_csv(out / 'comparison_summary.csv', index=False)

        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        order = [m for m in MODES if m in summary['mode'].tolist()]
        s = summary.set_index('mode').reindex(order).dropna(subset=['mean_execution_time_s'])
        fig, ax = plt.subplots(figsize=(11, 6.5))
        bars = ax.bar([m.upper() for m in s.index], s.mean_execution_time_s)
        ax.set_title(f"{args.problem} — {args.algorithm}: execution time comparison")
        ax.set_ylabel('Mean execution time (seconds)'); ax.grid(axis='y', alpha=.25)
        ax.bar_label(bars, fmt='%.4f s', padding=4)
        fig.tight_layout(); fig.savefig(out/'chart1_execution_time.png', dpi=180, bbox_inches='tight'); plt.close(fig)

        fig, ax = plt.subplots(figsize=(11, 6.5))
        means = df[df['status'] == 'Success'].groupby('mode').agg(speedup=('speedup','mean'), efficiency=('efficiency','mean')).reindex(order)
        x = list(range(len(means.index))); width = .36
        ax.bar([v-width/2 for v in x], means.speedup, width, label='Speedup')
        ax.bar([v+width/2 for v in x], means.efficiency, width, label='Efficiency')
        ax.set_xticks(x, [m.upper() for m in means.index]); ax.set_ylabel('Ratio')
        ax.set_title('Speedup and parallel efficiency (relative to Sequential)')
        ax.grid(axis='y', alpha=.25); ax.legend(); fig.tight_layout()
        fig.savefig(out/'chart2_speedup_efficiency.png', dpi=180, bbox_inches='tight'); plt.close(fig)

        fig, ax = plt.subplots(figsize=(11, 6.5))
        mem = s.mean_peak_memory_mb.dropna()
        if len(mem):
            bars = ax.bar([m.upper() for m in mem.index], mem.values)
            ax.bar_label(bars, fmt='%.1f MB', padding=4)
        ax.set_title('Average peak memory usage'); ax.set_ylabel('Memory (MB)')
        ax.grid(axis='y', alpha=.25); fig.tight_layout()
        fig.savefig(out/'chart3_memory_usage.png', dpi=180, bbox_inches='tight'); plt.close(fig)

    # Append to GUI history so Results/Analysis can compare the three modes.
    history = ROOT / 'results' / 'gui_experiments.csv'
    if history.exists():
        try:
            old = pd.read_csv(history)
            pd.concat([old, df], ignore_index=True, sort=False).to_csv(history, index=False)
        except Exception:
            df.to_csv(history, index=False)
    else:
        df.to_csv(history, index=False)

    env = {'run_id': run_id, 'timestamp': datetime.now().isoformat(timespec='seconds'),
           'python': platform.python_version(), 'problem': args.problem,
           'algorithm': args.algorithm, 'size': args.size, 'workers': args.workers,
           'chunk': args.chunk, 'repeats': args.repeats, 'seed': args.seed,
           'scheduling': args.scheduling, 'modes': list(MODES)}
    (out/'environment.json').write_text(json.dumps(env, indent=2), encoding='utf-8')
    print(f'COMPARE_SAVED {out}', flush=True)
    for _, row in df.groupby('mode').agg(status=('status','first'), mean_time=('execution_time_s','mean')).reset_index().iterrows():
        print(f"SUMMARY {row['mode']}: {row['status']} | mean={row['mean_time']}", flush=True)

if __name__ == '__main__':
    main()
