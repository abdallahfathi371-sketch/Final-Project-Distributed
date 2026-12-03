#!/usr/bin/env python3
"""
Generate clean averaged results + the 4 required charts.
"""

import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data.data_generator import generate_data
from algorithms.sequential_kmeans import sequential_kmeans
from algorithms.parallel_kmeans import parallel_kmeans
from algorithms.dask_kmeans import dask_kmeans
from experiments.benchmark import ResourceMonitor

DATASET_SIZES = [10_000, 100_000, 1_000_000]
WORKERS_LIST = [1, 2, 4]
N_REPEATS = 3
K = 4
CHUNK_SIZE = 10_000
CHUNK_OPTIONS = [100, 1_000, 10_000, 50_000]
SEED = 42
MAX_ITERS = 25
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# Each execution gets its own immutable output directory. The legacy
# results/ CSV and chart names are also refreshed for report compatibility.
from datetime import datetime
import json
import platform
import os
import psutil
import uuid
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
SESSION_DIR = RESULTS_DIR / "sessions" / RUN_ID
SESSION_DIR.mkdir(parents=True, exist_ok=True)
RAW_RUNS = []
PROGRESS_TOTAL = len(DATASET_SIZES) * (1 + len(WORKERS_LIST) * 2) * N_REPEATS + len(CHUNK_OPTIONS) * 2 * N_REPEATS
PROGRESS_COUNT = 0


def run_once(algorithm, data, initial_centroids, workers=1, chunk_size=CHUNK_SIZE, scheduling="static"):
    monitor = ResourceMonitor()
    monitor.start()
    try:
        if algorithm == "Sequential":
            res = sequential_kmeans(data, k=K, initial_centroids=initial_centroids, max_iterations=MAX_ITERS)
        elif algorithm == "Multiprocessing":
            res = parallel_kmeans(data, k=K, workers=workers, chunk_size=chunk_size,
                                  initial_centroids=initial_centroids,
                                  max_iterations=MAX_ITERS, scheduling=scheduling)
        else:  # Dask
            res = dask_kmeans(data, k=K, workers=workers, chunk_size=chunk_size,
                              initial_centroids=initial_centroids,
                              max_iterations=MAX_ITERS)
    finally:
        resource = monitor.stop()
    return {"execution_time": res["execution_time"], "iterations": res["iterations"],
            "communication_overhead": res.get("communication_overhead", 0.0),
            "task_creation_time": res.get("task_creation_time", 0.0),
            "task_submission_time": res.get("task_submission_time", 0.0),
            "result_collection_time": res.get("result_collection_time", 0.0),
            "memory_peak_mb": resource["memory_mb"],
            "cpu_percent": resource["cpu_percent"],
            "task_time_total": res.get("total_task_time", 0.0),
            "worker_utilization_estimate_pct": (
                res.get("total_task_time", 0.0) / (max(res.get("workers", workers), 1) * res["execution_time"]) * 100
                if algorithm != "Sequential" and res["execution_time"] > 0 else 0.0
            ),
            "workers": res.get("workers", workers),
            "task_timeline": res.get("task_timeline", [])}


def measure_config(algorithm, dataset_size, workers):
    times, iters, comms = [], [], []
    successful_runs = 0
    print(f"  -> {algorithm:15s} N={dataset_size:6d} w={workers} ", end="", flush=True)
    global PROGRESS_COUNT
    for r in range(N_REPEATS):
        run_seed = SEED + r*11
        data = generate_data(n_samples=dataset_size, n_clusters=K, random_state=run_seed)
        init_rng = np.random.default_rng(run_seed)
        init = data[init_rng.choice(len(data), K, replace=False)].copy()
        try:
            m = run_once(algorithm, data, init, workers, CHUNK_SIZE)
            times.append(m["execution_time"])
            successful_runs += 1
            iters.append(m["iterations"])
            comms.append(m["communication_overhead"])
            RAW_RUNS.append({"Dataset Size": dataset_size, "Algorithm": algorithm,
                             "Workers": workers, "Repeat": r+1,
                             "Execution Time (s)": m["execution_time"],
                             "Iterations": m["iterations"],
                             "Communication / Orchestration Estimate (s)": m["communication_overhead"],
                             "Task Creation Time (s)": m["task_creation_time"],
                             "Task Submission Time (s)": m["task_submission_time"],
                             "Result Collection Time (s)": m["result_collection_time"],
                             "Peak RSS (MB)": m["memory_peak_mb"],
                             "CPU Usage Sample Average (%)": m["cpu_percent"],
                             "Worker Utilization Estimate (%)": m["worker_utilization_estimate_pct"],
                             "Task Timeline": json.dumps(m["task_timeline"]),
                             "Status": "Success"})
            print(".", end="", flush=True)
            print("MONITOR " + json.dumps({"mode": algorithm, "algorithm": "K-Means", "workers": workers, "completed_tasks": sum(1 for _ in m.get("task_timeline", [])), "failed_tasks": 0}), flush=True)
        except Exception as e:
            print("X", end="", flush=True)
            times.append(np.nan)
            print("MONITOR " + json.dumps({"mode": algorithm, "algorithm": "K-Means", "workers": workers, "completed_tasks": 0, "failed_tasks": 1}), flush=True)
        PROGRESS_COUNT += 1
        print(f"PROGRESS {PROGRESS_COUNT}/{PROGRESS_TOTAL} | K-Means {algorithm} N={dataset_size} workers={workers}", flush=True)
    print(" done")
    return {
        "Dataset Size": dataset_size,
        "Algorithm": algorithm,
        "Workers": workers,
        "Mean Execution Time (s)": float(np.nanmean(times)),
        "Std Execution Time (s)": float(np.nanstd(times)),
        "Mean Iterations": float(np.nanmean(iters)) if iters else np.nan,
        "Mean Communication / Orchestration Estimate (s)": float(np.nanmean(comms)),
        "Mean Task Creation (s)": float(np.nanmean([x["Task Creation Time (s)"] for x in RAW_RUNS if x["Dataset Size"] == dataset_size and x["Algorithm"] == algorithm and x["Workers"] == workers])) if successful_runs else np.nan,
        "Mean Task Submission (s)": float(np.nanmean([x["Task Submission Time (s)"] for x in RAW_RUNS if x["Dataset Size"] == dataset_size and x["Algorithm"] == algorithm and x["Workers"] == workers])) if successful_runs else np.nan,
        "Mean Result Collection (s)": float(np.nanmean([x["Result Collection Time (s)"] for x in RAW_RUNS if x["Dataset Size"] == dataset_size and x["Algorithm"] == algorithm and x["Workers"] == workers])) if successful_runs else np.nan,
        "Mean Peak RSS (MB)": float(np.nanmean([x["Peak RSS (MB)"] for x in RAW_RUNS if x["Dataset Size"] == dataset_size and x["Algorithm"] == algorithm and x["Workers"] == workers])) if successful_runs else np.nan,
        "Mean Worker Utilization Estimate (%)": float(np.nanmean([x["Worker Utilization Estimate (%)"] for x in RAW_RUNS if x["Dataset Size"] == dataset_size and x["Algorithm"] == algorithm and x["Workers"] == workers])) if successful_runs else np.nan,
        "Runs": successful_runs,
        "Requested Runs": N_REPEATS,
        "Status": "Success" if successful_runs == N_REPEATS else "Incomplete",
    }


def compute_speedup_efficiency(df):
    rows = []
    for size in sorted(df["Dataset Size"].unique()):
        t1s = df[(df["Dataset Size"]==size) & (df["Algorithm"]=="Sequential")]["Mean Execution Time (s)"]
        if t1s.empty: continue
        t1 = t1s.values[0]
        for _, row in df[df["Dataset Size"]==size].iterrows():
            tn = row["Mean Execution Time (s)"]
            n = max(int(row["Workers"]), 1)
            speedup = t1 / tn if tn and tn > 0 else np.nan
            eff = speedup / n if n else np.nan
            d = row.to_dict()
            d["Speedup S(n)"] = speedup
            d["Efficiency E(n)"] = eff
            rows.append(d)
    return pd.DataFrame(rows)


def generate_charts(df, out_dir, chunk_df=None, timeline_df=None):
    out_dir.mkdir(exist_ok=True)
    largest = df["Dataset Size"].max()
    sub = df[df["Dataset Size"] == largest]

    # Chart 1: execution time comparison by worker count.
    plt.figure(figsize=(9,5))
    for algo, marker in [("Sequential","o"),("Multiprocessing","s"),("Dask","^")]:
        part=sub[sub["Algorithm"]==algo].sort_values("Workers")
        if not part.empty: plt.plot(part["Workers"],part["Mean Execution Time (s)"],marker=marker,lw=2,label=algo)
    plt.xlabel("Workers"); plt.ylabel("Mean execution time (s)"); plt.title(f"Execution Time vs Workers (N={largest})")
    plt.grid(True,alpha=.3); plt.legend(); plt.tight_layout(); plt.savefig(out_dir/"chart1_execution_time.png",dpi=150); plt.close()

    # Chart 2: speedup and efficiency in the same chart with two axes.
    fig,ax=plt.subplots(figsize=(9,5)); ax2=ax.twinx()
    for algo,marker in [("Multiprocessing","s"),("Dask","^")]:
        part=sub[sub["Algorithm"]==algo].sort_values("Workers")
        if not part.empty:
            ax.plot(part["Workers"],part["Speedup S(n)"],marker=marker,lw=2,label=f"{algo} speedup")
            ax2.plot(part["Workers"],part["Efficiency E(n)"],marker=marker,ls="--",label=f"{algo} efficiency")
    ax.set_xlabel("Workers"); ax.set_ylabel("Speedup"); ax2.set_ylabel("Efficiency")
    ax.set_title("Speedup and Parallel Efficiency vs Workers"); ax.grid(True,alpha=.3)
    h1,l1=ax.get_legend_handles_labels(); h2,l2=ax2.get_legend_handles_labels(); ax.legend(h1+h2,l1+l2,loc="best")
    fig.tight_layout(); fig.savefig(out_dir/"chart2_speedup_efficiency.png",dpi=150); plt.close(fig)

    # Chart 3: actual chunk-size sweep measurements.
    plt.figure(figsize=(9,5))
    if chunk_df is not None and not chunk_df.empty:
        for algo,marker in [("Multiprocessing","s"),("Dask","^")]:
            part=chunk_df[chunk_df["Algorithm"]==algo].groupby("Chunk Size")["Execution Time (s)"].mean().sort_index()
            if not part.empty: plt.plot(part.index,part.values,marker=marker,lw=2,label=algo)
    plt.xlabel("Chunk size (points)"); plt.ylabel("Mean execution time (s)"); plt.title("Effect of Chunk Size on Execution Time")
    plt.grid(True,alpha=.3); plt.legend(); plt.tight_layout(); plt.savefig(out_dir/"chart3_chunk_size.png",dpi=150); plt.close()

    # Chart 4: Gantt-style task timeline with worker and task labels.
    plt.figure(figsize=(12,6))
    if timeline_df is not None and not timeline_df.empty:
        q=timeline_df.copy(); q["worker_label"]=q["Algorithm"]+" / "+q["Worker ID"].astype(str)
        labels=list(q["worker_label"].unique()); ymap={v:i for i,v in enumerate(labels)}; t0=q["Start Time"].min()
        ax=plt.gca()
        for _,r in q.iterrows():
            left=r["Start Time"]-t0; width=max(.001,r["End Time"]-r["Start Time"]); y=ymap[r["worker_label"]]
            ax.barh(y,width,left=left,height=.55); ax.text(left+width/2,y,str(r["Task ID"]),ha="center",va="center",fontsize=6)
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels,fontsize=7); ax.set_xlabel("Seconds since first task start (task IDs shown inside bars)")
    plt.title("Worker Task Timeline"); plt.tight_layout(); plt.savefig(out_dir/"chart4_worker_timeline.png",dpi=150); plt.close()
    print("Four required charts saved in",out_dir)

def main():
    print("="*60); print("K-MEANS FULL BENCHMARK + CHUNK SWEEP (3 repeats)"); print("="*60)
    rows=[]
    for size in DATASET_SIZES: rows.append(measure_config("Sequential",size,1))
    for size in DATASET_SIZES:
        for w in WORKERS_LIST:
            for algo in ["Multiprocessing","Dask"]: rows.append(measure_config(algo,size,w))
    df=compute_speedup_efficiency(pd.DataFrame(rows))
    df.to_csv(RESULTS_DIR/"averaged_results.csv",index=False); df.to_csv(SESSION_DIR/"averages.csv",index=False)
    raw=pd.DataFrame(RAW_RUNS); raw.to_csv(SESSION_DIR/"runs.csv",index=False)

    # Dedicated chunk-size study on the largest required dataset.
    chunk_rows=[]; timeline_rows=[]; sweep_size=max(DATASET_SIZES); sweep_workers=max(WORKERS_LIST)
    global PROGRESS_COUNT
    for chunk in CHUNK_OPTIONS:
        for algo in ["Multiprocessing","Dask"]:
            for rep in range(N_REPEATS):
                run_seed=SEED+rep*11; data=generate_data(n_samples=sweep_size,n_clusters=K,random_state=run_seed)
                init_rng=np.random.default_rng(run_seed); init=data[init_rng.choice(len(data),K,replace=False)].copy()
                try:
                    m=run_once(algo,data,init,sweep_workers,chunk)
                    chunk_rows.append({"Algorithm":algo,"Dataset Size":sweep_size,"Workers":sweep_workers,"Chunk Size":chunk,"Repeat":rep+1,"Execution Time (s)":m["execution_time"],"Status":"Success"})
                    for ev in m["task_timeline"]:
                        timeline_rows.append({"Algorithm":algo,"Repeat":rep+1,"Task ID":ev.get("task_index",-1),"Worker ID":ev.get("worker_id","unknown"),"Start Time":ev.get("start_time",0),"End Time":ev.get("end_time",0),"Task Time":ev.get("task_time",0),"Iteration":ev.get("iteration",0)})
                    print(f"Chunk sweep {algo} chunk={chunk} repeat={rep+1}: {m['execution_time']:.3f}s")
                    print("MONITOR " + json.dumps({"mode": algo, "algorithm": "K-Means", "workers": sweep_workers, "completed_tasks": len(m.get("task_timeline", [])), "failed_tasks": 0}), flush=True)
                except Exception as e:
                    chunk_rows.append({"Algorithm":algo,"Dataset Size":sweep_size,"Workers":sweep_workers,"Chunk Size":chunk,"Repeat":rep+1,"Status":"Failed","Error":str(e)})
                    print(f"Chunk sweep failed: {algo}, chunk={chunk}: {e}")
                    print("MONITOR " + json.dumps({"mode": algo, "algorithm": "K-Means", "workers": sweep_workers, "completed_tasks": 0, "failed_tasks": 1}), flush=True)
                PROGRESS_COUNT += 1
                print(f"PROGRESS {PROGRESS_COUNT}/{PROGRESS_TOTAL} | K-Means chunk sweep {algo} chunk={chunk}", flush=True)
    chunk_df=pd.DataFrame(chunk_rows); timeline_df=pd.DataFrame(timeline_rows)
    chunk_df.to_csv(SESSION_DIR/"chunk_size_results.csv",index=False); timeline_df.to_csv(SESSION_DIR/"worker_timeline.csv",index=False)
    env={"run_id":RUN_ID,"timestamp":datetime.now().isoformat(timespec="seconds"),"platform":platform.platform(),"python_version":platform.python_version(),"processor":platform.processor() or "Not reported by OS","physical_cores":psutil.cpu_count(logical=False),"logical_cores":psutil.cpu_count(logical=True),"ram_total_gb":round(psutil.virtual_memory().total/(1024**3),2),"libraries":{}}
    for package in ["numpy","pandas","matplotlib","dask","distributed","scikit-learn","psutil","networkx","pytest"]:
        try:
            from importlib.metadata import version
            env["libraries"][package]=version(package)
        except Exception: env["libraries"][package]="Not installed"
    (SESSION_DIR/"environment.json").write_text(json.dumps(env,indent=2),encoding="utf-8")
    data=generate_data(n_samples=max(DATASET_SIZES),n_clusters=K,random_state=SEED)
    pd.DataFrame(data).to_csv(SESSION_DIR/"kmeans_dataset.csv",index=False,header=False)
    print("\nSaved averaged_results.csv"); print(df[["Dataset Size","Algorithm","Workers","Mean Execution Time (s)","Speedup S(n)","Efficiency E(n)"]].to_string(index=False,float_format=lambda x:f"{x:.4f}"))
    generate_charts(df,RESULTS_DIR,chunk_df,timeline_df); generate_charts(df,SESSION_DIR,chunk_df,timeline_df)
    print(f"\nSession artifacts: {SESSION_DIR.resolve()}"); print("Done.")


if __name__ == "__main__":
    main()
