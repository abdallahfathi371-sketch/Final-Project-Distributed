# Distributed Processing Lab

For Windows quick-start steps in Arabic, see [START_HERE_AR.md](START_HERE_AR.md).

Python desktop application comparing **Sequential**, **Multi-core (`multiprocessing`)** and **Distributed (Dask)** execution for K-Means, Graph Processing, and Monte Carlo portfolio-risk simulation.

## 1. Requirements and installation

- Python 3.10+
- Windows, Linux or macOS
- Tkinter (included with most Python installations)
- Dask is required for distributed mode and the worker-failure demonstration

```powershell
# Windows PowerShell (system Python; this also uses the Python installation that provides Tkinter)
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
```

Start the GUI:

```powershell
py app.py
```

You can also double-click `launch_gui.bat`. If you choose to use a virtual environment, make sure its Python installation can import Tkinter (`python -m tkinter`) before launching the GUI. On some Windows installations, a venv created from a Python installation with missing Tcl/Tk support cannot open the desktop window.

## 2. GUI screens

1. **Configure & Run** – select problem, graph algorithm, execution mode, data size, workers, chunk size, static/dynamic scheduling, repetitions, random seed, and optional input file. Start/stop experiments.
2. **Live Monitor** – progress, current mode, worker processes, completed/failed tasks, CPU/RAM samples, elapsed time, and live process output. The Dask dashboard is enabled for Dask LocalCluster runs. The GUI detects the actual dashboard URL, opens it automatically in the browser, and provides a sidebar shortcut while the cluster is running. Worker process status and failure/recovery events are also surfaced in Live Monitor.
3. **Advanced Lab** – compare advanced scheduling, dynamic load balancing, chunk optimization and controlled retry recovery across Sequential, Multi-core and Dask, with performance charts.
4. **Results** – history table, results directory, latest graph charts and report generation.

Input files:
- K-Means: CSV with numeric feature columns.
- Graph: JSON adjacency dictionary or CSV edge list (`source,target`; headerless two-column CSV is also accepted). The edge-list CSV is treated as an undirected graph.
- Portfolio Monte Carlo: CSV with at least three numeric asset-return columns. If no file is selected, reproducible synthetic scenarios are generated.

## 3. Problems and algorithms

### K-Means

The team implementation is in `algorithms/sequential_kmeans.py`, `parallel_kmeans.py`, and `dask_kmeans.py`. All modes can receive identical initial centroids. Parallel workers return per-cluster sums and counts; the driver combines these to update centroids. Multi-core supports static and dynamic chunk scheduling, retries for failed tasks, worker statistics and a task timeline. Dask uses a LocalCluster on the same machine, which is accepted by the assignment.

### Graph Processing

The twelve explicit backend modules are in `algorithms/`:
- `sequential_bfs.py`, `parallel_bfs.py`, `dask_bfs.py`
- `sequential_shortest_path.py`, `parallel_shortest_path.py`, `dask_shortest_path.py`
- `sequential_pagerank.py`, `parallel_pagerank.py`, `dask_pagerank.py`
- `sequential_degree_centrality.py`, `parallel_degree_centrality.py`, `dask_degree_centrality.py`

They share `algorithms/graph_engine.py` to keep behavior and result formats consistent. BFS searches from independent sources are dispatched as tasks (parallelism is across requested start nodes, not within a single BFS traversal). Shortest path reuses BFS parent/distance results for unweighted graphs. Degree centrality is calculated by node chunks. PageRank distributes source-node contributions and gathers them on every iteration before broadcasting updated ranks for the next iteration. The PageRank worker pool / Dask cluster remains alive across iterations. The graph benchmark records a sequential-reference correctness check for every parallel run, plus speedup/efficiency metrics.

Run the complete Graph benchmark (all four algorithms, all three modes, 1/2/4 workers, chunk-size sweep, three repetitions):

```powershell
python run_graph_benchmark.py --nodes 1000 --degree 8 --worker-counts 1,2,4 --chunk-sizes 50,100,250 --repeats 3 --scheduling dynamic
```

Run additional graph sizes and densities for the report, for example:

```powershell
python run_graph_benchmark.py --nodes 500 --degree 4 --repeats 3
python run_graph_benchmark.py --nodes 1000 --degree 8 --repeats 3
python run_graph_benchmark.py --nodes 2000 --degree 16 --repeats 3
```

Each session writes `graph_runs.csv`, `graph_averages.csv`, `worker_timeline.csv`, environment metadata and the four required charts.

### Monte Carlo portfolio risk

The required investment portfolio implementation is in:
- `algorithms/sequential_portfolio_monte_carlo.py`
- `algorithms/parallel_portfolio_monte_carlo.py`
- `algorithms/dask_portfolio_monte_carlo.py`

The model simulates three correlated assets with documented expected returns, volatilities and portfolio weights. It reports average portfolio return/value, probability of loss, 95% VaR (as a portfolio-loss fraction and currency amount) and the average return/value of the worst 1% of scenarios. Each chunk receives a deterministic independent random stream from `SeedSequence([seed, chunk_id])`; the stream is tied to the chunk, not the worker, so all modes produce identical scenarios and exact statistics for equal chunking. Each worker returns scenario returns so the final VaR and worst-tail statistics are calculated from the complete sample, not averaged percentiles.

The older `*_monte_carlo.py` modules are retained as an optional Monte Carlo Pi example for backward compatibility; they are **not** the required portfolio-risk problem.

## 4. Advanced requirements

`advanced/advanced_engine.py` provides one consistent implementation of the advanced task experiments in all three execution modes. The Advanced Lab GUI screen and `run_advanced_benchmark.py` compare:
- Scheduling: static batches versus dynamic task submission.
- Load balancing: heterogeneous task sizes with a dynamic work queue.
- Chunk optimization: configurable task grouping and throughput/timing comparison.
- Fault tolerance: a deterministic one-time task failure, retry, and result verification in each mode. The separate Dask Worker-Recovery Demo restarts one worker while pure tasks are active, allows Dask retry/rescheduling, and verifies every final result.

Run the complete advanced comparison:

```powershell
python run_advanced_benchmark.py --operation all --tasks 24 --workload-scale 30000 --workers 2 --chunk-sizes 1,4,8 --repeats 3 --scheduling both
```

For Scheduling and Load Balancing, `--scheduling both` runs matched Static and Dynamic policy comparisons. The comparison CSV reports mean runtime and per-worker compute-time imbalance. Advanced worker timelines contain task start/end wall-clock timestamps and generate a real overlap timeline chart.

Outputs are written to a unique `results/advanced_sessions/<run_id>/` folder, including raw runs, averages, speedup/efficiency, worker timeline, environment metadata and charts. A Dask run is only considered validated when the Dask tests and benchmarks complete successfully; missing Dask tests are reported as skipped.

- Static/dynamic scheduling is available for graph and portfolio backends; K-Means multiprocessing also supports both.
- Chunk size is user-configurable. The K-Means full benchmark runs a dedicated chunk-size sweep; the graph benchmark accepts `--chunk-sizes`.
- Dynamic scheduling submits individual tasks so a worker can take another task as it becomes free. Static scheduling preassigns task batches / Dask worker addresses.
- Worker timeline records task ID, worker ID, start/end wall-clock timestamps and task duration. The wall-clock timestamps are from worker processes on the same host; task duration is the reliable per-task measurement.
- `advanced/fault_tolerance.py` restarts one Dask worker while pure tasks are running, then gathers and verifies results after Dask retries/reschedules eligible work. This is a controlled worker-restart test rather than a forced operating-system process kill. External side effects are not automatically rolled back.

## 5. Benchmarking and outputs

Selected experiment:

```powershell
python run_experiment_gui.py --problem "Portfolio Monte Carlo" --algorithm Portfolio --mode multicore --size 100000 --workers 4 --chunk 10000 --seed 42 --repeats 3
```

Valid problems: `K-Means`, `Graph Processing`, `Portfolio Monte Carlo`. Modes: `sequential`, `multicore`, `dask`.

Full K-Means benchmark (10k/100k/1m, worker comparison, three repeats, chunk sweep and four charts):

```powershell
python generate_results_and_charts.py
python run_kmeans_k_sweep.py --sizes 10000,100000,1000000 --k-values 2,4,6 --repeats 3
```

Required portfolio benchmark (100k/1m/10m, all three modes and repeated statistics):

```powershell
python run_portfolio_benchmark.py --sizes 100000,1000000,10000000 --workers 1,2,4 --repeats 3
```

Graph density study (same node count, different average degrees):

```powershell
python run_graph_density_study.py --nodes 1000 --degrees 4,8,16 --workers 2 --repeats 3
```

Results are stored under `results/`, with unique session folders. The report uses actual saved measurements and leaves missing target-machine evidence clearly marked. Do not invent results for failed or skipped runs.

## 6. Correctness tests

```powershell
python run_tests.py
```

Tests include:
- Graph parity across sequential/multiprocessing and Dask (Dask tests run when installed), PageRank reference checks against NetworkX, isolated/unreachable nodes and uneven chunks.
- Portfolio Monte Carlo identical results across sequential/multiprocessing/Dask (Dask when installed), independent chunk streams, uneven final chunk and statistical output bounds.
- K-Means same initial centroids, multiprocessing parity, scikit-learn reference and uneven chunks.
- Optional Dask tests are skipped when `dask[distributed]` is unavailable. A skip is not evidence that Dask passed; install `requirements.txt` and rerun.

## 7. Report and live demo

```powershell
python generate_report.py
```

The generated `Final_Report_Draft.pdf` includes the latest available measured artifacts. Before submission, add team/course details, run all required sizes and modes on the target PC, confirm three successful repetitions, complete the Dask worker-failure demonstration, capture dashboard screenshots, and verify the report is within 15 pages.

## 8. Main project structure

```text
Project-Distributed/
├── app.py
├── algorithms/                 # K-Means, 12 graph backends, portfolio Monte Carlo
├── graph_processing/           # Original standalone graph algorithm references
├── execution/                  # Original integrated graph execution interface
├── advanced/                   # Three-mode advanced engine, scheduling, load balancing, chunking, fault tolerance
├── experiments/                # K-Means experiment controller
├── monitoring/                 # CPU/RAM monitoring utilities
├── data/                       # Synthetic K-Means data generation
├── tests/                      # Automated correctness tests
├── run_experiment_gui.py       # One selected problem/mode runner
├── run_graph_benchmark.py      # Graph comparison, parity checks, worker/chunk sweep, timeline and charts
├── run_advanced_benchmark.py   # Advanced operations comparison across all three modes
├── run_graph_density_study.py # Graph density experiment
├── run_portfolio_benchmark.py # Required 100k/1m/10m portfolio experiment
├── run_kmeans_k_sweep.py      # K-Means K=2/4/6 experiment
├── generate_results_and_charts.py
├── generate_report.py
├── requirements.txt
└── results/
```
