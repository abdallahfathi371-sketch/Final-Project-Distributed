"""Create a concise PDF report from the latest measured project artifacts.
The report never invents hardware values or benchmark results: missing values are
explicitly marked as requiring a run on the target machine.
"""
from pathlib import Path
import json, platform
import pandas as pd
import psutil
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                PageBreak, Image, KeepTogether)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = ROOT / "Final_Report_Draft.pdf"

def latest_session():
    base = RESULTS / "sessions"
    folders = sorted([p for p in base.glob("*") if p.is_dir()], reverse=True) if base.exists() else []
    return folders[0] if folders else None

def add_table(story, data, widths=None, font=7):
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE", (0,0), (-1,-1), font),
        ("GRID", (0,0), (-1,-1), 0.35, colors.HexColor("#9AA7B2")),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#EEF3F8")]),
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ("LEFTPADDING", (0,0), (-1,-1), 5),
        ("RIGHTPADDING", (0,0), (-1,-1), 5),
        ("TOPPADDING", (0,0), (-1,-1), 4),
        ("BOTTOMPADDING", (0,0), (-1,-1), 4),
    ]))
    story.append(t); story.append(Spacer(1, 5*mm))

def main():
    session = latest_session()
    env_path = session / "environment.json" if session else None
    avg_path = session / "averages.csv" if session else None
    runs_path = session / "runs.csv" if session else None
    env = json.loads(env_path.read_text(encoding="utf-8")) if env_path and env_path.exists() else {}
    df = pd.read_csv(avg_path) if avg_path and avg_path.exists() else pd.DataFrame()
    graph_base = RESULTS / "graph_sessions"
    graph_sessions = sorted([p for p in graph_base.glob("*") if p.is_dir()], reverse=True) if graph_base.exists() else []
    graph_session = graph_sessions[0] if graph_sessions else None
    graph_avg = pd.read_csv(graph_session / "graph_averages.csv") if graph_session and (graph_session / "graph_averages.csv").exists() else pd.DataFrame()
    gui_runs_path = RESULTS / "gui_experiments.csv"
    gui_runs = pd.read_csv(gui_runs_path) if gui_runs_path.exists() else pd.DataFrame()
    def latest_folder(name):
        base=RESULTS/name
        folders=sorted([p for p in base.glob("*") if p.is_dir()],reverse=True) if base.exists() else []
        return folders[0] if folders else None
    portfolio_session=latest_folder("portfolio_sessions")
    k_sweep_session=latest_folder("kmeans_k_sessions")
    density_session=latest_folder("graph_density_sessions")
    advanced_session=latest_folder("advanced_sessions")
    portfolio_avg=pd.read_csv(portfolio_session/"portfolio_averages.csv") if portfolio_session and (portfolio_session/"portfolio_averages.csv").exists() else pd.DataFrame()
    k_sweep=pd.read_csv(k_sweep_session/"kmeans_k_averages.csv") if k_sweep_session and (k_sweep_session/"kmeans_k_averages.csv").exists() else pd.DataFrame()
    density_avg=pd.read_csv(density_session/"density_averages.csv") if density_session and (density_session/"density_averages.csv").exists() else pd.DataFrame()
    advanced_avg=pd.read_csv(advanced_session/"advanced_averages.csv") if advanced_session and (advanced_session/"advanced_averages.csv").exists() else pd.DataFrame()
    advanced_policy=pd.read_csv(advanced_session/"scheduling_load_balance_comparison.csv") if advanced_session and (advanced_session/"scheduling_load_balance_comparison.csv").exists() else pd.DataFrame()
    test_path = RESULTS / "test_summary.json"
    tests = json.loads(test_path.read_text(encoding="utf-8")) if test_path.exists() else {"overall":"NOT RUN"}

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="CoverTitle", parent=styles["Title"], fontSize=22, leading=28, alignment=TA_CENTER, textColor=colors.HexColor("#17365D"), spaceAfter=12))
    styles.add(ParagraphStyle(name="H1x", parent=styles["Heading1"], textColor=colors.HexColor("#17365D"), spaceBefore=8, spaceAfter=6))
    styles.add(ParagraphStyle(name="Smallx", parent=styles["BodyText"], fontSize=8, leading=11))
    story = []
    story += [Spacer(1, 35*mm), Paragraph("PARALLEL & DISTRIBUTED PROCESSING", styles["CoverTitle"]),
              Paragraph("Performance Evaluation, Correctness and Fault Tolerance", styles["Heading2"]), Spacer(1, 12*mm),
              Paragraph("Chosen problems: K-Means Clustering, Graph Processing and Monte Carlo Portfolio Risk Simulation", styles["BodyText"]),
              Spacer(1, 15*mm), Paragraph("Team members: [ADD TEAM MEMBER NAMES]", styles["BodyText"]),
              Paragraph("Course / Instructor: [ADD COURSE DETAILS]", styles["BodyText"]),
              Paragraph("Generated from measured project artifacts. Complete the bracketed items before submission.", styles["Smallx"]), PageBreak()]

    story += [Paragraph("1. Introduction", styles["H1x"]), Paragraph(
        "This project compares three execution modes: sequential processing, multi-core multiprocessing, and distributed execution using Dask. The selected workloads are K-Means clustering, graph analytics (BFS, unweighted shortest path, degree centrality and PageRank), and Monte Carlo portfolio-risk estimation using three correlated assets. These workloads contain independent chunks or tasks that can be processed concurrently. Parallel execution can reduce elapsed time for sufficiently large inputs, but task scheduling, serialization, process startup and result aggregation introduce overhead.", styles["BodyText"]),
        Paragraph("2. System Design", styles["H1x"]), Paragraph(
        "The application generates or receives input data, partitions it into chunks, dispatches chunks to the selected execution backend, collects partial results, combines them, and records performance metrics. K-Means combines per-chunk cluster sums and counts to update centroids. Portfolio Monte Carlo generates independent market scenarios and combines scenario returns to calculate mean return, loss probability, 95% VaR and the average of the worst 1%. Graph processing combines per-source BFS results, per-chunk degree scores and PageRank contributions.", styles["BodyText"])]

    # Component architecture diagram
    diagram = Table([
        ["GUI / CLI", "Experiment Controller", "Results + Report"],
        ["Sequential", "Multiprocessing Pool", "Dask Scheduler / Workers"],
        ["Algorithms + Chunking", "Metrics / Monitoring", "CSV + Charts + PDF"]
    ], colWidths=[52*mm]*3, rowHeights=[13*mm]*3)
    diagram.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),colors.HexColor("#EAF1F8")),("TEXTCOLOR",(0,0),(-1,-1),colors.HexColor("#17365D")),("GRID",(0,0),(-1,-1),1,colors.HexColor("#6B8299")),("ALIGN",(0,0),(-1,-1),"CENTER"),("VALIGN",(0,0),(-1,-1),"MIDDLE"),("FONTNAME",(0,0),(-1,-1),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,-1),8)]))
    story += [Spacer(1, 4*mm), diagram, Paragraph("3. Experimental Setup", styles["H1x"])]
    hw = [
        ["Parameter", "Recorded value"],
        ["CPU", str(env.get("processor", "Not recorded — run benchmark on target PC"))],
        ["Physical / logical cores", f"{env.get('physical_cores', 'Not recorded')} / {env.get('logical_cores', 'Not recorded')}"],
        ["RAM", f"{env.get('ram_total_gb', 'Not recorded')} GB"],
        ["Python", str(env.get("python_version", "Not recorded — run benchmark on target PC"))],
        ["Run session", str(env.get("run_id", "No completed benchmark session found"))],
        ["Dataset sizes", "10,000; 100,000; 1,000,000"],
        ["Workers", "1, 2, 4"],
        ["Repeats", "At least 3 per configuration (verify Runs column)"]]
    add_table(story, hw, [48*mm, 105*mm], 8)
    story.append(Paragraph("Library versions", styles["Heading2"]))
    libs = env.get("libraries", {})
    add_table(story, [["Library","Version"]] + [[k,str(v)] for k,v in libs.items()] if libs else [["Library","Version"],["Status","No session environment file found; run the benchmark on the target machine."]], [60*mm,93*mm], 7)

    story += [Paragraph("4. Results", styles["H1x"])]
    if not df.empty:
        cols = [c for c in ["Dataset Size","Algorithm","Workers","Mean Execution Time (s)","Speedup S(n)","Efficiency E(n)","Mean Task Creation (s)","Mean Communication / Orchestration Estimate (s)","Mean Peak RSS (MB)","Mean Worker Utilization Estimate (%)","Runs"] if c in df.columns]
        rows = [[str(c) for c in cols]]
        for _, r in df[cols].head(30).iterrows():
            rows.append([f"{r[c]:.4g}" if isinstance(r[c], (int,float)) else str(r[c]) for c in cols])
        add_table(story, rows, font=6)
        if session:
            for name in ["chart1_execution_time.png","chart2_speedup_efficiency.png","chart3_chunk_size.png","chart4_worker_timeline.png"]:
                img = session / name
                if img.exists():
                    story.append(Paragraph(name.replace("_"," "), styles["Heading3"]))
                    story.append(Image(str(img), width=150*mm, height=83*mm))
    else:
        story.append(Paragraph("No averaged benchmark data is available yet. Run the full benchmark from the GUI or with python generate_results_and_charts.py, then regenerate this report.", styles["BodyText"]))

    story += [Paragraph("5. Graph Processing Results", styles["H1x"])]
    if not graph_avg.empty:
        graph_rows=[["Algorithm","Mode","Workers","Chunk size","Mean time (s)","Comm. est. (s)","Peak RAM MB"]]
        for _,r in graph_avg.head(32).iterrows():
            graph_rows.append([str(r.get("algorithm","")),str(r.get("mode","")),str(r.get("workers","")),str(r.get("chunk_size","")),f"{r.get('execution_time_s',0):.4f}",f"{r.get('communication_overhead_estimate_s',0):.4f}",f"{r.get('peak_memory_mb',0):.1f}"])
        add_table(story,graph_rows,[28*mm,23*mm,15*mm,18*mm,25*mm,25*mm,20*mm],5)
        for name in ["chart1_execution_time.png","chart2_speedup_efficiency.png","chart3_chunk_size.png","chart4_worker_timeline.png"]:
            img=graph_session/name
            if img.exists():
                story.append(Paragraph(name.replace("_"," "),styles["Heading3"]))
                story.append(Image(str(img),width=150*mm,height=83*mm))
    else:
        story.append(Paragraph("No graph benchmark session found. Run run_graph_benchmark.py from the GUI or command line to create graph-specific measurements and charts.",styles["BodyText"]))

    story += [Paragraph("6. Portfolio Monte Carlo Results", styles["H1x"]), Paragraph(
        "The illustrative portfolio contains three correlated assets with weights 50%, 30% and 20%; annual expected returns of 8%, 5% and 3%; and volatilities of 20%, 12% and 8%. The initial portfolio value is 100,000 currency units. The 95% VaR is reported as both a loss fraction and a currency amount. The worst-1% statistic is the mean return/value among the lowest-return scenarios. These are model assumptions, not market forecasts.", styles["BodyText"])]
    if not portfolio_avg.empty:
        cols=[c for c in ["size","mode","workers","mean_time_s","speedup","efficiency","mean_return","loss_probability","var95","var95_amount","worst_1pct","successful_runs","all_correct"] if c in portfolio_avg.columns]
        tab=[[c.replace("_"," ") for c in cols]]
        for _,r in portfolio_avg[cols].head(36).iterrows(): tab.append([str(r[c])[:22] for c in cols])
        add_table(story,tab,font=6)
        for name in ["portfolio_execution_time.png","portfolio_accuracy.png","portfolio_worker_timeline.png"]:
            img=portfolio_session/name
            if img.exists():
                story.append(Paragraph(name.replace("_"," "),styles["Heading3"]))
                story.append(Image(str(img),width=145*mm,height=75*mm))
    elif not gui_runs.empty and "problem" in gui_runs.columns:
        portfolio=gui_runs[gui_runs["problem"]=="Portfolio Monte Carlo"]
        if not portfolio.empty:
            cols=[c for c in ["mode","size","workers","chunk_size","execution_time_s","average_return","probability_of_loss","var","worst_1pct_average_return","status"] if c in portfolio.columns]
            tab=[[c.replace("_"," ") for c in cols]]
            for _,r in portfolio[cols].tail(20).iterrows(): tab.append([str(r[c])[:22] for c in cols])
            add_table(story,tab,font=6)
        else: story.append(Paragraph("Portfolio benchmark not yet run. Use the GUI button or run run_portfolio_benchmark.py for 100k, 1m and 10m simulations.",styles["BodyText"]))
    else: story.append(Paragraph("Portfolio benchmark not yet run. Use the GUI button or run run_portfolio_benchmark.py for 100k, 1m and 10m simulations.",styles["BodyText"]))

    story += [Paragraph("7. K-Means K-value and Graph Density Studies", styles["H1x"])]
    if not k_sweep.empty:
        krows=[["N","K","Mode","Mean time (s)","Mean inertia","Correct"]]
        for _,r in k_sweep.head(24).iterrows(): krows.append([str(r.get('dataset_size')),str(r.get('k')),str(r.get('mode')),f"{r.get('mean_time_s',0):.3f}",f"{r.get('mean_inertia',0):.3f}",str(r.get('all_correct'))])
        add_table(story,krows,[24*mm,12*mm,27*mm,28*mm,34*mm,20*mm],6)
    else: story.append(Paragraph("K-Means K sweep has not been run. Run run_kmeans_k_sweep.py to test K=2,4,6 across the required dataset sizes.",styles["BodyText"]))
    if not density_avg.empty:
        drows=[["Target degree","Algorithm","Mode","Mean time (s)"]]
        for _,r in density_avg.head(24).iterrows(): drows.append([str(r.get('target_average_degree')),str(r.get('algorithm')),str(r.get('mode')),f"{r.get('execution_time_s',0):.3f}"])
        add_table(story,drows,[30*mm,45*mm,35*mm,35*mm],6)
        density_img=density_session/"graph_density_effect.png"
        if density_img.exists(): story.append(Image(str(density_img),width=150*mm,height=83*mm))
    else: story.append(Paragraph("Graph density study has not been run. Run run_graph_density_study.py with multiple target average degrees.",styles["BodyText"]))

    story += [Paragraph("8. Advanced Operations Results", styles["H1x"])]
    if not advanced_avg.empty:
        adv_cols=[c for c in ["operation","mode","workers","chunk_size","execution_time_s","retry_count","correctness_pass"] if c in advanced_avg.columns]
        adv_rows=[[c.replace("_"," ") for c in adv_cols]]
        for _,r in advanced_avg[adv_cols].head(40).iterrows():
            adv_rows.append([str(r[c])[:24] for c in adv_cols])
        add_table(story,adv_rows,font=6)
        if not advanced_policy.empty:
            pcols=[c for c in ["operation","mode","static_time_s","dynamic_time_s","dynamic_vs_static_improvement_pct","static_imbalance_pct","dynamic_imbalance_pct"] if c in advanced_policy.columns]
            prows=[[c.replace("_"," ") for c in pcols]]
            for _,r in advanced_policy[pcols].head(24).iterrows(): prows.append([str(r[c])[:20] for c in pcols])
            story.append(Paragraph("Static vs Dynamic Scheduling / Load Balancing",styles["Heading2"]))
            add_table(story,prows,font=6)
        for name in ["chart1_advanced_execution.png","chart2_advanced_speedup.png","chart3_worker_distribution.png","chart4_advanced_worker_timeline.png"]:
            img=advanced_session/name
            if img.exists():
                story.append(Paragraph(name.replace("_"," "),styles["Heading3"]))
                story.append(Image(str(img),width=145*mm,height=75*mm))
    else:
        story.append(Paragraph("No Advanced Lab benchmark is available yet. Run run_advanced_benchmark.py or use the Advanced Lab screen to compare scheduling, load balancing, chunk optimization and retry recovery across the three execution modes.",styles["BodyText"]))

    story += [Paragraph("9. Performance Analysis", styles["H1x"]), Paragraph(
        "Speedup is computed as S(n) = T1 / Tn and efficiency as E(n) = S(n) / n. Speedup may be below the ideal linear value because of serial work, process or cluster startup, task creation, scheduling, data serialization, result collection, memory pressure and load imbalance. Multi-core execution usually avoids network transport but still pays process communication costs. Dask adds scheduler and distributed task-management overhead; this overhead may be worthwhile for larger or genuinely distributed workloads.", styles["BodyText"]), Paragraph(
        "Communication-related timings in this implementation are explicitly estimates of orchestration (task submission and result gathering). They are not a packet-level measurement of pure network transfer. Peak RSS is sampled from the parent process and its child processes and can overcount shared pages. Worker utilization is estimated from accumulated task execution time divided by available worker-time, not from a hardware performance counter.", styles["BodyText"])]

    story += [Paragraph("10. Fault Tolerance", styles["H1x"]), Paragraph(
        "The Dask demonstration starts a LocalCluster, schedules pure computational tasks with retry allowance, then restarts one worker while tasks are active. The worker interruption causes eligible unfinished tasks to be retried/rescheduled on available workers, and the program verifies every final result. This is a controlled worker-restart demonstration, not a forceful operating-system process crash. External side effects (for example, writing to a non-transactional file or charging a payment) are not automatically rolled back and require idempotency or transactional handling. Include evidence of worker restart and task recovery in the submitted report.", styles["BodyText"])]

    story += [Paragraph("11. Testing and Correctness", styles["H1x"])]
    test_rows = [["Test group","Result"]]
    test_rows += [["K-Means parity / scikit-learn / uneven chunks","Run pytest; see results/test_summary.json"],
                  ["Graph parity and NetworkX PageRank","Run pytest; see results/test_summary.json"],
                  ["Advanced scheduling / load balancing / chunking / retry recovery","Run tests/test_advanced_engine.py; see results/test_summary.json"],
                  ["Portfolio Monte Carlo: deterministic chunk streams, VaR and worst 1%","Run tests/test_graph_engine_and_portfolio.py; see results/test_summary.json"],
                  ["Dask-specific tests","Skipped if Dask is not installed; must run after dependency installation"],
                  ["Fault tolerance after worker loss","Run the Dask worker-recovery demo and attach evidence"]]
    add_table(story, test_rows, [72*mm,81*mm], 7)
    story.append(Paragraph(f"Latest automated test status: {tests.get('overall','NOT RUN')} — passed: {tests.get('passed','?')}, failed: {tests.get('failed','?')}, skipped: {tests.get('skipped','?')}.", styles["BodyText"]))

    story += [Paragraph("12. Conclusion", styles["H1x"]), Paragraph(
        "The project provides a common framework for comparing sequential, multi-core and distributed execution. The final conclusion about which mode performs best must be based on the completed repeated measurements for all required data sizes and worker counts. The main limitations are local-machine simulation of a distributed cluster, orchestration-overhead estimates rather than direct network instrumentation, and the need to repeat the Dask failure demonstration on the target machine.", styles["BodyText"]),
        Spacer(1, 5*mm), Paragraph("Submission checklist: replace team/course placeholders; run all benchmark configurations at least three times; run tests with Dask installed; perform the live fault-tolerance demo; include dashboard screenshots; review the final charts and report.", styles["Smallx"])]

    doc = SimpleDocTemplate(str(OUT), pagesize=A4, rightMargin=18*mm, leftMargin=18*mm, topMargin=15*mm, bottomMargin=15*mm, title="Parallel and Distributed Processing Report")
    doc.build(story)
    print(f"Created {OUT}")

if __name__ == "__main__": main()
