"""Sequential Pagerank backend."""
from algorithms.graph_engine import run_graph

def run(graph, workers=2, chunk_size=100, scheduling="dynamic", damping=0.85, max_iterations=100, tolerance=1e-6):
    return run_graph(graph, "pagerank", 'sequential', workers=workers, chunk_size=chunk_size, scheduling=scheduling, damping=damping, max_iterations=max_iterations, tolerance=tolerance)
