"""Sequential Degree Centrality backend."""
from algorithms.graph_engine import run_graph

def run(graph, workers=2, chunk_size=100, scheduling="dynamic"):
    return run_graph(graph, "degree_centrality", 'sequential', workers=workers, chunk_size=chunk_size, scheduling=scheduling)
