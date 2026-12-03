"""Sequential Bfs backend."""
from algorithms.graph_engine import run_graph

def run(graph, sources, workers=2, chunk_size=100, scheduling="dynamic"):
    return run_graph(graph, "bfs", 'sequential', sources=sources, workers=workers, chunk_size=chunk_size, scheduling=scheduling)
