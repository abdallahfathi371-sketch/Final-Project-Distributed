"""Sequential Shortest Path backend."""
from algorithms.graph_engine import run_graph

def run(graph, sources, target, workers=2, chunk_size=100, scheduling="dynamic"):
    return run_graph(graph, "shortest_path", 'sequential', sources=sources, target=target, workers=workers, chunk_size=chunk_size, scheduling=scheduling)
