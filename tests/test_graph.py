"""Graph algorithm parity and NetworkX reference tests."""
import math
import pytest
import networkx as nx
from graph_processing.bfs import bfs
from graph_processing.degree_centrality import degree_centrality
from graph_processing.pagerank import pagerank
from execution.sequential import run_sequential
from execution.multicore import run_multicore

GRAPH = {"A": ["B", "C"], "B": ["A", "D", "E"], "C": ["A", "F"],
         "D": ["B"], "E": ["B", "F"], "F": ["C", "E"]}


def test_pagerank_matches_networkx():
    directed = {"A": ["B", "C"], "B": ["C"], "C": ["A"], "D": ["C"]}
    actual = pagerank(directed, damping=0.85, tolerance=1e-10)
    graph = nx.DiGraph()
    graph.add_nodes_from(directed)
    graph.add_edges_from((u, v) for u, vs in directed.items() for v in vs)
    expected = nx.pagerank(graph, alpha=0.85, tol=1e-10, max_iter=1000)
    for node in directed:
        assert math.isclose(actual[node], expected[node], rel_tol=1e-6, abs_tol=1e-6)


def test_graph_sequential_and_multicore_match():
    seq = run_sequential(GRAPH, ["A", "B", "C"], "F")
    multi = run_multicore(GRAPH, ["A", "B", "C"], "F", workers=2)
    assert seq["bfs"] == multi["bfs"]
    assert seq["shortest_path"] == multi["shortest_path"]
    for node in seq["degree_centrality"]:
        assert math.isclose(seq["degree_centrality"][node], multi["degree_centrality"][node], abs_tol=1e-9)
    for node in seq["pagerank"]:
        assert math.isclose(seq["pagerank"][node], multi["pagerank"][node], abs_tol=1e-6)


def test_graph_small_and_isolated_node():
    g = {"A": ["B"], "B": ["A"], "C": []}
    ranks = pagerank(g)
    assert set(ranks) == set(g)
    assert math.isclose(sum(ranks.values()), 1.0, abs_tol=1e-6)
    assert bfs(g, "A")[0]["C"] == float("inf")


def test_distributed_graph_mode_when_available():
    pytest.importorskip("distributed")
    from execution.distributed import run_distributed
    seq = run_sequential(GRAPH, ["A"], "F")
    dist = run_distributed(GRAPH, ["A"], "F", workers=2)
    assert seq["bfs"] == dist["bfs"]
    assert seq["shortest_path"] == dist["shortest_path"]
    for node in seq["pagerank"]:
        assert math.isclose(seq["pagerank"][node], dist["pagerank"][node], abs_tol=1e-6)
