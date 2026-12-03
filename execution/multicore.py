
import time
import os
import math
from concurrent.futures import ProcessPoolExecutor

from graph_processing.bfs import bfs
from graph_processing.pagerank import pagerank
from graph_processing.degree_centrality import degree_centrality


# Divide a list into smaller chunks.
def split_into_chunks(items, number_of_chunks):
    if not items:
        return []

    chunk_size = math.ceil(len(items) / number_of_chunks)

    return [
        items[i:i + chunk_size]
        for i in range(0, len(items), chunk_size)
    ]


# Worker function: run BFS for one source node.
# This function must be outside the main function
# so that multiprocessing can call it on Windows.
def bfs_worker(args):
    graph, source = args

    distances, parents, traversal_order = bfs(graph, source)

    return source, {
        "distances": distances,
        "parents": parents,
        "traversal_order": traversal_order
    }

# Worker function: calculate degree centrality for part of the graph.
def degree_worker(args):
    graph, nodes, total_nodes = args

    local_results = {}

    for node in nodes:
        degree = len(graph.get(node, []))

        # Degree Centrality Formula:
        # C_D(v) = Degree(v) / (N - 1)
        if total_nodes > 1:
            centrality = degree / (total_nodes - 1)
        else:
            centrality = 0

        local_results[node] = centrality

    return local_results


# Worker function: calculate PageRank contributions
# for a chunk of source nodes.
def pagerank_worker(args):
    graph, source_nodes, ranks = args

    contributions = {}
    dangling_mass = 0

    for source in source_nodes:
        neighbors = graph.get(source, [])
        out_degree = len(neighbors)

        # Handle nodes that have no outgoing edges.
        if out_degree == 0:
            dangling_mass += ranks[source]
            continue

        # Each source node distributes its rank equally
        # among all its outgoing neighbors.
        for neighbor in neighbors:
            contribution = ranks[source] / out_degree

            contributions[neighbor] = (
                contributions.get(neighbor, 0) + contribution
            )

    return contributions, dangling_mass


def multicore_bfs(graph, sources, workers):
    tasks = [(graph, source) for source in sources]

    with ProcessPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(bfs_worker, tasks))

    return dict(results)


def multicore_degree_centrality(graph, workers):
    nodes = list(graph.keys())
    total_nodes = len(nodes)

    chunks = split_into_chunks(nodes, workers)

    tasks = [
        (graph, chunk, total_nodes)
        for chunk in chunks
    ]

    with ProcessPoolExecutor(max_workers=workers) as executor:
        partial_results = list(executor.map(degree_worker, tasks))

    final_results = {}

    # Combine the results returned by all workers.
    for result in partial_results:
        final_results.update(result)

    return final_results


def multicore_pagerank(
    graph,
    workers,
    damping=0.85,
    max_iterations=100,
    tolerance=1e-6
):
    nodes = list(graph.keys())
    total_nodes = len(nodes)

    if total_nodes == 0:
        return {}

    if not 0 < damping < 1:
        raise ValueError("Damping must be between 0 and 1.")

    # Initialize every node with an equal rank.
    ranks = {
        node: 1 / total_nodes
        for node in nodes
    }

    chunks = split_into_chunks(nodes, workers)

    with ProcessPoolExecutor(max_workers=workers) as executor:

        for iteration in range(max_iterations):

            tasks = [
                (graph, chunk, ranks)
                for chunk in chunks
            ]

            # Each worker calculates contributions for its source nodes.
            partial_results = list(
                executor.map(pagerank_worker, tasks)
            )

            # Combine contributions from all workers.
            total_contributions = {
                node: 0
                for node in nodes
            }

            total_dangling_mass = 0

            for contributions, dangling_mass in partial_results:
                total_dangling_mass += dangling_mass

                for node, value in contributions.items():
                    total_contributions[node] += value

            new_ranks = {}

            for node in nodes:

                # PageRank Formula:
                # PR(v) = (1 - d) / N
                #         + d * (Incoming Contributions + Dangling Mass / N)

                new_ranks[node] = (
                    (1 - damping) / total_nodes
                    + damping * (
                        total_contributions[node]
                        + total_dangling_mass / total_nodes
                    )
                )

            # Check whether the algorithm has converged.
            difference = sum(
                abs(new_ranks[node] - ranks[node])
                for node in nodes
            )

            ranks = new_ranks

            if difference < tolerance:
                break

    return ranks


def reconstruct_path(parents, source, target):
    if target not in parents:
        return None

    path = []
    current = target

    while current is not None:
        path.append(current)

        if current == source:
            break

        current = parents[current]

    if path[-1] != source:
        return None

    return path[::-1]


def run_multicore(graph, sources, target=None, workers=None):

    if workers is None:
        workers = os.cpu_count() or 2

    if workers < 1:
        raise ValueError("Workers must be at least 1.")

    total_start = time.perf_counter()

    # 1. Run BFS for all source nodes in parallel.
    start = time.perf_counter()

    bfs_results = multicore_bfs(graph, sources, workers)

    bfs_time = time.perf_counter() - start

    # 2. Reconstruct shortest paths using BFS parent information.
    shortest_start = time.perf_counter()
    shortest_paths = {}

    if target is not None:
        for source, result in bfs_results.items():
            shortest_paths[source] = {
                "path": reconstruct_path(
                    result["parents"], source, target
                ),
                "distance": result["distances"].get(target)
            }

    shortest_path_time = time.perf_counter() - shortest_start

    # 3. Run PageRank in parallel.
    start = time.perf_counter()

    pagerank_results = multicore_pagerank(graph, workers)

    pagerank_time = time.perf_counter() - start

    # 4. Calculate Degree Centrality in parallel.
    start = time.perf_counter()

    degree_results = multicore_degree_centrality(graph, workers)

    degree_time = time.perf_counter() - start

    total_time = time.perf_counter() - total_start

   
    return {
        "bfs": bfs_results,
        "shortest_path": shortest_paths,
        "pagerank": pagerank_results,
        "degree_centrality": degree_results,

        # Execution times
        "bfs_time": bfs_time,
        "shortest_path_time": shortest_path_time,
        "pagerank_time": pagerank_time,
        "degree_time": degree_time,
        "total_time": total_time,

        "workers": workers
    }



# Run this file directly to test Multi-core Processing.
if __name__ == "__main__":

    graph = {
        "A": ["B", "C"],
        "B": ["A", "D", "E"],
        "C": ["A", "F"],
        "D": ["B"],
        "E": ["B", "F"],
        "F": ["C", "E"]
    }

    sources = ["A", "B", "C"]
    target = "F"

    results = run_multicore(
        graph,
        sources,
        target,
        workers=2
    )

    print("\n===== MULTI-CORE RESULTS =====")

    print("\nWorkers:", results["workers"])

    print("\nShortest Paths:")
    for source, result in results["shortest_path"].items():
        print(source, "->", target, ":", result)

    print("\nPageRank:")
    print(results["pagerank"])

    print("\nDegree Centrality:")
    print(results["degree_centrality"])

    print("\nExecution Times:")
    for name in ("bfs_time", "shortest_path_time", "pagerank_time",
                 "degree_time", "total_time"):
        print(name, ":", round(results[name], 6), "seconds")
