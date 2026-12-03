
import time
import math
import os

from dask.distributed import Client, LocalCluster

from graph_processing.bfs import bfs
from graph_processing.pagerank import pagerank
from graph_processing.degree_centrality import degree_centrality


# Divide nodes into smaller chunks.
def split_into_chunks(items, number_of_chunks):

    if not items:
        return []

    chunk_size = math.ceil(len(items) / number_of_chunks)

    return [
        items[i:i + chunk_size]
        for i in range(0, len(items), chunk_size)
    ]


# Worker function: execute BFS for one source node.
def bfs_worker(graph, source):

    distances, parents, traversal_order = bfs(graph, source)

    return source, {
        "distances": distances,
        "parents": parents,
        "traversal_order": traversal_order
    }


# Worker function: calculate Degree Centrality for a chunk.
def degree_worker(graph, nodes, total_nodes):

    results = {}

    for node in nodes:

        degree = len(graph.get(node, []))

        # Degree Centrality Formula:
        # C_D(v) = Degree(v) / (N - 1)

        if total_nodes > 1:
            results[node] = degree / (total_nodes - 1)
        else:
            results[node] = 0

    return results


# Worker function: calculate PageRank contributions.
def pagerank_worker(graph, source_nodes, ranks):

    contributions = {}
    dangling_mass = 0

    for source in source_nodes:

        neighbors = graph.get(source, [])
        out_degree = len(neighbors)

        # Handle nodes without outgoing edges.
        if out_degree == 0:
            dangling_mass += ranks[source]
            continue

        # Distribute the source rank equally among its neighbors.
        for neighbor in neighbors:

            contribution = ranks[source] / out_degree

            contributions[neighbor] = (
                contributions.get(neighbor, 0) + contribution
            )

    return contributions, dangling_mass


def distributed_bfs(graph, sources, client):

    # Submit one BFS task for each source node.
    futures = [
        client.submit(bfs_worker, graph, source)
        for source in sources
    ]

    # Collect results from all workers.
    results = client.gather(futures)

    return dict(results)


def distributed_degree_centrality(graph, client, workers):

    nodes = list(graph.keys())
    total_nodes = len(nodes)

    chunks = split_into_chunks(nodes, workers)

    # Submit one degree centrality task per chunk.
    futures = [
        client.submit(
            degree_worker,
            graph,
            chunk,
            total_nodes
        )
        for chunk in chunks
    ]

    partial_results = client.gather(futures)

    # Combine results from all workers.
    final_results = {}

    for result in partial_results:
        final_results.update(result)

    return final_results


def distributed_pagerank(
    graph,
    client,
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

    # Initialize PageRank equally for all nodes.
    ranks = {
        node: 1 / total_nodes
        for node in nodes
    }

    chunks = split_into_chunks(nodes, workers)

    for iteration in range(max_iterations):

        # Send the latest ranks to all workers in this iteration.
        futures = [
            client.submit(
                pagerank_worker,
                graph,
                chunk,
                ranks
            )
            for chunk in chunks
        ]

        partial_results = client.gather(futures)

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

        # Calculate the total change in PageRank.
        difference = sum(
            abs(new_ranks[node] - ranks[node])
            for node in nodes
        )

        ranks = new_ranks

        # Stop when PageRank has converged.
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


def run_distributed(graph, sources, target=None, workers=2, keep_dashboard_open=False):

    # Create a local Dask cluster.
    cluster = LocalCluster(
        n_workers=workers,
        threads_per_worker=1,
        processes=True,
        dashboard_address=os.environ.get("DASK_DASHBOARD_ADDRESS", ":0"), host="127.0.0.1", silence_logs="ERROR", memory_limit=0
    )

    client = Client(cluster, timeout="30s")
    print(f"DASHBOARD_URL={client.dashboard_link}", flush=True)

    try:

        total_start = time.perf_counter()

        # 1. Distributed BFS.
        start = time.perf_counter()

        bfs_results = distributed_bfs(
            graph,
            sources,
            client
        )

        bfs_time = time.perf_counter() - start

        # 2. Reconstruct shortest paths.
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

        # 3. Distributed PageRank.
        start = time.perf_counter()

        pagerank_results = distributed_pagerank(
            graph,
            client,
            workers
        )

        pagerank_time = time.perf_counter() - start

        # 4. Distributed Degree Centrality.
        start = time.perf_counter()

        degree_results = distributed_degree_centrality(
            graph,
            client,
            workers
        )

        degree_time = time.perf_counter() - start

        total_time = time.perf_counter() - total_start

       
        results = {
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
        if keep_dashboard_open:
            print("\nDashboard is active. Open the URL above in your browser.", flush=True)
            input("Press Enter here when you want to close the dashboard and return to the menu...")
        return results

    finally:
        # Close the Dask client and cluster after execution (or after user inspection).
        client.close()
        cluster.close()
        print("DASHBOARD_STOPPED", flush=True)


# Test Distributed Processing.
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

    results = run_distributed(
        graph,
        sources,
        target,
        workers=2
    )

    print("\n===== DISTRIBUTED RESULTS =====")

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
