
import time

# Import our graph algorithms.
from graph_processing.bfs import bfs
from graph_processing.shortest_path import shortest_path
from graph_processing.pagerank import pagerank
from graph_processing.degree_centrality import degree_centrality


def run_sequential(graph, sources, target=None):
    """
    Sequential Graph Processing Engine.

    Executes all graph algorithms sequentially
    using a single process.

    Parameters:
        graph: Graph represented as an adjacency dictionary.
        sources: List of starting nodes for BFS.
        target: Optional destination node for shortest path.

    Returns:
        Dictionary containing algorithm results and execution times.

    Execution Mode:
        Sequential (Single Process)

    This mode is used as the reference for calculating speedup.
    """

    results = {}

    # Record the total experiment starting time.
    total_start = time.perf_counter()

    # -------------------------------------------------
    # 1. BFS - Breadth First Search
    # -------------------------------------------------

    bfs_start = time.perf_counter()

    bfs_results = {}

    # Run BFS independently from each source node.
    for source in sources:

        distances, parents, order = bfs(graph, source)

        bfs_results[source] = {
            "distances": distances,
            "parents": parents,
            "traversal_order": order
        }

    bfs_time = time.perf_counter() - bfs_start

    results["bfs"] = bfs_results
    results["bfs_time"] = bfs_time

    # -------------------------------------------------
    # 2. Shortest Path
    # -------------------------------------------------

    shortest_start = time.perf_counter()

    shortest_results = {}

    # Find paths from each source to the optional target.
    if target is not None:

        for source in sources:

            path, distance = shortest_path(
                graph,
                source,
                target
            )

            shortest_results[source] = {
                "path": path,
                "distance": distance
            }

    shortest_time = time.perf_counter() - shortest_start

    results["shortest_path"] = shortest_results
    results["shortest_path_time"] = shortest_time

    # -------------------------------------------------
    # 3. PageRank
    # -------------------------------------------------

    pagerank_start = time.perf_counter()

    # Calculate the importance score of every node.
    pagerank_results = pagerank(graph)

    pagerank_time = time.perf_counter() - pagerank_start

    results["pagerank"] = pagerank_results
    results["pagerank_time"] = pagerank_time

    # -------------------------------------------------
    # 4. Degree Centrality
    # -------------------------------------------------

    degree_start = time.perf_counter()

    # Calculate the normalized degree centrality.
    degree_results = degree_centrality(graph)

    degree_time = time.perf_counter() - degree_start

    results["degree_centrality"] = degree_results
    results["degree_time"] = degree_time

    # -------------------------------------------------
    # Total Execution Time
    # -------------------------------------------------

    total_time = time.perf_counter() - total_start

    results["total_time"] = total_time

    return results


# -------------------------------------------------
# Independent Test
# -------------------------------------------------

if __name__ == "__main__":

    # Create a sample graph.
    graph = {
        "A": ["B", "C"],
        "B": ["A", "D", "E"],
        "C": ["A", "F"],
        "D": ["B"],
        "E": ["B", "F"],
        "F": ["C", "E"]
    }

    # Select BFS starting nodes.
    sources = ["A", "B", "C"]

    # Select destination for shortest path.
    target = "F"

    # Execute all algorithms sequentially.
    results = run_sequential(
        graph,
        sources,
        target
    )

    # Display execution times.
    print("\n===== SEQUENTIAL RESULTS =====")

    print(f"BFS Time: {results['bfs_time']:.6f} seconds")

    print(
        f"Shortest Path Time: "
        f"{results['shortest_path_time']:.6f} seconds"
    )

    print(
        f"PageRank Time: "
        f"{results['pagerank_time']:.6f} seconds"
    )

    print(
        f"Degree Centrality Time: "
        f"{results['degree_time']:.6f} seconds"
    )

    print(
        f"Total Execution Time: "
        f"{results['total_time']:.6f} seconds"
    )

    print("\n===== SHORTEST PATHS =====")

    for source, result in results["shortest_path"].items():

        print(
            f"{source} -> {target}: "
            f"{result['path']} "
            f"(Distance: {result['distance']})"
        )

    print("\n===== PAGERANK =====")

    for node, score in results["pagerank"].items():
        print(f"{node}: {score:.6f}")
