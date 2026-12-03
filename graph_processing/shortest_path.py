
from graph_processing.bfs import bfs


def shortest_path(graph, start, target):
    """
    Shortest Path using BFS.

    Finds the shortest path between two nodes
    in an unweighted graph.

    BFS guarantees the shortest path in an unweighted graph
    because it explores nodes level by level.

    Parameters:
        graph: Graph represented as an adjacency dictionary.
        start: Starting node.
        target: Destination node.

    Returns:
        path: List containing the shortest path.
        distance: Number of edges in the shortest path.

    Time Complexity:
        O(V + E)
    """

    # Run BFS from the starting node.
    # We reuse the BFS implementation instead of repeating its logic.
    distances, parents, order = bfs(graph, start)

    # Make sure the destination exists.
    if target not in graph:
        raise ValueError(f"Target node {target} does not exist")

    # If distance is infinity, no path exists.
    if distances[target] == float("inf"):
        return None, float("inf")

    # Reconstruct the shortest path using parent information.
    path = []

    # Start reconstruction from the destination.
    current = target

    # Move backwards until reaching the starting node.
    while current is not None:

        # Add the current node to the path.
        path.append(current)

        # Move to the parent of the current node.
        current = parents[current]

    # Reverse the path because reconstruction starts from target.
    path.reverse()

    # Return the path and its total distance.
    return path, distances[target]


# Test the Shortest Path algorithm independently.
if __name__ == "__main__":

    graph = {
        "A": ["B", "C"],
        "B": ["A", "D", "E"],
        "C": ["A", "F"],
        "D": ["B"],
        "E": ["B", "F"],
        "F": ["C", "E"]
    }

    # Find the shortest path from A to F.
    path, distance = shortest_path(graph, "A", "F")

    print("Shortest Path:", path)
    print("Distance:", distance)
