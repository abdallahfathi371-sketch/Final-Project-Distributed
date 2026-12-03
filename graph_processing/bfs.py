
from collections import deque


def bfs(graph, start):
    """
    Breadth First Search (BFS)

    This algorithm explores a graph level by level.
    It starts from a given node and visits all its neighbors
    before moving to the next level.

    Parameters:
        graph: Graph represented as an adjacency dictionary.
        start: The starting node.

    Returns:
        distances: Shortest distance from start to each node.
        parents: Parent of each visited node.
        traversal_order: Order in which nodes are visited.

    Time Complexity:
        O(V + E)

        V = Number of vertices (nodes)
        E = Number of edges
    """

    # Make sure the starting node exists in the graph.
    if start not in graph:
        raise ValueError(f"Start node {start} does not exist")

    # Initially, all nodes are unreachable.
    # Infinity means that no path has been discovered yet.
    distances = {node: float("inf") for node in graph}

    # Store the parent of each node to reconstruct paths later.
    parents = {node: None for node in graph}

    # Queue follows FIFO (First In, First Out).
    # This guarantees level-by-level exploration.
    queue = deque([start])

    # Distance from the starting node to itself is zero.
    distances[start] = 0

    # Store the order in which nodes are visited.
    traversal_order = []

    # Continue until there are no more nodes to explore.
    while queue:

        # Remove the first node from the queue.
        current = queue.popleft()

        # Record the visited node.
        traversal_order.append(current)

        # Explore all neighbors of the current node.
        for neighbor in graph[current]:

            # Check that the neighbor exists in the graph.
            if neighbor not in graph:
                raise ValueError(f"Unknown node: {neighbor}")

            # Visit only nodes that have not been visited before.
            if distances[neighbor] == float("inf"):

                # BFS distance formula:
                # Distance(neighbor) = Distance(current) + 1
                distances[neighbor] = distances[current] + 1

                # Store the previous node to reconstruct the path.
                parents[neighbor] = current

                # Add the new node to the queue.
                queue.append(neighbor)

    return distances, parents, traversal_order


# Test the BFS algorithm independently.
if __name__ == "__main__":

    # Example graph represented using an adjacency dictionary.
    graph = {
        "A": ["B", "C"],
        "B": ["A", "D", "E"],
        "C": ["A", "F"],
        "D": ["B"],
        "E": ["B", "F"],
        "F": ["C", "E"]
    }

    # Start BFS from node A.
    distances, parents, order = bfs(graph, "A")

    print("BFS Traversal:", order)
    print("Distances:", distances)
    print("Parents:", parents)
