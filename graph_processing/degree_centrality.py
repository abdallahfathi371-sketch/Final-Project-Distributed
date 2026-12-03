
def degree_centrality(graph):
    """
    Degree Centrality Algorithm.

    Measures how connected each node is compared
    to the maximum possible number of connections.

    This implementation assumes an undirected graph.

    Parameters:
        graph: Graph represented as an adjacency dictionary.

    Returns:
        Dictionary containing normalized centrality scores.

    Time Complexity:
        O(V + E)
    """

    # Get all nodes in the graph.
    nodes = list(graph.keys())

    # Total number of nodes.
    n = len(nodes)

    # A graph with zero or one node has zero centrality.
    if n <= 1:
        return {node: 0.0 for node in nodes}

    # Make sure every neighbor exists in the graph.
    for node, neighbors in graph.items():
        for neighbor in neighbors:
            if neighbor not in graph:
                raise ValueError(f"Unknown node: {neighbor}")

    # Store the centrality score of each node.
    centrality = {}

    # Calculate the centrality for every node.
    for node in nodes:

        # Count unique neighbors.
        #
        # Degree(node) = Number of connected neighbors
        #
        degree = len(set(graph[node]))

        # Normalized Degree Centrality Formula:
        #
        # C_D(v) = Degree(v) / (N - 1)
        #
        # N = Total number of nodes.
        #
        # The result is between 0 and 1.
        centrality[node] = degree / (n - 1)

    return centrality


# Test Degree Centrality independently.
if __name__ == "__main__":

    graph = {
        "A": ["B", "C"],
        "B": ["A", "D", "E"],
        "C": ["A", "F"],
        "D": ["B"],
        "E": ["B", "F"],
        "F": ["C", "E"]
    }

    result = degree_centrality(graph)

    print("Degree Centrality Results:")

    # Sort nodes from highest to lowest centrality.
    for node, score in sorted(
        result.items(),
        key=lambda item: item[1],
        reverse=True
    ):
        print(f"{node}: {score:.4f}")
