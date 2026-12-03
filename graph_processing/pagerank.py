
def pagerank(graph, damping=0.85, max_iterations=100, tolerance=1e-6):
    """
    PageRank Algorithm.

    Measures the importance of each node based on
    the incoming links from other nodes.

    Parameters:
        graph: Directed graph represented as an adjacency dictionary.
        damping: Probability of following a link (default 0.85).
        max_iterations: Maximum number of iterations.
        tolerance: Minimum difference required for convergence.

    Returns:
        Dictionary containing PageRank score for each node.

    Time Complexity:
        O(I * (V + E))

        I = Number of iterations
        V = Number of vertices
        E = Number of edges
    """

    # Get all graph nodes.
    nodes = list(graph.keys())

    # Total number of nodes.
    n = len(nodes)

    # Handle an empty graph.
    if n == 0:
        return {}

    # Validate the damping factor.
    if not 0 <= damping <= 1:
        raise ValueError("Damping must be between 0 and 1")

    # Validate graph connections.
    for node, neighbors in graph.items():
        for neighbor in neighbors:
            if neighbor not in graph:
                raise ValueError(f"Unknown node: {neighbor}")

    # Initialize all PageRank scores equally.
    #
    # Initial Rank = 1 / N
    #
    ranks = {node: 1 / n for node in nodes}

    # Repeat PageRank calculations until convergence
    # or until the maximum number of iterations is reached.
    for iteration in range(max_iterations):

        # Initialize the new rank of each node.
        #
        # Basic Formula:
        # (1 - damping) / N
        #
        new_ranks = {
            node: (1 - damping) / n
            for node in nodes
        }

        # Find nodes that have no outgoing links.
        # These are called Dangling Nodes.
        dangling_sum = sum(
            ranks[node]
            for node in nodes
            if len(graph[node]) == 0
        )

        # Redistribute the rank of dangling nodes equally.
        #
        # Contribution = damping * dangling_sum / N
        #
        for node in nodes:
            new_ranks[node] += damping * dangling_sum / n

        # Calculate the contribution of each node
        # to all its outgoing neighbors.
        for node in nodes:

            neighbors = graph[node]

            # Avoid division by zero for dangling nodes.
            if neighbors:

                # Rank Contribution Formula:
                #
                # Contribution =
                # damping * Rank(node) / OutDegree(node)
                #
                contribution = (
                    damping * ranks[node] / len(neighbors)
                )

                # Add the contribution to each neighbor.
                for neighbor in neighbors:
                    new_ranks[neighbor] += contribution

        # Calculate the total difference between old and new ranks.
        #
        # Difference = Sum |NewRank - OldRank|
        #
        difference = sum(
            abs(new_ranks[node] - ranks[node])
            for node in nodes
        )

        # Update ranks for the next iteration.
        ranks = new_ranks

        # Stop if the algorithm has converged.
        if difference < tolerance:
            break

    return ranks


# Test the PageRank algorithm independently.
if __name__ == "__main__":

    graph = {
        "A": ["B", "C"],
        "B": ["C"],
        "C": ["A"],
        "D": ["C"]
    }

    result = pagerank(graph)

    print("PageRank Results:")

    # Display nodes sorted by their importance.
    for node, rank in sorted(
        result.items(),
        key=lambda item: item[1],
        reverse=True
    ):
        print(f"{node}: {rank:.6f}")
