import numpy as np
import matplotlib.pyplot as plt
from algorithms.sequential_kmeans import sequential_kmeans
from algorithms.parallel_kmeans import parallel_kmeans
from algorithms.dask_kmeans import dask_kmeans
from data.data_generator import generate_data

def main():

    
    data = generate_data(n_samples=4000, n_clusters=4)

    
    result = sequential_kmeans(data, k=4)

    print("Number of points:", len(data))
    print("Iterations:", result["iterations"])
    print("Execution Time:", result["execution_time"])

    
    print("\n--- Multiprocessing K-Means ---")

    parallel_result = parallel_kmeans(
        data,
        k=4,
        workers=4,
        chunk_size=1000
    )


    print("Workers:", parallel_result["workers"])
    print("Chunks:", parallel_result["chunks"])
    print("Iterations:", parallel_result["iterations"])
    print("Execution Time:", parallel_result["execution_time"])
    print("Centroids:")
    print(parallel_result["centroids"])
    print("Labels shape:", parallel_result["labels"].shape)
    print("First 10 labels:", parallel_result["labels"][:10])

    
    print("\n--- Dask Distributed K-Means ---")

    dask_result = dask_kmeans(
        data,
        k=4,
        workers=4,
        chunk_size=1000
    )

    print("Workers:", dask_result["workers"])
    print("Chunks:", dask_result["chunks"])
    print("Iterations:", dask_result["iterations"])
    print("Execution Time:", dask_result["execution_time"])
    print("Centroids:")
    print(dask_result["centroids"])

    print("Labels shape:", dask_result["labels"].shape)
   
   
    
    plt.figure(figsize=(8, 6))

    plt.scatter(
        data[:, 0],
        data[:, 1],
        c=result["labels"],
        cmap="viridis",
        s=10
    )

    plt.scatter(
        result["centroids"][:, 0],
        result["centroids"][:, 1],
        c="red",
        marker="X",
        s=200,
        label="Centroids"
    )

    plt.title("Sequential K-Means Clustering")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()