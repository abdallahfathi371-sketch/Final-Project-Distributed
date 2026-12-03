
# Interactive Menu for Distributed Processing Project

from execution.sequential import run_sequential
from execution.multicore import run_multicore
from execution.distributed import run_distributed

from advanced.scheduling import (
    static_scheduling,
    dynamic_scheduling
)

from advanced.load_balancing import load_balancing

from advanced.fault_tolerance import run_fault_tolerance

from advanced.chunk_optimization import run_chunk_experiment


# --------------------------------------------------
# Shared Project Data
# --------------------------------------------------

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

# Tasks used by advanced experiments.
tasks = [
    (1, 1000000),
    (2, 1200000),
    (3, 1400000),
    (4, 1600000),
    (5, 1800000),
    (6, 2000000),
    (7, 2200000),
    (8, 2400000)
]


# --------------------------------------------------
# Menu
# --------------------------------------------------

def show_menu():

    print("\n" + "=" * 55)
    print("       DISTRIBUTED PROCESSING PROJECT")
    print("=" * 55)

    print("1. Sequential Execution")
    print("2. Multi-core Execution")
    print("3. Distributed Execution")
    print("4. Static Scheduling")
    print("5. Dynamic Scheduling")
    print("6. Load Balancing")
    print("7. Fault Tolerance")
    print("8. Chunk-Size Optimization")
    print("9. Run All Experiments")
    print("0. Exit")

    print("=" * 55)

    return input("Choose experiments (example: 1,3,6): ")


# --------------------------------------------------
# Experiment Functions
# --------------------------------------------------

def run_sequential_experiment():

    print("\n===== SEQUENTIAL EXECUTION =====")

    results = run_sequential(graph, sources, target)

    print("Sequential execution completed.")
    print("Total Time:", results["total_time"])


def run_multicore_experiment(workers):

    print("\n===== MULTI-CORE EXECUTION =====")

    results = run_multicore(
        graph, sources, target, workers
    )

    print("Multi-core execution completed.")
    print("Workers:", workers)
    print("Total Time:", results["total_time"])


def run_distributed_experiment(workers):

    print("\n===== DISTRIBUTED EXECUTION =====")

    results = run_distributed(
        graph, sources, target, workers, keep_dashboard_open=True
    )

    print("Distributed execution completed.")
    print("Workers:", workers)
    print("Total Time:", results["total_time"])


def run_static_scheduling(workers):

    print("\n===== STATIC SCHEDULING =====")

    results, total_time = static_scheduling(tasks, workers)

    print("Static Scheduling completed.")
    print("Configured Workers:", workers)
    print("Workers Actually Used:", len({r["worker_id"] for r in results}))
    print("Completed Tasks:", len(results))
    print("Total Time:", total_time)


def run_dynamic_scheduling(workers):

    print("\n===== DYNAMIC SCHEDULING =====")

    results, total_time = dynamic_scheduling(tasks, workers)

    print("Dynamic Scheduling completed.")
    print("Configured Workers:", workers)
    print("Workers Actually Used:", len({r["worker_id"] for r in results}))
    print("Completed Tasks:", len(results))
    print("Total Time:", total_time)


def run_load_balancing(workers):

    print("\n===== LOAD BALANCING =====")

    results, worker_stats, total_time = load_balancing(
        tasks, workers
    )

    print("Load Balancing completed.")
    print("Total Time:", total_time)
    print("Worker Statistics:")

    for worker, stats in worker_stats.items():
        print(worker, stats)


def run_fault_tolerance_experiment():

    print("\n===== FAULT TOLERANCE =====")

    run_fault_tolerance()


def run_chunk_optimization(workers):

    print("\n===== CHUNK-SIZE OPTIMIZATION =====")

    chunk_sizes = [1, 2, 3, 4, 6]
    experiment_results = []

    for chunk_size in chunk_sizes:

        result = run_chunk_experiment(
            tasks,
            workers,
            chunk_size
        )
        experiment_results.append(result)

        print(
            f"Chunk Size: {result['chunk_size']} | "
            f"Time: {result['execution_time']:.4f}s | "
            f"Throughput: {result['throughput']:.2f} | "
            f"Completed: {result['completed_tasks']} | "
            f"Workers Used: {result['worker_count']} | "
            f"Correct: {result['correctness_pass']}"
        )

    best = min(experiment_results, key=lambda item: item["execution_time"])
    print(f"\nBest Chunk Size: {best['chunk_size']} | Time: {best['execution_time']:.4f}s")


# --------------------------------------------------
# Run Selected Experiment
# --------------------------------------------------

def run_experiment(choice, workers):

    if choice == "1":
        run_sequential_experiment()

    elif choice == "2":
        run_multicore_experiment(workers)

    elif choice == "3":
        run_distributed_experiment(workers)

    elif choice == "4":
        run_static_scheduling(workers)

    elif choice == "5":
        run_dynamic_scheduling(workers)

    elif choice == "6":
        run_load_balancing(workers)

    elif choice == "7":
        run_fault_tolerance_experiment()

    elif choice == "8":
        run_chunk_optimization(workers)


# --------------------------------------------------
# Main Program
# --------------------------------------------------

def main():

    while True:

        choice = show_menu()

        if choice.strip() == "0":
            print("\nExiting Project...")
            break

        # Accept one or multiple experiment numbers.
        selected = [
            item.strip()
            for item in choice.split(",")
            if item.strip()
        ]

        if not selected:
            print("Please select a valid experiment.")
            continue

        if "9" in selected:
            selected = ["1", "2", "3", "4", "5", "6", "7", "8"]

        valid_choices = set("12345678")

        if any(item not in valid_choices for item in selected):
            print("Invalid selection. Please try again.")
            continue

        try:
            workers = int(
                input("Enter number of workers (default 2): ") or "2"
            )

            if workers < 1:
                print("Number of workers must be at least 1.")
                continue

        except ValueError:
            print("Please enter a valid number.")
            continue

        # Execute selected experiments.
        for item in selected:

            try:
                run_experiment(item, workers)

            except Exception as error:
                print(
                    f"\nExperiment {item} failed: "
                    f"{type(error).__name__}: {error}"
                )

        print("\nSelected experiments finished.")


if __name__ == "__main__":
    main()
