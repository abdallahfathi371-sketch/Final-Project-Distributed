from experiments.benchmark import (
    run_experiment,
    run_algorithm_experiments,
    run_dataset_experiments,
    run_full_benchmark
)


def choose_option(title, options):

    print(f"\n{title}")

    for i, option in enumerate(options, 1):
        print(f"{i}. {option}")

    while True:

        try:
            choice = int(input("Enter your choice: "))

            if 1 <= choice <= len(options):
                return options[choice - 1]

            print("Invalid choice. Try again.")

        except ValueError:
            print("Please enter a number.")


def main():

    while True:

        print("\n================================")
        print("       K-MEANS EXPERIMENTS")
        print("================================")

        print("1. Run Single Experiment")
        print("2. Run One Algorithm on All Dataset Sizes")
        print("3. Compare All Algorithms on One Dataset")
        print("4. Run Full Benchmark")
        print("5. Exit")

        try:

            choice = int(input("\nChoose an option: "))

            if choice == 1:

                algorithm = choose_option(
                    "Select Algorithm:",
                    ["Sequential", "Multiprocessing", "Dask"]
                )

                dataset_size = choose_option(
                    "Select Dataset Size:",
                    [10000, 100000, 1000000]
                )

                workers = 4
                chunk_size = 10000
                scheduling = "static"

                if algorithm != "Sequential":

                    workers = choose_option(
                        "Select Number of Workers:",
                        [1, 2, 4]
                    )

                    chunk_size = choose_option(
                        "Select Chunk Size:",
                        [1000, 10000, 50000]
                    )

                if algorithm == "Multiprocessing":

                    scheduling = choose_option(
                        "Select Scheduling Method:",
                        ["static", "dynamic"]
                    )

                run_experiment(
                    algorithm=algorithm,
                    dataset_size=dataset_size,
                    workers=workers,
                    chunk_size=chunk_size,
                    scheduling=scheduling
                )

            elif choice == 2:

                algorithm = choose_option(
                    "Select Algorithm:",
                    ["Sequential", "Multiprocessing", "Dask"]
                )

                workers = 4
                chunk_size = 10000
                scheduling = "static"

                if algorithm != "Sequential":

                    workers = choose_option(
                        "Select Number of Workers:",
                        [1, 2, 4]
                    )

                    chunk_size = choose_option(
                        "Select Chunk Size:",
                        [1000, 10000, 50000]
                    )

                if algorithm == "Multiprocessing":

                    scheduling = choose_option(
                        "Select Scheduling Method:",
                        ["static", "dynamic"]
                    )

                run_algorithm_experiments(
                    algorithm=algorithm,
                    workers=workers,
                    chunk_size=chunk_size,
                    scheduling=scheduling
                )

            elif choice == 3:

                dataset_size = choose_option(
                    "Select Dataset Size:",
                    [10000, 100000, 1000000]
                )

                workers = choose_option(
                    "Select Number of Workers:",
                    [1, 2, 4]
                )

                chunk_size = choose_option(
                    "Select Chunk Size:",
                    [1000, 10000, 50000]
                )

                scheduling = choose_option(
                    "Select Scheduling Method:",
                    ["static", "dynamic"]
                )

                run_dataset_experiments(
                    dataset_size=dataset_size,
                    workers=workers,
                    chunk_size=chunk_size,
                    scheduling=scheduling
                )

            elif choice == 4:

                confirm = input(
                    "This may take some time. Continue? (y/n): "
                )

                if confirm.lower() == "y":
                    run_full_benchmark()

            elif choice == 5:

                print("Exiting...")
                break

            else:

                print("Invalid choice.")

        except KeyboardInterrupt:

            print("\nOperation interrupted.")

        except Exception as error:

            print(f"\nError: {error}")


if __name__ == "__main__":
    main()