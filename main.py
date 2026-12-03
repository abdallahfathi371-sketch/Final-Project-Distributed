
#!/usr/bin/env python3
"""
Distributed Processing Project
Complete CLI Experiment Runner - No GUI Required
"""

import sys
import subprocess
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent


# =========================
# Input Helpers
# =========================

def ask(prompt, default):
    value = input(f"{prompt} [{default}]: ").strip()
    return value if value else str(default)


def ask_positive_int(prompt, default):
    while True:
        try:
            value = int(ask(prompt, default))
            if value > 0:
                return value
            print("Enter a number greater than zero.")
        except ValueError:
            print("Please enter a valid integer.")


def ask_csv_ints(prompt, default):
    while True:
        value = ask(prompt, default)
        try:
            numbers = [int(x.strip()) for x in value.split(",")]
            if numbers and all(x > 0 for x in numbers):
                return ",".join(map(str, numbers))
            print("All values must be positive integers.")
        except ValueError:
            print("Example: 10000,100000,1000000")


def ask_scheduling():
    while True:
        value = ask("Scheduling (static/dynamic)", "dynamic").lower()
        if value in ("static", "dynamic"):
            return value
        print("Choose static or dynamic.")


# =========================
# Dependency Check
# =========================

def check_dependencies():
    packages = {
        "numpy": "numpy",
        "pandas": "pandas",
        "matplotlib": "matplotlib",
        "dask": "dask",
        "distributed": "distributed",
        "psutil": "psutil",
        "networkx": "networkx",
        "sklearn": "scikit-learn",
        "pytest": "pytest",
    }

    missing = []

    print("\nChecking project dependencies...\n")

    for module, package in packages.items():
        if importlib.util.find_spec(module) is None:
            print(f"[MISSING] {package}")
            missing.append(package)
        else:
            print(f"[OK] {package}")

    if missing:
        print("\nSome dependencies are missing.")
        print("Run this command inside your activated environment:")
        print("python -m pip install -r requirements.txt")
        return False

    print("\nAll required dependencies are installed.")
    return True


# =========================
# Run Script
# =========================

def run_script(filename, args=None):
    path = ROOT / filename

    if not path.exists():
        print(f"\n[ERROR] Cannot find {filename}")
        return False

    command = [sys.executable, str(path)]
    if args:
        command.extend(args)

    print("\n" + "=" * 65)
    print(f"RUNNING: {filename}")
    print("=" * 65)

    try:
        result = subprocess.run(command, cwd=ROOT)
        if result.returncode == 0:
            print(f"\n[PASS] {filename}")
            return True

        print(f"\n[FAIL] {filename} | Exit code: {result.returncode}")
        return False

    except KeyboardInterrupt:
        print("\nExperiment interrupted by user.")
        return False


# =========================
# 1. Unit Tests
# =========================

def unit_tests():
    return run_script("run_tests.py")


# =========================
# 2. K-Means
# =========================

def kmeans_experiment():
    print("\n========== K-MEANS CONFIGURATION ==========")

    sizes = ask_csv_ints(
        "Dataset sizes",
        "10000,100000,1000000"
    )

    k_values = ask_csv_ints(
        "K values",
        "2,4,6"
    )

    workers = ask_positive_int("Number of workers", 4)
    chunk = ask_positive_int("Chunk size", 10000)
    repeats = ask_positive_int("Number of repetitions", 3)
    seed = ask_positive_int("Random seed", 42)
    scheduling = ask_scheduling()

    args = [
        "--sizes", sizes,
        "--k-values", k_values,
        "--workers", str(workers),
        "--chunk-size", str(chunk),
        "--repeats", str(repeats),
        "--seed", str(seed),
        "--scheduling", scheduling
    ]

    return run_script("run_kmeans_k_sweep.py", args)


# =========================
# 3. Graph Processing
# =========================

def graph_experiment():
    print("\n========== GRAPH CONFIGURATION ==========")

    nodes = ask_positive_int("Number of graph nodes", 1000)
    degree = ask_positive_int("Average node degree", 8)

    workers = ask_csv_ints(
        "Worker counts to compare",
        "1,2,4"
    )

    chunk = ask_positive_int("Reference chunk size", 100)
    chunk_sizes = ask_csv_ints(
        "Chunk sizes to compare",
        "10,25,50"
    )

    repeats = ask_positive_int("Number of repetitions", 3)
    seed = ask_positive_int("Random seed", 42)
    scheduling = ask_scheduling()

    args = [
        "--nodes", str(nodes),
        "--degree", str(degree),
        "--worker-counts", workers,
        "--chunk", str(chunk),
        "--chunk-sizes", chunk_sizes,
        "--repeats", str(repeats),
        "--seed", str(seed),
        "--scheduling", scheduling
    ]

    return run_script("run_graph_benchmark.py", args)


# =========================
# 4. Graph Density Study
# =========================

def graph_density_experiment():
    print("\n========== GRAPH DENSITY CONFIGURATION ==========")

    nodes = ask_positive_int("Number of graph nodes", 1000)

    degrees = ask_csv_ints(
        "Average degrees to compare",
        "4,8,16"
    )

    workers = ask_positive_int("Number of workers", 2)
    chunk = ask_positive_int("Chunk size", 100)
    repeats = ask_positive_int("Number of repetitions", 3)
    seed = ask_positive_int("Random seed", 42)
    scheduling = ask_scheduling()

    args = [
        "--nodes", str(nodes),
        "--degrees", degrees,
        "--workers", str(workers),
        "--chunk", str(chunk),
        "--repeats", str(repeats),
        "--seed", str(seed),
        "--scheduling", scheduling
    ]

    return run_script("run_graph_density_study.py", args)


# =========================
# 5. Portfolio Monte Carlo
# =========================

def portfolio_experiment():
    print("\n========== PORTFOLIO MONTE CARLO CONFIGURATION ==========")

    sizes = ask_csv_ints(
        "Number of simulations",
        "100000,1000000,10000000"
    )

    workers = ask_csv_ints(
        "Worker counts to compare",
        "1,2,4"
    )

    chunk = ask_positive_int("Chunk size", 100000)
    repeats = ask_positive_int("Number of repetitions", 3)
    seed = ask_positive_int("Random seed", 42)
    scheduling = ask_scheduling()

    args = [
        "--sizes", sizes,
        "--workers", workers,
        "--chunk-size", str(chunk),
        "--repeats", str(repeats),
        "--seed", str(seed),
        "--scheduling", scheduling
    ]

    return run_script("run_portfolio_benchmark.py", args)


# =========================
# 6. Fault Tolerance
# =========================

def fault_tolerance():
    print("\n========== FAULT TOLERANCE TEST ==========")

    if not check_dependencies():
        return False

    try:
        from advanced.fault_tolerance import run_fault_tolerance
        run_fault_tolerance()
        return True

    except Exception as error:
        print("\n[FAIL] Fault Tolerance")
        print("Error:", repr(error))
        return False


# =========================
# 7. Interactive Menu
# =========================

def interactive_experiments():
    if not check_dependencies():
        return False

    try:
        from interactive_menu import main
        main()
        return True
    except Exception as error:
        print("\n[FAIL] Interactive Menu")
        print("Error:", repr(error))
        return False


# =========================
# 8. Run All
# =========================

def run_all():
    print("\nThis will run all project experiments.")
    print("Large datasets may take a long time.")

    confirm = input("Continue? (y/n): ").strip().lower()
    if confirm != "y":
        return

    results = []

    experiments = [
        ("Unit Tests", unit_tests),
        ("K-Means", kmeans_experiment),
        ("Graph Processing", graph_experiment),
        ("Graph Density", graph_density_experiment),
        ("Portfolio Monte Carlo", portfolio_experiment),
        ("Fault Tolerance", fault_tolerance),
    ]

    for name, function in experiments:
        print(f"\n\n########## {name} ##########")
        try:
            result = function()
        except Exception as error:
            print(f"[ERROR] {name}: {error}")
            result = False

        results.append((name, result))

    print("\n" + "=" * 65)
    print("              COMPLETE EXPERIMENT SUMMARY")
    print("=" * 65)

    for name, result in results:
        print(f"{name:<35} {'PASS' if result else 'FAIL'}")

    print("=" * 65)


# =========================
# Main Menu
# =========================

def show_menu():
    print("\n" + "=" * 65)
    print("       DISTRIBUTED PROCESSING PROJECT")
    print("                  CLI TEST SYSTEM")
    print("=" * 65)

    print("1. Unit Tests")
    print("2. K-Means Experiments")
    print("3. Graph Processing Benchmark")
    print("4. Graph Density Study")
    print("5. Portfolio Monte Carlo Benchmark")
    print("6. Fault Tolerance Demo")
    print("7. Check Dependencies")
    print("8. Interactive Experiment Menu")
    print("9. Run ALL Experiments")
    print("0. Exit")

    print("=" * 65)


def main():
    while True:
        show_menu()
        choice = input("\nChoose an option: ").strip()

        if choice == "0":
            print("\nExiting project. Goodbye!")
            break

        if choice == "7":
            check_dependencies()
        elif choice == "1":
            if check_dependencies():
                unit_tests()
        elif choice == "2":
            if check_dependencies():
                kmeans_experiment()
        elif choice == "3":
            if check_dependencies():
                graph_experiment()
        elif choice == "4":
            if check_dependencies():
                graph_density_experiment()
        elif choice == "5":
            if check_dependencies():
                portfolio_experiment()
        elif choice == "6":
            fault_tolerance()
        elif choice == "8":
            interactive_experiments()
        elif choice == "9":
            if check_dependencies():
                run_all()
        else:
            print("\nInvalid choice. Select a number from 0 to 9.")

        input("\nPress Enter to return to the main menu...")


if __name__ == "__main__":
    main()
