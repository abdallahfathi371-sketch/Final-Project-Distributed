
import time
import psutil
import os


class PerformanceMonitor:

    def __init__(self):

        # Store monitoring records.
        self.records = []

        # Record the starting time.
        self.start_time = time.perf_counter()

    def record(self, active_workers=0,
               completed_tasks=0, failed_tasks=0):

        # Measure CPU usage.
        cpu_usage = psutil.cpu_percent(interval=0.2)

        # Measure RAM usage in percentage.
        ram_usage = psutil.virtual_memory().percent

        # Measure RAM usage in MB.
        ram_used = (
            psutil.virtual_memory().used / (1024 * 1024)
        )

        # Calculate elapsed execution time.
        elapsed_time = time.perf_counter() - self.start_time

        # Save the current monitoring information.
        record = {
            "timestamp": time.time(),
            "elapsed_time": elapsed_time,
            "cpu_usage": cpu_usage,
            "ram_usage": ram_usage,
            "ram_used_mb": ram_used,
            "active_workers": active_workers,
            "completed_tasks": completed_tasks,
            "failed_tasks": failed_tasks
        }

        self.records.append(record)

        return record

    def get_summary(self):

        if not self.records:
            return {}

        # Calculate average CPU usage.
        average_cpu = sum(
            record["cpu_usage"] for record in self.records
        ) / len(self.records)

        # Calculate average RAM usage.
        average_ram = sum(
            record["ram_usage"] for record in self.records
        ) / len(self.records)

        # Find peak RAM usage.
        peak_ram = max(
            record["ram_used_mb"] for record in self.records
        )

        return {
            "average_cpu": average_cpu,
            "average_ram": average_ram,
            "peak_ram_mb": peak_ram,
            "monitoring_samples": len(self.records)
        }

    def save_report(self, filename="results/monitoring_report.csv"):

        import csv

        # Create the results directory if it does not exist.
        os.makedirs(os.path.dirname(filename), exist_ok=True)

        if not self.records:
            return

        # Save monitoring data as a CSV file.
        with open(filename, "w", newline="") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=self.records[0].keys()
            )

            writer.writeheader()
            writer.writerows(self.records)


# Test Performance Monitoring.
if __name__ == "__main__":

    monitor = PerformanceMonitor()

    print("\n===== PERFORMANCE MONITORING =====")

    # Simulate monitoring several execution stages.
    for completed in range(1, 6):

        time.sleep(1)

        record = monitor.record(
            active_workers=3,
            completed_tasks=completed,
            failed_tasks=0
        )

        print("\nMonitoring Sample:", completed)

        print("CPU Usage:", record["cpu_usage"], "%")

        print("RAM Usage:", record["ram_usage"], "%")

        print("RAM Used:", round(record["ram_used_mb"], 2), "MB")

        print("Active Workers:", record["active_workers"])

        print("Completed Tasks:", record["completed_tasks"])

    # Print final monitoring summary.
    summary = monitor.get_summary()

    print("\n===== MONITORING SUMMARY =====")

    for key, value in summary.items():
        print(key, ":", round(value, 2))

    # Export monitoring records.
    monitor.save_report()

    print("\nMonitoring report saved successfully.")
