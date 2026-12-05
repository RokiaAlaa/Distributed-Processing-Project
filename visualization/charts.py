import os
import pandas as pd
import matplotlib.pyplot as plt


def plot_execution_time(df, problem):
    data = df[df["problem"] == problem].copy()

    size_column = (
        "dataset_size" if "dataset_size" in data.columns
        else "n_simulations"
    )

    summary = (
        data.groupby([size_column, "mode"])["execution_time_seconds"]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    for mode in summary["mode"].unique():
        mode_data = summary[summary["mode"] == mode]
        ax.plot(
            mode_data[size_column],
            mode_data["execution_time_seconds"],
            marker="o",
            label=mode
        )

    ax.set_title(f"{problem} - Execution Time vs Dataset Size")
    ax.set_xlabel("Dataset Size")
    ax.set_ylabel("Average Execution Time (seconds)")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()

    return fig


def plot_speedup_efficiency(df, problem):
    data = df[df["problem"] == problem].copy()

    if data.empty:
        raise ValueError(f"No data found for {problem}")

    if "dataset_size" in data.columns:
        size_column = "dataset_size"
    elif "n_simulations" in data.columns:
        size_column = "n_simulations"
    else:
        raise ValueError("Dataset size column not found")

    summary = (
        data.groupby([size_column, "mode"])[
            ["speedup", "efficiency"]
        ]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    for mode in summary["mode"].unique():

        if mode.lower() == "sequential":
            continue

        mode_data = summary[
            summary["mode"] == mode
        ].sort_values(by=size_column)

        ax.plot(
            mode_data[size_column],
            mode_data["speedup"],
            marker="o",
            linestyle="-",
            label=f"{mode} Speedup"
        )

        ax.plot(
            mode_data[size_column],
            mode_data["efficiency"],
            marker="s",
            linestyle="--",
            label=f"{mode} Efficiency"
        )

    ax.set_title(
        f"{problem} - Speedup and Efficiency vs Dataset Size"
    )
    ax.set_xlabel("Dataset Size")
    ax.set_ylabel("Value")
    ax.legend()
    ax.grid(True)

    fig.tight_layout()

    return fig


def plot_chunk_size_effect(df, problem):
    data = df[df["problem"] == problem].copy()

    summary = (
        data.groupby(["mode", "chunk_size"])["execution_time_seconds"]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    for mode in summary["mode"].unique():
        mode_data = summary[summary["mode"] == mode]

        ax.plot(
            mode_data["chunk_size"],
            mode_data["execution_time_seconds"],
            marker="o",
            label=mode
        )

    ax.set_title(f"{problem} - Chunk Size Effect")
    ax.set_xlabel("Chunk Size")
    ax.set_ylabel("Average Execution Time (seconds)")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()

    return fig


def plot_worker_timeline(records, problem):
    data = pd.DataFrame(records)

    data = data[data["problem"] == problem].copy()

    if data.empty:
        raise ValueError(f"No records found for {problem}")

    # Select multiprocessing mode
    data = data[data["mode"] == "multiprocessing"].copy()

    if data.empty:
        raise ValueError("No multiprocessing records found")

    # Select first repeat
    if "repeat" in data.columns:
        data = data[data["repeat"] == data["repeat"].min()]

    # Select largest dataset
    size_column = (
        "dataset_size" if "dataset_size" in data.columns
        else "n_simulations"
    )

    if size_column in data.columns:
        data = data[data[size_column] == data[size_column].max()]

    # Calculate elapsed time
    first_start = data["start_time"].min()

    data["elapsed_start"] = data["start_time"] - first_start
    data["duration"] = data["end_time"] - data["start_time"]

    data = data[data["duration"] > 0]

    fig, ax = plt.subplots(figsize=(12, 6))

    workers = sorted(data["worker_id"].unique())

    for worker in workers:
        worker_data = data[data["worker_id"] == worker]

        ax.barh(
            worker,
            worker_data["duration"],
            left=worker_data["elapsed_start"],
            height=0.6,
            label=f"Worker {worker}"
        )

    ax.set_yticks(workers)
    ax.set_yticklabels([f"Worker {w}" for w in workers])

    ax.set_title(f"{problem} - Worker Timeline (Multiprocessing)")
    ax.set_xlabel("Elapsed Time (seconds)")
    ax.set_ylabel("Worker ID")
    ax.grid(True, axis="x")

    fig.tight_layout()

    return fig

def save_all_charts():
    os.makedirs("results/charts", exist_ok=True)

    # Load K-Means data
    kmeans = pd.read_csv(
        "results/csv/kmeans_dataset_size_results.csv"
    )
    kmeans_summary = pd.read_csv(
        "results/csv/kmeans_dataset_size_summary.csv"
    )

    # Load Monte Carlo data
    montecarlo = pd.read_csv(
        "results/csv/montecarlo_results.csv"
    )
    montecarlo_summary = pd.read_csv(
        "results/csv/montecarlo_summary.csv"
    )

    # Chunk size data contains both problems
    chunks = pd.read_csv(
        "results/csv/chunk_size_results.csv"
    )

    # Task records
    kmeans_records = pd.read_csv(
        "results/csv/kmeans_dataset_size_task_records.csv"
    )
    montecarlo_records = pd.read_csv(
        "results/csv/montecarlo_task_records.csv"
    )

    charts = [
        (plot_execution_time(kmeans, "K-Means"),
         "kmeans_execution_time.png"),

        (plot_speedup_efficiency(kmeans_summary, "K-Means"),
         "kmeans_speedup_efficiency.png"),

        (plot_chunk_size_effect(chunks, "K-Means"),
         "kmeans_chunk_size.png"),

        (plot_worker_timeline(kmeans_records.to_dict("records"), "K-Means"),
         "kmeans_worker_timeline.png"),

        (plot_execution_time(montecarlo, "Monte Carlo"),
         "monte_carlo_execution_time.png"),

        (plot_speedup_efficiency(montecarlo_summary, "Monte Carlo"),
         "monte_carlo_speedup_efficiency.png"),

        (plot_chunk_size_effect(chunks, "Monte Carlo"),
         "monte_carlo_chunk_size.png"),

        (plot_worker_timeline(
            montecarlo_records.to_dict("records"), "Monte Carlo"
        ),
         "monte_carlo_worker_timeline.png")
    ]

    for fig, filename in charts:
        fig.savefig(
            os.path.join("results/charts", filename),
            dpi=300,
            bbox_inches="tight"
        )
        plt.close(fig)
        print(f"Saved: {filename}")

    print("\nAll 8 charts generated successfully!")