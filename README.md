# Distributed Processing Project

A Python desktop application that solves two large problems, **K-Means clustering** and **Monte Carlo portfolio risk simulation**, in three execution modes and compares their performance:

| Mode | How it runs |
|---|---|
| Sequential | One process. The reference result. |
| Multi-core | Python multiprocessing: chunks run on several processes. |
| Distributed | Dask Distributed on a `LocalCluster`. |

## Requirements

- Python 3 (developed on Windows with Python 3.13)
- Packages listed in `requirements.txt` (the GUI uses PyQt6)

## Installation

```bash
git clone https://github.com/RokiaAlaa/Distributed-Processing-Project.git
cd Distributed-Processing-Project
python -m venv venv
venv\Scripts\activate        # Windows  (Linux/Mac: source venv/bin/activate)
python -m pip install -r requirements.txt
```

## Run the application

From the project root:

```bash
python main.py
```

On Windows, any script that uses multiprocessing or Dask must start under `if __name__ == "__main__":`.

## Using the application

### 1. Configure & Run

- Choose the problem: **K-Means** or **Monte Carlo**.
- K-Means: dataset size and K, using synthetic data or a loaded CSV.
- Monte Carlo: number of simulations, number of assets and confidence level.
- Choose the mode, number of workers, chunk size, scheduling (static or dynamic), repetitions and random seed.
- Press **Start**. **Stop** cancels the experiment. A task that is already running finishes first, and K-Means multi-core stops between iterations.

CSV files for K-Means must contain numeric columns only, one point per row. A header row is optional. Every column is treated as a feature.

### 2. Live Monitor

- Progress, current mode, active workers, completed and failed/retried tasks.
- CPU usage, system RAM, application RAM (current and peak) and elapsed time.
- **Run failure scenario**: kills one Dask worker during a run, shows detection and recovery, and checks the result. It needs at least 2 workers, uses dynamic scheduling and cannot be stopped.

### 3. Results

- Charts: execution time, speedup and efficiency, chunk size effect and worker timeline.
- The first three charts are read from the experiment CSV files in `results/csv/`. Press **Reload** after running new experiments.
- The worker timeline shows the run selected in the history table.
- The history is kept between sessions in `results/gui_history.jsonl` (not committed to Git).
- **Export CSV** saves the history table.

## Run the experiments

Close heavy programs first. These runs take a long time and overwrite the existing files in `results/csv/`.

```bash
python -c "from experiments.experiments import *; run_kmeans_size_experiments(); run_kmeans_k_experiments(); run_montecarlo_size_experiments(); run_chunk_size_experiments()"
python -c "from visualization.charts import save_all_charts; save_all_charts()"
```

The charts are saved in `results/charts/`.

### Scheduling and load balancing

```bash
python run_person4.py
```

### Fault tolerance (without the GUI)

```bash
python -m fault_tolerance.fault_tolerance
```

### Monte Carlo accuracy study

```bash
python experiments/montecarlo_accuracy.py --repeats 10
```

Results are saved in `results/csv/montecarlo_accuracy.csv`.

## Run the tests

```bash
python -m pytest tests -v
```

## Project structure

| Path | Contents |
|---|---|
| `main.py` | Application entry point |
| `core/` | K-Means, Monte Carlo, runners, Dask runner |
| `gui/` | The three screens and `backend.py`, which connects them to the runners |
| `monitoring/` | CPU, RAM, workers and task monitoring |
| `scheduling/` | Static/dynamic scheduling and load balancing |
| `fault_tolerance/` | Dask worker failure and recovery |
| `experiments/` | Experiment runner, metrics and accuracy study |
| `visualization/` | The four charts |
| `tests/` | Correctness tests |
| `results/` | Experiment CSV files and chart images |

## Monte Carlo design notes

- Each chunk uses its own random stream from `SeedSequence(seed, spawn_key=(chunk_id,))` (the same as `spawn()`), so results do not depend on the number of workers.
- Chunks return their raw portfolio returns. VaR and the worst-case value are computed from the percentile of all results in the main process.
- VaR and worst-case are reported as positive losses.

## Performance notes

- For small problems the parallel modes can be slower than sequential, because starting workers and moving data costs more than the computation saved.
- Very small chunk sizes create many tasks and make the parallel modes much slower.
