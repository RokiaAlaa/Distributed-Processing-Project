# Distributed Processing Project

Python desktop application that solves two large problems — **K-Means clustering**
and **Monte Carlo portfolio risk simulation** — in three execution modes:
Sequential, Multi-core (multiprocessing) and Distributed (Dask).

## Installation
```bash
git clone https://github.com/RokiaAlaa/Distributed-Processing-Project.git
cd Distributed-Processing-Project
python -m venv venv
venv\Scripts\activate        # Windows  (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
```

## Run the application
```bash
python main.py
```
(On Windows, scripts using multiprocessing/Dask must run under `if __name__ == "__main__":`.)

## Run the tests
```bash
python -m pytest tests -v
```

## Monte Carlo accuracy study
```bash
python experiments/montecarlo_accuracy.py --repeats 10
```
Results are saved in `results/csv/montecarlo_accuracy.csv`.

## Project structure
- `core/` – computation (K-Means, Monte Carlo, runners, Dask runner)
- `gui/` – the three screens (Configure & Run, Live Monitor, Results)
- `monitoring/` – CPU, RAM, workers, tasks
- `scheduling/` – static/dynamic scheduling, load balancing
- `fault_tolerance/` – Dask worker failure and recovery
- `experiments/` – experiment runner, metrics, accuracy study
- `visualization/` – the four charts
- `tests/` – correctness tests

## Monte Carlo design notes
- Each chunk uses its own random stream from `SeedSequence(seed, spawn_key=(chunk_id,))`
  (same as `spawn()`), so results do not depend on the number of workers.
- Chunks return their raw portfolio returns; VaR and worst-case are computed
  from the percentile of all results in the main process.
- VaR and worst-case are reported as positive losses.