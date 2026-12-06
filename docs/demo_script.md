# Live demo script (about 10 minutes)

**Before the demo (30 min earlier)**
- Close heavy programs (browser tabs, games). Plug in the laptop.
- `venv\Scripts\activate` then `python -m pytest tests -q -m "not slow"` -> must be all green.
- Open the app once (`python main.py`) to be sure it starts, then close it.
- Keep `results/csv/` and `results/charts/` filled (run the experiments the day before, they take long).
- Have a backup: screenshots of the four charts + a short screen recording.

| # | Time | Who | What to do / say | If it goes wrong |
|---|------|-----|------------------|------------------|
| 1 | 0:00 | P1 | One sentence on the problem: two big problems (K-Means, Monte Carlo), three modes (Sequential, Multi-core, Distributed/Dask). Show the folder structure for 20 s. | - |
| 2 | 0:45 | P2 | `python main.py`. **Configure & Run**: choose **K-Means**, 100,000 points, K=3. Mode: Sequential. Press Start. | Use 10,000 points. |
| 3 | 1:30 | P4 | Switch to **Live Monitor**: progress, CPU, RAM, active workers, elapsed time. | Say what each number means; results still arrive. |
| 4 | 2:30 | P1/P2 | Same K-Means, mode **Multi-core**, 4 workers, dynamic. Show same centers/inertia as Sequential. | - |
| 5 | 3:30 | P5 | Same K-Means, mode **Distributed (Dask)**, 4 workers. Say: same initial centers in all modes -> same result. | Reduce to 2 workers. |
| 6 | 4:30 | P3 | Select **Monte Carlo**: 1,000,000 simulations, 3 assets, 95%. Run all three modes. Point to mean return, loss probability, VaR, worst case: identical in all modes (one random stream per chunk). | Use 100,000 simulations. |
| 7 | 6:00 | P4 | Scheduling: run the same problem with **static** then **dynamic**. Mention `run_person4.py` (uneven chunks) shows the difference and load balancing. | Show saved comparison table. |
| 8 | 7:00 | P5 | **Fault tolerance**: Live Monitor -> **Run failure scenario** (needs >= 2 workers). One Dask worker is killed; show the failure event, the retried tasks and "recovered" **only after** the result is checked. Do this for K-Means and Monte Carlo. | CLI: `python -m fault_tolerance.fault_tolerance` or show the saved evidence. |
| 9 | 8:30 | P6 | **Results**: the four charts (execution time, speedup/efficiency, chunk size, worker timeline), history table, **Export CSV**. | Open the PNG files in `results/charts/`. |
| 10 | 9:30 | P7 | Test table: 119 tests, all pass. Show `docs/test_results.md`. Close with the conclusion: parallel modes pay off only for large problems (startup cost > gain for small ones). | - |

**Key sentences to remember**
- Speedup = Sequential time / Parallel time. Efficiency = Speedup / workers.
- For small problems the parallel modes can be slower: starting workers and moving data costs more than the work saved.
- Very small chunks create many tasks -> overhead.
- Recovery is claimed only after the computation finishes and the result is validated against the failure-free run.

**Rehearsal plan:** two full run-throughs with a stopwatch, one on the machine that will be used for the demo. Each person knows their own step number and the fallback in the last column.
