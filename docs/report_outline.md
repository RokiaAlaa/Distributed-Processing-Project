# Final report outline (max 15 pages, appendices excluded)

Deadline for member sections: **day 8**. Every member: about half a page plus results.

| Section | Owner | Pages | Source of content |
|---|---|---|---|
| Cover page (title, team, course, date) | P7 | 0.5 | - |
| 1. Introduction: problems, goals, three modes | P7 | 1 | Plan sections 1 and 8 |
| 2. System design: component diagram, folder structure, shared interfaces | P7 + P1 | 1.5 | Plan sections 2 and 6 |
| 3. K-Means module, Sequential and Multi-core runners | P1 | 1 | `core/kmeans.py`, `core/execution.py` |
| 4. Monte Carlo module, random streams, memory cost at 10M | P3 | 1 | `core/montecarlo.py`, accuracy table |
| 5. Dask distributed mode | P5 | 1 | `core/dask_runner.py` |
| 6. Fault tolerance: scenario, what was recovered, limits | P5 | 1 | `fault_tolerance/`, saved evidence |
| 7. Monitoring, scheduling, load balancing (before/after) | P4 | 1.5 | `run_person4.py` output |
| 8. GUI: three screens and user flow | P2 | 1 | Screenshots |
| 9. Experimental setup: machine, versions, parameters | P7 | 0.5 | Fill in below |
| 10. Results: four charts per problem, speedup/efficiency, chunk size, RAM | P6 | 2 | `results/csv`, `results/charts` |
| 11. Multi-core vs Distributed: scalability, communication overhead | P7 + P6 | 1 | CSV files |
| 12. Testing: test plan, table, what was verified | P7 | 1 | `docs/test_results.md` |
| 13. Conclusion and limitations | P7 | 0.5 | - |
| Appendices: API guide, test details, extra charts | all | - | - |

## Experimental setup (section 9): fill in on the machine used for the final runs
- CPU model / physical cores / logical cores: ...
- RAM: ...
- OS: Windows ...
- Python version: 3.13 (from README) - confirm with `python --version`
- Package versions: run `python -m pip freeze` (numpy, pandas, dask, distributed, scikit-learn, PyQt6)
- Parameters: K-Means 10,000 / 100,000 / 1,000,000 points, K in {...}; Monte Carlo 100,000 / 1,000,000 / 10,000,000 simulations; workers {...}; chunk sizes {100, 1,000, 10,000, 50,000}; every run repeated 3 times (average); seed 42.
- Dask: LocalCluster, one thread per worker, one process per worker.

## Testing section: what to write
1. Test plan: three groups: correctness (P1, P3), modes and chunks (P7), scheduling and fault tolerance (P4, P5).
2. Table: copy `docs/test_results.md` (regenerate on the final machine with `python tests/make_test_table.py`).
3. Two or three sentences each on: same result in all modes; uneven chunks and no lost simulation; one worker / more workers than chunks; recovery validated after finishing.
4. Manual checks (add what you tested yourself): GUI stays responsive during a long run; Stop works; CSV export opens in Excel; failure scenario with Live Monitor.
