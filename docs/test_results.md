# Test results

Date: 2026-12-07 | Python 3.12.3 | Windows-11-10.0.26200-SP0 | pytest

| Test file | Owner | What it checks | Tests | Passed | Failed | Skipped | Time (s) | Result |
|---|---|---|---|---|---|---|---|---|
| test_montecarlo_correctness.py | P3 | Monte Carlo statistics, uneven chunks, VaR/worst case | 11 | 11 | 0 | 0 | 1.3 | PASS |
| test_random_streams.py | P3 | Independent random stream per chunk | 7 | 7 | 0 | 0 | 0.1 | PASS |
| test_scheduling.py | P4 | Static / dynamic scheduling and load balancing | 23 | 23 | 0 | 0 | 11.9 | PASS |
| test_execution_callbacks.py | P1/P2 | Progress, task callbacks and Stop | 13 | 13 | 0 | 0 | 6.3 | PASS |
| test_fault_tolerance.py | P5 | Dask worker failure and recovery | 14 | 14 | 0 | 0 | 30.7 | PASS |
| test_execution_modes.py | P7 | All three modes give the same results | 16 | 16 | 0 | 0 | 11.7 | PASS |
| test_chunk_handling.py | P7 | Uneven chunks, 1 worker, more workers than chunks, min/max sizes | 36 | 36 | 0 | 0 | 19.4 | PASS |
| **Total** | | | **120** | **120** | **0** | **0** | | **PASS** |
