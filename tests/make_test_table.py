"""Person 7: run the whole test suite and write the test-results table.

    python tests/make_test_table.py

Creates docs/test_results.md (for the report) and docs/test_results.csv.
Run it from the project root, after all branches are merged into main.
"""
import csv
import os
import platform
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import OrderedDict
from datetime import date

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
XML = os.path.join(ROOT, "docs", "junit.xml")

# file -> (owner, what it checks)
INFO = OrderedDict([
    ("test_kmeans_correctness", ("P1", "Manual K-Means vs scikit-learn")),
    ("test_montecarlo_correctness", ("P3", "Monte Carlo statistics, uneven chunks, VaR/worst case")),
    ("test_random_streams", ("P3", "Independent random stream per chunk")),
    ("test_scheduling", ("P4", "Static / dynamic scheduling and load balancing")),
    ("test_execution_callbacks", ("P1/P2", "Progress, task callbacks and Stop")),
    ("test_fault_tolerance", ("P5", "Dask worker failure and recovery")),
    ("test_execution_modes", ("P7", "All three modes give the same results")),
    ("test_chunk_handling", ("P7", "Uneven chunks, 1 worker, more workers than chunks, min/max sizes")),
])


def main():
    os.makedirs(os.path.dirname(XML), exist_ok=True)
    subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:warnings",
                    "--junitxml", XML], cwd=ROOT)
    suite = ET.parse(XML).getroot()
    stats = OrderedDict((k, {"owner": v[0], "what": v[1], "passed": 0,
                             "failed": 0, "skipped": 0, "time": 0.0})
                        for k, v in INFO.items())
    for case in suite.iter("testcase"):
        name = case.get("classname", "").split(".")[-1]
        s = stats.setdefault(name, {"owner": "?", "what": "", "passed": 0,
                                    "failed": 0, "skipped": 0, "time": 0.0})
        s["time"] += float(case.get("time", 0))
        if case.find("failure") is not None or case.find("error") is not None:
            s["failed"] += 1
        elif case.find("skipped") is not None:
            s["skipped"] += 1
        else:
            s["passed"] += 1

    rows = [(f + ".py", s["owner"], s["what"], s["passed"] + s["failed"] + s["skipped"],
             s["passed"], s["failed"], s["skipped"], "%.1f" % s["time"],
             "PASS" if s["failed"] == 0 else "FAIL")
            for f, s in stats.items() if s["passed"] + s["failed"] + s["skipped"]]
    head = ("Test file", "Owner", "What it checks", "Tests", "Passed",
            "Failed", "Skipped", "Time (s)", "Result")

    with open(os.path.join(ROOT, "docs", "test_results.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)

    total = [sum(r[i] for r in rows) for i in (3, 4, 5, 6)]
    with open(os.path.join(ROOT, "docs", "test_results.md"), "w", encoding="utf-8") as f:
        f.write("# Test results\n\n")
        f.write("Date: %s | Python %s | %s | pytest\n\n" % (
            date.today().isoformat(), platform.python_version(), platform.platform()))
        f.write("| " + " | ".join(head) + " |\n")
        f.write("|" + "---|" * len(head) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(x) for x in r) + " |\n")
        f.write("| **Total** | | | **%d** | **%d** | **%d** | **%d** | | **%s** |\n" % (
            total[0], total[1], total[2], total[3], "PASS" if total[2] == 0 else "FAIL"))
    print("\nWrote docs/test_results.md and docs/test_results.csv")
    print("Total: %d tests, %d passed, %d failed" % (total[0], total[1], total[2]))
    return 1 if total[2] else 0


if __name__ == "__main__":
    sys.exit(main())
