"""Reproduce the whole project: python src/run_all.py"""
import subprocess, sys, time
from pathlib import Path
SRC = Path(__file__).parent
for script, what in [("make_data.py", "generate the Olist-schema tables + campaign"),
                     ("features.py", "SQL feature build + RFM segmentation"),
                     ("uplift.py", "four uplift learners vs oracle"),
                     ("ab_test.py", "power, peeking, CUPED")]:
    print(f"\n{'=' * 72}\n>>> {script} — {what}\n{'=' * 72}")
    t0 = time.time()
    if subprocess.run([sys.executable, script], cwd=SRC).returncode:
        sys.exit(f"FAILED at {script}")
    print(f"--- {time.time() - t0:.1f}s")
