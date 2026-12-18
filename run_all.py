"""One command that rebuilds everything:

    python run_all.py

1. runs the test suite           -> results/test_report.txt
2. runs every experiment         -> results/*.csv, figures/*.png
3. draws the circuit diagrams    -> figures/circuits/
4. builds the technical report   -> report/CS420_Grover_Search_Report.docx
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(args, log=None):
    print(f"\n=== {' '.join(args)}")
    proc = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=log is not None, text=True)
    if log is not None:
        log.parent.mkdir(exist_ok=True)
        log.write_text(proc.stdout + proc.stderr)
        print(proc.stdout[-1500:])
    if proc.returncode != 0:
        print(proc.stderr[-3000:] if log is not None else "")
        sys.exit(f"step failed: {' '.join(args)}")


if __name__ == "__main__":
    run(["-m", "pytest", "-q"], log=ROOT / "results" / "test_report.txt")
    run(["scripts/run_experiments.py"])
    run(["scripts/draw_circuits.py"])
    run(["scripts/make_report.py"])
    print("\nAll done. Report: report/CS420_Grover_Search_Report.docx   Demo: streamlit run app.py")
