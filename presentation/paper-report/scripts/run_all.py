"""Regenerate all SVG + 300-DPI PNG schematics and scientific charts
for the CS2203 Overleaf LaTeX paper.

Usage (from repository root):
    uv run python presentation/paper-report/scripts/run_all.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
SCRIPTS = [
    "make_fig1_architecture.py",
    "make_fig2_protocol.py",
    "make_fig3_forest_ci.py",
    "make_fig4_diagnostics.py",
    "make_fig5_efficiency.py",
]


def main() -> int:
    for script in SCRIPTS:
        script_path = SCRIPTS_DIR / script
        print(f"--- Running {script} ---")
        res = subprocess.run([sys.executable, str(script_path)], check=False)
        if res.returncode != 0:
            print(f"[FAIL] {script} exited with code {res.returncode}")
            return res.returncode
    print("\nAll SVG and 300-DPI PNG figures generated successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
