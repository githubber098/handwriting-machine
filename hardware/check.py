"""Builds every model in models.py and runs the cad skill's FDM print check on each. One line per part.
Run from hardware/ (after `cad server start`): PYTHONPATH=. cad run check.py
"""
import subprocess

import models

ARGS = ["--process", "printing", "--technology", "fdm", "--material", "pla", "--build-volume", "256x256x256"]

if __name__ == "__main__":
    for m in models.ALL:
        h = m()
        r = subprocess.run(["cad", "model", "dfm", h.id, *ARGS], capture_output=True, text=True)
        lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
        print(f"{h.name:18} exit {r.returncode}: {lines[-1] if lines else r.stderr.strip()[-200:]}")
