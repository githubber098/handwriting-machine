"""The check gate. Run it after every change, from hardware/ (after `cad server start`):
    PYTHONPATH=. cad run check.py
1. Screw lengths (parts.screw_checks).
2. BOM.csv against the CAD: every printed phase row has the right part count, and every fastener row holds what the
   build uses plus at least one spare (parts.FASTENERS).
3. The cad skill's FDM print check on each part: one line per part.
It ends with "CHECK PASSED" or "CHECK FAILED". The clash check is assembly.py; the slicer check is slicer/phases.py.
"""
import csv
import subprocess
from pathlib import Path

import parts as p

ARGS = ["--process", "printing", "--technology", "fdm", "--material", "pla", "--build-volume", "256x256x256"]
BOM = Path(__file__).resolve().parent.parent / "BOM.csv"


def bom_errors(rows):
    errors = []
    phases = p.PHASES(lambda make: make)
    for folder, items in phases.items():
        if folder == "first":
            continue
        want = sum(n for n, _, _ in items)
        found = [r for r in rows if f"print/{folder}/" in r["Notes"]]
        if len(found) != 1:
            errors.append(f"BOM: {len(found)} rows point to print/{folder}/, not 1")
        elif int(found[0]["Quantity"]) != want:
            errors.append(f"BOM: print/{folder} row says {found[0]['Quantity']} parts, the CAD has {want}")
    for row in rows:
        if "print/" in row["Notes"] and not any(f"print/{f}/" in row["Notes"] for f in phases):
            errors.append(f"BOM: row {row['Name'][:40]} points to a print folder that does not exist")
    for name, (pack, uses) in p.FASTENERS.items():
        found = [r for r in rows if r["Name"].startswith(name)]
        need = sum(uses.values()) + 1
        if len(found) != 1:
            errors.append(f"BOM: {len(found)} rows named '{name}...', not 1")
        elif int(found[0]["Quantity"]) * pack < need:
            errors.append(f"BOM: {name}: {found[0]['Quantity']} x {pack} pieces, the build needs {need} with a spare")
    return errors


def dfm_errors():
    import models
    errors = []
    for m in models.ALL:
        h = m()
        r = subprocess.run(["cad", "model", "dfm", h.id, *ARGS], capture_output=True, text=True)
        lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
        print(f"{h.name:18} exit {r.returncode}: {lines[-1] if lines else r.stderr.strip()[-200:]}")
        if r.returncode != 0:
            errors.append(f"print check: {h.name}")
    return errors


if __name__ == "__main__":
    p.screw_checks()
    with BOM.open() as f:
        errors = bom_errors(list(csv.DictReader(f)))
    errors += dfm_errors()
    for e in errors:
        print("FAIL", e)
    print("CHECK FAILED" if errors else "CHECK PASSED")
