"""The check gate. Run it after every change, from hardware/ (after `cad server start`):
    PYTHONPATH=. cad run check.py
1. Screw lengths (parts.screw_checks).
2. BOM.csv against the CAD: every printed phase row has the right part count, and every fastener row holds what the
   build uses plus at least one spare (parts.FASTENERS).
3. The cad skill's FDM print check on each part: one line per part.
It also writes BOM.md (the BOM as a table, grouped by when to buy) from BOM.csv, so the two never differ.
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
    groups = {}                                    # "phase1": every folder phase1_*, which one BOM row covers
    for folder, items in phases.items():
        groups.setdefault(folder.split("_")[0], []).extend(items)
    groups.pop("first")
    for key, items in groups.items():
        want = sum(n for n, _, _ in items)
        found = [r for r in rows if f"print/{key}_" in r["Notes"]]
        if len(found) != 1:
            errors.append(f"BOM: {len(found)} rows point to print/{key}_*, not 1")
        elif int(found[0]["Quantity"]) != want:
            errors.append(f"BOM: print/{key} row says {found[0]['Quantity']} parts, the CAD has {want}")
    for name, (pack, uses) in p.FASTENERS.items():
        found = [r for r in rows if r["Name"].startswith(name)]
        need = sum(uses.values()) + 1
        if len(found) != 1:
            errors.append(f"BOM: {len(found)} rows named '{name}...', not 1")
        elif int(found[0]["Quantity"]) * pack < need:
            errors.append(f"BOM: {name}: {found[0]['Quantity']} x {pack} pieces, the build needs {need} with a spare")
    return errors


SECTIONS = ["Order now", "Buy soon: local shop", "Print now", "Order with phase 2", "Print with phase 2"]
WHEN = {"Order now": "Phase 1: the machine writes. Order these online today; free delivery is at 999 or more per store.",
        "Buy soon: local shop": "Buy these while the phase 1 batches print. Ask for the MDF pieces in one visit.",
        "Print now": "", "Order with phase 2": "The page turner. Order these when phase 1 writes well.",
        "Print with phase 2": ""}


def write_bom_md(rows):
    """BOM.md: one table per section, rows by store, with each store's total in that section."""
    out = ["# Bill of materials", "", "Made from BOM.csv by hardware/check.py. Do not edit it by hand.", ""]
    for sec in SECTIONS:
        part = sorted((r for r in rows if r["Section"] == sec), key=lambda r: r["Store"])
        out += [f"## {sec}", ""] + ([WHEN[sec], ""] if WHEN[sec] else [])
        out += ["| Item | Qty | Price | Store | Notes |", "|---|---|---|---|---|"]
        totals = {}
        for r in part:
            cost = float(r["Unit price"]) * int(r["Quantity"])
            totals[r["Store"]] = totals.get(r["Store"], 0) + cost
            item = f"[{r['Name']}]({r['Link']})" if r["Link"] else r["Name"]
            price = f"₹{cost:,.0f}" if cost else "-"
            out.append(f"| {item} | {r['Quantity']} | {price} | {r['Store']} | {r['Notes']} |")
        paid = {s: t for s, t in totals.items() if t}
        if paid:
            out += ["", "Totals: " + ", ".join(f"{s} ₹{t:,.0f}" for s, t in paid.items())
                    + f". Section total ₹{sum(paid.values()):,.0f}."]
        out.append("")
    BOM.with_suffix(".md").write_text("\n".join(out))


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
        rows = list(csv.DictReader(f))
    errors = bom_errors(rows)
    errors += [f"BOM: section '{r['Section']}' is not one of {SECTIONS}" for r in rows if r["Section"] not in SECTIONS]
    write_bom_md(rows)
    errors += dfm_errors()
    for e in errors:
        print("FAIL", e)
    print("CHECK FAILED" if errors else "CHECK PASSED")
