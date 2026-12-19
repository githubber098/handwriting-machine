"""Slices every print phase and checks each result. Run from hardware/ after parts.py:
    python3 slicer/phases.py
For each folder in out/print/ (except first/): slice.sh with the strong profile (light.json for a folder whose name
ends in _light), then check that the .gcode.3mf opens
(a zip whose XML parses) and holds one object per part in parts.PHASES. Ends with "SLICE PASSED" or "SLICE FAILED".
"""
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree

HERE = Path(__file__).parent
PRINT = HERE.parent / "out" / "print"


def check(gcode_3mf, want):
    with zipfile.ZipFile(gcode_3mf) as z:
        for name in z.namelist():
            if name.endswith((".config", ".model", ".rels")) and name != "Metadata/project_settings.config":
                ElementTree.fromstring(z.read(name))          # raises on bad XML
        objects = ElementTree.fromstring(z.read("Metadata/model_settings.config")).findall("object")
        plates = [n for n in z.namelist() if re.fullmatch(r"Metadata/plate_\d+\.gcode", n)]
    assert len(objects) == want, f"{len(objects)} objects, the phase has {want} parts"
    assert plates, "no sliced plate"
    return len(plates)


if __name__ == "__main__":
    failed = False
    for folder in sorted(d for d in PRINT.iterdir() if d.is_dir() and d.name != "first"):
        files = []
        for stl in sorted(folder.glob("*x_*.stl")):
            files += [str(stl)] * int(stl.name.split("x_")[0])
        r = subprocess.run([str(HERE / "slice.sh"), str(HERE / ("light.json" if folder.name.endswith("_light") else "strong.json")), str(folder), folder.name, *files],
                           capture_output=True, text=True)
        print(folder.name, r.stdout.strip() or r.stderr.strip()[-300:])
        try:
            plates = check(folder / f"{folder.name}.gcode.3mf", len(files))
            print(f"  OK: {len(files)} parts on {plates} plates")
        except Exception as e:
            failed = True
            print("  FAIL", e)
    print("SLICE FAILED" if failed else "SLICE PASSED")
    sys.exit(failed)
