#!/bin/zsh
# Slice STL files for the Bambu Lab P1S (0.4 nozzle, PLA).
# Use: slice.sh <process.json> <out_dir> <name> <file.stl>...
# Writes <out_dir>/<name>.gcode.3mf (open it in Bambu Studio or send it to the printer) and prints grams and time per plate.
set -e
P=~/Applications/BambuStudio.app/Contents/Resources/profiles/BBL
B=~/Applications/BambuStudio.app/Contents/MacOS/BambuStudio
proc=${1:A}; out=${2:A}; name=$3; shift 3; mkdir -p "$out"
files=(); for f in "$@"; do files+=(${f:A}); done
cd "$out"
$B --load-settings "$P/machine/Bambu Lab P1S 0.4 nozzle.json;$proc" --load-filaments "$P/filament/Generic PLA.json" \
   --arrange 1 --orient 0 --slice 0 --export-3mf "$name.gcode.3mf" --outputdir "$out" "${files[@]}" > slice.log 2>&1 || { tail -5 slice.log; exit 1; }
for g in plate_*.gcode; do
  mm=$(grep -m1 'total filament length' $g | sed 's/.*: //')
  echo "$g $(python3 -c "print(round($mm * 3.14159 * 0.875 ** 2 / 1000 * 1.24))") g, $(grep -m1 'model printing time' $g | sed 's/; model printing time: //;s/;.*//')"   # PLA 1.24 g/cm3
done
