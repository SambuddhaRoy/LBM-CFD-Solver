#!/bin/bash
# Host: SST cases on a NASA TMR C-grid. Usage: prepare_tmr.sh WINDIR GRID.p2dfmt [naca0012.py options]
set -e
export MSYS_NO_PATHCONV=1
here=$(cd "$(dirname "$0")" && pwd -W)
out=$1; grid=$2; shift 2
python "$here/naca0012.py" "$out" --model sst "$@"
python "$here/p2d_to_foam.py" "$grid" "$out/meshcase"
for c in "$out"/aoa_*; do rm -rf "$c/constant/polyMesh"; cp -r "$out/meshcase/constant/polyMesh" "$c/constant/"; done
