#!/bin/bash
# Inside the OpenFOAM container: convert DIR/airfoil.msh, set patch types,
# check it, and copy the mesh into every aoa_* case of DIR.

source /usr/lib/openfoam/openfoam2506/etc/bashrc; set -e
cd "$1"
mkdir -p meshcase/system meshcase/constant
cp aoa_*/system/controlDict meshcase/system/ 2>/dev/null || true
cp "$(ls -d aoa_* | head -1)"/system/{controlDict,fvSchemes,fvSolution} meshcase/system/
gmshToFoam -case meshcase airfoil.msh > log.gmshToFoam 2>&1
B=meshcase/constant/polyMesh/boundary
sed -i '/front/,/}/s/type.*patch;/type empty;/; /back/,/}/s/type.*patch;/type empty;/; /wall/,/}/s/type.*patch;/type wall;/' $B
sed -i '/front/,/}/{/physicalType/d}; /back/,/}/{/physicalType/d}; /wall/,/}/{/physicalType/d}' $B
checkMesh -case meshcase > log.checkMesh 2>&1 || true
grep -E "cells:|Max non-orth|Max skew|aspect|Mesh OK|Failed" log.checkMesh
for c in aoa_*; do rm -rf $c/constant/polyMesh; cp -r meshcase/constant/polyMesh $c/constant/; done
