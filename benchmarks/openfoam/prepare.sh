#!/bin/bash
# Host (Git Bash on Windows): case generation, gmsh in WSL, conversion in the
# OpenFOAM container. Usage: prepare.sh WINDIR [naca0012.py options]
# WINDIR is a Windows path, e.g. C:/Users/me/of/lam_medium.
set -e
export MSYS_NO_PATHCONV=1
here=$(cd "$(dirname "$0")" && pwd -W)
out=$1; shift
python "$here/naca0012.py" "$out" "$@"
wsl_out=$(wsl -d Ubuntu -e wslpath -u "$out")
t0=$(date +%s.%N)
wsl -d Ubuntu -e bash -c "cd '$wsl_out' && gmsh -3 airfoil.geo -o airfoil.msh -v 1"
parent=$(dirname "$out"); name=$(basename "$out")
docker run --rm -v "$parent":/work -v "$here":/scripts opencfd/openfoam-default:2506 bash /scripts/mesh.sh "/work/$name"
echo "meshing seconds $(awk "BEGIN{print $(date +%s.%N)-$t0}")" | tee "$out/meshing.txt"
