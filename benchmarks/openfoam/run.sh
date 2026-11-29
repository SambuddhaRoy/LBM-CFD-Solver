#!/bin/bash
# Host: run every case in WINDIR inside the OpenFOAM container. Usage: run.sh WINDIR [NP]
export MSYS_NO_PATHCONV=1
here=$(cd "$(dirname "$0")" && pwd -W)
parent=$(dirname "$1"); name=$(basename "$1")
docker run --rm -v "$parent":/work -v "$here":/scripts opencfd/openfoam-default:2506 bash /scripts/run_cases.sh "/work/$name" ${2:-8}
