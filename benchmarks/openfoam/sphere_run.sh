#!/bin/bash
# Inside the OpenFOAM container: mesh (timed, serial) and solve (timed, NP ranks)
# the sphere case in DIR. Writes DIR/meshing.txt and DIR/timing.txt.
source /usr/lib/openfoam/openfoam2506/etc/bashrc
cd "$1"; NP=${2:-8}
[ -f done ] && exit 0
t0=$(date +%s.%N)
blockMesh > log.blockMesh 2>&1
snappyHexMesh -overwrite > log.snappyHexMesh 2>&1
t1=$(date +%s.%N)
echo "meshing seconds $(awk "BEGIN{print $t1-$t0}")" > meshing.txt
checkMesh > log.checkMesh 2>&1
app=$(foamDictionary -entry application -value system/controlDict)
decomposePar -force > log.decomposePar 2>&1
t0=$(date +%s.%N)
mpirun --allow-run-as-root --oversubscribe -np $NP $app -parallel > log.$app 2>&1
t1=$(date +%s.%N)
rm -rf processor*
mkdir -p aoa_000.0; echo "aoa_000.0 $(awk "BEGIN{print $t1-$t0}")" > timing.txt
touch done
