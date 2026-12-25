#!/bin/bash
# Inside the OpenFOAM container: run every aoa_* case of DIR on NP MPI ranks
# (default 8) and append "case seconds" (solver wall time) to DIR/timing.txt.
source /usr/lib/openfoam/openfoam2506/etc/bashrc
cd "$1"; NP=${2:-8}
for c in aoa_*; do
  [ -f "$c/done" ] && continue
  cd "$c"
  sed -i "s/numberOfSubdomains .*/numberOfSubdomains $NP;/" system/decomposeParDict
  app=$(foamDictionary -entry application -value system/controlDict)
  decomposePar -force > log.decomposePar 2>&1
  t0=$(date +%s.%N)
  mpirun --allow-run-as-root --oversubscribe -np $NP $app -parallel > log.$app 2>&1
  t1=$(date +%s.%N)
  reconstructPar -latestTime > log.reconstructPar 2>&1; rm -rf processor*
  echo "$c $(awk "BEGIN{print $t1-$t0}")" >> ../timing.txt
  touch done
  cd ..
done
