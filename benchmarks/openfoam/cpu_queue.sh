#!/bin/bash
# Inside the container: the OpenFOAM benchmark queue, after the Re 1000 sweep.
while [ $(ls /work/lam_medium/aoa_*/done 2>/dev/null | wc -l) -lt 11 ]; do sleep 60; done
bash /scripts/run_cases.sh /work/sst_449 8
bash /scripts/run_cases.sh /work/lams_medium 8
bash /scripts/run_cases.sh /work/lams_coarse 8
bash /scripts/run_cases.sh /work/lams_fine 8
bash /scripts/sphere_run.sh /work/sphere_re100 8
bash /scripts/sphere_run.sh /work/sphere_re300 8
bash /scripts/run_cases.sh /work/sst_897 8
touch /work/CPU_QUEUE_DONE
