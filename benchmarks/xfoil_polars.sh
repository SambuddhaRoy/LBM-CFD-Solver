#!/bin/sh
# XFOIL 6.99 polars for the NACA 0012 comparison (paper, Section 9).
# Usage: xfoil_polars.sh path/to/xfoil.exe   (writes polar_*.txt in the current directory)
# Windows build: https://web.mit.edu/drela/Public/web/xfoil/XFOIL6.99.zip
X=${1:-xfoil}
run() {  # $1 Re, $2 transition x/c (1 = free, e^9), $3 alpha end, $4 output
  rm -f "$4"
  printf 'PLOP\nG F\n\nNACA 0012\nPPAR\nN 240\n\n\nOPER\nVISC %s\nMACH 0\nVPAR\nXTR %s %s\nN 9\n\nITER 500\nPACC\n%s\n\nASEQ 0 %s 1\nPACC\n\nQUIT\n' \
    "$1" "$2" "$2" "$4" "$3" | "$X" > "$4.log" 2>&1
}
run 1000 1.0  8  polar_re1000.txt   # not used: at Re 1000 the result depends on the starting angle
run 6e6  0.05 18 polar_0.05.txt     # transition forced at 5% chord; converges to 13 deg
run 6e6  1.0  18 polar_1.0.txt      # free transition
run 1e6  0.05 11 polar_re1e6_0.05.txt
run 2e7  0.05 11 polar_re2e7_0.05.txt
