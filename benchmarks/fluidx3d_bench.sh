#!/bin/sh
# FluidX3D's own 256^3 benchmark in FP32, FP16S and FP16C, for the throughput
# comparison of Section 8. Needs git and MSBuild (Visual Studio Build Tools).
# Usage: fluidx3d_bench.sh "path/to/MSBuild.exe"
MSB=$1
[ -d FluidX3D ] || git clone https://github.com/ProjectPhysX/FluidX3D.git
cd FluidX3D && git checkout f2c180d && cp src/defines.hpp defines.orig
build() {  # $1 sed script on defines.hpp, $2 output name
  cp defines.orig src/defines.hpp && sed -i "$1" src/defines.hpp
  "$MSB" FluidX3D.vcxproj -p:Configuration=Release -p:Platform=x64 -p:PlatformToolset=v145 -m -v:q -nologo
  cp bin/FluidX3D.exe "bin/$2.exe"
}
build 's|^#define FP16S |//#define FP16S |' fx_fp32
build 's|^#define FP16S|#define FP16S|' fx_fp16s
build 's|^#define FP16S |//#define FP16S |; s|^//#define FP16C |#define FP16C |' fx_fp16c
cp defines.orig src/defines.hpp
cd bin && for v in fx_fp32 fx_fp16s fx_fp16c; do ./$v.exe < /dev/null | grep -a "Peak MLUPs"; done
