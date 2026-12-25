#pragma once
// tests.hpp — self-test against the CPU reference, throughput benchmark,
// and the CFD validation suite.

#include "solver.hpp"

#include <string>
#include <vector>

namespace wt {

struct BenchOptions {
    uint32_t nx = 256, ny = 256, nz = 256;
    uint32_t steps = 200;
    double   peakGBs = 0;          // device peak bandwidth, for the % column
    std::vector<Precision> precisions{Precision::FP32, Precision::FP16S, Precision::FP16C};
};

int runSelfTest(gpu::Context& ctx);
int runBenchmark(gpu::Context& ctx, const BenchOptions& o);
// suite: standard, laminar, bluff, turbulent, stability, airfoil, car or all
// (see validate.cpp). Returns 0 on pass, 1 on fail, 2 for an unknown suite.
// diameter: cells across the cylinder in the turbulent case (default 40),
// along the car in the car case (default 280). mesh/speed: the car case's
// model and wind speed in m/s (0: 50, 70 and 90 m/s).
int runValidation(gpu::Context& ctx, Precision prec, const std::string& suite = "standard",
                  float diameter = 0.f, const std::string& mesh = "", float speed = 0.f);
// Compressible solver: exact solutions, and bodies D cells across (validate_gas.cpp).
void gasSuite(gpu::Context& ctx, bool& ok);
void gasBodies(gpu::Context& ctx, bool& ok, float D);

} // namespace wt
