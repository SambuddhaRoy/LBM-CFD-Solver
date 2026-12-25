// ============================================================================
// main.cpp — command line entry point
// ============================================================================

#include "app.hpp"
#include "geometry.hpp"
#include "tests.hpp"
#include "vk.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <initializer_list>
#include <string>

namespace {

void usage() {
    std::printf(
        "Wind Tunnel v3: real-time GPU aerodynamics, lattice Boltzmann at low speed and\n"
        "compressible Navier-Stokes above Mach 0.3\n\n"
        "  (no arguments)          interactive wind tunnel\n"
        "  --selftest              GPU solver vs CPU reference, all precisions\n"
        "  --bench                 throughput benchmark (MLUPS)\n"
        "  --validate [SUITE]      CFD validation against exact solutions and experiments:\n"
        "                          standard (default: laminar exact solutions + bluff\n"
        "                          bodies, ~15 min), laminar, bluff, turbulent (cylinder Re 3900,\n"
        "                          3D LES, ~15 min at D = 40), stability (default tunnel,\n"
        "                          every body, flow model and speed stays bounded, ~5 min),\n"
        "                          car (--mesh FILE: a car on a moving road at 180, 252,\n"
        "                          324 km/h, or --speed M), airfoil (NACA 0012 lift and\n"
        "                          drag against angle of attack; env WT_RE, WT_AOA,\n"
        "                          WT_SPAN, WT_TCONV, see validate.cpp),\n"
        "                          refine (nested grids, a decaying vortex), gas (compressible\n"
        "                          solver, exact solutions), gasbodies (cylinder and sphere,\n"
        "                          Mach 0.2 to 3), all. env WT_LEVELS=N puts N finer grids round\n"
        "                          the body in bluff, turbulent, airfoil and car; WT_MACH=M runs\n"
        "                          the airfoil with the compressible solver\n"
        "  --diameter D            turbulent suite: cells across the cylinder (default 40);\n"
        "                          car suite: cells along the car (default 280);\n"
        "                          airfoil suite: cells along the chord (default 128)\n"
        "  --grid X Y Z            benchmark grid (default 256 256 256)\n"
        "  --steps N               benchmark steps per timing (default 200)\n"
        "  --precision P           fp32 | fp16s | fp16c | all (default: all for --bench,\n"
        "                          fp16c otherwise)\n"
        "  --peak GBs              device peak bandwidth, adds a %% of peak column\n"
        "  --capture FILE [N]      run the interactive app for N frames (default 300),\n"
        "                          save the window as a PNG and exit\n"
        "  --ui-test DIR           drive every control of the app with scripted input, check\n"
        "                          it after each step, save screenshots in DIR (add --mesh\n"
        "                          FILE to include model loading; WT_VALIDATION=1 adds\n"
        "                          Vulkan validation)\n\n"
        "Initial state of the interactive app:\n"
        "  --preset N              grid preset index (default 1)\n"
        "  --mesh FILE             load a model (STL, OBJ, glTF, FBX, PLY, ...)\n"
        "  --realtime              start in real-time mode\n"
        "  --road                  moving ground under the body (cars)\n"
        "  --speed M               wind speed in m/s (default 30)\n"
        "  --flow F                auto | laminar | les\n"
        "  --solver S              auto (compressible above Mach 0.3) | low-speed | compressible\n"
        "  --refine N              finer grids round the body, 0 to 2\n"
        "  --mesh-info FILE        list a model's parts, check it is watertight, and exit\n"
        "  --shape S               sphere | cube | cylinder | wing\n"
        "  --pitch DEG             body pitch (angle of attack)\n"
        "  --view 2d|3d            slice or 3D camera\n"
        "  --field F               speed | pressure | vorticity | q, and in compressible runs\n"
        "                          mach | temperature | schlieren\n"
        "  --zoom X                magnification relative to the fitted view\n");
}

// Index of `s` in `names`; an unknown value is an error, not a silent default.
int choice(const std::string& option, const std::string& s, std::initializer_list<const char*> names) {
    int k = 0;
    for (const char* n : names) { if (s == n) return k; ++k; }
    std::fprintf(stderr, "%s: unknown value '%s' (", option.c_str(), s.c_str());
    k = 0;
    for (const char* n : names) std::fprintf(stderr, "%s%s", k++ ? ", " : "", n);
    std::fprintf(stderr, ")\n");
    std::exit(2);
}

bool parsePrecision(const std::string& s, std::vector<wt::Precision>& out) {
    if (s == "fp32")  { out = {wt::Precision::FP32};  return true; }
    if (s == "fp16s") { out = {wt::Precision::FP16S}; return true; }
    if (s == "fp16c") { out = {wt::Precision::FP16C}; return true; }
    if (s == "all")   { out = {wt::Precision::FP32, wt::Precision::FP16S, wt::Precision::FP16C}; return true; }
    return false;
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);  // the suites run for minutes: show progress through a pipe or file too
    std::string mode;
    wt::BenchOptions bench;
    std::vector<wt::Precision> precs;
    wt::StartSetup setup;
    std::string suite = "standard";
    float diameter = 0.f;
    bool speedGiven = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--mesh-info" && i + 1 < argc) return wt::printMeshInfo(argv[++i]);
        if (a == "--selftest" || a == "--bench") mode = a;
        else if (a == "--validate") {
            mode = a;
            if (i + 1 < argc && argv[i + 1][0] != '-') suite = argv[++i];
        }
        else if (a == "--grid" && i + 3 < argc) {
            bench.nx = uint32_t(std::strtoul(argv[++i], nullptr, 10));
            bench.ny = uint32_t(std::strtoul(argv[++i], nullptr, 10));
            bench.nz = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--steps" && i + 1 < argc) bench.steps = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--peak" && i + 1 < argc)  bench.peakGBs = std::strtod(argv[++i], nullptr);
        else if (a == "--capture" && i + 1 < argc) {
            setup.capturePath = argv[++i];
            if (i + 1 < argc && argv[i + 1][0] != '-')
                setup.captureFrames = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        }
        else if (a == "--preset" && i + 1 < argc) setup.preset = std::atoi(argv[++i]);
        else if (a == "--mesh" && i + 1 < argc)   setup.meshPath = argv[++i];
        else if (a == "--realtime")               setup.realtime = true;
        else if (a == "--road")                   setup.road = true;
        else if (a == "--ui-test" && i + 1 < argc) setup.uiTestDir = argv[++i];
        else if (a == "--speed" && i + 1 < argc)  { setup.speed = float(std::atof(argv[++i])); speedGiven = true; }
        else if (a == "--flow" && i + 1 < argc)   setup.flowModel = choice(a, argv[++i], {"auto", "laminar", "les"});
        else if (a == "--solver" && i + 1 < argc) setup.regime = choice(a, argv[++i], {"auto", "low-speed", "compressible"});
        else if (a == "--refine" && i + 1 < argc) setup.refine = choice(a, argv[++i], {"0", "1", "2"});
        else if (a == "--diameter" && i + 1 < argc) diameter = float(std::atof(argv[++i]));
        else if (a == "--pitch" && i + 1 < argc)  setup.pitch = float(std::atof(argv[++i]));
        else if (a == "--zoom" && i + 1 < argc)   setup.zoom = std::max(1e-3f, float(std::atof(argv[++i])));
        else if (a == "--view" && i + 1 < argc)   setup.view3d = choice(a, argv[++i], {"2d", "3d"});
        else if (a == "--shape" && i + 1 < argc)
            setup.shape = wt::Shape(choice(a, argv[++i], {"sphere", "cube", "cylinder", "wing"}));
        else if (a == "--field" && i + 1 < argc)
            setup.field = wt::Field(choice(a, argv[++i], {"speed", "pressure", "vorticity", "q", "mach", "temperature", "schlieren"}));
        else if (a == "--precision" && i + 1 < argc) {
            if (!parsePrecision(argv[++i], precs)) { usage(); return 2; }
        } else { usage(); return a == "--help" ? 0 : 2; }
    }

    if (bench.nx == 0 || bench.ny == 0 || bench.nz == 0 || bench.steps == 0) {
        std::fprintf(stderr, "--grid and --steps need positive integers\n");
        return 2;
    }

    try {
        if (mode.empty()) {
            wt::App app;
            if (!precs.empty()) setup.precision = precs.front();
            return app.run(setup);
        }
        gpu::Context ctx;
        ctx.init(nullptr);
        std::printf("GPU: %s\n", ctx.deviceName.c_str());
        int rc = 0;
        if (mode == "--selftest") rc = wt::runSelfTest(ctx);
        else if (mode == "--bench") {
            if (!precs.empty()) bench.precisions = precs;
            rc = wt::runBenchmark(ctx, bench);
        } else rc = wt::runValidation(ctx, precs.empty() ? wt::Precision::FP16C : precs.front(), suite, diameter,
                                      setup.meshPath, speedGiven ? setup.speed : 0.f);
        ctx.destroy();
        return rc;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "\nerror: %s\n", e.what());
        return 1;
    }
}
