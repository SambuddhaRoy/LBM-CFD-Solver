// ============================================================================
// validate_gas.cpp — the compressible solver (gas.comp) against exact
// solutions and experiments.
// ============================================================================

#include "geometry.hpp"
#include "solver.hpp"
#include "tests.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

#include <glm/gtc/packing.hpp>

namespace wt {

namespace {

constexpr double kG = 1.4, kPi = 3.14159265358979;
struct State { double r = 1, u = 0, v = 0, p = 1; };

void setState(gpu::Context& ctx, Solver& s, const std::function<State(double, double)>& fn) {
    const auto& g = s.grid();
    std::vector<float> f[5];
    for (auto& a : f) a.resize(s.cells());
    for (uint32_t z = 0; z < g.nz; ++z) for (uint32_t y = 0; y < g.ny; ++y) for (uint32_t x = 0; x < g.nx; ++x) {
        const State q = fn(x, y);
        const size_t n = (size_t(z) * g.ny + y) * g.nx + x;
        f[0][n] = float(q.r); f[1][n] = float(q.u); f[2][n] = float(q.v); f[3][n] = 0.f; f[4][n] = float(q.p);
    }
    for (uint32_t q = 0; q < 5; ++q) ctx.upload(s.ddf(q), f[q].data(), s.cells() * 4);
}
void getState(gpu::Context& ctx, Solver& s, std::vector<float> (&f)[5]) {
    for (uint32_t q = 0; q < 5; ++q) { f[q].resize(s.cells()); ctx.download(s.ddf(q), f[q].data(), s.cells() * 4); }
}
void march(gpu::Context& ctx, Solver& s, uint32_t steps) {
    const uint32_t chunk = uint32_t(std::clamp<uint64_t>(200'000'000ull / s.cells(), 1, 500));
    for (uint32_t d = 0; d < steps; d += chunk)
        ctx.submitNow([&](VkCommandBuffer cmd) { s.recordSteps(cmd, std::min(chunk, steps - d), false, false); });
}
GridConfig gasGrid(uint32_t nx, uint32_t ny, uint32_t nz, bool periodic) {
    GridConfig g;
    g.nx = nx; g.ny = ny; g.nz = nz; g.gas = true;
    g.periodicX = periodic; g.farFieldY = !periodic; g.farFieldZ = !periodic && nz > 1;
    return g;
}

// Exact solution of the Riemann problem (Toro 1997, ch. 4), sampled at x / t.
State riemannExact(const State& L, const State& R, double xi) {
    const double aL = std::sqrt(kG * L.p / L.r), aR = std::sqrt(kG * R.p / R.r);
    auto f = [&](double p, const State& K, double a, double& d) {
        if (p > K.p) {
            const double A = 2 / ((kG + 1) * K.r), B = (kG - 1) / (kG + 1) * K.p, q = std::sqrt(A / (p + B));
            d = q * (1 - 0.5 * (p - K.p) / (B + p));
            return (p - K.p) * q;
        }
        d = 1 / (K.r * a) * std::pow(p / K.p, -(kG + 1) / (2 * kG));
        return 2 * a / (kG - 1) * (std::pow(p / K.p, (kG - 1) / (2 * kG)) - 1);
    };
    double p = 0.5 * (L.p + R.p), dl, dr;
    for (int k = 0; k < 50; ++k) p = std::max(1e-9, p - (f(p, L, aL, dl) + f(p, R, aR, dr) + R.u - L.u) / (dl + dr));
    const double u = 0.5 * (L.u + R.u) + 0.5 * (f(p, R, aR, dr) - f(p, L, aL, dl));
    const bool left = xi < u;
    const State& K = left ? L : R;
    const double a = left ? aL : aR, sg = left ? -1 : 1;
    const double gm = (kG - 1) / (kG + 1);
    if (p > K.p) {
        const double S = K.u + sg * a * std::sqrt((kG + 1) / (2 * kG) * p / K.p + (kG - 1) / (2 * kG));
        if (sg * (xi - S) > 0) return K;
        return {K.r * (p / K.p + gm) / (gm * p / K.p + 1), u, 0, p};
    }
    const double as = a * std::pow(p / K.p, (kG - 1) / (2 * kG));
    if (sg * (xi - (K.u + sg * a)) > 0) return K;
    if (sg * (xi - (u + sg * as)) < 0) return {K.r * std::pow(p / K.p, 1 / kG), u, 0, p};
    const double c = 2 / (kG + 1) - sg * gm / a * (K.u - xi), uf = 2 / (kG + 1) * (-sg * a + (kG - 1) / 2 * K.u + xi);
    return {K.r * std::pow(c, 2 / (kG - 1)), uf, 0, K.p * std::pow(c, 2 * kG / (kG - 1))};
}

// Sod's shock tube on n cells: mean density error at t = 0.2.
double sod(gpu::Context& ctx, uint32_t n) {
    Solver s;
    s.create(ctx, gasGrid(2 * n, 4, 1, true));      // two tubes back to back, for the periodic ends
    const double c = 0.2;
    const State L{1, 0, 0, c * c}, R{0.125, 0, 0, 0.1 * c * c};
    s.flow.nu = 0;
    setState(ctx, s, [&](double x, double) { return x > 0.5 * n - 0.5 && x < 1.5 * n - 0.5 ? L : R; });
    const uint32_t steps = uint32_t(0.2 * n / c);
    march(ctx, s, steps);
    std::vector<float> f[5]; getState(ctx, s, f);
    double e = 0;
    for (uint32_t x = n; x < 2 * n; ++x)
        e += std::abs(f[0][x] - riemannExact(L, R, (x + 0.5 - 1.5 * n) / steps).r) / n;
    s.destroy();
    return e;
}

// Isentropic vortex carried once across a periodic box: exact for the inviscid
// equations. R.m.s. velocity error over the vortex speed.
double vortex(gpu::Context& ctx, uint32_t n) {
    Solver s;
    s.create(ctx, gasGrid(n, n, 1, true));
    const double a = 0.25, M = 0.5, Rv = n / 12.0, beta = 0.3;      // peak swirl beta a
    s.flow.nu = 0;
    auto at = [&](double x, double y) {
        const double dx = (x - 0.5 * n) / Rv, dy = (y - 0.5 * n) / Rv, e = beta * std::exp(0.5 * (1 - dx * dx - dy * dy));
        const double T = 1 - 0.5 * (kG - 1) * e * e;
        const double r = std::pow(T, 1 / (kG - 1));
        return State{r, a * (M - dy * e), a * (0.5 * M + dx * e), r * T * a * a / kG};
    };
    setState(ctx, s, at);
    const uint32_t steps = uint32_t(std::lround(2 * n / (M * a)));  // twice across in x, once in y
    march(ctx, s, steps);
    std::vector<float> f[5]; getState(ctx, s, f);
    double e = 0;
    for (uint32_t y = 0; y < n; ++y) for (uint32_t x = 0; x < n; ++x) {
        const State q = at(x, y);
        e += std::pow(f[1][y * n + x] - q.u, 2) + std::pow(f[2][y * n + x] - q.v, 2);
    }
    s.destroy();
    return std::sqrt(e / (Rv * Rv)) / (beta * a);
}

// Inside a steady normal shock. With Pr = 3/4 the total enthalpy is constant
// (Becker 1922) and the momentum equation is one ODE for the velocity:
//   4/3 mu(T) du/dx = m (u - u1) + p - p1.
// Tests every term: convection, pressure, normal stress, conduction, mu(T).
// Returns the largest error of u and of T, over the jump.
void shockStructure(gpu::Context& ctx, double M, double cells, double& eu, double& eT) {
    const uint32_t n = 3000;
    Solver s;
    s.create(ctx, gasGrid(n, 4, 1, true));
    // The step also has to resolve the viscous limit, nu <= 0.03.
    const double jump = 1 - ((kG - 1) * M * M + 2) / ((kG + 1) * M * M);
    const double u1 = std::min(double(scaleGas(M, 1e9, 1).uIn), 8 * 0.03 / (cells * jump)), a1 = u1 / M, p1 = a1 * a1 / kG, cp = kG / (kG - 1);
    const double u2 = u1 * ((kG - 1) * M * M + 2) / ((kG + 1) * M * M);
    const double nu = cells * (u1 - u2) / 8;         // shock about `cells` wide
    s.flow.nu = float(nu); s.flow.uIn = float(u1); s.flow.mach = float(M); s.flow.prandtl = 0.75f;
    const double S = s.flow.sutherland, H = cp * p1 + 0.5 * u1 * u1;
    auto T = [&](double u) { return (H - 0.5 * u * u) / cp; };
    auto slope = [&](double u) {
        const double x = T(u) / p1;
        return (u1 * (u - u1) + u1 * T(u) / u - p1) / (4.0 / 3 * nu * std::pow(x, 1.5) * (1 + S) / (x + S));
    };
    std::vector<double> prof(n);
    for (const int d : {1, -1}) {
        double u = 0.5 * (u1 + u2);
        for (int x = int(n) / 2; x >= 0 && x < int(n); x += d) {
            prof[size_t(x)] = u;
            for (int k = 0; k < 20; ++k) {
                const double h = d * 0.05, k1 = slope(u), k2 = slope(u + 0.5 * h * k1), k3 = slope(u + 0.5 * h * k2), k4 = slope(u + h * k3);
                u += h / 6 * (k1 + 2 * k2 + 2 * k3 + k4);
            }
        }
    }
    setState(ctx, s, [&](double x, double) {
        const double u = prof[size_t(x)];
        return State{u1 / u, u, 0, u1 / u * T(u)};
    });
    march(ctx, s, uint32_t(20 * cells / u1));        // 20 crossings; the ends are still out of reach
    std::vector<float> f[5]; getState(ctx, s, f);
    // It may settle a fraction of a cell off: compare at the best shift.
    const double um = 0.5 * (u1 + u2);
    uint32_t c = n / 2 - 50;
    while (f[1][c + 1] > um) ++c;
    const double shift = c + (f[1][c] - um) / (f[1][c] - f[1][c + 1]) - n / 2;
    eu = eT = 0;
    for (int x = int(n) / 2 - int(3 * cells); x <= int(n) / 2 + int(3 * cells); ++x) {
        const double y = x - shift; const size_t i = size_t(std::floor(y)); const double w = y - double(i);
        // Cubic through the exact values, which sit on whole cells.
        const double u = -w*(w-1)*(w-2)/6 * prof[i-1] + (w+1)*(w-1)*(w-2)/2 * prof[i] - (w+1)*w*(w-2)/2 * prof[i+1] + (w+1)*w*(w-1)/6 * prof[i+2];
        eu = std::max(eu, std::abs(f[1][size_t(x)] - u) / (u1 - u2));
        eT = std::max(eT, std::abs(f[4][size_t(x)] / f[0][size_t(x)] - T(u)) / (T(u2) - p1));
    }
    if (!std::isfinite(um * shift + f[1][n / 2])) eu = eT = 1;
    s.destroy();
}

// Decay of a sine of transverse velocity (viscosity) or of temperature at
// constant pressure (conduction): measured rate over exact.
double decay(gpu::Context& ctx, bool heat) {
    const uint32_t n = 64;
    Solver s;
    s.create(ctx, gasGrid(n, 4, 1, true));
    const double a = 0.25, k = 2 * kPi / n, nu = 0.02, A = 0.05;     // FP32 rounding costs 2 % at 0.001
    s.flow.nu = float(nu); s.flow.uIn = float(0.5 * a); s.flow.mach = 0.5f;
    setState(ctx, s, [&](double x, double) {
        const double w = A * std::sin(k * x);
        return heat ? State{1 / (1 + w), 0, 0, a * a / kG} : State{1, 0, a * w, a * a / kG};
    });
    const uint32_t steps = uint32_t(0.7 / (nu * k * k));
    march(ctx, s, steps);
    std::vector<float> f[5]; getState(ctx, s, f);
    double amp = 0;
    for (uint32_t x = 0; x < n; ++x)
        amp += 2.0 / n * std::sin(k * x) * (heat ? f[4][x] / f[0][x] / (a * a / kG) - 1 : f[2][x] / a);
    const double rate = -std::log(amp / A) / (k * k * steps);
    const double pr = s.flow.prandtl;
    s.destroy();
    return rate / (heat ? nu / pr : nu);
}

// Attached shock on a wedge: angle and surface pressure against the exact
// oblique-shock relation.
void wedge(gpu::Context& ctx, double M, double thetaDeg, double& beta, double& p2, double& betaX, double& p2X) {
    const uint32_t nx = 480, ny = 480;
    Solver s;
    s.create(ctx, gasGrid(nx, ny, 1, false));
    const double th = thetaDeg * kPi / 180, x0 = 80.3, y0 = 240.2;
    std::vector<uint16_t> sdf(s.cells() + 1);
    for (uint32_t y = 0; y < ny; ++y) for (uint32_t x = 0; x < nx; ++x) {
        const double dx = x - x0, dy = std::abs(y - y0);
        const double along = dx * std::cos(th) + dy * std::sin(th), d = dy * std::cos(th) - dx * std::sin(th);
        sdf[size_t(y) * nx + x] = glm::packHalf1x16(float(std::clamp(along < 0 ? std::hypot(dx, dy) : d, -8.0, 8.0)));
    }
    ctx.upload(s.sdf(), sdf.data(), (s.cells() * 2 + 3) & ~size_t(3));
    const GasScaling sc = scaleGas(M, 1e7, 400);
    s.flow.uIn = sc.uIn; s.flow.nu = sc.nu; s.flow.mach = float(M);
    ctx.submitNow([&](VkCommandBuffer cmd) { s.applyGeometry(cmd); s.reset(cmd); });
    march(ctx, s, uint32_t(6 * nx / sc.uIn));
    std::vector<float> f[5]; getState(ctx, s, f);
    const double pi = sc.uIn * sc.uIn / (M * M * kG);
    // Exact: weak solution of tan(theta) = 2 cot(beta) (M^2 sin^2(beta) - 1) / (M^2 (g + cos 2 beta) + 2).
    betaX = std::asin(1 / M);
    while (2 / std::tan(betaX) * (std::pow(M * std::sin(betaX), 2) - 1) / (M * M * (kG + std::cos(2 * betaX)) + 2) < std::tan(th)) betaX += 1e-5;
    p2X = 1 + 2 * kG / (kG + 1) * (std::pow(M * std::sin(betaX), 2) - 1);
    // Shock: half-way pressure in two columns. Surface: first cells outside the wedge.
    double yS[2]; const uint32_t col[2] = {200, 360};
    for (int k = 0; k < 2; ++k) {
        uint32_t y = ny - 3;
        auto P = [&](uint32_t j) { return f[4][size_t(j) * nx + col[k]] / pi; };
        const double mid = 0.5 * (1 + p2X);
        while (y > ny / 2 && P(y) < mid) --y;
        yS[k] = y + (P(y) - mid) / (P(y) - P(y + 1));
    }
    beta = std::atan((yS[1] - yS[0]) / double(col[1] - col[0])) * 180 / kPi;
    betaX *= 180 / kPi;
    p2 = 0; int m = 0;
    for (uint32_t x = 200; x < 360; ++x) {
        uint32_t y = uint32_t(y0);
        while (glm::unpackHalf1x16(sdf[size_t(y) * nx + x]) < 0) ++y;
        p2 += f[4][size_t(y) * nx + x] / pi; ++m;
    }
    p2 /= m;
    s.destroy();
}

struct Bluff { double cd = 0, standoff = 0, cpStag = 0, leak = 0, seconds = 0, mlups = 0; };
// Sphere, or cylinder across the tunnel (2D): drag, distance of the bow shock from
// the nose in radii, and stagnation pressure coefficient.
Bluff bluffGas(gpu::Context& ctx, Shape shape, double M, double Re, float D, double tunnel, double settle, double avg) {
    const auto start = std::chrono::steady_clock::now();
    const bool ball = shape == Shape::Sphere;
    const uint32_t h = uint32_t(tunnel * D), len = uint32_t((ball ? 5 : tunnel * 1.25) * D);
    Solver s;
    s.create(ctx, gasGrid(len, h, ball ? h : 1, false));
    const GasScaling sc = scaleGas(M, Re, D);
    s.flow.uIn = sc.uIn; s.flow.nu = sc.nu; s.flow.mach = float(M);
    Geometry geo; geo.create(ctx);
    Body b;
    b.shape = shape; b.length = D;
    b.center = {float(ball ? 2.0 * D : 0.4 * len), 0.5f * h + 0.3f, ball ? 0.5f * h + 0.3f : 0.f};
    geo.apply(s, b);
    ctx.submitNow([&](VkCommandBuffer cmd) { s.reset(cmd); });
    const uint32_t tu = uint32_t(D / sc.uIn), every = std::max(1u, uint32_t(std::min<uint64_t>(200'000'000ull / s.cells(), 50)));
    double drag = 0; int m = 0;
    while (s.t < uint64_t((settle + avg) * tu)) {
        ctx.submitNow([&](VkCommandBuffer cmd) { s.recordSteps(cmd, every, true, true); });
        if (s.t > settle * tu) { drag += s.forces()[0]; ++m; }
    }
    Bluff r;
    const double q = 0.5 * sc.uIn * sc.uIn;
    r.cd = drag / m / (q * (ball ? 0.25 * kPi * D * D : D));
    std::vector<float> f[5]; getState(ctx, s, f);
    const double pi = sc.uIn * sc.uIn / (M * M * kG);
    auto P = [&](uint32_t x) { return double(f[4][(size_t(ball ? h / 2 : 0) * h + size_t(b.center.y)) * len + x]); };
    const double nose = b.center.x - 0.5 * D;
    uint32_t x = 2;
    if (M > 1) {
        const double pj = pi * (1 + kG / (kG + 1) * (M * M - 1));       // half the normal-shock jump
        while (x < nose && P(x) < pj) ++x;
        r.standoff = (nose - (x - 1 + (pj - P(x - 1)) / (P(x) - P(x - 1)))) / (0.5 * D);
    }
    r.cpStag = (P(uint32_t(std::floor(nose - 0.5))) - pi) / q;
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    r.mlups = double(s.cells()) * double(s.t) / r.seconds / 1e6;
    geo.destroy(); s.destroy();
    return r;
}

// Stagnation pressure coefficient behind a normal shock (Rayleigh), or isentropic.
double cpStagnation(double M) {
    const double g = kG;
    const double p0 = M <= 1 ? std::pow(1 + 0.5 * (g - 1) * M * M, g / (g - 1))
        : std::pow(std::pow(g + 1, 2) * M * M / (4 * g * M * M - 2 * (g - 1)), g / (g - 1)) * (1 - g + 2 * g * M * M) / (g + 1);
    return (p0 - 1) / (0.5 * g * M * M);
}

const char* verdict(bool& ok, bool pass) { ok = ok && pass; return pass ? "PASS" : "FAIL"; }

} // namespace

void gasSuite(gpu::Context& ctx, bool& ok) {
    auto check = [&](bool pass) { return verdict(ok, pass); };
    std::printf("\n  COMPRESSIBLE NAVIER-STOKES (gas.comp), exact solutions\n");
    double prev = 0;
    for (const uint32_t n : {100u, 200u, 400u}) {
        const double e = sod(ctx, n), order = prev > 0 ? std::log2(prev / e) : 0;
        std::printf("  shock tube (Sod), %3u cells: mean density error %.2e, order %.2f (at most 1 with a shock)  %s\n", n, e, order,
                    check(e < 1.2 / n && (prev == 0 || order > 0.6)));
        prev = e;
    }
    prev = 0;
    for (const uint32_t n : {64u, 128u, 256u}) {
        const double e = vortex(ctx, n), order = prev > 0 ? std::log2(prev / e) : 0;
        std::printf("  carried vortex, %3u^2: velocity error %.2e, order %.2f  %s\n", n, e, order, check(prev == 0 || order > 1.7));
        prev = e;
    }
    for (const double M : {1.5, 3.0}) {
        prev = 0;
        for (const double w : {8.0, 16.0}) {
            double eu, eT;
            shockStructure(ctx, M, w, eu, eT);
            std::printf("  inside a Mach %.1f shock %2.0f cells wide: largest error, velocity %.2f%%, temperature %.2f%% of the jump  %s\n",
                        M, w, 100 * eu, 100 * eT, check(std::max(eu, eT) < (w > 10 ? 0.01 : 0.04)));
        }
    }
    const double v = decay(ctx, false), k = decay(ctx, true);
    std::printf("  viscosity %.4f, conductivity %.4f of the exact decay rate  %s\n", v, k, check(std::abs(v - 1) < 0.01 && std::abs(k - 1) < 0.01));
    struct { double M, th; } const wd[] = {{2.0, 10}, {2.5, 15}, {4.0, 20}};
    for (const auto& c : wd) {
        double b, p, bx, px;
        wedge(ctx, c.M, c.th, b, p, bx, px);
        std::printf("  %.0f deg wedge at Mach %.1f: shock at %.2f deg (exact %.2f), surface pressure %.3f (%.3f)  %s\n", c.th, c.M, b, bx, p, px,
                    check(std::abs(b - bx) < 0.6 && std::abs(p / px - 1) < 0.03));
    }
    std::fflush(stdout);
}

// Bodies: drag from experiments, bow-shock distance from Billig's (1967) fit to
// experiments, stagnation pressure from Rayleigh's exact formula.
void gasBodies(gpu::Context& ctx, bool& ok, float D) {
    struct Case { const char* name; Shape shape; double M, Re, cd, standoff; double tunnel, settle, avg; };
    const double low = 0.2;
    const Case cases[] = {
        {"cylinder Re 40",  Shape::Cylinder, low, 40,  1.52, 0, 20, 60, 5},
        {"cylinder",        Shape::Cylinder, 3.0, 1e5, 0,    0.386 * std::exp(4.67 / 9), 10, 20, 10},
        {"sphere Re 100",   Shape::Sphere,   low, 100, 1.087, 0, 5, 25, 2},
        {"sphere",          Shape::Sphere,   1.5, 1e6, 0.96, 0.143 * std::exp(3.24 / 2.25), 5, 12, 6},
        {"sphere",          Shape::Sphere,   2.0, 1e6, 1.00, 0.143 * std::exp(3.24 / 4), 5, 12, 6},
        {"sphere",          Shape::Sphere,   3.0, 1e6, 0.95, 0.143 * std::exp(3.24 / 9), 5, 12, 6},
    };
    std::printf("\n  COMPRESSIBLE BODIES, %.0f cells across\n  body             Mach   C_D              shock distance / R   stagnation Cp      time  MLUPS\n", double(D));
    const char* only = std::getenv("WT_GAS_CASE");
    int i = 0;
    for (const Case& c : cases) {
        if (only && std::atoi(only) != i++) continue;
        const Bluff r = bluffGas(ctx, c.shape, c.M, c.Re, D, c.tunnel, c.settle, c.avg);
        const double cp = cpStagnation(c.M);
        const bool pass = (c.cd == 0 || std::abs(r.cd / c.cd - 1) < 0.10) && (c.standoff == 0 || std::abs(r.standoff / c.standoff - 1) < 0.10)
                       && (c.Re < 1e3 || std::abs(r.cpStag / cp - 1) < 0.05);
        std::printf("  %-15s  %4.1f   %.3f (%.3f)    %.3f (%.3f)        %.3f (%.3f)   %4.0f s  %4.0f  %s\n", c.name, c.M, r.cd, c.cd,
                    r.standoff, c.standoff, r.cpStag, cp, r.seconds, r.mlups, verdict(ok, pass));
        std::fflush(stdout);
    }
}

} // namespace wt
