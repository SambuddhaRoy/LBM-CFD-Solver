// ============================================================================
// solver.cpp — buffer management and command recording for the LBM solver
// ============================================================================

#include "solver.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace wt {

const char* precisionName(Precision p) {
    switch (p) {
    case Precision::FP32:  return "FP32";
    case Precision::FP16S: return "FP16S";
    default:               return "FP16C";
    }
}

static constexpr uint32_t kFarSdf = 0x48004800u;     // +8.0 twice, IEEE half

uint32_t bytesPerCell(Precision p) {
    const uint32_t ddf = p == Precision::FP32 ? 4u : 2u;
    return 19u * ddf + 1u /*flags*/ + 2u /*sdf*/ + 8u /*field*/;
}

FlowScaling scaleFlow(double re, float cells, float u, int model, int levels) {
    FlowScaling s;
    cells = std::max(cells, 1.f);
    const double fine = double(1 << levels);
    re = std::max(re, 1e-3);
    // A subgrid model is only needed once the grid can no longer resolve the
    // smallest eddies: with the Kolmogorov scale eta ~ L Re^(-3/4) and a
    // resolved simulation needing dx <~ 2 eta, that is Re > (2 L / dx)^(4/3).
    // Below it the flow is computed directly; the Smagorinsky model would only
    // add spurious viscosity (measured: +4% at tau = 0.515, +10% at 0.505 in
    // laminar channel flow).
    s.reResolved = float(std::pow(2.0 * cells * fine, 4.0 / 3.0));
    const bool les = model == 2 || (model == 0 && re > s.reResolved);
    s.smagorinsky = les ? 0.12f : 0.f;
    // Without a model the run cannot go past what the grid resolves: an
    // under-resolved direct simulation diverges within a few hundred steps
    // (every body, every speed from 1 m/s up, in --validate stability).
    // Laminar therefore simulates the highest Re the grid computes directly.
    const double target = les ? re : std::min(re, double(s.reResolved));
    // Floor: tau - 1/2 stays 17 FP32 ulps clear of 1/2 (6% viscosity
    // quantization), enough for Re ~1e7 at 48 cells. LES is on long before
    // that, and its eddy viscosity dwarfs the molecular one wherever the flow
    // is turbulent, so the floor barely moves the result.
    const double tauMin = 0.5 + 1e-6;
    s.tau = float(std::max(0.5 + 3.0 * u * cells / target, tauMin));
    s.reSimulated = float(3.0 * u * cells / (double(s.tau) - 0.5));
    s.limited = s.reSimulated < 0.99 * re;
    // Outer layer: 0.09 delta (Escudier 1966), with delta of a turbulent flat
    // plate as long as the body at its end, 0.37 L Re^(-1/5).
    s.mixLength = float(0.09 * 0.37 * cells * std::pow(double(s.reSimulated), -0.2));
    return s;
}

GasScaling scaleGas(double mach, double re, float cells) {
    // Heun with the third-order reconstruction is stable while the wave speeds
    // |u| + a of the three axes add up to about one cell per step. The bound uses
    // the stagnation speed of sound, the highest in the flow.
    const double a0 = std::sqrt(1.0 / (mach * mach) + 0.2);      // over the wind speed
    double u = 0.8 / (1.0 + 3.0 * a0);
    u = std::min(u, 0.04 * re / cells);                          // and nu <= 0.04
    return {float(u), float(u * cells / re)};
}

uint32_t Solver::bytesPerCell(const GridConfig& g) { return g.gas ? 51 : wt::bytesPerCell(g.precision); }

void Solver::create(gpu::Context& ctx, const GridConfig& g) {
    ctx_ = &ctx;
    g_   = g;
    if (g.gas) g_.precision = Precision::FP32;
    if (g.nx < 4 || g.ny < 1 || g.nz < 1)
        throw std::runtime_error("grid must be at least 4 cells long in x");
    const uint64_t n = cells();
    if (n >= (1ull << 32))
        throw std::runtime_error("grid exceeds 2^32 cells");

    const uint64_t need = n * bytesPerCell(g_);
    if (double(need) > 0.92 * double(ctx.vramBytes))
        throw std::runtime_error("grid needs " + std::to_string(need >> 20) + " MiB but the GPU has "
                                 + std::to_string(ctx.vramBytes >> 20) + " MiB");

    const VkDeviceSize ddfBytes = n * (g_.precision == Precision::FP32 ? 4 : 2);
    for (size_t q = 0; q < (g.gas ? 10u : 19u); ++q) ddf_[q] = ctx.createBuffer(ddfBytes, 0, gpu::Mem::Device);
    flags_ = ctx.createBuffer((n + 3) & ~3ull, 0, gpu::Mem::Device);
    sdf_   = ctx.createBuffer((n * 2 + 3) & ~3ull, 0, gpu::Mem::Device);
    field_ = ctx.createBuffer(n * 8, 0, gpu::Mem::Device);
    plane_ = ctx.createBuffer(VkDeviceSize(2) * g.ny * g.nz * 16, 0, gpu::Mem::Device);
    forceSum_ = ctx.createBuffer(16, 0, gpu::Mem::Device);
    forcePartials_ = ctx.createBuffer(VkDeviceSize(stepGroups()) * 16, 0, gpu::Mem::Device);

    // Statistics on a strided subsample of at most ~4M cells. An odd stride
    // keeps the samples from lining up in columns of the grid.
    statStride_ = uint32_t(std::max<uint64_t>(1, n / (1u << 22)));
    if (statStride_ > 1 && statStride_ % 2 == 0) ++statStride_;
    statCount_ = uint32_t((n - 1) / statStride_ + 1);
    statPrev_     = ctx.createBuffer(VkDeviceSize(statCount_) * 16, 0, gpu::Mem::Device);
    statPartials_ = ctx.createBuffer(VkDeviceSize(gpu::Context::groupCount(statCount_)) * 32, 0,
                                     gpu::Mem::Device);
    for (uint32_t s = 0; s < kSlots; ++s) {
        forceOut_[s] = ctx.createBuffer(16, 0, gpu::Mem::Readback);
        statOut_[s]  = ctx.createBuffer(32, 0, gpu::Mem::Readback);
    }

    const std::string p = std::to_string(uint32_t(g_.precision));
    loadStepKernels();
    init_      = ctx.loadKernel(g.gas ? "gas_init" : "init_p" + p);
    classify_  = ctx.loadKernel("classify_p" + p);
    probe_     = ctx.loadKernel("probe_p" + p);
    wallmask_  = ctx.loadKernel("wallmask");
    pinch_     = ctx.loadKernel("pinch");
    stats_     = ctx.loadKernel("stats");
    reduce_    = ctx.loadKernel("reduce");

    VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qi.queryType  = VK_QUERY_TYPE_TIMESTAMP;
    qi.queryCount = 2 * kSlots;
    gpu::check(vkCreateQueryPool(ctx.device, &qi, nullptr, &queries_), "query pool");

    // Everything starts as fluid with a far-away surface.
    ctx.fill(flags_, 0);
    ctx.fill(statPrev_, 0);
    ctx.fill(sdf_, kFarSdf);
}

void Solver::loadStepKernels() {
    const std::string p = std::to_string(uint32_t(g_.precision)), n = child_ || isChild_ ? "nest_" : "";
    for (uint32_t parity = 0; parity < 2; ++parity) {
        ctx_->destroyKernel(step_[parity]);
        ctx_->destroyKernel(stepForce_[parity]);
        if (g_.gas) {       // here the two are the stages of a step
            step_[parity]      = ctx_->loadKernel("gas", {parity, wgx_, wgy_});
            stepForce_[parity] = ctx_->loadKernel("gas_force", {parity, wgx_, wgy_});
            continue;
        }
        step_[parity]      = ctx_->loadKernel("step_" + n + "p" + p, {parity, wgx_, wgy_});
        stepForce_[parity] = ctx_->loadKernel("step_" + n + "force_p" + p, {parity, wgx_, wgy_});
    }
}

void Solver::destroy() {
    if (!ctx_) return;
    unrefine();
    auto& c = *ctx_;
    vkDeviceWaitIdle(c.device);
    c.destroyBuffer(imposed_);
    isChild_ = false; phase_ = half_ = 0;
    for (auto& b : ddf_) c.destroyBuffer(b);
    for (auto* b : {&flags_, &sdf_, &field_, &plane_, &planeOld_, &forcePartials_, &forceSum_, &statPrev_, &statPartials_})
        c.destroyBuffer(*b);
    for (uint32_t s = 0; s < kSlots; ++s) { c.destroyBuffer(forceOut_[s]); c.destroyBuffer(statOut_[s]); }
    for (auto* k : {&step_[0], &step_[1], &stepForce_[0], &stepForce_[1], &init_, &classify_,
                    &wallmask_, &pinch_, &probe_, &stats_, &reduce_})
        c.destroyKernel(*k);
    vkDestroyQueryPool(c.device, queries_, nullptr);
    ctx_ = nullptr;
}

// step.comp runs wgx_ x wgy_ x 1 workgroups over the grid.
uint32_t Solver::stepGroups() const {
    return ((g_.nx + wgx_ - 1) / wgx_) * ((g_.ny + wgy_ - 1) / wgy_) * g_.nz;
}

gpu::Bindings Solver::bindings() const {
    gpu::Bindings b = ctx_->emptyBindings();
    for (uint32_t q = 0; q < 19; ++q) if (ddf_[q].buf) b[q] = ddf_[q].buf;
    b[19] = flags_.buf;
    b[20] = sdf_.buf;
    b[21] = field_.buf;
    b[24] = imposed_.buf;
    return b;
}

StepPush Solver::push(bool writeField) const {
    StepPush p{};
    p.nx = g_.nx; p.ny = g_.ny; p.nz = g_.nz;
    p.t = uint32_t(t);
    p.tau0    = flow.tau;
    p.smag2   = flow.smagorinsky * flow.smagorinsky;
    p.turb    = flow.turbulence;
    p.bouzidi = flow.bouzidi ? 1.f : 0.f;
    p.wallModel = flow.wallModel ? 1u : 0u;
    p.sgs = flow.wale ? 1u : 0u;
    p.mixLength = flow.mixLength;
    p.uin[0]  = flow.uIn; p.uin[1] = flow.vIn;
    p.vortex[0] = flow.vortexX; p.vortex[1] = flow.vortexY; p.vortex[2] = flow.circulation;
    p.writeField = writeField ? 1u : 0u;
    p.faces = (g_.farFieldY ? 1u : 0u) | (g_.farFieldZ && !flow.periodicZ ? 2u : 0u) | (g_.periodicX ? 4u : 0u)
            | (flow.ground ? 8u : 0u) | (isChild_ ? 16u : 0u) | (g_.gas ? 32u : 0u);
    if (g_.gas) {
        p.tau0 = flow.nu;
        p.vortex[0] = flow.gamma; p.vortex[1] = flow.mach; p.vortex[2] = flow.sutherland; p.vortex[3] = flow.prandtl;
    }
    if (child_) {       // the ring starts three cells in from each coupled side (nest.glsl)
        const uint32_t lo[3] = {uint32_t(boxLo_[0] + 3), uint32_t(boxKind_ & 1u ? 0 : boxLo_[1] + 3),
                                uint32_t(boxKind_ & 2u ? 0 : boxLo_[2] + 3)};
        const uint32_t hi[3] = {uint32_t(boxHi_[0] - 3), uint32_t(boxHi_[1] - 3),
                                uint32_t(boxKind_ & 2u ? boxHi_[2] : boxHi_[2] - 3)};
        p.nest[0] = lo[0] | lo[1] << 16; p.nest[1] = lo[2] | hi[0] << 16; p.nest[2] = hi[1] | hi[2] << 16;
        p.aux[1] = boxKind_;
    }
    p.nest[3] = phase_ | half_ << 1;
    return p;
}

void Solver::applyGeometry(VkCommandBuffer cmd) {
    auto& c = *ctx_;
    const StepPush p = push(false);
    gpu::Context::computeBarrier(cmd);
    c.bind(cmd, classify_, bindings(), &p, sizeof p);
    gpu::Context::dispatchThreads(cmd, cells());
    gpu::Context::computeBarrier(cmd);
    // Close pockets on the road (pinch.comp): a few mark-and-fill rounds,
    // since each fill can wall in a neighbour.
    for (int round = 0; flow.ground && round < 4; ++round)
        for (uint32_t pass = 0; pass < 2; ++pass) {
            StepPush q = p;
            q.pad1 = pass;
            c.bind(cmd, pinch_, bindings(), &q, sizeof q);
            gpu::Context::dispatchThreads(cmd, cells());
            gpu::Context::computeBarrier(cmd);
        }
    c.bind(cmd, wallmask_, bindings(), &p, sizeof p);
    gpu::Context::dispatchThreads(cmd, cells());
    gpu::Context::computeBarrier(cmd);
    if (child_) { syncChild(); child_->applyGeometry(cmd); }
}

// ─── Nested grids ───────────────────────────────────────────────────────────

void Solver::unrefine() {
    if (!child_) return;
    child_->destroy();
    child_.reset();
    ctx_->destroyBuffer(shell_);
    for (auto* k : {&restrict_, &extract_, &prolong_}) ctx_->destroyKernel(*k);
    if (!isChild_) ctx_->destroyBuffer(imposed_);
    loadStepKernels();
}

uint32_t Solver::ghostSlots() const {
    return isChild_ ? 2 * (g_.ny * g_.nz + g_.nx * g_.nz + g_.nx * g_.ny) : 0;
}

uint32_t Solver::nestKind() const {
    const bool zFull = g_.nz == 1 || !(g_.farFieldZ && !flow.periodicZ);
    return (flow.ground ? 1u : 0u) | (zFull ? 2u : 0u) | (g_.nz == 1 ? 4u : 0u);
}

bool Solver::refineBox(std::array<int, 3> lo, std::array<int, 3> hi) {
    const int n[3] = {int(g_.nx), int(g_.ny), int(g_.nz)};
    boxKind_ = nestKind();
    const bool road = boxKind_ & 1u, zFull = boxKind_ & 2u;
    if (road) lo[1] = 0;
    if (zFull) { lo[2] = 0; hi[2] = n[2] - 1; }
    const int m = isChild_ ? 6 : 8;     // clear of our own faces
    // Whole 32 x 8 workgroups in the child where there is room.
    const int rx = lo[0] + (hi[0] - lo[0] + 16) / 16 * 16 - 1, ry = lo[1] + (hi[1] - lo[1] + 4) / 4 * 4 - 1;
    if (rx <= n[0] - 1 - m) hi[0] = rx;
    if (ry <= n[1] - 1 - m) hi[1] = ry;
    for (int a = 0; a < 3; ++a) {
        if (a == 2 && zFull) continue;
        if (hi[a] - lo[a] < 11 || hi[a] > n[a] - 1 - m || (lo[a] < m && !(a == 1 && road))) return false;
    }
    boxLo_ = lo; boxHi_ = hi;

    GridConfig g = g_;
    g.nx = uint32_t(2 * (hi[0] - lo[0] + 1));
    g.ny = uint32_t(2 * (hi[1] - lo[1] + 1) - (road ? 1 : 0));    // the road's row counts half
    g.nz = n[2] == 1 ? 1u : uint32_t(2 * (hi[2] - lo[2] + 1));
    g.farFieldY = true; g.farFieldZ = !zFull; g.periodicX = false;
    const uint64_t outer = outerBytes_ + cells() * bytesPerCell(g_);
    if (double(outer + uint64_t(g.nx) * g.ny * g.nz * bytesPerCell(g)) > 0.92 * double(ctx_->vramBytes)) return false;
    ctx_->fill(sdf_, kFarSdf);          // the body moves to the finer grid
    child_ = std::make_unique<Solver>();
    child_->isChild_ = true;
    child_->outerBytes_ = outer;
    child_->create(*ctx_, g);

    const std::string p = std::to_string(uint32_t(g_.precision));
    restrict_ = ctx_->loadKernel("restrict_p" + p);
    extract_  = ctx_->loadKernel("extract_p" + p);
    prolong_  = ctx_->loadKernel("prolong");
    loadStepKernels();
    child_->imposed_ = ctx_->createBuffer(VkDeviceSize(child_->ghostSlots()) * 2 * 48, 0, gpu::Mem::Device);
    const VkDeviceSize bx = hi[0] - lo[0] + 5, by = hi[1] - lo[1] + 5, bz = hi[2] - lo[2] + (zFull ? 1 : 5);
    shell_ = ctx_->createBuffer(8 * (by * bz + bx * bz + bx * by) * 48, 0, gpu::Mem::Device);
    // Ours: the ghosts (if we are a child) and the cover ring.
    const VkDeviceSize ring = 2 * (by * bz + bx * bz + bx * by);
    ctx_->destroyBuffer(imposed_);
    imposed_ = ctx_->createBuffer((VkDeviceSize(ghostSlots()) * 2 + ring) * 48, 0, gpu::Mem::Device);
    syncChild();
    return true;
}

bool Solver::refineAround(std::array<float, 3> lo, std::array<float, 3> hi, float length, int levels,
                          RefineMargin m) {
    unrefine();
    refinedFor_ = length;
    if (levels <= 0) return true;
    if (g_.gas) return false;       // the grids couple through the LBM's stress
    // Each box clears the next finer one by a tenth of the body, at least 12 of
    // its own cells, and by twice that in the wake.
    float side = 0.f, down = 0.f;
    for (int l = 1; l < levels; ++l) {
        const float gap = std::max(0.1f * length, 12.f / float(1 << l));
        side += gap; down += 2.f * gap;
    }
    // The finest keeps 8 of our cells to the body: the coupling takes the first
    // five, and a body reaching into those read 8 % too much drag.
    const float s = std::max(m.side * length, 8.f) + side;
    const float up3[3] = {std::max(m.up * length, 8.f) + side, s, s};
    const float dn3[3] = {std::max(m.down * length, 8.f) + down, s, s};
    std::array<int, 3> a{}, b{};
    for (int k = 0; k < 3; ++k) {
        a[size_t(k)] = int(std::floor(lo[size_t(k)] - up3[k]));
        b[size_t(k)] = int(std::ceil(hi[size_t(k)] + dn3[k]));
    }
    if (!refineBox(a, b)) return false;
    auto toChild = [&](std::array<float, 3> p) {
        for (size_t k = 0; k < 3; ++k) {
            const bool same = k == 2 && (boxKind_ & 4u);
            if (!same) p[k] = 2.f * (p[k] - (k == 1 && (boxKind_ & 1u) ? 0.25f : float(boxLo_[k]) - 0.25f));
        }
        return p;
    };
    return child_->refineAround(toChild(lo), toChild(hi), 2.f * length, levels - 1, m);
}

bool Solver::refinementHolds(std::array<float, 3> lo, std::array<float, 3> hi, float length, int levels) const {
    if (this->levels() != levels) return false;
    if (levels == 0) return true;
    if (nestKind() != boxKind_ || length < 0.7f * refinedFor_ || length > 1.5f * refinedFor_) return false;
    // At least the six cells the coupling needs, of the eight refineAround leaves.
    lo = toFinest(lo); hi = toFinest(hi);
    const auto& f = finest().g_;
    const float n[3] = {float(f.nx), float(f.ny), float(f.nz)}, m = 6.f * fineScale();
    for (size_t k = 0; k < 3; ++k) {
        if (k == 2 && (boxKind_ & 2u)) continue;
        if ((lo[k] < m && !(k == 1 && (boxKind_ & 1u))) || hi[k] > n[k] - 1.f - m) return false;
    }
    return true;
}

std::array<float, 3> Solver::toFinest(std::array<float, 3> p) const {
    if (!child_) return p;
    for (size_t k = 0; k < 3; ++k)
        if (!(k == 2 && (boxKind_ & 4u)))
            p[k] = 2.f * (p[k] - (k == 1 && (boxKind_ & 1u) ? 0.25f : float(boxLo_[k]) - 0.25f));
    return child_->toFinest(p);
}

// Same lattice speed on every grid, so a force goes with the area in cells; in
// 2D, one cell of span on both, with the length.
double Solver::forceScale() const {
    return child_ ? (boxKind_ & 4u ? 0.5 : 0.25) * child_->forceScale() : 1.0;
}

void Solver::syncChild() {
    FlowParams& f = child_->flow;
    f = flow;
    f.tau = 0.5f + 2.f * (flow.tau - 0.5f);     // same viscosity: nu_lattice = nu dt / dx^2
    f.mixLength = 2.f * flow.mixLength;
    f.turbulence = 0.f;
    f.circulation = 0.f;
    child_->t = 2 * t;
    if (child_->child_) child_->syncChild();
}

void Solver::restrictChild(VkCommandBuffer cmd) {
    StepPush p = child_->push(false);
    const StepPush own = push(false);
    for (int k = 0; k < 3; ++k) p.nest[k] = own.nest[k];
    p.aux[0] = 6 * ghostSlots();
    p.aux[1] = boxKind_;
    auto b = child_->bindings();
    b[24] = imposed_.buf;
    const uint32_t dx = uint32_t(boxHi_[0] - boxLo_[0] - 5), dy = uint32_t(boxHi_[1] - boxLo_[1] - (boxKind_ & 1u ? 2 : 5)),
                   dz = uint32_t(boxHi_[2] - boxLo_[2] - (boxKind_ & 2u ? -1 : 5));
    ctx_->bind(cmd, restrict_, b, &p, sizeof p);
    gpu::Context::dispatchThreads(cmd, 2ull * (uint64_t(dy) * dz + uint64_t(dx) * dz + (boxKind_ & 2u ? 0ull : uint64_t(dx) * dy)));
    gpu::Context::computeBarrier(cmd);
}

void Solver::prolongChild(VkCommandBuffer cmd, uint32_t half) {
    const StepPush own = push(false);
    auto b = bindings();
    b[24] = shell_.buf;
    ctx_->bind(cmd, extract_, b, &own, sizeof own);
    gpu::Context::dispatchThreads(cmd, shell_.size / 48);
    gpu::Context::computeBarrier(cmd);
    StepPush p = child_->push(false);
    for (int k = 0; k < 3; ++k) p.nest[k] = own.nest[k];
    p.aux[0] = 3 * half * child_->ghostSlots();
    p.aux[1] = boxKind_;
    b = ctx_->emptyBindings();
    b[23] = shell_.buf;
    b[24] = child_->imposed_.buf;
    ctx_->bind(cmd, prolong_, b, &p, sizeof p);
    gpu::Context::dispatchThreads(cmd, child_->ghostSlots());
    gpu::Context::computeBarrier(cmd);
}

// Room for the wall model's store (wmIndex in stream.glsl), four floats per cell behind the
// outlet planes. Made when the model is first used; the old buffer may still be
// in flight, so it lives as long as the solver.
void Solver::growPlane(VkCommandBuffer cmd) {
    planeOld_ = plane_;
    plane_ = ctx_->createBuffer(planeOld_.size + (cells() + 3) / 4 * 64, 0, gpu::Mem::Device);
    const VkBufferCopy all{0, 0, planeOld_.size};
    vkCmdCopyBuffer(cmd, planeOld_.buf, plane_.buf, 1, &all);
    vkCmdFillBuffer(cmd, plane_.buf, planeOld_.size, VK_WHOLE_SIZE, 0);
    gpu::Context::computeBarrier(cmd);
}

void Solver::stepOnce(VkCommandBuffer cmd, bool field, bool sums) {
    if (g_.gas) {
        auto b = bindings();
        b[22] = forcePartials_.buf;
        const StepPush p = push(field);
        for (uint32_t stage = 0; stage < 2; ++stage) {
            ctx_->bind(cmd, sums && stage == 1 ? stepForce_[1] : step_[stage], b, &p, sizeof p);
            vkCmdDispatch(cmd, (g_.nx + wgx_ - 1) / wgx_, (g_.ny + wgy_ - 1) / wgy_, g_.nz);
            gpu::Context::computeBarrier(cmd);
        }
        ++t;
        return;
    }
    if (child_) restrictChild(cmd);
    if (flow.wallModel && !child_ && !planeOld_.buf) growPlane(cmd);
    auto b = bindings();
    b[22] = forcePartials_.buf;
    b[23] = plane_.buf;
    const uint32_t parity = uint32_t(t & 1);
    const StepPush p = push(field);
    ctx_->bind(cmd, sums && !child_ ? stepForce_[parity] : step_[parity], b, &p, sizeof p);
    vkCmdDispatch(cmd, (g_.nx + wgx_ - 1) / wgx_, (g_.ny + wgy_ - 1) / wgy_, g_.nz);
    gpu::Context::computeBarrier(cmd);
    ++t;
    if (!child_) return;
    prolongChild(cmd, 1 - child_->phase_);
    child_->half_ = 0;
    child_->stepOnce(cmd, false, false);
    child_->half_ = 1;
    child_->stepOnce(cmd, field, sums);
    child_->half_ = 0;
    child_->phase_ ^= 1;
}

void Solver::reset(VkCommandBuffer cmd) {
    t = 0;
    auto b = bindings();
    b[23] = plane_.buf;
    const StepPush p = push(true);
    gpu::Context::computeBarrier(cmd);
    ctx_->bind(cmd, init_, b, &p, sizeof p);
    gpu::Context::dispatchThreads(cmd, cells());
    vkCmdFillBuffer(cmd, statPrev_.buf, 0, VK_WHOLE_SIZE, 0);
    if (planeOld_.buf) vkCmdFillBuffer(cmd, plane_.buf, planeOld_.size, VK_WHOLE_SIZE, 0);   // wall model's store
    gpu::Context::computeBarrier(cmd);
    if (child_) {
        syncChild();
        child_->reset(cmd);
        primeChild(cmd);
    }
}

void Solver::primeChild(VkCommandBuffer cmd) {
    if (!child_) return;
    syncChild();
    child_->phase_ = child_->half_ = 0;
    gpu::Context::computeBarrier(cmd);
    prolongChild(cmd, 0);
    child_->primeChild(cmd);
}

void Solver::recordSteps(VkCommandBuffer cmd, uint32_t n, bool field, bool forces,
                         uint32_t slot, bool timestamps) {
    auto& c = *ctx_;
    if (child_) syncChild();
    if (timestamps) {
        vkCmdResetQueryPool(cmd, queries_, 2 * slot, 2);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_NONE, queries_, 2 * slot);
    }
    for (uint32_t i = 0; i < n; ++i) stepOnce(cmd, field && i + 1 == n, forces && i + 1 == n);
    if (timestamps)
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, queries_, 2 * slot + 1);

    if (forces && n > 0) {
        const Solver& body = finest();      // the body is on the finest grid
        struct { uint32_t count, K, maxMask, pad; } rp{body.stepGroups(), 1, 0, 0};
        auto rb = c.emptyBindings();
        rb[22] = body.forcePartials_.buf;
        rb[23] = forceSum_.buf;
        c.bind(cmd, reduce_, rb, &rp, sizeof rp);
        vkCmdDispatch(cmd, 1, 1, 1);
        gpu::Context::computeBarrier(cmd);
        const VkBufferCopy region{0, 0, 16};
        vkCmdCopyBuffer(cmd, forceSum_.buf, forceOut_[slot].buf, 1, &region);
        gpu::Context::computeBarrier(cmd);
    }
}

void Solver::recordStats(VkCommandBuffer cmd, uint32_t slot) {
    auto& c = *ctx_;
    auto b = bindings();
    b[22] = statPrev_.buf;
    b[23] = statPartials_.buf;
    struct { uint32_t N, stride, count, pad; } sp{uint32_t(cells()), statStride_, statCount_, 0};
    c.bind(cmd, stats_, b, &sp, sizeof sp);
    gpu::Context::dispatchThreads(cmd, statCount_);
    gpu::Context::computeBarrier(cmd);

    // Second vec4 of each partial is (max|u|, kinetic energy): bit 4 = max.
    struct { uint32_t count, K, maxMask, pad; } rp{gpu::Context::groupCount(statCount_), 2, 1u << 4, 0};
    auto rb = c.emptyBindings();
    rb[22] = statPartials_.buf;
    rb[23] = statOut_[slot].buf;
    c.bind(cmd, reduce_, rb, &rp, sizeof rp);
    vkCmdDispatch(cmd, 2, 1, 1);
    gpu::Context::computeBarrier(cmd);
    if (child_) finest().recordStats(cmd, slot);
}

std::array<double, 3> Solver::forces(uint32_t slot) const {
    vmaInvalidateAllocation(ctx_->vma, forceOut_[slot].alloc, 0, VK_WHOLE_SIZE);
    const float* f = static_cast<const float*>(forceOut_[slot].map);
    const double k = forceScale();
    return {k * f[0], k * f[1], k * f[2]};
}

Stats Solver::stats(uint32_t slot) const {
    vmaInvalidateAllocation(ctx_->vma, statOut_[slot].alloc, 0, VK_WHOLE_SIZE);
    const float* v = static_cast<const float*>(statOut_[slot].map);
    Stats s;
    s.samples  = uint32_t(v[3]);
    s.residual = v[1] > 0.f ? std::sqrt(v[0] / v[1]) : 1.f;
    s.rhoMean  = v[3] > 0.f ? v[2] / v[3] : 1.f;
    s.maxU     = v[4];
    s.kinetic  = v[5];
    if (child_) {       // the fastest flow is at the body; a NaN counts as fastest
        const float fine = finest().stats(slot).maxU;
        if (std::isfinite(s.maxU) && !(fine <= s.maxU)) s.maxU = fine;
    }
    return s;
}

double Solver::lastBatchMs(uint32_t slot) const {
    uint64_t ts[2] = {};
    vkGetQueryPoolResults(ctx_->device, queries_, 2 * slot, 2, sizeof ts, ts, sizeof(uint64_t),
                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    return double(ts[1] - ts[0]) * ctx_->timestampPeriodNs * 1e-6;
}

void Solver::probe(std::vector<float>& rhoU) {
    auto& c = *ctx_;
    if (g_.gas) {
        rhoU.resize(cells() * 4);
        std::vector<float> v(cells());
        for (size_t k = 0; k < 4; ++k) {
            c.download(ddf_[k], v.data(), cells() * 4);
            for (size_t n = 0; n < v.size(); ++n) rhoU[4 * n + k] = v[n];
        }
        return;
    }
    gpu::Buffer out = c.createBuffer(cells() * 16, 0, gpu::Mem::Device);
    auto b = bindings();
    b[22] = out.buf;
    b[23] = plane_.buf;
    const StepPush p = push(false);
    c.submitNow([&](VkCommandBuffer cmd) {
        gpu::Context::computeBarrier(cmd);
        c.bind(cmd, probe_, b, &p, sizeof p);
        gpu::Context::dispatchThreads(cmd, cells());
    });
    rhoU.resize(cells() * 4);
    c.download(out, rhoU.data(), cells() * 16);
    c.destroyBuffer(out);
}

void Solver::probeAll(std::vector<float>& a) {
    probe(a);
    if (!child_) return;
    std::vector<float> f;
    child_->probeAll(f);
    const auto& c = child_->g_;
    const int kz = boxKind_ & 4u ? 1 : 2, yShift = boxKind_ & 1u ? 1 : 0;
    const int rim = 3;      // the ring and everything inside it
    for (int z = boxLo_[2] + (boxKind_ & 2u ? 0 : rim); z <= boxHi_[2] - (boxKind_ & 2u ? 0 : rim); ++z)
        for (int y = boxKind_ & 1u ? 1 : boxLo_[1] + rim; y <= boxHi_[1] - rim; ++y)
            for (int x = boxLo_[0] + rim; x <= boxHi_[0] - rim; ++x) {
                double s[4] = {};
                for (int k = 0; k < 4 * kz; ++k) {
                    const size_t fx = size_t(2 * (x - boxLo_[0]) + (k & 1));
                    const size_t fy = size_t(2 * (y - boxLo_[1]) + ((k >> 1) & 1) - yShift);
                    const size_t fz = kz == 1 ? 0 : size_t(2 * (z - boxLo_[2]) + (k >> 2));
                    for (size_t i = 0; i < 4; ++i) s[i] += f[4 * ((fz * c.ny + fy) * c.nx + fx) + i];
                }
                for (size_t i = 0; i < 4; ++i)
                    a[4 * ((size_t(z) * g_.ny + size_t(y)) * g_.nx + size_t(x)) + i] = float(s[i] / (4 * kz));
            }
}

} // namespace wt
