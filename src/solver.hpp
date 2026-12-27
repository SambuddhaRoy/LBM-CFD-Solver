#pragma once
// ============================================================================
// solver.hpp — D3Q19 lattice Boltzmann solver on the GPU.
//
// Memory per cell: 19 distributions (2 B each in FP16, 4 B in FP32), a flag
// byte, a 16-bit signed distance and an 8-byte render field: 49 B in FP16,
// 87 B in FP32. The distributions are streamed in place (Esoteric-Pull), so
// there is a single copy of them.
//
// A solver can hold a finer one around the body (refine, shaders/nest.glsl), and
// that one another. The outer solver drives them all: steps, forces and the body
// are given in its cells, whatever the depth.
// ============================================================================

#include "vk.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace wt {

enum class Precision : uint32_t { FP32 = 0, FP16S = 1, FP16C = 2 };
const char* precisionName(Precision p);
uint32_t    bytesPerCell(Precision p);

struct GridConfig {
    uint32_t  nx = 256, ny = 128, nz = 128;
    Precision precision = Precision::FP16C;
    bool      farFieldY = true;    // false: periodic in Y
    bool      farFieldZ = true;    // false: periodic in Z (2D runs use nz = 1)
    bool      periodicX = false;   // true: no inlet/outlet, periodic in X (test flows)
    bool      gas       = false;   // compressible Navier-Stokes (gas.comp) instead of lattice Boltzmann; always FP32
};

struct FlowParams {
    float tau         = 0.52f;     // molecular relaxation time, nu = (tau - 1/2)/3
    float smagorinsky = 0.12f;     // Smagorinsky constant; 0 disables LES
    float turbulence  = 0.f;       // inlet perturbation, fraction of the inlet speed
    float uIn         = 0.08f;     // inlet speed along +x, lattice units
    float vIn         = 0.f;       // ... along +y
    bool  bouzidi     = true;      // interpolated walls (else halfway bounce-back)
    bool  ground      = false;     // moving road at y = 0, wall at y = 1/2 (apply geometry after changing)
    bool  periodicZ   = false;     // Z faces periodic whatever the grid says (apply geometry after changing)
    bool  wallModel   = false;     // law-of-the-wall slip at body walls (high Re, see stream.glsl)
    float vortexX = 0.f, vortexY = 0.f, circulation = 0.f;   // far-field vortex correction (2D lifting body; 0 = off)
    float mixLength   = 0.f;       // wall model: see FlowScaling
    bool  wale        = false;     // WALE instead of Smagorinsky (same constant scaled; see step.comp)
    // Compressible solver only. It reads nu, uIn and ground from above too.
    float nu = 0.f, mach = 2.f, gamma = 1.4f, sutherland = 0.383f, prandtl = 0.71f;
};

// Circulation of a section from its lift per unit span (Kutta-Joukowski),
// followed over ~2000 steps so the far-field faces see no force noise.
inline float followCirculation(float now, double lift, float uIn, float span, uint32_t steps) {
    const float w = float(steps) / (float(steps) + 2000.f);
    return now + w * (float(lift) / (uIn * span) - now);
}

struct Stats {
    float    residual = 1.f;       // sqrt(sum|u - u_prev|^2 / sum|u|^2) between samples
    float    rhoMean  = 1.f;
    float    maxU     = 0.f;
    float    kinetic  = 0.f;       // sum of 1/2 rho u^2 over the sampled cells
    uint32_t samples  = 0;
};

// Relaxation time and turbulence model for a body `cells` long at lattice
// speed `u` that should see Reynolds number `re`. model: 0 auto, 1 laminar,
// 2 LES. Shared by the app and the stability suite, so the suite tests the
// policy the app runs. With `levels` finer grids round the body, `cells` and the
// result are the outer grid's, but what the finest one resolves decides.
struct FlowScaling {
    float tau = 0.6f, smagorinsky = 0.f;
    float reSimulated = 0.f;
    float mixLength = 0.f;     // outer mixing length of the body's boundary layer, cells (wall model)
    float reResolved = 0.f;    // highest Re the grid resolves without a model
    bool  limited = false;     // reSimulated < re
};
FlowScaling scaleFlow(double re, float cells, float u, int model, int levels = 0);

// Lattice speed and viscosity for a compressible run: the speed is as high as the
// time step's stability allows (one step is one unit of time, so the speed sets
// it) at Mach number `mach` for a body `cells` long at Reynolds number `re`.
struct GasScaling { float uIn = 0.1f, nu = 0.f; };
GasScaling scaleGas(double mach, double re, float cells);

// Mirror of `Params` in shaders/lattice.glsl.
struct StepPush {
    uint32_t nx, ny, nz, t;
    float    tau0, smag2, turb, bouzidi;
    float    uin[4];
    uint32_t writeField, faces, pad1, wallModel;
    uint32_t sgs;
    float    mixLength;
    uint32_t pad2[2];
    float    vortex[4];
    uint32_t nest[4], aux[4];
};
static_assert(sizeof(StepPush) == 128);

// Clearance round the body of the finest grid, in body lengths.
struct RefineMargin { float up = 0.15f, down = 0.5f, side = 0.15f; };

class Solver {
public:
    static constexpr uint32_t kSlots = 2;   // readback slots for frames in flight

    void create(gpu::Context& ctx, const GridConfig& g);
    void destroy();

    // After writing the signed distance field (see geometry.hpp): rebuild cell
    // types and keep the running flow, reviving cells the body uncovered.
    void applyGeometry(VkCommandBuffer cmd);
    // Equilibrium at the inlet velocity everywhere; restarts the flow.
    void reset(VkCommandBuffer cmd);

    // Records n steps. The last one writes the render field if `field` and
    // sums the momentum-exchange force into readback slot `slot` if `forces`.
    void recordSteps(VkCommandBuffer cmd, uint32_t n, bool field, bool forces,
                     uint32_t slot = 0, bool timestamps = false);
    // Residual, mean density, peak speed from the render field (needs a step
    // with field = true before it).
    void recordStats(VkCommandBuffer cmd, uint32_t slot = 0);

    // Valid once the submission that recorded them has completed.
    std::array<double, 3> forces(uint32_t slot = 0) const;   // lattice units
    Stats  stats(uint32_t slot = 0) const;
    double lastBatchMs(uint32_t slot = 0) const;              // needs timestamps

    // Puts `levels` nested grids round a body whose bounds are lo..hi in this
    // grid's cells, each with cells half as large as the one outside it. Set
    // flow.ground and flow.periodicZ first; apply the geometry and reset after.
    // Returns false (and refines less) if a box does not fit in the tunnel or in
    // GPU memory.
    bool refineAround(std::array<float, 3> lo, std::array<float, 3> hi, float length, int levels,
                      RefineMargin margin = {});
    void unrefine();
    // Whether the grids refineAround made still suit the body after it changed.
    bool refinementHolds(std::array<float, 3> lo, std::array<float, 3> hi, float length, int levels) const;
    // Hands the finer grids our present state at their edges. reset does this;
    // call it after writing populations directly (tests).
    void primeChild(VkCommandBuffer cmd);
    Solver*       child()       { return child_.get(); }
    const Solver* child() const { return child_.get(); }
    Solver&       finest()       { return child_ ? child_->finest() : *this; }
    const Solver& finest() const { return child_ ? child_->finest() : *this; }
    int   levels() const { return child_ ? 1 + child_->levels() : 0; }
    // Position in this grid's cells -> the finest grid's; one of its cells is
    // 1 / fineScale() of ours.
    std::array<float, 3> toFinest(std::array<float, 3> p) const;
    float fineScale() const { return child_ ? 2.f * child_->fineScale() : 1.f; }
    // Where the child's cell (0, 0, 0) sits in our cells; its cells are half ours.
    std::array<float, 3> childOrigin() const {
        return {float(boxLo_[0]) - 0.25f, boxKind_ & 1u ? 0.25f : float(boxLo_[1]) - 0.25f,
                boxKind_ & 4u ? 0.f : float(boxLo_[2]) - 0.25f};
    }
    // Forces on the finest grid in units of this one's.
    double forceScale() const;
    // Cell updates per step of this grid, all levels together; cells stored.
    uint64_t updatesPerStep() const { return cells() + (child_ ? 2 * child_->updatesPerStep() : 0); }
    uint64_t totalCells() const { return cells() + (child_ ? child_->totalCells() : 0); }

    // Exact FP32 (rho, ux, uy, uz) of every cell; submits and waits. Compressible
    // runs keep their state as it is: ddf(0..4) = rho, u, v, w, p.
    void probe(std::vector<float>& rhoU);
    // The same with the cells under a finer grid averaged from it.
    void probeAll(std::vector<float>& rhoU);

    bool created() const { return ctx_ != nullptr; }
    const GridConfig& grid() const { return g_; }
    uint64_t cells() const { return uint64_t(g_.nx) * g_.ny * g_.nz; }
    static uint32_t bytesPerCell(const GridConfig& g);
    gpu::Bindings bindings() const;
    const gpu::Buffer& sdf()   const { return sdf_; }
    const gpu::Buffer& ddf(uint32_t q) const { return ddf_[q]; }   // tests: direct state upload
    const gpu::Buffer& flags() const { return flags_; }
    const gpu::Buffer& field() const { return field_; }

    FlowParams flow;
    uint64_t   t = 0;     // steps taken since reset; parity drives the streaming

private:
    StepPush push(bool writeField) const;
    uint32_t stepGroups() const;
    void loadStepKernels();
    bool refineBox(std::array<int, 3> lo, std::array<int, 3> hi);
    void syncChild();                                         // flow of the child from ours
    void growPlane(VkCommandBuffer cmd);
    void stepOnce(VkCommandBuffer cmd, bool field, bool sums);
    void restrictChild(VkCommandBuffer cmd);
    void prolongChild(VkCommandBuffer cmd, uint32_t half);    // into that half of its ghost store
    uint32_t ghostSlots() const;
    uint32_t nestKind() const;                                // NEST_ bits a child would get now

    gpu::Context* ctx_ = nullptr;
    GridConfig    g_;
    std::array<gpu::Buffer, 19> ddf_;
    gpu::Buffer flags_, sdf_, field_, plane_, planeOld_, forcePartials_, forceSum_, statPrev_, statPartials_;
    std::array<gpu::Buffer, kSlots> forceOut_, statOut_;
    uint32_t statCount_ = 0, statStride_ = 1;
    // step.comp workgroup shape. A sweep on an RTX 5070 Ti (32x8, 32x4,
    // 32x2, 64x4, 64x1, 128x2, 256x1) put 32-wide rows clearly ahead: each
    // warp then covers exactly one row segment.
    static constexpr uint32_t wgx_ = 32, wgy_ = 8;

    gpu::Kernel step_[2], stepForce_[2];      // [parity]
    gpu::Kernel init_, classify_, wallmask_, pinch_, probe_, stats_, reduce_;
    gpu::Kernel restrict_, extract_, prolong_;

    std::unique_ptr<Solver> child_;           // the finer grid inside this one
    std::array<int, 3> boxLo_{}, boxHi_{};    // what it covers, our cells (inclusive)
    uint32_t boxKind_ = 0;                    // NEST_ bits of nest.glsl
    bool     isChild_ = false;
    float    refinedFor_ = 0.f;               // body length at refineAround
    uint64_t outerBytes_ = 0;                 // child: memory of the grids outside it
    uint32_t phase_ = 0, half_ = 0;           // child: ghost store half with the parent's t; second half step
    gpu::Buffer imposed_, shell_;
    VkQueryPool queries_ = VK_NULL_HANDLE;
};

} // namespace wt
