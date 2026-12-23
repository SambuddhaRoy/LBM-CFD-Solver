// ============================================================================
// stream.glsl — the load half of a step: Esoteric-Pull streaming with
// halfway / Bouzidi bounce-back, folded straight into raw moments. Shared by
// step.comp and probe.comp so the readback used by tests and validation sees
// exactly what the solver sees. Requires bindings 1 (flags), 2 (sdf) and
// 3 (render field, read by the wall model).
// ============================================================================

layout(std430, set = 0, binding = 1) readonly buffer Flags { uint8_t flags[]; };
layout(std430, set = 0, binding = 2) readonly buffer Sdf { float16_t sdf[]; };
layout(std430, set = 0, binding = 3) buffer Field { f16vec4 field[]; };   // rho - 1, u

bool isSolid(uint idx) { return (uint(flags[idx]) & FLAG_SOLID) != 0u; }

// Fraction of the link from fluid cell n to solid cell s at which the wall
// sits, from the signed distance at both ends. 1/2 is halfway bounce-back.
// Recomputed where needed rather than cached: wall cells are rare, and a
// per-direction cache would cost every cell 19 registers.
float linkQ(uint n, uint s) {
    if (pc.bouzidi == 0.0) return 0.5;
    const float phiF = float(sdf[n]);
    const float d = phiF - float(sdf[s]);
    return d > 1e-6 ? clamp(phiF / d, 0.0, 1.0) : 0.5;
}

// Bit q of the result: the population arriving along c_q comes from a solid
// cell (n - c_q) and must be bounced back instead.
uint wallLinks(const Nbr b) {
    uint solid = 0u;
    [[unroll]] for (uint i = 1u; i < 19u; i += 2u) {
        if (isSolid(nb(b, i + 1u))) solid |= 1u << i;          // n - c_i
        if (isSolid(nb(b, i)))      solid |= 1u << (i + 1u);   // n + c_i
    }
    return solid;
}

// Net mass the body's wall links add to the flow (sum of returned minus sent
// populations) and the sum of their lattice weights; step.comp reduces both,
// and the solver turns them into wallLeak, the correction per unit weight that
// cancels the net flux (see the wall model below).
float exNet = 0.0, exWeight = 0.0;
float wallLeak = 0.0;

// Raw moments of the shifted populations: everything the collision needs.
struct Moments {
    float rhom1;                                  // sum f~ = rho - 1
    vec3  mom;                                    // sum c f~ = rho u
    float sxx, syy, szz, sxy, syz, sxz;           // sum c c f~
    float tauw;                                   // wall model relaxation time (0: none)
};

void addPop(inout Moments m, uint q, float f) {
    const vec3 c = vec3(C[q]);
    m.rhom1 += f;
    m.mom   += c * f;
    m.sxx += c.x*c.x*f; m.syy += c.y*c.y*f; m.szz += c.z*c.z*f;
    m.sxy += c.x*c.y*f; m.syz += c.y*c.z*f; m.sxz += c.x*c.z*f;
}

// ─── Wall model ─────────────────────────────────────────────────────────────
// At high Reynolds number the first cell sits far out in the log layer
// (y+ ~ 100-1000), where no-slip bounce-back makes the near-wall gradient,
// and with it the skin friction and boundary-layer growth, wrong by an order
// of magnitude. With pc.wallModel set, a wall cell instead:
//
//   1. samples the velocity WM_PROBE cells further out along the wall normal
//      (the render field, which cells near the body write every step,
//      filtered [1 2 1] per axis) and finds the friction velocity u_tau
//      there from Spalding's law of the wall;
//   2. takes the law-of-the-wall velocity u_c at the reference distance
//      y = WM_REF, and the log-layer eddy viscosity nu_eff = nu0 + kappa u_tau y D^2 (van Driest
//      damping D), floored at tau = 0.52, as its relaxation time;
//   3. bounces back off a wall sliding at u_s = u_c - u_tau^2 y / nu_eff, so
//      that nu_eff carries the wall stress u_tau^2 across the gap y once the
//      cell moves at u_c.
//
// Lessons from getting this stable on a NACA 0012 at Re 6e6:
//   - u_s must not come from the cell's own velocity: that feeds back through
//     the bounce-back and drives an odd-even (checkerboard) mode along the
//     wall. Sampled further out and filtered, the wall is an ordinary moving
//     wall like the road.
//   - At tau ~ 1/2 the wall cell still rings; at 128 cells per chord
//     tau >= 0.515 was stable, 0.51 was not (0.52 also at 256). The floor
//     stiffens the cell's coupling to the flow above.
//   - The slip must run along the true tangent t (see below).
//   - y must be the same for every wall cell. With each cell's own distance,
//     cells at the staircase steps (y ~ 0) slide far slower than those on the
//     terraces, the mass the two exchange with the wall no longer cancels, and
//     the airfoil swallows fluid: 0.0064 U c at 256 cells per chord, which reads
//     as 2 x 0.0064 = 0.013 of extra C_D at zero incidence.
//   - What net flux remains is measured each batch and taken back evenly over
//     all wall links (wallLeak, leak.comp).
//   C_D at 0 deg, 256 cells: 0.0200 without the last two, 0.0107 with zero net
//   flux only, 0.0071 with both; measured 0.0081, k-omega SST 0.0070.
//
// The model is for high Reynolds numbers (FlowParams::wallModel, off by
// default): below y+ ~ 5 u_s = 0, but the tau floor still applies.
// The sampled field lags at most one step (it is written in the same
// dispatch), so wall-modelled runs are reproducible only to that level.
const float KAPPA = 0.41, E_WALL = 9.8;   // log law u+ = ln(E y+) / kappa
const float WM_PROBE = 2.0;               // sample distance along the normal, cells
const float WM_REF = 1.0;                 // distance at which the slip is evaluated, cells

// Spalding: y+ = u+ + (e^{k u+} - 1 - k u+ - (k u+)^2/2 - (k u+)^3/6) / E.
float spalding(float up, out float dydu) {
    const float x = KAPPA * min(up, 60.0);
    const float ex = exp(x), p2 = 1.0 + x + 0.5*x*x;
    dydu = 1.0 + KAPPA * (ex - p2) / E_WALL;
    return up + (ex - p2 - x*x*x/6.0) / E_WALL;
}
float logLaw(float yp) { return yp < 11.0 ? yp : log(E_WALL * yp) / KAPPA; }

// u+ at a given y+ (Newton; y+(u+) is monotone and convex).
float uPlus(float yp) {
    float up = logLaw(yp);
    for (int k = 0; k < 4; ++k) {
        float d; const float g = spalding(up, d) - yp;
        up = max(up - g / d, 1e-4);
    }
    return up;
}

// u+ from the local Reynolds number R = y u / nu, i.e. y+ = R / u+ (Newton on
// u+ + f(u+) - R / u+, monotone in u+).
float uPlusFromR(float R) {
    float up = sqrt(R);
    if (R > 121.0) { up = 20.0; for (int k = 0; k < 3; ++k) up = log(E_WALL * R / up) / KAPPA; }
    for (int k = 0; k < 4; ++k) {
        float d; const float g = spalding(up, d) - R / up;
        up = clamp(up - g / (d + R / (up*up)), 1e-4, max(sqrt(R), 1e-4));
    }
    return up;
}

// Bouzidi weight of the slip term on the link along c_q (wall cell n - c_q).
float slipScale(const Nbr b, uint q) {
    const float s = linkQ(b.n, nb(b, (q & 1u) != 0u ? q + 1u : q - 1u));
    return s >= 0.5 ? 0.5 / s : 1.0;
}

// Velocity around cell c from the field of the fluid cells, filtered [1 2 1]
// along each axis: that cancels the odd-even mode exactly, which the slip
// would otherwise feed (see above).
vec3 nearVelocity(ivec3 c) {
    const ivec3 hi = ivec3(pc.Nx, pc.Ny, pc.Nz) - 1;
    vec3 u = vec3(0.0);
    float ws = 0.0;
    for (int k = 0; k < 27; ++k) {
        const ivec3 o = ivec3(k % 3, (k / 3) % 3, k / 9) - 1;
        const ivec3 q = clamp(c + o, ivec3(0), hi);
        const uint i = (uint(q.z) * pc.Ny + uint(q.y)) * pc.Nx + uint(q.x);
        const float w = float((2 - abs(o.x)) * (2 - abs(o.y)) * (2 - abs(o.z)));
        if (!isSolid(i)) { u += w * vec3(field[i].yzw); ws += w; }
    }
    return ws > 0.0 ? u / ws : vec3(0.0);
}

void wallModel(const Nbr b, uint links, inout Moments m, inout vec3 fin) {
    if (links == 0u) return;
    const float y = WM_REF;
    vec3 nrm = vec3(float(sdf[nb(b, 1u)]) - float(sdf[nb(b, 2u)]),
                    float(sdf[nb(b, 3u)]) - float(sdf[nb(b, 4u)]),
                    float(sdf[nb(b, 5u)]) - float(sdf[nb(b, 6u)]));
    if (dot(nrm, nrm) < 1e-12) return;
    nrm = normalize(nrm);
    const ivec3 cp = ivec3(round(vec3(coords(b.n)) + WM_PROBE * nrm));
    const vec3 uo = nearVelocity(cp);
    const float yo = float(sdf[(uint(cp.z) * pc.Ny + uint(cp.y)) * pc.Nx + uint(cp.x)]);
    const vec3 ut = uo - dot(uo, nrm) * nrm;
    const float U = length(ut);
    // Only where the flow runs along the wall: at a trailing edge (normal
    // downstream) a 'tangential' slip would push the flow round the edge and
    // undo the Kutta condition; at stagnation points there is no shear anyway.
    if (U < 1e-7 || U < abs(dot(uo, nrm))) return;
    const vec3 t = ut / U;

    const float nu0 = (pc.tau0 - 0.5) / 3.0;
    const float utau = U / uPlusFromR(max(yo, y) * U / nu0);
    const float ypc = y * utau / nu0;
    const float uc = utau * uPlus(ypc);
    const float damp = 1.0 - exp(-ypc / 26.0);
    const float nue = nu0 + KAPPA * utau * y * damp * damp;
    // Floored like the row above the road (step.comp): at tau ~ 1/2 the wall
    // cell rings. u_s below uses the floored value, so the stress is unchanged.
    m.tauw = max(0.5 + 3.0 * nue, 0.52);

    // Slip: the wall moves at u_s so that the cell's viscosity carries u_tau^2
    // across the gap y once the cell moves at u_c.
    const float us = clamp(uc - utau * utau * y * 3.0 / (m.tauw - 0.5), 0.0, uc);
    // Moving-wall terms 6 w_q rho c_q.u_s (scaled 1/2q where Bouzidi puts the
    // wall beyond halfway), added to the moments after streaming. On a
    // staircase they do not sum to zero: each step gains mass at one corner
    // and loses it at the other, which lets the near-wall flow run along the
    // true surface instead of round the steps. Every massless variant tried
    // (slip turned away from t, mass taken back evenly from the links or from
    // the rest population) cost most of the lift (NACA 0012, Re 6e6, 4 deg:
    // C_L 0.07-0.20 against 0.45 with this and 0.44 from RANS).
    const float rho = 1.0 + m.rhom1;
    [[unroll]] for (uint q = 1u; q < 19u; ++q)
        if ((links & (1u << q)) != 0u) {
            const vec3 c = vec3(C[q]);
            const float df = 6.0 * slipScale(b, q) * W[q] * rho * us * dot(c, t);
            addPop(m, q, df);
            fin -= c * df;
            exNet += df;
        }
}

// Streams in the populations arriving at fluid cell b.n one opposite pair at
// a time and folds them into raw moments, so no 19-entry array is ever live.
// `fin` collects the incoming half of the momentum exchange on wall links.
//
// `road`: this cell is in the first row above a moving ground (the solid row
// y = 0, wall halfway at y = 1/2, moving at the inlet velocity like a road
// under a car). Its links into the road bounce back with the moving-wall
// term 6 w_q (c_q . u_road) and are left out of the body's force.
Moments streamIn(const Nbr b, bool odd, uint solid, bool road, inout vec3 fin) {
    Moments m;
    m.rhom1 = 0.0; m.mom = vec3(0.0);
    m.sxx = 0.0; m.syy = 0.0; m.szz = 0.0; m.sxy = 0.0; m.syz = 0.0; m.sxz = 0.0;
    m.tauw = 0.0;
    addPop(m, 0u, ddfLoad(0u, b.n));
    [[unroll]] for (uint i = 1u; i < 19u; i += 2u) {
        const bool sm = (solid & (1u << i)) != 0u;
        const bool sp = (solid & (1u << (i + 1u))) != 0u;
        // Bounce-back = the same location with the parity flipped: the slot
        // this cell wrote its wall-bound population into one step ago. Each
        // side of the branch names a fixed slot, so with the parity a
        // compile-time constant (step.comp) no load ever picks its buffer at
        // runtime.
        float a = sm ? ddfLoad(slotOwn(i, !odd), b.n)      : ddfLoad(slotOwn(i, odd), b.n);
        float c = sp ? ddfLoad(slotNbr(i, !odd), nb(b, i)) : ddfLoad(slotNbr(i, odd), nb(b, i));
        // a arrives along c_i from n - c_i, c along -c_i from n + c_i: below
        // this cell when c_i points up, respectively down.
        const bool rA = sm && road && C[i].y > 0;
        const bool rC = sp && road && C[i].y < 0;

        // Bouzidi with the wall closer than halfway (q < 1/2): interpolate
        // the bounced value with the population that arrived from the
        // opposite side; both are local. The q >= 1/2 branch needs this
        // cell's post-collision values, so step.comp applies it at store
        // time; that split is what keeps interpolated walls race-free under
        // in-place streaming. A one-cell gap (both sides solid) is halfway.
        if (sm != sp && pc.bouzidi != 0.0 && !rA && !rC) {
            const float a0 = a, c0 = c;
            if (sp) {
                const float q = linkQ(b.n, nb(b, i));
                if (q < 0.5) c = 2.0*q*c0 + (1.0 - 2.0*q)*a0;
            } else {
                const float q = linkQ(b.n, nb(b, i + 1u));
                if (q < 0.5) a = 2.0*q*a0 + (1.0 - 2.0*q)*c0;
            }
        }
        // Incoming half of the momentum exchange: for a population that came
        // back off a wall along c_q the wall-bound direction is -c_q, so its
        // share c_out * f_in is -c_q f_q. Shifted populations (f - w) are
        // used, which takes out the ambient pressure: on a closed body it
        // sums to zero anyway, but a body standing on the road has no fluid
        // under its contact patches, and the ambient pressure (rho/3, ~67x
        // the dynamic pressure at u = 0.1) on the rest of it would read as
        // tonnes of downforce.
        if (rA) a += 6.0 * W[i] * dot(vec3(C[i]), pc.uin.xyz);
        if (rC) c += 6.0 * W[i] * dot(vec3(C[i + 1u]), pc.uin.xyz);
        if (sm && !rA) { a += W[i] * wallLeak; fin -= vec3(C[i])      * a; exNet += a; exWeight += W[i]; }
        if (sp && !rC) { c += W[i] * wallLeak; fin -= vec3(C[i + 1u]) * c; exNet += c; exWeight += W[i]; }
        addPop(m, i, a);
        addPop(m, i + 1u, c);
    }
    // Links into the road keep their own moving-wall term.
    const uint ROAD_UP = (1u << 3) | (1u << 7) | (1u << 11) | (1u << 14) | (1u << 17);
    if (solid != 0u && pc.wallModel != 0u) wallModel(b, road ? solid & ~ROAD_UP : solid, m, fin);
    return m;
}
