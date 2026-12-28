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
//
// Where the body is about a cell thick (a wing's tail) the solid cell's distance
// is to the nearer surface, perhaps the far one, which put this wall up to 0.3
// cells off and bent the tail like a flap. The distance then rises faster
// between n and `o`, the cell opposite s, than it falls towards s; that outer
// slope is the right one. A curved surface alone differs by less than SDF_KINK.
//
// With the wall model on (tau close to 1/2) a wall never sits at exactly 1/2:
// halfway walls and in-place streaming conserve the momentum that alternates
// from cell to cell and step to step, so nothing damps it, and along a flat
// plate 600 cells long it grew without end. 0.02 cells off is enough.
const float SDF_KINK = 0.25;
float linkQ(uint n, uint s, uint o) {
    if (pc.bouzidi == 0.0) return 0.5;
    const float phiF = float(sdf[n]);
    float d = phiF - float(sdf[s]);
    const float dOut = float(sdf[o]) - phiF;
    if (dOut - d > SDF_KINK) d = dOut;
    const float q = d > 1e-6 ? clamp(phiF / d, 0.0, 1.0) : 0.5;
    return pc.wallModel != 0u && abs(q - 0.5) < 0.02 ? 0.52 : q;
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

// Net mass this cell's wall links add to the flow (returned minus sent
// populations), and the correction per unit weight that cancels it on links
// that slide (see the wall model below).
float exNet = 0.0, wallLeak = 0.0;
bool  slides = false;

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
//   2. follows the same velocity profile down to the reference distance
//      y = WM_REF, where it gives u_c, and takes the log-layer eddy viscosity
//      nu_eff = nu0 + kappa u_tau y D^2 (van Driest damping D), floored at
//      tau = 0.53, as its relaxation time;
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
//     tau >= 0.515 was stable, 0.51 was not. At 256, 0.52 still rang at the
//     suction peak for some grid positions and tripped separation at 10 deg;
//     0.53 did not at any of seven positions. The floor stiffens the cell's
//     coupling to the flow above.
//   - Cells barely inside the body must not count as solid (classify.comp).
//   - The slip must run along the true tangent t (see below).
//   - y must be the same for every wall cell. With each cell's own distance,
//     cells at the staircase steps (y ~ 0) slide far slower than those on the
//     terraces, the mass the two exchange with the wall no longer cancels, and
//     the airfoil swallows fluid: 0.0064 U c at 256 cells per chord, which reads
//     as 2 x 0.0064 = 0.013 of extra C_D at zero incidence.
//   - The wall must not gain or lose mass anywhere, not just on the whole:
//     with only the total cancelled, a thin plate still sucked on one side and
//     blew on the other, and its skin friction was off by up to 2. Each cell
//     integrates its own flux into wallLeak, smoothed over its neighbours
//     (step.comp). Balancing every cell exactly, every step, made the flow
//     separate from the nose at 10 deg.
//   - Only links that slide are corrected and counted: air sealed inside a car
//     model otherwise gained mass without end.
//   - The thickness of the boundary layer must be the local one, and the rise of
//     pressure along the wall must enter the profile (below). Without the first the
//     nose of a wing drags too much; with only the first it does not stall.
//   - Above the wall cells the flow needs a real mixing length (step.comp),
//     and the profile must be the one that length gives. With the log law all
//     the way out the friction rose with every refinement.
//
// The model is for high Reynolds numbers (FlowParams::wallModel, off by
// default): below y+ ~ 5 u_s = 0, but the tau floor still applies.
// The sampled field lags at most one step (it is written in the same
// dispatch), so wall-modelled runs are reproducible only to that level.
const float KAPPA = 0.41, E_WALL = 9.8;   // log law u+ = ln(E y+) / kappa
const float WM_PROBE = 2.0;               // sample distance along the normal, cells
const float WM_REF = 1.2;                 // distance at which the slip is evaluated, cells: a
                                          // compromise between --validate plate and the wing at Re 6e6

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

// Outer part of the profile: u+ gained from y = a to b where the mixing length
// stays at l_max = 0.09 delta and the stress falls as 1 - y/delta, that is
// du+/dy = sqrt(1 - y/delta) / l_max.
float outerRise(float a, float b, float lmax) {
    const float d = lmax / 0.09;
    const vec2 s = max(1.0 - vec2(a, b) / d, 0.0);
    return (s.x * sqrt(s.x) - s.y * sqrt(s.y)) / 0.135;
}

// Bouzidi weight of the slip term on the link along c_q (wall cell n - c_q).
float slipScale(const Nbr b, uint q) {
    const float s = linkQ(b.n, nb(b, (q & 1u) != 0u ? q + 1u : q - 1u), nb(b, q));
    return s >= 0.5 ? 0.5 / s : 1.0;
}

// Velocity around cell c from the field of the fluid cells, filtered [1 2 1]
// along each axis: that cancels the odd-even mode exactly, which the slip
// would otherwise feed (see above).
vec4 nearVelocity(ivec3 c) {
    const ivec3 hi = ivec3(pc.Nx, pc.Ny, pc.Nz) - 1;
    vec4 u = vec4(0.0);
    float ws = 0.0;
    for (int k = 0; k < 27; ++k) {
        const ivec3 o = ivec3(k % 3, (k / 3) % 3, k / 9) - 1;
        const ivec3 q = clamp(c + o, ivec3(0), hi);
        const uint i = (uint(q.z) * pc.Ny + uint(q.y)) * pc.Nx + uint(q.x);
        const float w = float((2 - abs(o.x)) * (2 - abs(o.y)) * (2 - abs(o.z)));
        if (!isSolid(i)) { u += w * vec4(field[i].yzwx); ws += w; }
    }
    return ws > 0.0 ? u / ws : vec4(0.0);
}

// Signed distance between cells, trilinear.
float sdfAt(vec3 x) {
    const vec3 f = clamp(floor(x), vec3(0.0), vec3(pc.Nx, pc.Ny, pc.Nz) - 1.0);
    const vec3 w = clamp(x - f, 0.0, 1.0);
    const uvec3 hi = uvec3(pc.Nx, pc.Ny, pc.Nz) - 1u;
    float s = 0.0;
    for (uint k = 0u; k < 8u; ++k) {
        const uvec3 o = uvec3(k & 1u, (k >> 1u) & 1u, k >> 2u), q = min(uvec3(f) + o, hi);
        const vec3 a = mix(1.0 - w, w, vec3(o));
        s += a.x * a.y * a.z * float(sdf[(q.z * pc.Ny + q.y) * pc.Nx + q.x]);
    }
    return s;
}

// Per-cell store of the wall model behind the outlet planes, one float a cell:
// k = 0 mass correction, 1 run of the boundary layer, 2 its outer mixing length,
// 3 density - 1 above the wall, averaged over time.
uint wmIndex(uint k, uint n) { return 8u * pc.Ny * pc.Nz + k * ((cellCount() + 3u) / 4u * 4u) + n; }
// ponytail: 16 bytes for every cell though only those near the body use them; an
// index list of near cells would save it if memory ever runs short.
float wmAt(uint k, uint n);      // defined where the buffer is bound
float runNew = 0.0, lmaxNew = 0.0, rhoNew = 0.0;
// Speed gained from the wall to y because the stress grows as u_tau^2 + b y:
// du/dy = sqrt(u_tau^2 + b y) / (kappa y), less the part without b.
float presRise(float ut, float by) {
    const float r = sqrt(1.0 + by / max(ut * ut, 1e-12));
    return 2.0 * ut / KAPPA * (r - 1.0 - log(0.5 * (r + 1.0)));
}
void wallModel(const Nbr b, uint links, inout Moments m, inout vec3 fin) {
    if (links == 0u) return;
    const float y = WM_REF;
    vec3 nrm;
    const float phi = float(sdf[b.n]);
    [[unroll]] for (uint a = 0u; a < 3u; ++a) {
        const float dp = float(sdf[nb(b, 2u*a + 1u)]) - phi, dm = float(sdf[nb(b, 2u*a + 2u)]) - phi;
        nrm[a] = dp - dm;
        if (dp + dm > SDF_KINK) nrm[a] = dp > dm ? 2.0 * dp : -2.0 * dm;   // thin body: see linkQ
    }
    if (dot(nrm, nrm) < 1e-12) return;
    nrm = normalize(nrm);
    const ivec3 cp = clamp(ivec3(round(vec3(coords(b.n)) + WM_PROBE * nrm)), ivec3(0), ivec3(pc.Nx, pc.Ny, pc.Nz) - 1);
    const vec4 near = nearVelocity(cp);
    const vec3 uo = near.xyz;
    const float yo = float(sdf[(uint(cp.z) * pc.Ny + uint(cp.y)) * pc.Nx + uint(cp.x)]);
    // In a gap between two walls the sample lands near or inside the other one
    // and says nothing about this one: plain no-slip there, as in one-cell slots
    // (walls at both ends of a link) and in the corner between body and road
    // (streamIn). With the slip on, the car model on its road diverged.
    const uint PAIRS = 0x2AAAAu;
    const bool nearRoad = (pc.faces & 8u) != 0u && cp.y < 4;      // the road is not in the distance field
    if (nearRoad || yo < phi + 1.0 || (links & (links >> 1u) & PAIRS) != 0u) { m.tauw = 0.53; return; }
    const vec3 ut = uo - dot(uo, nrm) * nrm;
    float U = length(ut);
    // Only where the flow runs along the wall: at a trailing edge (normal
    // downstream) a 'tangential' slip would push the flow round the edge and
    // undo the Kutta condition; at stagnation points there is no shear anyway.
    if (U < 1e-7) return;
    // Faded, not switched: a cell near the limit flipped every other step, and
    // the leak and force sums, taken every few dozen steps, saw one half of the
    // flip (C_D between -0.013 and 0.034 instead of 0.010 at 0 deg, 128 cells).
    const float fade = clamp(2.0 * (1.0 - abs(dot(uo, nrm)) / U), 0.0, 1.0);
    const vec3 t = ut / U;

    // Round a bend the flow is fastest at the surface: outside the boundary
    // layer u (R + y) is constant. At a wing's nose, 2 to 4 cells in radius, the
    // speed sampled at yo is far below the one at the wall, and the slip taken
    // from it held the flow back: half the excess drag at 10 deg.
    const float kap = clamp((sdfAt(vec3(cp) + 1.5 * t) + sdfAt(vec3(cp) - 1.5 * t) - 2.0 * yo) / 2.25, -0.5, 0.5);
    U *= clamp(1.0 / (1.0 - kap * max(yo - y, 0.0)), 0.5, 2.5);
    const float nu0 = (pc.tau0 - 0.5) / 3.0;
    // Boundary layer of this cell. Its edge speed V follows from the pressure at
    // the surface (Bernoulli), its thickness from the length of flat plate that
    // would have grown the same layer, X = int V^4 ds / V^4 (Truckenbrodt), summed
    // along the wall from the neighbours upstream. One thickness
    // everywhere, that of a plate as long as the body, is tens of times too much at a
    // wing's nose, and the drag at 10 deg was a fifth too high. Neighbours whose flow
    // runs the other way are left out, so the sum starts afresh at a stagnation line.
    const float rhoOld = wmAt(3u, b.n), uinf2 = dot(pc.uin.xyz, pc.uin.xyz);
    rhoNew = mix(rhoOld, near.w, 0.002);
    const float V = sqrt(clamp(uinf2 - 2.0 / 3.0 * rhoNew, U * U, 4.0 * U * U));
    const float v2 = max(V * V / uinf2, 4e-4), v4 = v2 * v2;
    float ys = 0.0, ws = 0.0, pn = 0.0, pd = 0.0;
    {
        const ivec3 p0 = ivec3(coords(b.n)), hi = ivec3(pc.Nx, pc.Ny, pc.Nz) - 1;
        for (int k = 0; k < 27; ++k) {
            const ivec3 o = ivec3(k % 3, (k / 3) % 3, k / 9) - 1;
            const float ds = -dot(vec3(o), t);
            if (abs(ds) < 0.3) continue;
            const ivec3 q = clamp(p0 + o, ivec3(0), hi);
            const uint i = (uint(q.z) * pc.Ny + uint(q.y)) * pc.Nx + uint(q.x);
            if ((uint(flags[i]) & (FLAG_SOLID | FLAG_WALL)) != FLAG_WALL || dot(vec3(field[i].yzw), t) <= 0.0) continue;
            const float w = ds * ds / dot(vec3(o), vec3(o));
            pn += w * ds * (rhoOld - wmAt(3u, i)); pd += w * ds * ds;
            if (ds > 0.0) { ys += w * (wmAt(1u, i) + v4 * ds); ws += w; }
        }
    }
    runNew = ws > 0.0 ? ys / ws : 0.5 * v4;
    // Where the pressure rises the stress grows away from the wall as u_tau^2 + b y,
    // b = dp/ds less the part the slowing air carries itself. Averaged over some 500
    // steps: taken raw, sound waves fed back through the slip and the run blew up.
    const float dpds = pd > 0.0 ? max(pn / pd, 0.0) / 3.0 : 0.0;
    float beta = 0.0;
    // Law of the wall up to y_l, where kappa y reaches l_max; outerRise above it. The
    // cap on l_max only matters where streamlines close, which would sum for ever.
    const float lmax = clamp(0.0333 * pow(runNew / v4, 0.8) * pow(nu0 / V, 0.2), 0.01, 4.0 * pc.mixLength),
                yl = min(lmax / KAPPA, yo);
    float utau = U / uPlusFromR(yo * U / nu0);
    [[unroll]] for (int k = 0; k < 3; ++k) {
        const float r = utau * uPlus(min(y, yl) * utau / nu0) / V;
        beta = min(dpds * clamp(1.0 - r * r, 0.0, 1.0), 100.0 * utau * utau);
        const float Ul = max(U - utau * outerRise(yl, yo, lmax) - presRise(utau, beta * yl), 0.1 * U);
        utau = Ul / uPlusFromR(yl * Ul / nu0);
    }
    lmaxNew = lmax;
    const float ypc = y * utau / nu0;
    const float uc = utau * (uPlus(min(y, yl) * utau / nu0)
                          + outerRise(min(y, yl), y, lmax)) + presRise(utau, beta * min(y, yl));
    const float damp = 1.0 - exp(-ypc / 26.0);
    const float nue = nu0 + KAPPA * utau * y * damp * damp;
    // Floored like the row above the road (step.comp): at tau ~ 1/2 the wall
    // cell rings. u_s below uses the floored value, so the stress is unchanged.
    m.tauw = max(0.5 + 3.0 * nue, 0.53);

    // Slip: the wall moves at u_s so that the cell's viscosity carries u_tau^2
    // across the gap y once the cell moves at u_c.
    const float us = fade * clamp(uc - utau * utau * y * 3.0 / (m.tauw - 0.5), 0.0, uc);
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
            const float df = W[q] * (6.0 * slipScale(b, q) * rho * us * dot(c, t) + wallLeak);
            addPop(m, q, df);
            fin -= c * df;
            exNet += df;
        }
    slides = true;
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
                const float q = linkQ(b.n, nb(b, i), nb(b, i + 1u));
                if (q < 0.5) c = 2.0*q*c0 + (1.0 - 2.0*q)*a0;
            } else {
                const float q = linkQ(b.n, nb(b, i + 1u), nb(b, i));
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
        if (sm && !rA) { fin -= vec3(C[i])      * a; exNet += a; }
        if (sp && !rC) { fin -= vec3(C[i + 1u]) * c; exNet += c; }
        addPop(m, i, a);
        addPop(m, i + 1u, c);
    }
    if (solid != 0u && !road && pc.wallModel != 0u) wallModel(b, solid, m, fin);
    return m;
}
