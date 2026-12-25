// ============================================================================
// nest.glsl — coupling of a grid with the finer grid inside it.
//
// A child covers a box of its parent with cells half as large and takes two
// steps for each of the parent's, so both run at the same lattice speed.
// One parent step (Solver::recordSteps):
//
//   restrict   child, at the parent's time t  -> the parent's COVER ring
//   step       parent, t -> t+1
//   extract    parent, at t+1                 -> a shell buffer round the box
//   prolong    shell                          -> the child's GHOST cells
//   step       child twice, ghosts at t and halfway between t and t+1
//
// The collision keeps nothing of a cell but density, velocity and stress, so
// those ten numbers are all that crosses. A ghost or cover cell runs the normal
// update with them imposed, like the inlet. The stress crosses as
// sigma = P / tau = -2 rho cs^2 S (S: strain rate per step), which each grid
// multiplies by its own relaxation time; S halves with the cell.
//
// Along each coupled axis, in parent cells, with the box starting at X0:
//   X0-2 .. X0+1   shell: support of the cubic interpolation to the ghosts
//   X0             contains the child's ghost cell (at X0 - 1/4)
//   X0+3           cover ring; everything further in is switched off
// and mirrored at the far side. The box may instead stand on the road
// (y: child row 0 is the upper half of the parent's road row, so the wall plane
// is the same) or span the tunnel in z.
// ============================================================================

const uint FLAG_GHOST = 64u;    // child face cell: state from the parent
const uint FLAG_COVER = 128u;   // parent cell under the child: state from the child
const uint FLAG_OFF   = 192u;   // both: under the child, not computed

const uint NEST_ROAD = 1u;      // the child's box stands on the road
const uint NEST_ZFULL = 2u;     // ... spans the tunnel in z
const uint NEST_2D = 4u;        // one cell in z on both grids

struct Box { ivec3 lo, hi; };
Box coverBox() {                // pc.nest.xyz, packed by Solver::push; hi.x = 0: no child
    return Box(ivec3(pc.nest.x & 0xFFFFu, pc.nest.x >> 16u, pc.nest.y & 0xFFFFu),
               ivec3(pc.nest.y >> 16u, pc.nest.z & 0xFFFFu, pc.nest.z >> 16u));
}
// The child's box in parent cells, from its cover ring.
Box childBox(uint kind) {
    Box b = coverBox();
    b.lo.x -= 3; b.hi.x += 3; b.hi.y += 3;
    if ((kind & NEST_ROAD) == 0u) b.lo.y -= 3;
    if ((kind & NEST_ZFULL) == 0u) { b.lo.z -= 3; b.hi.z += 3; }
    return b;
}

// Slot of a cell on the surface of a box, six full faces one after the other.
uint faceSlots(ivec3 d) { return 2u * uint(d.y*d.z + d.x*d.z + d.x*d.y); }
uint faceSlot(ivec3 p, Box b) {
    const ivec3 d = b.hi - b.lo + 1, q = p - b.lo;
    const uint a = uint(d.y*d.z), c = uint(d.x*d.z), e = uint(d.x*d.y);
    if (q.x == 0)       return uint(q.z*d.y + q.y);
    if (q.x == d.x - 1) return a + uint(q.z*d.y + q.y);
    if (q.y == 0)       return 2u*a + uint(q.z*d.x + q.x);
    if (q.y == d.y - 1) return 2u*a + c + uint(q.z*d.x + q.x);
    return 2u*(a + c) + (q.z == 0 ? 0u : e) + uint(q.y*d.x + q.x);
}
ivec3 faceCell(uint s, Box b) {     // inverse of faceSlot
    const ivec3 d = b.hi - b.lo + 1;
    const uint a = uint(d.y*d.z), c = uint(d.x*d.z), e = uint(d.x*d.y);
    ivec3 q;
    if (s < 2u*a)            { const int r = int(s % a); q = ivec3(s < a ? 0 : d.x - 1, r % d.y, r / d.y); }
    else if (s < 2u*(a + c)) { s -= 2u*a; const int r = int(s % c); q = ivec3(r % d.x, s < c ? 0 : d.y - 1, r / d.x); }
    else                     { s -= 2u*(a + c); const int r = int(s % e); q = ivec3(r % d.x, r / d.x, s < e ? 0 : d.z - 1); }
    return b.lo + q;
}

// State that crosses: 3 vec4 = (rho - 1, u), (sigma xx, yy, zz, xy), (sigma yz, xz, 0, 0).
struct Macro { vec4 a, b, c; };
layout(std430, set = 0, binding = 6) buffer Imposed { vec4 imposed[]; };
