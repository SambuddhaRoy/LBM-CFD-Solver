#!/usr/bin/env python3
"""NASA TMR plot3d C-grid (2D, .p2dfmt) -> OpenFOAM polyMesh, one cell thick.

The C-grid's wake cut (j = 0 behind the trailing edge, where point i meets
point ni-1-i) is merged, so the wake is interior. Patches: wall (the airfoil),
farfield (outer C and both outflow faces), front/back (empty).

Usage: p2d_to_foam.py GRID.p2dfmt CASE_DIR
"""
import os, sys


def read(path):
    v = open(path).read().split()
    ni, nj = int(v[1]), int(v[2])
    n = ni * nj
    xs = [float(t) for t in v[3:3 + n]]
    ys = [float(t) for t in v[3 + n:3 + 2 * n]]
    return ni, nj, xs, ys


def main(grid, case):
    ni, nj, xs, ys = read(grid)
    P = lambda i, j: j * ni + i
    # Merge the wake cut: point (i, 0) coincides with (ni-1-i, 0).
    pid = list(range(ni * nj))
    for i in range(ni // 2):
        a, b = P(i, 0), P(ni - 1 - i, 0)
        if abs(xs[a] - xs[b]) + abs(ys[a] - ys[b]) < 1e-10:
            pid[b] = a
    used = sorted(set(pid))
    new = {p: k for k, p in enumerate(used)}
    pt = [new[pid[p]] for p in range(ni * nj)]
    n2 = len(used)
    pts = [(xs[p], ys[p], 0.0) for p in used] + [(xs[p], ys[p], 1.0) for p in used]

    ncell = (ni - 1) * (nj - 1)
    C = lambda i, j: j * (ni - 1) + i
    cen = [None] * ncell
    edges = {}
    for j in range(nj - 1):
        for i in range(ni - 1):
            q = [pt[P(i, j)], pt[P(i + 1, j)], pt[P(i + 1, j + 1)], pt[P(i, j + 1)]]
            c = C(i, j)
            cen[c] = (sum(pts[k][0] for k in q) / 4, sum(pts[k][1] for k in q) / 4)
            for e, kind in ((q[0], q[1]), "j0"), ((q[1], q[2]), "i1"), ((q[2], q[3]), "j1"), ((q[3], q[0]), "i0"):
                key = (min(e), max(e))
                edges.setdefault(key, []).append((c, e, kind, i, j))

    def face(e, cell_from):
        # Quad over edge (a, b) extruded in z, oriented away from cell_from.
        a, b = e
        f = [a, b, b + n2, a + n2]
        ex, ey = pts[b][0] - pts[a][0], pts[b][1] - pts[a][1]
        nx, ny = ey, -ex                      # normal of a -> b -> b' -> a' (right-hand)
        mx = (pts[a][0] + pts[b][0]) / 2 - cen[cell_from][0]
        my = (pts[a][1] + pts[b][1]) / 2 - cen[cell_from][1]
        return f if nx * mx + ny * my > 0 else f[::-1]

    internal, wall, far = [], [], []
    for key, lst in edges.items():
        if len(lst) == 2:
            (c0, e0, *_), (c1, *_) = lst
            own, nei = min(c0, c1), max(c0, c1)
            internal.append((own, nei, face(e0, own)))
        else:
            c, e, kind, i, j = lst[0]
            (wall if kind == "j0" else far).append((c, face(e, c)))
    internal.sort(key=lambda t: (t[0], t[1]))
    back = [(c, None) for c in range(ncell)]

    faces, owner, neigh = [], [], []
    for o, n, f in internal:
        faces.append(f); owner.append(o); neigh.append(n)
    patches = []
    for name, typ, lst in (("wall", "wall", wall), ("farfield", "patch", far)):
        patches.append((name, typ, len(lst), len(faces)))
        for c, f in lst:
            faces.append(f); owner.append(c)
    # front (z = 1) and back (z = 0): cell quads, normals +z and -z
    for name, z in (("front", 1), ("back", 0)):
        patches.append((name, "empty", ncell, len(faces)))
        for j in range(nj - 1):
            for i in range(ni - 1):
                q = [pt[P(i, j)], pt[P(i + 1, j)], pt[P(i + 1, j + 1)], pt[P(i, j + 1)]]
                # signed area of the quad in (x, y): positive = counter-clockwise
                ar = sum(pts[q[k]][0] * pts[q[(k + 1) % 4]][1] - pts[q[(k + 1) % 4]][0] * pts[q[k]][1]
                         for k in range(4))
                ccw = ar > 0
                f = [k + n2 for k in q] if z else list(q)
                if ccw != bool(z): f = f[::-1]
                faces.append(f); owner.append(C(i, j))

    d = os.path.join(case, "constant", "polyMesh")
    os.makedirs(d, exist_ok=True)
    hdr = lambda cls, obj, note="": ("FoamFile { version 2.0; format ascii; class %s; %sobject %s; }\n"
                                     % (cls, note, obj))
    with open(os.path.join(d, "points"), "w", newline="\n") as f:
        f.write(hdr("vectorField", "points") + "%d\n(\n" % len(pts))
        f.writelines("(%.12g %.12g %.12g)\n" % p for p in pts)
        f.write(")\n")
    with open(os.path.join(d, "faces"), "w", newline="\n") as f:
        f.write(hdr("faceList", "faces") + "%d\n(\n" % len(faces))
        f.writelines("4(%d %d %d %d)\n" % tuple(q) for q in faces)
        f.write(")\n")
    note = 'note "nPoints:%d nCells:%d nFaces:%d nInternalFaces:%d"; ' % (len(pts), ncell, len(faces), len(internal))
    for name, lst in (("owner", owner), ("neighbour", neigh)):
        with open(os.path.join(d, name), "w", newline="\n") as f:
            f.write(hdr("labelList", name, note) + "%d\n(\n" % len(lst))
            f.writelines("%d\n" % k for k in lst)
            f.write(")\n")
    with open(os.path.join(d, "boundary"), "w", newline="\n") as f:
        f.write(hdr("polyBoundaryMesh", "boundary") + "%d\n(\n" % len(patches))
        for name, typ, n, s in patches:
            f.write("%s { type %s; nFaces %d; startFace %d; }\n" % (name, typ, n, s))
        f.write(")\n")
    print("%d x %d grid: %d cells, %d wall faces, %d far-field faces, %d wake-cut points merged"
          % (ni, nj, ncell, len(wall), len(far), ni * nj - n2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
