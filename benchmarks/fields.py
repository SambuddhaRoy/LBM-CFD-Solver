#!/usr/bin/env python3
"""Flow-field comparisons, this solver beside OpenFOAM.

  fields.py airfoil LBM.bin OF_PLANE_DIR AOA OUT.pdf [speed|vorticity]
  fields.py sphere  LBM_re100.bin OF_DIR100 LBM_re300.bin OF_DIR300 OUT.pdf [mirror]

LBM files come from WT_DUMP (see dumpPlane in src/validate.cpp). OF_PLANE_DIR is
one time folder of a cuttingPlane `surfaces` function object in raw format
(U_mid.raw, p_mid.raw, and vorticity_mid.raw if there is one). "mirror" flips the OpenFOAM Re 300 field in y: the wake may
tilt to either side. Both are interpolated onto the same grid.
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator

plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm", "savefig.bbox": "tight", "savefig.dpi": 250})


def lbm(path):
    """Interpolators of (u, v, Cp) in body lengths from the reference point."""
    b = open(path, "rb").read(); i = b.index(b"\n"); h = b[:i].split()
    nx, ny, x0, y0 = map(int, h[:4]); L, U, cx, cy = map(float, h[4:])
    a = np.frombuffer(b[i + 1:], np.float32).reshape(ny, nx, 4)
    f = np.stack([a[..., 1]/U, a[..., 2]/U, 2*(a[..., 0] - 1)/3/U**2], -1)
    g = RegularGridInterpolator(((np.arange(ny) + y0 - cy)/L, (np.arange(nx) + x0 - cx)/L), f, bounds_error=False)
    return lambda X, Y: g(np.stack([Y, X], -1))


def foam(d, box):
    U, p = np.loadtxt(d + "/U_mid.raw"), np.loadtxt(d + "/p_mid.raw")
    m = .15; k = (U[:, 0] > box[0]-m) & (U[:, 0] < box[1]+m) & (U[:, 1] > box[2]-m) & (U[:, 1] < box[3]+m)
    v = [U[k, 3:5], 2*p[k, 3]]
    if os.path.exists(d + "/vorticity_mid.raw"): v.append(np.loadtxt(d + "/vorticity_mid.raw")[k, 5])
    g = LinearNDInterpolator(U[k, :2], np.column_stack(v))
    return lambda X, Y: g(np.stack([X, Y], -1))


def naca(aoa):
    """Closed profile with the quarter chord at the origin, pitched nose up."""
    x = .5*(1 - np.cos(np.linspace(0, np.pi, 300))); a = np.radians(aoa)
    t = .6*(.2969*np.sqrt(x) - .126*x - .3516*x**2 + .2843*x**3 - .1036*x**4)
    X, Y = np.r_[x, x[::-1]] - .25, np.r_[t, -t[::-1]]
    return np.c_[X*np.cos(a) + Y*np.sin(a), -X*np.sin(a) + Y*np.cos(a)]


def grid(box, n=900):
    x = np.linspace(box[0], box[1], n); h = x[1] - x[0]; y = np.arange(box[2], box[3], h)
    return np.meshgrid(x, y), h


def value(f, X, Y, h, kind, inside):
    v = f(X, Y)
    if kind == "vorticity" and v.shape[-1] == 4:   # OpenFOAM's own: differences of its cell values look speckled
        v[inside] = np.nan; return v[..., 3]
    v[inside] = np.nan if kind != "vorticity" else 0
    if kind == "speed": return np.hypot(v[..., 0], v[..., 1])
    if kind == "cp": return v[..., 2]
    w = np.gradient(v[..., 1], h, axis=1) - np.gradient(v[..., 0], h, axis=0)
    w[inside] = np.nan; return w


STYLE = {"speed": (r"$|\mathbf{u}|/U$", "viridis", 0, 1.4), "cp": (r"$C_p$", "RdBu_r", -1, 1),
         "vorticity": (r"$\omega_z L/U$", "RdBu_r", -12, 12)}


def panel(ax, f, box, kind, shape, title, lim=None):
    (X, Y), h = grid(box); inside = Path(shape).contains_points(np.c_[X.ravel(), Y.ravel()]).reshape(X.shape)
    lab, cm, lo, hi = STYLE[kind]
    if lim: lo, hi = lim
    im = ax.imshow(value(f, X, Y, h, kind, inside), origin="lower", extent=box, cmap=cm, vmin=lo, vmax=hi, interpolation="bilinear")
    ax.fill(*shape.T, fc="#c9c8c3", ec="#0b0b0b", lw=.6); ax.set_title(title, fontsize=8); ax.set_xlim(box[:2]); ax.set_ylim(box[2:])
    return im, lab


def airfoil(lb, of, aoa, out, kinds="speed"):
    a = float(aoa); q = np.radians(a); shape = naca(a); R = np.array([[np.cos(q), np.sin(q)], [-np.sin(q), np.cos(q)]])
    kinds = kinds.split(","); box = (-.45, 1.75, -.55, .55) if "vorticity" in kinds else (-.45, 1.05, -.35, .35)
    # OpenFOAM keeps the airfoil level (leading edge at 0) and turns the stream; turn its field back.
    raw = foam(of, (-.6, 2.4, -1.2, 1.4))
    def f(X, Y):
        P = np.stack([X, Y], -1) @ R; v = raw(P[..., 0] + .25, P[..., 1])
        uv = v[..., :2] @ R.T; return np.concatenate([uv, v[..., 2:]], -1)
    fig, axs = plt.subplots(len(kinds), 2, figsize=(7, 1.75*len(kinds) + .1), sharex=True, sharey=True, squeeze=False,
                            gridspec_kw={"wspace": .05, "hspace": .22})
    for r, k in zip(axs, kinds):
        im, lab = panel(r[0], lbm(lb), box, k, shape, "LBM"); panel(r[1], f, box, k, shape, "OpenFOAM")
        fig.colorbar(im, ax=list(r), label=lab, fraction=.025, pad=.015); r[0].set_ylabel("$y/c$")
    for x in axs[-1]: x.set_xlabel("$x/c$")
    fig.savefig(out)


def mirrored(f):
    def g(X, Y): v = f(X, -Y); v[..., 1] *= -1; return v
    return g


def sphere(l1, o1, l3, o3, out, mirror=""):
    t = np.linspace(0, 2*np.pi, 200); shape = .5*np.c_[np.cos(t), np.sin(t)]; box = (-1.2, 6, -1.3, 1.3)
    fig, axs = plt.subplots(2, 2, figsize=(7, 3.1), sharex=True, sharey=True, gridspec_kw={"wspace": .05, "hspace": .25})
    for r, l, o, re in ((axs[0], l1, o1, 100), (axs[1], l3, o3, 300)):
        im, lab = panel(r[0], lbm(l), box, "speed", shape, f"LBM, Re = {re}" + (", FP32" if re == 300 else ""), (0, 1.2))
        g = foam(o, box)
        panel(r[1], mirrored(g) if mirror and re == 300 else g, box, "speed", shape, f"OpenFOAM, Re = {re}", (0, 1.2)); r[0].set_ylabel("$y/D$")
    for x in axs[1]: x.set_xlabel("$x/D$")
    fig.colorbar(im, ax=axs, label=lab, fraction=.025, pad=.015); fig.savefig(out)


if __name__ == "__main__":
    {"airfoil": airfoil, "sphere": sphere}[sys.argv[1]](*sys.argv[2:])
