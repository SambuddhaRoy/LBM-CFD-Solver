#!/usr/bin/env python3
"""Schematic for the paper: flow domain, D3Q19 lattice, wall-link variables.

Usage: schematic.py OUT.pdf
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

BLUE, OR, GR, INK, SOFT = "#2a78d6", "#eb6834", "#1a9e77", "#0b0b0b", "#8a8984"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm", "savefig.bbox": "tight"})
C = [(0,0,0),(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1),(1,1,0),(-1,-1,0),(1,0,1),(-1,0,-1),(0,1,1),
     (0,-1,-1),(1,-1,0),(-1,1,0),(1,0,-1),(-1,0,1),(0,1,-1),(0,-1,1)]     # order of shaders/lattice.glsl


def arrow(ax, a, b, color=INK, lw=1.0, **k):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0,
                                                    mutation_scale=7, **k))


def domain(ax):
    ax.add_patch(Rectangle((0, 0), 24, 20, fc="#f3f6fa", ec=INK, lw=1))
    for y in (3, 6.5, 13.5, 17): arrow(ax, (0.3, y), (3.0, y), BLUE)
    x = np.linspace(0, 1, 60)
    t = .6*(.2969*np.sqrt(x) - .126*x - .3516*x**2 + .2843*x**3 - .1036*x**4)
    s, a = 5.0, np.radians(12)                       # airfoil drawn 5 times its size
    X, Y = np.r_[x, x[::-1]] - .25, np.r_[t, -t[::-1]]
    ax.fill(8 + s*(X*np.cos(a) + Y*np.sin(a)), 10 + s*(-X*np.sin(a) + Y*np.cos(a)), fc="#c9c8c3", ec=INK, lw=.8)
    ax.plot([8, 14.2], [10, 10], ls=":", color=INK, lw=.8)
    ax.text(12.9, 9.35, r"$\alpha$", va="center"); ax.text(8.5, 11.2, r"chord $c$ ($N$ cells)")
    ax.text(.7, 18.2, r"$\mathbf{u}_\infty$", color=BLUE)
    ax.text(12, 20.5, r"far field: $\rho=1$, $\mathbf{u}=\mathbf{u}_\infty$", ha="center")
    ax.text(12, -.5, r"far field", ha="center", va="top")
    ax.text(-.6, 10, r"inlet: $\rho=1$, $\mathbf{u}=\mathbf{u}_\infty$", rotation=90, ha="right", va="center")
    ax.text(24.5, 10, r"outlet: $\rho=1$, $\partial_x\mathbf{u}=0$", rotation=270, ha="left", va="center")
    ax.annotate("", xy=(0, 5), xytext=(8, 5), arrowprops=dict(arrowstyle="<->", color=SOFT, lw=.8))
    ax.text(4.4, 5.2, r"$8c$", color="#52514e"); ax.plot([8, 8], [4.6, 9.7], color=SOFT, lw=.6)
    arrow(ax, (18, 2), (21, 2)); arrow(ax, (18, 2), (18, 5))
    ax.text(21.2, 1.5, r"$x$"); ax.text(17.6, 5.3, r"$y$")
    ax.plot(18, 2, "o", mfc="white", mec=INK, ms=5); ax.plot(18, 2, ".", color=INK, ms=2)
    ax.text(17.2, 1.7, r"$z$ (periodic)", ha="right")
    ax.set_xlim(-3, 27); ax.set_ylim(-3, 22.5); ax.set_title("(a) domain and boundary conditions", fontsize=8)


def lattice(ax):
    P = lambda v: np.array([v[0] + .42*v[2]*-1, v[1] - .34*v[2]])          # oblique projection, z towards the reader
    for a in (-1, 1):
        for b in (-1, 1):
            for e in ([(-1, a, b), (1, a, b)], [(a, -1, b), (a, 1, b)], [(a, b, -1), (a, b, 1)]):
                p, q = P(e[0]), P(e[1]); ax.plot([p[0], q[0]], [p[1], q[1]], color="#cfcec9", lw=.7, zorder=0)
    for i, c in enumerate(C):
        if i == 0: continue
        n = sum(map(abs, c)); arrow(ax, (0, 0), P(c), BLUE if n == 1 else OR, 1.1 if n == 1 else .8)
        p = P(c); ax.text(*(p + .14*p/np.hypot(*p)), str(i), ha="center", va="center", fontsize=6.5,
                          color=BLUE if n == 1 else "#b8481d")
    ax.plot(0, 0, "o", color=INK, ms=3.5); ax.text(.07, -.2, "0", fontsize=6.5)
    ax.text(0, -1.82, r"$w_0=\frac{1}{3}$", ha="right"); ax.text(.1, -1.82, r"$w_{1-6}=\frac{1}{18}$", color=BLUE)
    ax.text(.1, -2.2, r"$w_{7-18}=\frac{1}{36}$", color="#b8481d")
    ax.set_xlim(-1.75, 1.75); ax.set_ylim(-2.3, 1.65); ax.set_title("(b) D3Q19 velocities $\\mathbf{c}_i$", fontsize=8)


def wall(ax):
    f = lambda x: 0.95 + .28*x                                             # wall line
    xs = np.linspace(-.5, 5.5, 2); ax.fill_between(xs, f(xs), -.5, color="#dedcd6", lw=0); ax.plot(xs, f(xs), color=INK, lw=1.2)
    for i in range(6):
        for j in range(6):
            s = j < f(i); ax.plot(i, j, "s" if s else "o", ms=3.4, mfc="#8a8984" if s else "white", mec=INK, mew=.6)
    a, b = np.array([2, 2.]), np.array([3, 1.])
    arrow(ax, a, b, OR, 1.3); t = (a[1] - f(a[0]))/(1 + .28); w = a + t*(b - a)
    ax.plot(*w, "x", color=OR, ms=5, mew=1.4)
    ax.text(1.88, 2.2, r"$\mathbf{x}_f$", ha="right"); ax.text(3.12, .72, r"$\mathbf{x}_s$"); ax.text(2.66, 1.0, r"$\mathbf{c}_i$", color="#b8481d", ha="right")
    ax.text(2.36, 1.82, r"$q$", color="#b8481d")
    n = np.array([-.28, 1])/np.hypot(.28, 1); o = np.array([4, 3.]); k = (o[1] - f(o[0]))*n[1]; foot = o - k*n
    ax.plot([foot[0], o[0] + 2*n[0]], [foot[1], o[1] + 2*n[1]], color=GR, lw=.9, ls="--")
    pr = o + 2*n; ax.plot(*pr, "D", color=GR, ms=4)
    ax.text(pr[0] + .18, pr[1] + .12, r"$\mathbf{u}_o$", color=GR); ax.text(4.08, 3.42, r"$2\mathbf{n}$", color=GR)
    arrow(ax, (.1, f(.1)), (1.25, f(1.25)), BLUE, 1.4); ax.text(.5, 1.38, r"$u_s\,\mathbf{t}$", color=BLUE, ha="center")
    ax.text(3.1, -.42, r"solid, $\phi<0$"); ax.text(.1, 5.3, r"fluid, $\phi>0$")
    ax.set_xlim(-.5, 5.6); ax.set_ylim(-.5, 5.6); ax.set_title("(c) wall links and wall model", fontsize=8)


fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7), gridspec_kw={"width_ratios": [1.2, 1, 1.05], "wspace": .08})
for ax, g in zip(axs, (domain, lattice, wall)):
    g(ax); ax.set_aspect("equal"); ax.axis("off")
fig.savefig(sys.argv[1])
if len(sys.argv) > 2: fig.savefig(sys.argv[2], dpi=170)
