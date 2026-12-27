#!/usr/bin/env python3
"""Paper figures for the OpenFOAM benchmark (Section 9) from results.csv
(collect.py output, several runs concatenated) and the NASA reference data.

Usage: figures.py results.csv LADSON.dat CFL3D_SST.dat OUTDIR [XFOIL_DIR]

XFOIL_DIR holds the polars written by xfoil_polars.sh (polar_0.05.txt is used).
"""
import csv, os, sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LBM, OF, WM, REF = "#2a78d6", "#eb6834", "#1a9e77", "#0b0b0b"   # categorical slots 1-3; reference in ink
plt.rcParams.update({
    "font.size": 9, "axes.grid": True, "grid.color": "#dcdcd8", "grid.linewidth": 0.6,
    "axes.edgecolor": "#8a8984", "axes.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.labelcolor": "#0b0b0b",
    "legend.frameon": False, "lines.linewidth": 1.6, "lines.markersize": 4.5,
    "savefig.dpi": 300, "savefig.bbox": "tight", "font.family": "serif",
})


def load(path):
    runs = defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r["solver"] == "solver": continue
        runs[r["case"]].append({k: float(v) for k, v in r.items() if k not in ("solver", "case")})
    for v in runs.values(): v.sort(key=lambda r: r["aoa"])
    return runs


def ladson(path, zone="180 grit"):
    rows, on = [], False
    for line in open(path):
        if line.startswith("zone"): on = zone in line; continue
        v = line.split()
        if on and len(v) == 3 and not line.startswith(("#", "var")):
            rows.append(tuple(map(float, v)))
    return rows


def xfoil(path):
    """Rows (alpha, CL, CD) of an XFOIL polar file, or [] if it is missing."""
    if not path or not os.path.exists(path): return []
    rows = []
    for line in open(path):
        v = line.split()
        if len(v) == 7:
            try: rows.append(tuple(map(float, v[:3])))
            except ValueError: pass
    return rows


# ANSYS Fluent, Kurtulus (2022) Table 1, medium mesh, Re 1000, alpha 10 deg.
FLUENT_RE1000 = (10.0, 0.418, 0.165)


def main(results, ladson_path, cfl3d_path, out, xfoil_dir=None):
    os.makedirs(out, exist_ok=True)
    runs = load(results)

    # Re 1000: both solvers, same window
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw={"wspace": 0.3})
    s = [("re1000_c128_fp32.txt", "LBM, 128 cells/chord", LBM, "s", "-"),
         ("re1000_c256_fp32.txt", "LBM, 256 cells/chord", LBM, "o", "none"),
         ("lam_medium", "OpenFOAM, 134k cells", OF, "^", "-"),
         ("lamt_fine", "OpenFOAM, 512k cells", OF, "v", "none")]
    s = [x for x in s if x[0] in runs]
    # The finer grids, run at a few angles only: open markers in the same hue.
    for ax, key, yl in ((axs[0], "cl", "$C_L$"), (axs[1], "cd", "$C_D$")):
        for case, label, color, marker, ls in s:
            r = runs[case]
            ax.plot([p["aoa"] for p in r], [p[key] for p in r], color=color, marker=marker, ls=ls, label=label,
                    **({"mfc": "none", "ms": 7} if ls == "none" else {}))
        # No XFOIL here: at Re 1000 its answer depends on the starting angle (paper, Section 9.2).
        k = 1 if key == "cl" else 2
        ax.plot([FLUENT_RE1000[0]], [FLUENT_RE1000[k]], ls="none", marker="D", mfc="white", mec=REF, ms=5,
                label="ANSYS Fluent (Kurtulus 2022)")
        ax.set_xlabel(r"angle of attack $\alpha$ [deg]"); ax.set_ylabel(yl)
    axs[0].legend(loc="upper center", bbox_to_anchor=(1.1, -0.2), ncol=3)
    fig.savefig(f"{out}/polar_re1000.pdf"); plt.close(fig)

    # Re 6e6: Ladson tripped, OpenFOAM SST, LBM LES
    lad = [r for r in ladson(ladson_path) if r[0] > -1]
    cfl = [tuple(map(float, l.split())) for l in open(cfl3d_path) if l[:1].isdigit()]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw={"wspace": 0.3})
    for ax, k, yl in ((axs[0], 1, "$C_L$"), (axs[1], 2, "$C_D$")):
        ax.plot([r[0] for r in lad], [r[k] for r in lad], ls="none", marker="o", mfc="white",
                mec=REF, mew=1.0, ms=5, label="Ladson (1988), experiment")
        ax.plot([r[0] for r in cfl], [r[k] for r in cfl], ls="none", marker="x", color=REF, ms=5,
                label=r"CFL3D SST, 897$\times$257 (NASA TMR)")
        xf = xfoil(xfoil_dir and f"{xfoil_dir}/polar_0.05.txt")
        if xf:
            ax.plot([r[0] for r in xf], [r[k] for r in xf], ls=":", color=REF, lw=1.0,
                    label="XFOIL, transition at 5% chord")
        for case, label, color, marker in (("sst_449u", "OpenFOAM, k-$\\omega$ SST", OF, "^"),
                                           ("re6e6_wm_2d_c256.txt", "LBM, LES + wall model, 2D, 256 cells/chord", WM, "D"),
                                           ("re6e6_3d_c128.txt", "LBM, LES, 3D, 128 cells/chord", LBM, "s"),
                                           ("re6e6_2d_c256.txt", "LBM, LES, 2D, 256 cells/chord", LBM, "o")):
            if case not in runs: continue
            r = runs[case]
            ls = "--" if case == "re6e6_2d_c256.txt" and "re6e6_3d_c128.txt" in runs else "-"
            ax.plot([p["aoa"] for p in r], [p["cl" if k == 1 else "cd"] for p in r], color=color,
                    marker=marker, ls=ls, label=label)
        other = [p for c, r in runs.items() if c.startswith("re6e6_wm_2d_c256_dy") for p in r]
        ax.plot([p["aoa"] for p in other], [p["cl" if k == 1 else "cd"] for p in other], color=WM, marker="D",
                mfc="white", ls="none", label="LBM, wall model, other grid positions")
        ax.set_xlabel(r"angle of attack $\alpha$ [deg]"); ax.set_ylabel(yl)
    axs[1].set_yscale("log")
    axs[0].legend(loc="upper center", bbox_to_anchor=(1.1, -0.2), ncol=2)
    fig.savefig(f"{out}/polar_re6e6.pdf"); plt.close(fig)

    # Convergence at 4 deg: C_L and C_D against resolution, as the deviation from
    # OpenFOAM's finest mesh. FP32 and FP16C storage share the LBM hue.
    ref = next(p for p in runs["lams_fine"] if p["aoa"] == 4)
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw={"wspace": 0.35})
    ladders = (("LBM, 32-bit storage (FP32)", LBM, "o", "-",
                [(c, f"re1000_c{c}_fp32.txt") for c in (48, 64, 96, 128, 256)]),
               ("LBM, 16-bit storage (FP16C)", LBM, "s", "--",
                [(c, f"re1000_c{c}_fp16c.txt") for c in (64, 128, 256)]),
               ("OpenFOAM, steady", OF, "^", "-", [(100, "lams_coarse"), (200, "lams_medium"), (400, "lams_fine")]))
    for ax, key, yl in ((axs[0], "cl", r"$C_L$ deviation [%]"), (axs[1], "cd", r"$C_D$ deviation [%]")):
        ax.axhline(0, color=REF, lw=0.8)
        for label, color, marker, ls, cases in ladders:
            pts = [(n, p) for n, c in cases if c in runs for p in runs[c] if p["aoa"] == 4]
            ax.plot([n for n, _ in pts], [100 * (p[key] / ref[key] - 1) for _, p in pts], color=color,
                    marker=marker, ls=ls, label=label, mfc="white" if ls == "--" else color)
        ax.set_xscale("log"); ax.set_xticks([50, 100, 200, 400], ["50", "100", "200", "400"]); ax.minorticks_off()
        ax.set_xlabel("cells per chord, or points per surface"); ax.set_ylabel(yl)
    axs[1].set_ylim(-3, 3)
    axs[0].legend(loc="upper center", bbox_to_anchor=(1.15, -0.22), ncol=3)
    fig.savefig(f"{out}/convergence_re1000.pdf"); plt.close(fig)


if __name__ == "__main__":
    main(*sys.argv[1:6])
