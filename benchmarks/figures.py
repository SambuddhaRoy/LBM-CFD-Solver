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


def load(path, name="case"):
    runs = defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r.get("solver") == "solver": continue
        runs[r[name]].append({k: float(v) for k, v in r.items() if k not in ("solver", name)})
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


# ANSYS Fluent, Kurtulus (2022) Table 1, fine mesh, Re 1000, alpha 10 deg.
FLUENT_RE1000 = (10.0, 0.4188, 0.1651)


def cost(path, out):
    """Wall time of both solvers per case (log scale), with the ratio written beside each pair."""
    rows = list(csv.DictReader(open(path)))[::-1]
    span = lambda s: f"{s / 3600:.1f} h" if s >= 3600 else f"{s / 60:.0f} min" if s >= 600 else f"{s:.0f} s"
    fig, ax = plt.subplots(figsize=(6.6, 0.55 * len(rows) + 0.7))
    for i, r in enumerate(rows):
        t = float(r["lbm_s"]), float(r["openfoam_s"])
        for v, dy, color, label in ((t[1], -0.19, OF, "OpenFOAM, 8 CPU cores"), (t[0], 0.19, LBM, "LBM (this solver), one GPU")):
            ax.barh(i + dy, v - 1, 0.34, left=1, color=color, label=label if i == 0 else None)
            ax.annotate(span(v), (v, i + dy), (3, 0), textcoords="offset points", va="center", fontsize=7.5, color="#52514e")
        k = t[1] / t[0]
        ax.annotate(f"{k:.0f}\u00d7 faster" if k >= 3 else f"{k:.1f}\u00d7 faster" if k > 1.5 else "similar", (1.02, i),
                    xycoords=("axes fraction", "data"), va="center", fontsize=9, fontweight="bold" if k >= 3 else "normal")
    ax.set_yticks(range(len(rows)), [r["case"].replace(" deg", "\u00b0").replace(", ", ",\n", 2).replace(",\n", ", ", 1) for r in rows])
    ax.set_xscale("log"); ax.set_xlim(1, 1.2e5); ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("wall time [s], logarithmic scale")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2)
    fig.savefig(f"{out}/cost.pdf"); plt.close(fig)


def main(results, ladson_path, cfl3d_path, out, xfoil_dir=None):
    os.makedirs(out, exist_ok=True)
    runs = load(results)
    cost(os.path.join(os.path.dirname(results), "wall_times.csv"), out)

    # Re 1000: both solvers, same window
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw={"wspace": 0.3})
    s = [("re1000_c512_fp32_2finer.txt", "LBM", LBM, "s", "-"), ("lam_medium", "OpenFOAM", OF, "^", "-")]
    runs["lam_medium"] = sorted(runs["lams_medium"] + runs["lam_medium"], key=lambda p: p["aoa"])  # steady up to 6 deg
    pub = load(os.path.join(os.path.dirname(results), "published_re1000.csv"), "source")
    for ax, key, yl in ((axs[0], "cl", "$C_L$"), (axs[1], "cd", "$C_D$")):
        for case, label, color, marker, ls in s:
            r = runs[case]
            ax.plot([p["aoa"] for p in r], [p[key] for p in r], color=color, marker=marker, ls=ls, label=label)
        for case, label, marker in (("kurtulus2015", "Kurtulus (2015), ANSYS Fluent", "o"), ("diilio2018", "Di Ilio et al. (2018), hybrid LBM", "x")):
            r = [p for p in pub[case] if p["aoa"] % 2 == 0]
            ax.plot([p["aoa"] for p in r], [p[key] for p in r], ls="none", marker=marker, mfc="none", mec=REF, ms=5, label=label, zorder=5)
        # No XFOIL here: at Re 1000 its answer depends on the starting angle (paper, Section 9.2).
        k = 1 if key == "cl" else 2
        ax.plot([FLUENT_RE1000[0]], [FLUENT_RE1000[k]], ls="none", marker="D", mfc="white", mec=REF, ms=5,
                label="Kurtulus (2022), ANSYS Fluent")
        ax.set_xlabel(r"angle of attack $\alpha$ [deg]"); ax.set_ylabel(yl)
    axs[0].legend(loc="upper center", bbox_to_anchor=(1.1, -0.2), ncol=3)
    fig.savefig(f"{out}/polar_re1000.pdf"); plt.close(fig)

    # Re 6e6: Ladson tripped, CFL3D, XFOIL, OpenFOAM SST and the LBM, first with the
    # wall model, then without it in a figure of its own.
    lad = [r for r in ladson(ladson_path) if r[0] > -1]
    cfl = [tuple(map(float, l.split())) for l in open(cfl3d_path) if l[:1].isdigit()]
    xf = xfoil(xfoil_dir and f"{xfoil_dir}/polar_0.05.txt")

    def polar6e6(name, solvers, full):
        fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw={"wspace": 0.3})
        for ax, k, yl in ((axs[0], 1, "$C_L$"), (axs[1], 2, "$C_D$")):
            ax.plot([r[0] for r in lad], [r[k] for r in lad], ls="none", marker="o", mfc="white",
                    mec=REF, mew=1.0, ms=5, label="Ladson (1988), experiment")
            if full:
                ax.plot([r[0] for r in cfl], [r[k] for r in cfl], ls="none", marker="x", color=REF, ms=5,
                        label=r"CFL3D SST, 897$\times$257 (NASA TMR)")
                if xf:
                    ax.plot([r[0] for r in xf], [r[k] for r in xf], ls=":", color=REF, lw=1.0,
                            label="XFOIL, transition at 5% chord")
            for case, label, color, marker, ls in solvers:
                r = runs[case]
                ax.plot([p["aoa"] for p in r], [p["cl" if k == 1 else "cd"] for p in r], color=color,
                        marker=marker, ls=ls, mfc="white" if ls == "--" else color, label=label)
            ax.set_xlabel(r"angle of attack $\alpha$ [deg]"); ax.set_ylabel(yl)
        axs[1].set_yscale("log")
        axs[0].legend(loc="upper center", bbox_to_anchor=(1.1, -0.2), ncol=2)
        fig.savefig(f"{out}/{name}.pdf"); plt.close(fig)

    sst = ("sst_449u", "OpenFOAM, k-$\\omega$ SST", OF, "^", "-")
    polar6e6("polar_re6e6", (sst, ("re6e6_wm_2d_c256_1finer.txt", "LBM, 256 cells per chord", LBM, "s", "-"),
                             ("re6e6_wm_2d_c512_2finer.txt", "LBM, 512 cells per chord", LBM, "D", "--")), True)
    polar6e6("polar_re6e6_nowall", (sst, ("re6e6_2d_c256.txt", "LBM, no wall model, 2D, 256 cells per chord", WM, "o", "--"),
                                    ("re6e6_3d_c128.txt", "LBM, no wall model, 3D, 128 cells per chord", WM, "s", "-")), False)

    # Convergence at 4 deg: C_L and C_D against resolution, as the deviation from
    # OpenFOAM's finest mesh. FP32 and FP16C storage share the LBM hue.
    ref = next(p for p in runs["lams_fine"] if p["aoa"] == 4)
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw={"wspace": 0.35})
    ladders = (("LBM, 32-bit storage (FP32)", LBM, "o", "-",
                [(c, f"re1000_c{c}_fp32.txt") for c in (48, 64, 96, 128, 256)]),
               ("LBM, 16-bit storage (FP16C)", LBM, "s", "--",
                [(c, f"re1000_c{c}_fp16c.txt") for c in (64, 128, 256)]),
               ("LBM, nested grids (FP32)", WM, "D", "-",
                [(c, f"re1000_c{c}_fp32_2finer.txt") for c in (128, 256, 512)] + [(1024, "re1000_c1024_fp32_3finer.txt")]),
               ("OpenFOAM, steady", OF, "^", "-", [(100, "lams_coarse"), (200, "lams_medium"), (400, "lams_fine")]))
    for ax, key, yl in ((axs[0], "cl", r"$C_L$ deviation [%]"), (axs[1], "cd", r"$C_D$ deviation [%]")):
        ax.axhline(0, color=REF, lw=0.8)
        for label, color, marker, ls, cases in ladders:
            pts = [(n, p) for n, c in cases if c in runs for p in runs[c] if p["aoa"] == 4]
            ax.plot([n for n, _ in pts], [100 * (p[key] / ref[key] - 1) for _, p in pts], color=color,
                    marker=marker, ls=ls, label=label, mfc="white" if ls == "--" else color)
        ax.set_xscale("log"); ax.set_xticks([50, 100, 200, 400, 800], ["50", "100", "200", "400", "800"]); ax.minorticks_off()
        ax.set_xlabel("cells per chord, or points per surface"); ax.set_ylabel(yl)
    axs[1].set_ylim(-3, 3)
    axs[0].legend(loc="upper center", bbox_to_anchor=(1.15, -0.22), ncol=2)
    fig.savefig(f"{out}/convergence_re1000.pdf"); plt.close(fig)


if __name__ == "__main__":
    main(*sys.argv[1:6])
