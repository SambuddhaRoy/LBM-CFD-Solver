#!/usr/bin/env python3
"""Collects NACA 0012 polars from both solvers into CSV.

  collect.py lbm  RUN.txt [...]   -> rows from the "POLAR" lines of --validate airfoil
  collect.py of   CASEDIR [...]   -> OpenFOAM: mean C_L, C_D over the averaging
                                     window (time-weighted) or the last iteration
                                     (steady), plus solver wall time (steady: the
                                     share until C_L, C_D settled within 0.1%)
Prints CSV: solver,case,aoa,cl,cd,cl_rms,st,seconds
"""
import glob, math, os, re, sys


def lbm(path):
    raw = open(path, "rb").read()
    text = raw.decode("utf-16") if raw[:2] in (bytes([255, 254]), bytes([254, 255])) else raw.decode("utf-8", "replace")
    for line in text.splitlines():
        if line.lstrip().startswith("POLAR ") and not line.split()[1].startswith("aoa"):
            a, cl, cd, rms, st, sec, _ = line.split()[1:8]
            yield float(a), float(cl), float(cd), float(rms), float(st), float(sec)


def coeffs(case):
    files = sorted(glob.glob(f"{case}/postProcessing/forces/*/coefficient*.dat"))
    t, cd, cl = [], [], []
    for f in files:
        cols = None
        for line in open(f):
            if line.startswith("#"):
                h = line[1:].split()
                if "Cd" in h and "Cl" in h: cols = h
                continue
            v = line.split()
            if cols and len(v) == len(cols):
                t.append(float(v[0])); cd.append(float(v[cols.index("Cd")])); cl.append(float(v[cols.index("Cl")]))
    return t, cd, cl


def spectral_st(t, x):
    # Hann-windowed periodogram peak on a uniform resample (chord-based St, U = c = 1).
    n = 4096
    if len(t) < 16: return 0.0
    T = t[-1] - t[0]
    ts = [t[0] + T * i / (n - 1) for i in range(n)]
    xs, j = [], 0
    for s in ts:
        while j + 1 < len(t) - 1 and t[j + 1] < s: j += 1
        f = (s - t[j]) / max(t[j + 1] - t[j], 1e-30)
        xs.append(x[j] + f * (x[j + 1] - x[j]))
    m = sum(xs) / n
    best, bp = 0.0, -1.0
    # Quarter steps of the resolution 1/T, then ten finer steps on either side of the peak.
    grid = [k * 0.25 / T for k in range(2, 400)] + [None] * 21
    for k, f in enumerate(grid):
        if f is None:
            if k == 398: coarse = best
            f = coarse + (k - 408) * 0.025 / T
        re_ = im = 0.0
        for i, v in enumerate(xs):
            w = 0.5 - 0.5 * math.cos(2 * math.pi * i / (n - 1))
            ph = 2 * math.pi * f * (ts[i] - ts[0])
            re_ += w * (v - m) * math.cos(ph); im += w * (v - m) * math.sin(ph)
        if re_ * re_ + im * im > bp: bp, best = re_ * re_ + im * im, f
    return best


def of(case_dir):
    settings = dict(kv.split("=") for kv in open(f"{case_dir}/settings").read().split())
    timing = {}
    if os.path.exists(f"{case_dir}/timing.txt"):
        for line in open(f"{case_dir}/timing.txt"):
            c, s = line.split(); timing[c] = float(s)
    for case in sorted(glob.glob(f"{case_dir}/aoa_*")):
        name = os.path.basename(case)
        if name not in timing: continue
        a = float(name[4:])
        t, cd, cl = coeffs(case)
        if not t: continue
        if "tavg" in settings and settings.get("model") == "laminar" and os.path.exists(f"{case}/log.pimpleFoam"):
            t0 = float(settings["tend"]) - float(settings["tavg"])
            idx = [i for i in range(1, len(t)) if t[i] > t0]
            w = [t[i] - t[i - 1] for i in idx]
            W = sum(w)
            mcl = sum(cl[i] * wi for i, wi in zip(idx, w)) / W
            mcd = sum(cd[i] * wi for i, wi in zip(idx, w)) / W
            rms = math.sqrt(sum((cl[i] - mcl) ** 2 * wi for i, wi in zip(idx, w)) / W)
            st = spectral_st([t[i] for i in idx], [cl[i] for i in idx]) if rms > 1e-3 else 0.0
        else:   # steady: last iteration; time until C_L, C_D stayed within 0.1% of it
            mcl, mcd, rms, st = cl[-1], cd[-1], 0.0, 0.0
            n = len(t) - 1
            # C_L tolerance floored at 1e-4: at zero lift a relative one never settles
            while n > 0 and abs(cl[n - 1] - mcl) <= max(1e-3 * abs(mcl), 1e-4) and abs(cd[n - 1] - mcd) <= 1e-3 * abs(mcd):
                n -= 1
            timing[name] *= t[n] / t[-1]
        yield a, mcl, mcd, rms, st, timing[name]


if __name__ == "__main__":
    kind, paths = sys.argv[1], sys.argv[2:]
    print("solver,case,aoa,cl,cd,cl_rms,st,seconds")
    for p in paths:
        rows = lbm(p) if kind == "lbm" else of(p)
        for r in rows:
            print(f"{kind},{os.path.basename(p.rstrip('/'))}," + ",".join(f"{v:.6g}" for v in r))
