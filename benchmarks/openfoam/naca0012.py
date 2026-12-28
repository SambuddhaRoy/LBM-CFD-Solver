#!/usr/bin/env python3
"""OpenFOAM reference cases for the NACA 0012 polar (paper, Section 9).

Writes a gmsh geometry and one OpenFOAM case per angle of attack. The airfoil
is the same closed-trailing-edge NACA 0012 the lattice Boltzmann solver uses
(last thickness coefficient -0.1036), chord 1, leading edge at the origin.
The mesh is fixed; the angle of attack turns the free stream.

  laminar  Re 1000: pimpleFoam, no turbulence model, time-accurate, the same
           settle + average window (in c/U) as the LBM run
  sst      Re 6e6:  simpleFoam, k-omega SST, steady, y+ < 1

Usage: naca0012.py OUT --re 1000 --model laminar --level medium --aoa 0,2,4
Then run run_cases.sh OUT inside the OpenFOAM container.
"""
import argparse, math, os

LEVELS = {  # surface points per side, first cell height, wake cell size: x2 per level
    "laminar": {"coarse": (100, 2e-3, 0.04), "medium": (200, 1e-3, 0.02), "fine": (400, 5e-4, 0.01)},
    "sst":     {"coarse": (120, 4e-6, 0.08), "medium": (240, 2e-6, 0.04), "fine": (480, 1e-6, 0.02)},
}


def naca(n):
    yt = lambda x: 0.6 * (0.2969 * math.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    # Points by arc length, spacing 0.2x the mean at both ends (s - 0.8 sin(2 pi s) / 2 pi),
    # so the leading edge is resolved without the needlessly tiny trailing-edge
    # cells a cosine distribution makes (they would set the time step).
    dense = [0.5 * (1 - math.cos(math.pi * i / 20000)) for i in range(20001)]
    arc = [0.0]
    for a, b in zip(dense, dense[1:]):
        arc.append(arc[-1] + math.hypot(b - a, yt(b) - yt(a)))
    out, j = [], 0
    for i in range(n + 1):
        t = i / n
        s = arc[-1] * (t - 0.8 * math.sin(2 * math.pi * t) / (2 * math.pi))
        while j + 1 < len(arc) - 1 and arc[j + 1] < s: j += 1
        f = (s - arc[j]) / (arc[j + 1] - arc[j])
        x = dense[j] + f * (dense[j + 1] - dense[j])
        out.append((x, yt(x)))
    return out                               # LE -> TE, upper; lower is the mirror


def geo(n, h0, wake, re_model):
    pts = naca(n)
    R, far = 50.0, 4.0                        # far-field radius and cell size, chords
    # The layers grow by 12%, so a cell at height y is 0.12 y thick on every level. End them where that
    # reaches the size of the triangles outside, or refining would leave the separated shear layer as it was.
    bl = (wake / 4 - h0) / 0.12 if re_model == "laminar" else 0.04
    L = ['SetFactory("Built-in");', "Mesh.MshFileVersion = 2.2;"]
    k = 1
    up, lo = [], []
    for i, (x, y) in enumerate(pts):          # shared LE (i = 0) and TE (i = n)
        L.append(f"Point({k}) = {{{x:.9f}, {y:.9f}, 0}};"); up.append(k); k += 1
    lo = [up[0]]
    for x, y in pts[1:-1]:
        L.append(f"Point({k}) = {{{x:.9f}, {-y:.9f}, 0}};"); lo.append(k); k += 1
    lo.append(up[-1])
    le, te = up[0], up[-1]
    L.append(f"Spline(1) = {{{', '.join(map(str, reversed(up)))}}};")   # TE -> LE over the top
    L.append(f"Spline(2) = {{{', '.join(map(str, lo))}}};")            # LE -> TE underneath
    L.append(f"Transfinite Curve{{1, 2}} = {n + 1};")   # one node per control point
    c = k
    L.append(f"Point({c}) = {{0.5, 0, 0}};")
    for j, (x, y) in enumerate([(0.5 + R, 0), (0.5, R), (0.5 - R, 0), (0.5, -R)]):
        L.append(f"Point({c + 1 + j}) = {{{x}, {y}, 0, {far}}};")
    for j in range(4):
        L.append(f"Circle({10 + j}) = {{{c + 1 + j}, {c}, {c + 1 + (j + 1) % 4}}};")
    L += ["Curve Loop(20) = {10, 11, 12, 13};", "Curve Loop(21) = {1, 2};",
          "Plane Surface(1) = {20, 21};",
          "Field[1] = BoundaryLayer;", "Field[1].CurvesList = {1, 2};",
          f"Field[1].Size = {h0};", "Field[1].Ratio = 1.12;", f"Field[1].Thickness = {bl};",
          "Field[1].Quads = 1;", f"Field[1].FanPointsList = {{{te}}};", "BoundaryLayer Field = 1;",
          "Field[2] = Distance;", "Field[2].CurvesList = {1, 2};", "Field[2].Sampling = 400;",
          "Field[3] = Threshold;", "Field[3].InField = 2;",
          f"Field[3].SizeMin = {1.0 / n:.5f};", f"Field[3].SizeMax = {far};",
          "Field[3].DistMin = 0.02;", "Field[3].DistMax = 25;",
          # wake box: the free stream turns up with the angle, so the wake rises, 2 chords at x = 6 for 20 degrees
          "Field[4] = Box;", f"Field[4].VIn = {wake};", f"Field[4].VOut = {far};",
          "Field[4].XMin = -0.3; Field[4].XMax = 6; Field[4].YMin = -0.8; Field[4].YMax = 2.6;",
          "Field[4].Thickness = 3;",
          # where the vortices form
          "Field[6] = Box;", f"Field[6].VIn = {wake / 4};", f"Field[6].VOut = {far};",
          "Field[6].XMin = -0.1; Field[6].XMax = 1.8; Field[6].YMin = -0.15; Field[6].YMax = 0.7;",
          "Field[6].Thickness = 20;",
          "Field[5] = Min;", "Field[5].FieldsList = {3, 4, 6};", "Background Field = 5;",
          "Mesh.MeshSizeExtendFromBoundary = 0;", "Mesh.MeshSizeFromPoints = 0;",
          "Mesh.MeshSizeFromCurvature = 0;",
          "Mesh.Algorithm = 6;", "Mesh.Smoothing = 10;",   # without it one cell got a skewness of 1.5 and the run diverged
          "ex[] = Extrude {0, 0, 1} { Surface{1}; Layers{1}; Recombine; };",
          'Physical Surface("back") = {1};', 'Physical Surface("front") = {ex[0]};',
          'Physical Volume("fluid") = {ex[1]};',
          'Physical Surface("farfield") = {ex[2], ex[3], ex[4], ex[5]};',
          'Physical Surface("wall") = {ex[6], ex[7]};']
    return "\n".join(L) + "\n"


HDR = """FoamFile {{ version 2.0; format ascii; class {cls}; object {obj}; }}
"""


def w(path, cls, obj, body):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="\n") as f:
        f.write(HDR.format(cls=cls, obj=obj) + body)


def case(d, re, model, aoa, n, tconv, steady, co=1.0):
    a = math.radians(aoa)
    U = (math.cos(a), math.sin(a))
    nu = 1.0 / re
    sst = model == "sst"
    bc = "front { type empty; } back { type empty; }"
    w(f"{d}/0/U", "volVectorField", "U", f"""dimensions [0 1 -1 0 0 0 0];
internalField uniform ({U[0]} {U[1]} 0);
boundaryField {{
  farfield {{ type freestreamVelocity; freestreamValue uniform ({U[0]} {U[1]} 0); }}
  wall {{ type noSlip; }}
  {bc}
}}
""")
    w(f"{d}/0/p", "volScalarField", "p", f"""dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField {{
  farfield {{ type freestreamPressure; freestreamValue uniform 0; }}
  wall {{ type zeroGradient; }}
  {bc}
}}
""")
    if sst:
        # Free stream as NASA TMR runs it (CFL3D, FUN3D): k / a^2 = 9e-9 and
        # omega mu / (rho a^2) = 1e-6 at M = 0.15 (a = U / 0.15), i.e. nu_t / nu = 0.009
        a2 = (1 / 0.15) ** 2
        k_inf, om_inf = 9e-9 * a2, 1e-6 * a2 * re
        for f, cls, dim, val, wall in [
            ("k", "volScalarField", "[0 2 -2 0 0 0 0]", f"{k_inf:.6g}", "type fixedValue; value uniform 1e-12;"),
            ("omega", "volScalarField", "[0 0 -1 0 0 0 0]", f"{om_inf:.6g}",
             f"type omegaWallFunction; value uniform {om_inf:.6g};"),
            ("nut", "volScalarField", "[0 2 -1 0 0 0 0]", f"{k_inf / om_inf:.6g}",
             "type nutLowReWallFunction; value uniform 0;")]:
            far = (f"type calculated; value uniform {k_inf / om_inf:.6g};" if f == "nut"
                   else f"type inletOutlet; inletValue uniform {val}; value uniform {val};")
            w(f"{d}/0/{f}", cls, f, f"""dimensions {dim};
internalField uniform {val};
boundaryField {{ farfield {{ {far} }} wall {{ {wall} }} {bc} }}
""")
    w(f"{d}/constant/transportProperties", "dictionary", "transportProperties",
      f"transportModel Newtonian;\nnu {nu:.10g};\n")
    # Plain SST: the free-stream k decays over the 500-chord domain. SST-sust
    # (decayControl yes; kInf; omegaInf) was tried and made simpleFoam
    # oscillate without converging (C_L 0.25-0.89 at 10 deg on 449x129).
    w(f"{d}/constant/turbulenceProperties", "dictionary", "turbulenceProperties",
      "simulationType RAS;\nRAS { RASModel kOmegaSST; turbulence on; printCoeffs off; }\n" if sst
      else "simulationType laminar;\n")
    fc = f"""functions {{
  forces {{
    type forceCoeffs; libs (forces); patches (wall); writeControl timeStep; writeInterval 1;
    rho rhoInf; rhoInf 1; CofR (0.25 0 0); magUInf 1; lRef 1; Aref 1;
    liftDir ({-U[1]} {U[0]} 0); dragDir ({U[0]} {U[1]} 0); pitchAxis (0 0 1);
  }}
}}
"""
    if steady:
        ctrl = f"""application simpleFoam; startFrom startTime; startTime 0; stopAt endTime; endTime 6000;
deltaT 1; writeControl timeStep; writeInterval 6000; purgeWrite 1; writeFormat binary;
runTimeModifiable false;
"""
    else:
        t_end = sum(tconv)
        ctrl = f"""application pimpleFoam; startFrom startTime; startTime 0; stopAt endTime; endTime {t_end};
deltaT 1e-4; adjustTimeStep yes; maxCo {co}; writeControl runTime; writeInterval {t_end};
purgeWrite 1; writeFormat binary; runTimeModifiable false;
"""
    w(f"{d}/system/controlDict", "dictionary", "controlDict", ctrl + fc)
    div = ("bounded Gauss linearUpwind grad(U)" if steady else "Gauss linearUpwind grad(U)")
    # First-order convection of k and omega, as CFL3D runs its SST results. Second order
    # (linearUpwind) gave C_D 0.0070 at 0 deg on 449x129 against their 0.0081 (first order:
    # 0.0080), and another solution altogether (0.026) on 897x257 (first order: 0.0081).
    turb = "div(phi,k) bounded Gauss upwind; div(phi,omega) bounded Gauss upwind;" if sst else ""
    # The limiter flattens the velocity peaks round a vortex, which laminar flow does not need.
    grad = "cellLimited Gauss linear 1" if sst else "Gauss linear"
    w(f"{d}/system/fvSchemes", "dictionary", "fvSchemes", f"""ddtSchemes {{ default {'steadyState' if steady else 'backward'}; }}
gradSchemes {{ default Gauss linear; grad(U) {grad}; }}
divSchemes {{ default none; div(phi,U) {div}; {turb}
  div((nuEff*dev2(T(grad(U))))) Gauss linear; }}
laplacianSchemes {{ default Gauss linear corrected; }}
interpolationSchemes {{ default linear; }}
snGradSchemes {{ default corrected; }}
wallDist {{ method meshWave; }}
""")
    if steady:
        alg = """SIMPLE { nNonOrthogonalCorrectors 1; consistent yes;
  residualControl { p 1e-6; U 1e-7; """ + ("k 1e-7; omega 1e-7; " if sst else "") + """} }
relaxationFactors { equations { U 0.9; k 0.7; omega 0.7; } fields { p 1; } }
"""
        fin = ""
    else:
        alg = "PIMPLE { nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 0; }\n"
        fin = """  pFinal { $p; relTol 0; }
  "(U|k|omega)Final" { $U; relTol 0; }
"""
    w(f"{d}/system/fvSolution", "dictionary", "fvSolution", f"""solvers {{
  p {{ solver GAMG; smoother GaussSeidel; tolerance 1e-6; relTol {0.05 if steady else 0.01}; }}
  "(U|k|omega)" {{ solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.1; }}
{fin}}}
{alg}""")
    w(f"{d}/system/decomposeParDict", "dictionary", "decomposeParDict",
      "numberOfSubdomains 8;\nmethod scotch;\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--re", type=float, default=1000)
    ap.add_argument("--model", choices=["laminar", "sst"], default="laminar")
    ap.add_argument("--level", choices=["coarse", "medium", "fine"], default="medium")
    ap.add_argument("--aoa", default="0,2,4,6,8,10,12,14,16,18,20")
    ap.add_argument("--steady", action="store_true", help="laminar: simpleFoam instead of pimpleFoam")
    ap.add_argument("--tconv", default="20,20", help="laminar: settle,average in c/U")
    ap.add_argument("--courant", type=float, default=1.0, help="laminar, time-dependent")
    a = ap.parse_args()
    n, h0, wake = LEVELS[a.model][a.level]
    tconv = tuple(float(x) for x in a.tconv.split(","))
    os.makedirs(a.out, exist_ok=True)
    with open(f"{a.out}/airfoil.geo", "w", newline="\n") as f:
        f.write(geo(n, h0, wake, a.model))
    with open(f"{a.out}/settings", "w", newline="\n") as f:
        f.write(f"re={a.re:g} model={a.model} level={a.level} tavg={tconv[1]:g} tend={sum(tconv):g}\n")
    for s in a.aoa.split(","):
        case(f"{a.out}/aoa_{float(s):05.1f}", a.re, a.model, float(s), n, tconv, a.steady or a.model == "sst", a.courant)


if __name__ == "__main__":
    main()
