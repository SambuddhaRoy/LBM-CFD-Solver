#!/usr/bin/env python3
"""OpenFOAM reference case for the sphere (paper, Section 9): the LBM
validation box (12 D x 6 D x 6 D, centre 3.5 D behind the inlet, side faces
held at the free stream), meshed with snappyHexMesh.

  Re 100: simpleFoam, steady.  Re 300: pimpleFoam, settle 54 + average 30 D/U,
  the LBM run's window (36000 + 20000 steps at D = 40, U = 0.06).

Usage: sphere.py OUT --re 300
Then: blockMesh, snappyHexMesh -overwrite, and the solver (sphere_run.sh).
"""
import argparse, os

HDR = "FoamFile {{ version 2.0; format ascii; class {cls}; object {obj}; }}\n"


def w(path, cls, obj, body):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="\n") as f:
        f.write(HDR.format(cls=cls, obj=obj) + body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--re", type=float, default=300)
    a = ap.parse_args()
    d, steady = a.out, a.re < 200
    x0, x1, h = -3.5, 8.5, 3.0
    w(f"{d}/system/blockMeshDict", "dictionary", "blockMeshDict", f"""convertToMeters 1;
vertices ( ({x0} {-h} {-h}) ({x1} {-h} {-h}) ({x1} {h} {-h}) ({x0} {h} {-h})
           ({x0} {-h} {h}) ({x1} {-h} {h}) ({x1} {h} {h}) ({x0} {h} {h}) );
blocks ( hex (0 1 2 3 4 5 6 7) (96 48 48) simpleGrading (1 1 1) );
boundary (
  inlet  {{ type patch; faces ((0 4 7 3)); }}
  outlet {{ type patch; faces ((1 2 6 5)); }}
  sides  {{ type patch; faces ((0 1 5 4) (3 7 6 2) (0 3 2 1) (4 5 6 7)); }}
);
""")
    w(f"{d}/system/snappyHexMeshDict", "dictionary", "snappyHexMeshDict", """castellatedMesh true; snap true; addLayers true;
geometry {
  sphere { type searchableSphere; centre (0 0 0); radius 0.5; }
  near   { type searchableSphere; centre (0 0 0); radius 0.9; }
  wake   { type searchableBox; min (-0.8 -1.0 -1.0); max (6.0 1.0 1.0); }
}
castellatedMeshControls {
  maxLocalCells 4000000; maxGlobalCells 20000000; minRefinementCells 0; nCellsBetweenLevels 3;
  maxLoadUnbalance 0.1; resolveFeatureAngle 30; allowFreeStandingZoneFaces true;
  features ();
  refinementSurfaces { sphere { level (3 3); patchInfo { type wall; } } }
  refinementRegions { near { mode inside; levels ((1E15 3)); } wake { mode inside; levels ((1E15 2)); } }
  locationInMesh (-3 0.1 0.1);
}
snapControls { nSmoothPatch 3; tolerance 2.0; nSolveIter 100; nRelaxIter 5; nFeatureSnapIter 10; }
addLayersControls {
  relativeSizes true; layers { sphere { nSurfaceLayers 5; } }
  expansionRatio 1.2; finalLayerThickness 0.5; minThickness 0.1; nGrow 0;
  featureAngle 130; nRelaxIter 5; nSmoothSurfaceNormals 1; nSmoothNormals 3; nSmoothThickness 10;
  maxFaceThicknessRatio 0.5; maxThicknessToMedialRatio 0.3; minMedialAxisAngle 90;
  nBufferCellsNoExtrude 0; nLayerIter 50;
}
meshQualityControls {
  maxNonOrtho 65; maxBoundarySkewness 20; maxInternalSkewness 4; maxConcave 80; minVol 1e-13;
  minTetQuality 1e-15; minArea -1; minTwist 0.02; minDeterminant 0.001; minFaceWeight 0.05;
  minVolRatio 0.01; minTriangleTwist -1; nSmoothScale 4; errorReduction 0.75;
}
mergeTolerance 1e-6;
""")
    w(f"{d}/0/U", "volVectorField", "U", """dimensions [0 1 -1 0 0 0 0];
internalField uniform (1 0 0);
boundaryField {
  inlet  { type fixedValue; value uniform (1 0 0); }
  sides  { type fixedValue; value uniform (1 0 0); }
  outlet { type inletOutlet; inletValue uniform (0 0 0); value uniform (1 0 0); }
  sphere { type noSlip; }
}
""")
    w(f"{d}/0/p", "volScalarField", "p", """dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField {
  inlet  { type zeroGradient; } sides { type zeroGradient; }
  outlet { type fixedValue; value uniform 0; } sphere { type zeroGradient; }
}
""")
    w(f"{d}/constant/transportProperties", "dictionary", "transportProperties",
      f"transportModel Newtonian;\nnu {1.0 / a.re:.10g};\n")
    w(f"{d}/constant/turbulenceProperties", "dictionary", "turbulenceProperties", "simulationType laminar;\n")
    fc = """functions {
  forces { type forceCoeffs; libs (forces); patches (sphere); writeControl timeStep; writeInterval 1;
    rho rhoInf; rhoInf 1; CofR (0 0 0); magUInf 1; lRef 1; Aref 0.785398163;
    liftDir (0 1 0); dragDir (1 0 0); pitchAxis (0 0 1); }
}
"""
    if steady:
        ctrl = """application simpleFoam; startFrom startTime; startTime 0; stopAt endTime; endTime 3000; deltaT 1;
writeControl timeStep; writeInterval 3000; purgeWrite 1; writeFormat binary; runTimeModifiable false;
"""
    else:
        ctrl = """application pimpleFoam; startFrom startTime; startTime 0; stopAt endTime; endTime 84; deltaT 1e-3;
adjustTimeStep yes; maxCo 1.0; writeControl runTime; writeInterval 84; purgeWrite 1; writeFormat binary;
runTimeModifiable false;
"""
    w(f"{d}/system/controlDict", "dictionary", "controlDict", ctrl + fc)
    w(f"{d}/system/fvSchemes", "dictionary", "fvSchemes", f"""ddtSchemes {{ default {'steadyState' if steady else 'backward'}; }}
gradSchemes {{ default Gauss linear; grad(U) cellLimited Gauss linear 1; }}
divSchemes {{ default none; div(phi,U) {'bounded ' if steady else ''}Gauss linearUpwind grad(U);
  div((nuEff*dev2(T(grad(U))))) Gauss linear; }}
laplacianSchemes {{ default Gauss linear limited corrected 0.5; }}
interpolationSchemes {{ default linear; }}
snGradSchemes {{ default limited corrected 0.5; }}
""")
    alg = ("""SIMPLE { nNonOrthogonalCorrectors 1; consistent yes; residualControl { p 1e-6; U 1e-7; } }
relaxationFactors { equations { U 0.9; } fields { p 1; } }
""" if steady else "PIMPLE { nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 1; }\n")
    w(f"{d}/system/fvSolution", "dictionary", "fvSolution", f"""solvers {{
  p {{ solver GAMG; smoother GaussSeidel; tolerance 1e-6; relTol {0.05 if steady else 0.01}; }}
  pFinal {{ $p; relTol 0; }}
  "(U|UFinal)" {{ solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol {0.1 if steady else 0}; }}
}}
{alg}""")
    w(f"{d}/system/decomposeParDict", "dictionary", "decomposeParDict", "numberOfSubdomains 8;\nmethod scotch;\n")
    with open(f"{d}/settings", "w", newline="\n") as f:
        f.write(f"re={a.re:g} model=laminar tavg=30 tend=84\n")


if __name__ == "__main__":
    main()
