# Benchmark data and scripts

The results behind [docs/validation.md](../docs/validation.md) and the paper.

## Results

| File | Contents |
|---|---|
| `results/naca0012.csv` | NACA 0012 lift, drag, r.m.s. lift, Strouhal number and wall time, this solver and OpenFOAM |
| `results/xfoil/` | XFOIL polars at Re 6 million: transition forced at 5% chord (`polar_0.05.txt`) and free (`polar_1.0.txt`); Re 1 and 20 million, forced (`polar_re1e6_0.05.txt`, `polar_re2e7_0.05.txt`) |
| `results/wall_model_ablation.csv` | NACA 0012 at Re 6 million, and the skin friction of a flat plate, with one part of the wall model switched off at a time |
| `results/throughput.csv` | every throughput run, this solver and FluidX3D |

Case names in `naca0012.csv` (`cN` is N cells per chord):

| Case | Meaning |
|---|---|
| `re1000_cN_fp32` | Re 1000, 32-bit storage, 20 convective times to settle, 20 averaged |
| `re1000_c128_fp32_Kfiner` | same with K finer grids round the airfoil |
| `re1000_cN_fp16c` | same as `_fp32` in 16-bit storage |
| `re1000_cN_t40`, `_box`, `_dyD` | older 16-bit runs, before the wall positions at thin tails were corrected (up to 1.6% at 128 cells); `_box`: tunnel of 36 x 30 chords |
| `short_cN_tS_A` | 4 degrees, 32-bit, S to settle and A averaged |
| `re6e6_2d`, `re6e6_3d` | Re 6 million, LES without the wall model |
| `re6e6_wm_2d` | with the wall model, tunnel 12 x 10 chords, wing 5 chords behind the inlet (`WT_BOX=12,10 WT_UP=5`); 256 cells: 20 convective times to settle, then 10 averaged up to 12 degrees, 30 + 15 above; 128 cells: 30 + 15; 48 cells: 40 + 20 |
| `re1e6_wm_2d`, `re2e7_wm_2d` | same at Re 1 and 20 million |
| `..._box24x20` | tunnel 24 x 20 chords, wing 8 chords behind the inlet |
| `..._dyD` | airfoil D cells off its usual height on the grid row (usual: 0.3; -0.5 and 0 are symmetric) |
| `lam_medium` | OpenFOAM, Re 1000, time-dependent (`pimpleFoam`), 134k cells |
| `lams_coarse`, `_medium`, `_fine` | OpenFOAM, Re 1000, steady (`simpleFoam`), 38k, 134k, 512k cells |
| `lamt_fine` | OpenFOAM, Re 1000, time-dependent, 512k cells, 6 processes, other jobs running, so do not use its time |
| `sst_449u`, `sst_897u` | OpenFOAM, Re 6 million, k-omega SST, NASA 449 x 129 and 897 x 257 grids, k and omega convected at first order as in CFL3D. The 897 runs used 4 processes |

The Strouhal number means something only where the flow sheds vortices. Ignore it
where `cl_rms` is small.

## Running them again

**This solver.** Set the case with environment variables, then run the airfoil suite.
For example, Re 1000 at 128 cells per chord:

```sh
WT_RE=1000 WT_FLOW=laminar WindTunnel --validate airfoil --diameter 128 > run.txt
python collect.py lbm run.txt
```

`WT_FLOW=laminar` turns the turbulence model off, as in all the Re 1000 runs. `WT_AOA`, `WT_TCONV`, `WT_SPAN`, `WT_BOX` and `WT_WALL` set the angles, times, span,
tunnel size and wall model. They are described above `airfoilSuite` in
[`src/validate.cpp`](../src/validate.cpp).

**OpenFOAM** (`openfoam/`). Needs Docker with the `opencfd/openfoam-default:2506`
image, and gmsh in WSL.

| Script | Use |
|---|---|
| `prepare.sh` | make the airfoil cases and mesh |
| `prepare_tmr.sh` | make the cases on a [NASA grid](https://tmbwg.github.io/turbmodels/naca0012_grids.html) |
| `run.sh` | run every case in a folder |
| `sphere.py`, `sphere_run.sh` | make and run the sphere |

**XFOIL and FluidX3D.** `xfoil_polars.sh` and `fluidx3d_bench.sh`.

**Flow fields.** `WT_DUMP=PREFIX` writes the final flow field of an airfoil or sphere
run. `fields.py` plots it beside an OpenFOAM plane, and `schematic.py` draws the
paper's schematic.

**Figures.** `figures.py` draws the figures from `results/naca0012.csv` and `results/xfoil/`. It also needs
the Ladson and CFL3D data files from the
[NASA Turbulence Modeling Resource](https://tmbwg.github.io/turbmodels/naca0012_val.html).
