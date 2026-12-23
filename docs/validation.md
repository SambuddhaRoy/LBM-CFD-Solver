# Validation and benchmarks

All runs used one desktop computer: NVIDIA RTX 5070 Ti (16 GB, 896 GB/s) for this
solver and AMD Ryzen 7 9700X (8 cores) for OpenFOAM. Coefficients are raw, with no
blockage or other correction. *Cells* means cells across the body.

Contents: [self-test](#self-test) · [exact solutions](#exact-solutions) ·
[cylinder and sphere](#cylinder-and-sphere) · [turbulent wake](#turbulent-wake) ·
[OpenFOAM and other codes](#openfoam-and-other-codes) · [stability](#stability) ·
[car](#car-on-a-road) · [throughput](#throughput) · [known limits](#known-limits)

## Self-test

`--selftest` compares the GPU with a separate double-precision CPU version written
in the textbook way. After 60 steps, velocities agree to 6e-8 and forces to 1e-6 in
32-bit storage, which is rounding error. It also checks model import against exact
shapes and the fluid properties against reference tables.

## Exact solutions

`--validate laminar`, 32-bit storage:

| Flow | Result |
|---|---|
| Shear wave carried by the wind | viscosity within 0.25%, speed within 0.07% |
| Wall set in motion (Stokes' first problem) | within 1.2% |
| Channel flow (Poiseuille) | profile within 0.4%, viscosity within 1.3% |
| Flat-plate boundary layer | thickness within 1 to 4% of Thwaites' method |

The plate's boundary layer is 2 to 8% thinner than the Blasius solution, because a
plate in a tunnel of finite height speeds up the air around it. Thwaites' method
takes that into account.

## Cylinder and sphere

`--validate bluff` with `WT_BLUFF_BOX=2` (tunnel twice the default width), 40
cells, FP16C. Published values are in brackets.

| Case | Re | Drag coefficient | Strouhal number | Wake length / D |
|---|---|---|---|---|
| Cylinder | 20 | 2.010 (2.050) | | 0.92 (0.93) |
| | 40 | 1.540 (1.520) | | 2.31 (2.13) |
| | 100 | 1.356 (1.330) | 0.167 (0.164) | |
| | 150 | 1.343 (1.320) | 0.186 (0.183) | |
| Sphere | 10 | 4.420 (4.258) | | |
| | 100 | 1.123 (1.087) | | 0.87 (0.88) |
| | 300 | 0.674 (0.653) | | |

In the default, narrower tunnel, drag is 4 to 7% high. Sources: Coutanceau and
Bouard 1977, Williamson 1996, Clift et al. 1978, Johnson and Patel 1999, Dennis and
Chang 1970, Park et al. 1998.

## Turbulent wake

`--validate turbulent`: cylinder at Re 3900, 3D LES. Measured values (Norberg 1994,
Parnaudeau et al. 2008) are in the header.

| Cells | Total cells | Drag (0.98) | Strouhal (0.208 to 0.215) | Base pressure (-0.88) | Wake length / D (1.51) |
|---|---|---|---|---|---|
| 32 | 51M | 1.001 | 0.221 | -0.817 | 2.11 |
| 40 | 101M | 1.005 | 0.202 | -0.844 | 1.92 |
| 56 | 276M | 0.968 | 0.215 | -0.832 | 1.95 |

**The wake is 27 to 40% too long, and we do not know why.** A finer grid does not
shorten it. Halving the Smagorinsky constant shortens it only slightly. The WALE
turbulence model away from the wall (`WT_SGS=wale`) makes it longer (2.04), and WALE
up to the wall diverges. The test prints the wake length but does not fail on it.

## OpenFOAM and other codes

### NACA 0012 at Re 1000

![Lift and drag at Re 1000](figures/polar_re1000.png)

Vorticity at 16 degrees, same phase of the shedding cycle:

![Vorticity at 16 degrees, this solver and OpenFOAM](figures/fields_re1000.png)

| Flow | This solver | OpenFOAM v2506 | Agreement |
|---|---|---|---|
| Steady, 4 degrees | 211 s (256 cells) | 8 s with meshing | both within 1.5% of a fine OpenFOAM mesh |
| Shedding, 10 to 20 degrees | 70 s per angle (128 cells) | 1230 to 1890 s | within 6% |
| Same, finer | 558 s per angle (256 cells) | as above | within 6% |
| All 11 angles | 13 min (128 cells) | 3.7 h | |

At 10 degrees, published ANSYS Fluent results (Kurtulus 2022) are within 2.2% of
both codes.

### Sphere

| Re | This solver | OpenFOAM | Time, this solver | Time, OpenFOAM |
|---|---|---|---|---|
| 100 | 1.141 | 1.130 | 119 s | 587 s with meshing |
| 300, FP32 | 0.681 | 0.680 | 321 s | 6.6 h |
| 300, FP16C | 0.683 | 0.680 | 166 s | 6.6 h |

![Air speed behind the sphere, this solver and OpenFOAM](figures/fields_sphere.png)

**Use FP32 for this wake.** FP16C gets the mean drag right but weakens the shedding: the side
force coefficient swings between 0.040 and 0.048, against 0.054 to 0.080 in FP32 and 0.043 to
0.088 in OpenFOAM.

Both used the default narrow tunnel, which is why drag is about 4% above the
published 1.087 and 0.653 in both.

### NACA 0012 at Re 6 million

![Lift and drag at Re 6 million](figures/polar_re6e6.png)

Speed and pressure at 4 degrees, with the wall model:

![Speed and pressure at 4 degrees, this solver and OpenFOAM](figures/fields_re6e6.png)

This is the regime of real wings. The first cell is hundreds of times thicker than the
layer that sets the friction, so **this solver needs its wall model here, and even then
is reliable only at small angles.**

| Method | Lift | Drag |
|---|---|---|
| XFOIL | 4 to 7% high | within 3.5% up to 12 degrees |
| OpenFOAM, k-omega SST | within 4% from 2 to 16 degrees | 14% below CFL3D at 0 degrees, 21% above experiment at 10 |
| This solver, no wall model | 10 to 19% low from 4 to 16 degrees | 3 to 21 times too high |
| This solver, wall model, as plotted | within 3% from 4 to 10 degrees, 8% low at 2 and 12, 12 to 23% low from 14 to 17 | within 17% up to 6 degrees, 28% high at 8, 51% high at 10, 2 to 6 times too high from 14 to 17 |
| Same, wing moved by less than a cell | 1% low to 9% high at 4 degrees, 2 to 21% low at 10 | up to 12% high at 4 degrees, 1.5 to 2.1 times too high at 10 |

**The wall-model result depends on where the wing sits on the grid.** The plotted position
happens to give the best lift at 8 and 10 degrees, so read the last row as the real accuracy.
We do not know the cause yet. `WT_DY` sets the position. At Re 1000, without the wall
model, the same test changes lift by 2.9% and drag by 0.2%.

Earlier versions of the wall model reported 2.3 to 2.7 times too much drag. The model
leaked mass into the airfoil, and a body that absorbs fluid feels a false drag. All wall
cells now slide at a speed taken at the same distance from the wall, and the solver
measures the remaining net flux and cancels it (`shaders/leak.comp`). Part of the good
drag at 0 degrees is still luck: the nose loses too much energy and the rest of the
surface too little.

The experiment is Ladson 1988. The OpenFOAM results come from the 449 x 129 NASA
grid. The finer 897 x 257 grid converged to a different solution, so they are not
confirmed by a grid study.

## 16-bit storage

On the Re 100 cylinder, FP16C changes drag by 0.9% from FP32. On a laminar flat
plate the boundary layer comes out 2 to 6% too thin. On the Re 1000 airfoil its rounding
error grows with resolution, so a grid study needs FP32. It also weakens the vortex shedding of the Re 300 sphere.
Use FP32 when friction drag or a weakly unsteady wake matters.

![Grid convergence in FP32 and FP16C](figures/convergence_re1000.png)

## Stability

`--validate stability` runs a sphere, a cube and a wing from 1 to 300 m/s in the
default tunnel with both flow models and at two lattice speeds, 30 runs in all. It
fails if any run diverges. If a run diverges in the app, the app restarts the flow
and says so.

## Car on a road

`--validate car --mesh FILE` with a display model of a 2025 Formula One car
(5.61 m long):

| Cells along the car | Speed | Downforce area, -C_L A (m²) | Drag area, C_D A (m²) |
|---|---|---|---|
| 140 (40 mm) | 252 km/h | -2.55 (lift) | 2.46 |
| 280 (20 mm) | 180 km/h | 0.21 | 1.90 |
| 280 (20 mm) | 252 km/h | 0.20 | 1.90 |
| 280 (20 mm) | 324 km/h | 0.24 | 1.90 |
| 374 (15 mm) | 252 km/h | 0.37 | 1.72 |

**This does not validate downforce.** A real car is estimated to reach 5 to 8 m². The
model has no sealed floor edges, shrink-wrapping closes the slots between the wing
elements, and the cells are too coarse for the boundary layers. The test shows that a
complex, leaky model on a moving road runs without diverging.

## Throughput

`--bench` on 22 December 2026, million cell updates per second, with the share of
the card's 896 GB/s in brackets. A step moves 153 bytes per cell in FP32 and 77 in
FP16.

| Grid | Cells | FP32 | FP16S | FP16C |
|---|---|---|---|---|
| 256 x 256 x 256 | 16.8M | 4,692 (80%) | 9,209 (79%) | 8,492 (73%) |
| 512 x 384 x 256 | 50.3M | 4,676 (80%) | 9,221 (79%) | 8,460 (73%) |
| 640 x 320 x 320 | 65.5M | 4,663 (80%) | 9,039 (78%) | 8,450 (73%) |
| 1024 x 448 x 448 | 205.5M | does not fit | 9,139 (79%) | 8,796 (76%) |
| 1024 x 512 x 512 | 268.4M | does not fit | 9,287 (80%) | 8,742 (75%) |

FP16C varies between sessions on the same machine, from 8,010 to 9,610. Compare codes
only when they run in the same session, as in the FluidX3D table in the
[README](../README.md#speed). FluidX3D's own benchmark is an empty box with a simpler
collision; ours has a sphere in it.

The interactive app, with rendering and force measurement:

| Grid | Throughput | Display |
|---|---|---|
| 384 x 192 x 192 | 8,034 | 24 frames/s |
| 640 x 320 x 320 | 7,451 | 23 frames/s |
| 1024 x 448 x 448 | 7,779 | 19 frames/s |

## Known limits

- **Drag at high Reynolds number** is unreliable without the wall model, and with it
  beyond small angles. The wall model has been tested on one airfoil in 2D.
- **The turbulent wake length** is 27 to 40% too long at Re 3900.
- **No local refinement.** The grid is equally fine everywhere, so detail is
  expensive. Below 32 cells across the body the app warns.
- **Thin parts.** Walls of sheets thinner than about two cells are misplaced by up to
  half a cell.
- **Tunnel walls.** The app shows the share of the tunnel the body blocks and warns
  above 10%.
- **Low speed only.** The app flags Mach numbers above 0.3 but does not model
  compressibility or heat.
- **One GPU**, tested on Windows. All results are from an NVIDIA card. On an AMD
  integrated GPU (Ryzen 7 9700X) the self-test passes, with FP16S about 30 times less
  exact than on NVIDIA; the default FP16C is not affected.
