# Validation and benchmarks

All runs used one desktop computer: NVIDIA RTX 5070 Ti (16 GB, 896 GB/s) for this
solver and AMD Ryzen 7 9700X (8 cores) for OpenFOAM. Coefficients are raw, with no
blockage or other correction. *Cells* means cells across the body.

Contents: [self-test](#self-test) · [exact solutions](#exact-solutions) ·
[cylinder and sphere](#cylinder-and-sphere) · [turbulent wake](#turbulent-wake) ·
[finer grids](#finer-grids) · [compressible flow](#compressible-flow) ·
[OpenFOAM and other codes](#openfoam-and-other-codes) · [stability](#stability) ·
[car](#car-on-a-road) · [throughput](#throughput) · [known limits](#known-limits)

## Self-test

`--selftest` compares the GPU with a separate double-precision CPU version written
in the textbook way. After 60 steps, velocities agree to 6e-8 and forces to 1e-6 in
32-bit storage, which is rounding error. It also checks model import against exact
shapes and the fluid properties against reference tables.

## The equations

`python benchmarks/check_equations.py` (needs sympy) takes the collision and streaming rules of the
low-speed solver and derives, by computer algebra, the equations they solve. They are
conservation of mass and momentum with the full viscous stress of a gas at constant
temperature, plus error terms that grow with the cube of the lattice speed. There is no
energy equation, so this solver is not the full compressible Navier-Stokes system. The
[compressible solver](#compressible-flow) is.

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

`--validate bluff --precision fp32` with `WT_BLUFF_BOX=4 WT_LEVELS=2`: a tunnel four times
the default size with two finer grids round the body, 40 cells across. Published values are in
brackets.

| Case | Re | Drag coefficient | Strouhal number | Wake length / D |
|---|---|---|---|---|
| Cylinder | 20 | 2.032 (2.050) | | 0.91 (0.93, 0.94) |
| | 40 | 1.520 (1.520) | | 2.26 (2.13, 2.35) |
| | 100 | 1.337 (1.330) | 0.165 (0.164) | |
| | 150 | 1.324 (1.320) | 0.184 (0.183) | |
| Sphere | 10 | 4.310 (4.258) | | |
| | 100 | 1.093 (1.087) | | 0.85 (0.88) |
| | 300 | 0.659 (0.653) | | |

Each run takes 15 to 100 s. In the default, narrow tunnel drag is 3 to 7% high: the tunnel
walls squeeze the flow. Where two wake lengths are given, the first was measured and the second
computed. Sources: Coutanceau and Bouard 1977, Williamson 1996, Clift et al. 1978, Johnson and
Patel 1999, Dennis and Chang 1970, Park et al. 1998.

## Turbulent wake

`--validate turbulent`: cylinder at Re 3900, 3D LES. Measured values (Norberg 1994,
Parnaudeau et al. 2008) are in the header.

| Cells | Total cells | Drag (0.98) | Strouhal (0.208 to 0.215) | Base pressure (-0.88) | Wake length / D (1.51) |
|---|---|---|---|---|---|
| 32 | 51M | 1.001 | 0.221 | -0.817 | 2.11 |
| 40 | 101M | 1.005 | 0.202 | -0.844 | 1.92 |
| 56 | 276M | 0.968 | 0.215 | -0.832 | 1.95 |

**The wake is 27 to 40% too long, and we have not found a fix.** A finer grid does not
shorten it. Halving the Smagorinsky constant shortens it only slightly. The WALE
turbulence model away from the wall (`WT_SGS=wale`) makes it longer (2.04), and WALE
up to the wall diverges. The width of the slice matters most: at 32 cells in a smaller
tunnel, half the width gives 1.66 against 2.01. But that narrow slice forces the wake to move
in step and drag comes out 13% too high, so it is not a fix. The test prints the wake length
but does not fail on it.
Averaging five times longer (300 D/U, one finer grid) does not change it either: 2.12 in FP16C
and 2.05 in FP32. At 80 cells with one finer grid the wake
length is 2.02, and 1.94 with half the Smagorinsky constant (`WT_CS=0.06`).

## Finer grids

`--validate refine` follows a decaying vortex, whose exact solution is known, as it is
carried through the edges of the finer grids. The error falls with the square of the cell
size, with or without them:

| Cells | One grid | 1 finer grid | 2 finer grids |
|---|---|---|---|
| 56 x 56 | 1.35e-3 | 1.45e-3 | 1.36e-3 |
| 112 x 112 | 3.44e-4 | 3.57e-4 | 3.68e-4 |
| 224 x 224 | 1.00e-4 | 1.02e-4 | 1.05e-4 |

Real flows, with the same cells at the body. `WT_LEVELS=N` adds N finer grids to a suite. The wing was run
without the far-field vortex correction (`WT_VORTEX=0`):

| Case | One grid | 1 finer grid | 2 finer grids |
|---|---|---|---|
| Cylinder Re 20, 40 cells, drag | 2.141 | 2.183 | 2.173 |
| Cylinder Re 100, drag | 1.396 | 1.394 | 1.388 |
| Cylinder Re 150, drag | 1.377 | 1.375 | 1.370 |
| Sphere Re 100, drag | 1.141 | 1.136 | 1.136 |
| Wing Re 1000, 8 degrees, 128 cells, lift / drag | 0.336 / 0.144 | 0.330 / 0.143 | 0.323 / 0.143 |
| ... time | 304 s | 94 s | 41 s |
| Turbulent cylinder Re 3900, 40 cells, drag | 1.005 | 0.981 | |
| ... time | 16 min | 2 min | |

At 80 cells across, only possible with a finer grid on this card, the turbulent cylinder
has drag 0.954, Strouhal number 0.207, base pressure -0.824 and wake length 2.02. The
wake stays too long.

## Compressible flow

`--validate gas` compares the compressible solver with exact solutions:

| Flow | Result |
|---|---|
| Shock tube (Sod) | converges at order 0.8 to 0.9, the most a shock allows is 1 |
| Vortex carried by the wind | second order (2.1, 1.9) |
| Inside of a Mach 1.5 and a Mach 3 shock | velocity and temperature within 0.6% with 8 cells across it, 0.12% with 16 |
| Decay of a shear wave and of a hot spot | viscosity within 0.1%, heat conduction within 0.4% |
| 10, 15, 20 degree wedge at Mach 2, 2.5, 4 | shock angle within 0.25 degrees, surface pressure within 2% |

The third row tests viscosity, heat conduction and compression together: the profile of
a shock is an exact solution of the full Navier-Stokes equations.

`--validate gasbodies`, 48 cells across, published values in brackets:

| Body | Mach | Drag coefficient | Shock distance / radius | Pressure at the nose, Cp |
|---|---|---|---|---|
| Cylinder Re 40 | 0.2 | 1.535 (1.520) | | |
| Sphere Re 100 | 0.2 | 1.089 (1.087) | | |
| Cylinder | 3 | 1.311 | 0.707 (0.649) | 1.742 (1.756) |
| Sphere | 1.5 | 0.993 (0.960) | 0.610 (0.604) | 1.505 (1.532) |
| Sphere | 2 | 0.977 (1.000) | 0.350 (0.321) | 1.630 (1.657) |
| Sphere | 3 | 0.912 (0.950) | 0.210 (0.205) | 1.695 (1.756) |

Shock distances are Billig's fits to experiments. The three spheres also run at 32, 36, 40,
44, 52 and 56 cells across. All stay within 10% except Mach 3 at 32 and 36 cells, so use at
least 40.

NACA 0012 at Re 10 million in a tunnel 12 x 10 chords, compared with published
inviscid results (AGARD AR-211), which leave out friction drag:

| Mach | Angle | Cells | Lift | Drag |
|---|---|---|---|---|
| 0.8 | 1.25 | 128 | 0.27 and 0.40 (0.35) | 0.030 and 0.031 (0.022) |
| | | 256 | 0.33 and 0.36 (0.35) | 0.032 and 0.033 (0.022) |
| 1.2 | 7 | 64 | 0.486 (0.521) | 0.153 (0.154) |
| | | 128 | 0.502 and 0.515 (0.521) | 0.154 and 0.157 (0.154) |
| | | 256 | 0.519 (0.521) | 0.159 (0.154) |

Two values are for two positions of the wing between grid lines. At Mach 0.8 the lift
hangs on where the shock sits, and that still depends on the position. Friction adds about
0.006 to 0.008 to the drag. At Mach 0.8 the rest of the excess is the solver's error.

## OpenFOAM and other codes

![Wall time of this solver and OpenFOAM for six cases](figures/cost.png)

Both ran on the same computer, this solver on the RTX 5070 Ti and OpenFOAM on the 8 cores of a Ryzen
7 9700X. The times are in [`wall_times.csv`](../benchmarks/results/wall_times.csv).

### NACA 0012 at Re 1000

![Lift and drag at Re 1000](figures/polar_re1000.png)

Vorticity at 16 degrees, same phase of the shedding cycle:

![Vorticity at 16 degrees, this solver and OpenFOAM](figures/fields_re1000.png)

| Flow | This solver | OpenFOAM v2506 | Agreement |
|---|---|---|---|
| Steady, 0 to 6 degrees | 512 cells | 268k cells | drag within 0.5%, lift within 1.0% |
| Shedding, 8 to 20 degrees | 512 cells | 268k cells | lift within 2.0%, drag within 2.3%, frequency within 1.1% |

This solver is the higher of the two at every shedding angle. At 10 degrees ANSYS Fluent gives lift 0.419 and drag
0.165 (Kurtulus 2022), against 0.418 and 0.166 here and 0.413 and 0.164 in OpenFOAM.

| Time per angle | This solver | OpenFOAM, alone on 8 cores | |
|---|---|---|---|
| Steady, 4 degrees, both within 0.7% of a 1.04M cell mesh | 11 s (256 cells) | 10 s with meshing (72k cells) | equal |
| Shedding, coarser grids | 26 to 27 s (256 cells) | 247 to 295 s (72k cells) | 9 to 11 times faster |
| Shedding, 14 degrees, the grids of the plot | 164 s (512 cells) | 3090 s (268k cells) | 19 times faster |

Cells are per chord at the wing, with two finer grids (`WT_LEVELS=2`), so the outer grid has a quarter
of them. These grids make the difference: with 256 cells per chord everywhere, one angle takes 1100 s. All runs
use 32-bit storage and the far-field vortex correction (`WT_VORTEX=0` turns it off).

**An OpenFOAM mesh to avoid.** Up to December 2026 this page showed gaps of up to 5%. Most of that was our
OpenFOAM mesh. Its wall layers reached 0.12 chords out and grew by 12% per layer, which fixes the cell
size at a given distance from the wall whatever the first cell is. Refining the mesh left the cells in the separated
flow as they were, so two meshes of 70k and 512k cells agreed on a lift of 0.744 at 16 degrees and looked converged.
With layers that stop where they reach the size of the cells outside, it is 0.762.

### Sphere

| Re | This solver | OpenFOAM | Time, this solver | Time, OpenFOAM |
|---|---|---|---|---|
| 100, FP32 | 1.130 | 1.130 | 231 s | 587 s with meshing |
| 100, FP16C | 1.141 | 1.130 | 119 s | 587 s with meshing |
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

The faint grain in our pressure field is 16-bit rounding: at 128 cells it is 30 times
weaker in FP32, with the same lift and drag.

This is the regime of real wings. The first cell is hundreds of times thicker than the
layer that sets the friction, so **this solver needs its wall model here.** With it, lift and drag stay
close to OpenFOAM up to 14 degrees, in about the same time per angle.

| Method | Lift against OpenFOAM | Drag against OpenFOAM | Time per angle |
|---|---|---|---|
| Wall model, 512 cells at the wing, two finer grids | within 8% up to 14 degrees | within 6% up to 6 degrees, 10% up to 12, 14% at 14 | 39 s |
| Wall model, 256 cells, one finer grid | within 7% from 4 to 16 degrees, 13% low at 2 | within 17% up to 16 degrees, mostly low | 22 s |
| Wall model, 128 cells, one grid | within 15% up to 17 degrees | 63% low to 22% high: do not use | 21 s |
| No wall model | 11 to 21% low from 4 to 17 degrees | 3 to 19 times too high | 552 s |

Against the experiment, OpenFOAM is within 3% in lift from 2 to 17 degrees. Its drag is within 1% up to 4 degrees,
5% up to 10, and 9 to 17% high from 12 to 17. XFOIL's lift is 4 to 7% high and its drag within 3.5% up to 12 degrees.
At 256 cells this solver is within 8% of the measured drag from 4 to 16 degrees.

**The two grids do not agree with each other.** Drag differs by up to 35% between 256 and 512 cells, and
lies on either side of OpenFOAM from 10 to 14 degrees. Moving the wing by less than a cell changes drag by 6 to 10%, and lift by 11% at 4
degrees and 2 to 5% above. A tunnel twice the size takes off another 4 to 5% of drag.

**Do not trust the stall.** The real wing stalls between 17 and 18 degrees and loses almost a third of
its lift. From 15 degrees up, this solver may keep the flow attached or shed large vortices, depending on where the wing
sits on the grid. When it does shed, lift comes out far too high, because
vortices in two dimensions do not break up. OpenFOAM's model does not stall at all.

![Lift and drag without the wall model](figures/polar_re6e6_nowall.png)

At 48 cells along the chord, about what a wing gets in the app's default tunnel, the drag is noise: from -0.014 to +0.014 where 0.008 to
0.015 is expected. Lift at 4 degrees is 0.38 to 0.53 depending on position, against 0.43 measured.

These runs use a tunnel 12 chords long and 10 high, with the wing 5 chords behind the inlet.

### The wall model on a flat plate

`--validate plate [--diameter LENGTH]` measures the skin friction of a turbulent flat plate and
divides it by the Karman-Schoenherr formula. It runs the plate at five slopes to the grid and
four positions between grid rows, on both sides. Mean, with the range in brackets:

| Slope to the grid | 300 cells long | 600 | 1000 |
|---|---|---|---|
| 0 | 0.52 [0.21 to 0.88] | 0.61 [0.21 to 1.03] | 0.70 [0.24 to 1.20] |
| 0.05 | 0.83 [0.74 to 0.90] | 0.84 [0.79 to 0.89] | 1.05 [1.02 to 1.09] |
| 0.1 | 0.94 [0.85 to 1.05] | 0.89 [0.82 to 0.96] | 1.11 [1.02 to 1.20] |
| 0.25 | 1.26 [1.11 to 1.42] | 1.04 [0.93 to 1.18] | 1.33 [1.22 to 1.44] |
| 0.5 | 1.61 [1.12 to 1.96] | 1.14 [0.78 to 1.46] | 1.37 [1.02 to 1.69] |
| mean of slopes above 0 | 1.16 | 0.98 | 1.21 |

The model has one free setting, the distance from the wall at which it works out the slip
(`WM_REF` in `shaders/stream.glsl`). We use 1.2 cells everywhere. Friction on the plate is then 12% high on
average. A larger value would suit the plate better, but it lowers the wing's drag at 0 degrees, which is already low. Friction depends on it strongly: 0.6 cells
doubles it and 1.8 cells halve it, and no theory says it must be 1.2. **A wall exactly in line with the grid gets 30 to 50% too little friction**,
and the result depends on where the wall sits between two rows.

[`wall_model_ablation.csv`](../benchmarks/results/wall_model_ablation.csv) has the results with
each part of the model switched off in turn. Two more Reynolds numbers at 256 cells, against
XFOIL (brackets; transition at 5% chord):

| Reynolds number | Angle | Lift | Drag |
|---|---|---|---|
| 1 million | 4 | 0.426 (0.447) | 0.0110 (0.0115) |
| 1 million | 10 | 1.026 (1.074) | 0.0158 (0.0168) |
| 20 million | 4 | 0.443 (0.463) | 0.0060 (0.0068) |
| 20 million | 10 | 1.088 (1.133) | 0.0089 (0.0093) |

What the model needs beyond the law of the wall:

- **A profile that matches the flow above.** Near the wall it follows the law of the wall.
  Further out the mixing length stops growing, at 0.09 of the boundary-layer thickness, and the
  profile is worked out from that.
- **The local thickness of the boundary layer.** At the nose the layer is tens of times thinner than
  at the tail. Each wall cell adds up how far the air has run along the wall from its upstream neighbours, more
  where it is fast (Truckenbrodt 1952). With one thickness everywhere drag is 19 to 27% high.
- **Rising pressure.** Where air slows down along the wall, the stress grows away from it and the
  layer thickens. Without this the wing holds on too well: drag at 14 degrees is 27% low.
- **Speed at the nose.** The model reads the air speed two cells off the wall. Round the nose
  air is fastest at the surface, so the reading is corrected for the curvature of the wall.
- **No mass through the wall.** A body that absorbs fluid feels a false drag, and one that
  emits it a false thrust. Every wall cell sums its own flux and cancels it, smoothed over its
  neighbours (`leakSmooth` in `shaders/step.comp`).
- **The thin tail.** Where the body is about a cell thick, a solid cell's distance is to the
  nearer surface, which may be the far one (`linkQ` in `shaders/stream.glsl`).
- **Edges of the tunnel.** A lifting wing bends the wind far beyond the tunnel. The edges
  carry the field of a vortex as strong as the wing's lift (Thomas and Salas 1986).
- **No wall exactly halfway between two rows.** There nothing damps a wiggle that alternates from cell
  to cell, and a plate 600 cells long blew up. The wall is taken 0.02 cells off (`linkQ`).
- **No spikes.** A cell is solid only when its centre is 0.2 cells deep
  (`shaders/classify.comp`).

`WT_DY` sets the wing's position on the grid.

The experiment is Ladson 1988. The OpenFOAM results come from the 449 x 129 NASA grid. On the
897 x 257 grid drag changes by less than 1% and lift by 0.4%. The turbulence quantities use
first-order convection, as CFL3D does. With second-order convection the finer grid
converged to a wrong solution.

## 16-bit storage

On the Re 100 cylinder, FP16C changes drag by 0.9% from FP32. On a laminar flat
plate the boundary layer comes out 2 to 6% too thin. On the Re 1000 airfoil its rounding
error grows with resolution, so a grid study needs FP32. It also weakens the vortex shedding of the Re 300 sphere.
Use FP32 when friction drag or a weakly unsteady wake matters.

![Grid convergence in FP32 and FP16C](figures/convergence_re1000.png)

## Stability

`--validate stability` runs a sphere, a cube and a wing in the default tunnel: from 1 to
300 m/s with both flow models and at two lattice speeds, and from 120 to 1700 m/s (Mach
0.35 to 5) with the compressible solver, 42 runs in all. It
fails if any run diverges. If a run diverges in the app, the app restarts the flow
and says so.

## Car on a road

`--validate car --mesh FILE` with a display model of a 2025 Formula One car
(5.61 m long):

| Cells along the car | Speed | Wall model | Downforce area, -C_L A (m²) | Drag area, C_D A (m²) |
|---|---|---|---|---|
| 140 (40 mm) | 252 km/h | off | -0.59 (lift) | 2.47 |
| 280 (20 mm) | 180 km/h | off | 0.26 | 1.90 |
| 280 (20 mm) | 252 km/h | off | 0.28 | 1.91 |
| 280 (20 mm) | 324 km/h | off | 0.26 | 1.91 |
| 374 (15 mm) | 252 km/h | off | 0.37 | 1.74 |
| 140 (40 mm) | 252 km/h | on | 1.03 | 2.73 |
| 280 (20 mm) | 252 km/h | on | 1.21 | 2.01 |
| 374 (15 mm) | 252 km/h | on | 1.66 | 1.81 |

With finer grids (`WT_LEVELS`), wall model on, 252 km/h:

| Cells at the car | Finer grids | Gap under the floor | Downforce area (m²) | Drag area (m²) | Time |
|---|---|---|---|---|---|
| 20 mm | 1 | closed | 1.25 | 1.98 | 52 s |
| 10 mm | 2 | 75 to 85 mm, open | 2.80 | 1.80 | 8 min |

With the floor open and half the cell size, downforce is 2.2 times higher. A published simulation of a 2021 car has 5.6 and
1.83, so drag is close and downforce is half.

`WT_WALL=1` turns the wall model on. It used to make this case diverge. The rows at 140
cells are not settled: downforce differs by 25 to 50% between the two halves of the
averaging time, and it changes sign between nearby grid sizes.

**This does not validate downforce.** A real car is estimated to reach 5 to 8 m². Gaps under
the body thinner than 4 cells are closed. That is 80 mm at 280 cells, so most of the floor
is blocked there. With finer grids it is open. The model also has no sealed floor edges, and shrink-wrapping closes the slots
between the wing elements. The test shows that a complex, leaky model on a moving road runs
without diverging.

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

- **Drag at high Reynolds number** is unreliable without the wall model. With it, drag of the
  one wing tested is within 17% of OpenFOAM from 256 cells along the chord, but it still changes with the grid, and it is unusable at 128 cells and below.
- **Walls in line with the grid** get 30 to 50% too little friction from the wall model.
- **Stall** is not reliable: it can start anywhere from 15 degrees up or not at all.
- **The turbulent wake length** is 27 to 40% too long at Re 3900.
- **Finer grids** form boxes round the body only, not along the wake, and only in the
  low-speed solver. Below 32 cells across the body the app warns.
- **Thin parts.** Walls of sheets thinner than about two cells are misplaced by up to
  half a cell.
- **Tunnel walls.** The app shows the share of the tunnel the body blocks and warns
  above 10%.
- **Compressible solver.** No turbulence model, so separation and friction at high
  Reynolds number are rough. The road is frictionless. The gas is perfect: above about
  Mach 5 real air starts to depart from that. Below Mach 0.3 use the other solver.
- **Heat.** The low-speed solver has none.
- **One GPU**, tested on Windows. All results are from an NVIDIA card. On an AMD
  integrated GPU (Ryzen 7 9700X) the self-test passes, with FP16S about 30 times less
  exact than on NVIDIA; the default FP16C is not affected.
