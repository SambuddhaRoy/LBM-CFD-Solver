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

**The wake is 27 to 40% too long, and we have not found a fix.** A finer grid does not
shorten it. Halving the Smagorinsky constant shortens it only slightly. The WALE
turbulence model away from the wall (`WT_SGS=wale`) makes it longer (2.04), and WALE
up to the wall diverges. The width of the slice matters most: at 32 cells in a smaller
tunnel, half the width gives 1.66 against 2.01. But that narrow slice forces the wake to move
in step and drag comes out 13% too high, so it is not a fix. The test prints the wake length
but does not fail on it.
These averages also vary between runs: a repeat at 32 cells gave drag 1.014, Strouhal
number 0.208, base pressure -0.835 and wake length 1.95.

## Finer grids

`--validate refine` follows a decaying vortex, whose exact solution is known, as it is
carried through the edges of the finer grids. The error falls with the square of the cell
size, with or without them:

| Cells | One grid | 1 finer grid | 2 finer grids |
|---|---|---|---|
| 56 x 56 | 1.35e-3 | 1.45e-3 | 1.36e-3 |
| 112 x 112 | 3.44e-4 | 3.57e-4 | 3.68e-4 |
| 224 x 224 | 1.00e-4 | 1.02e-4 | 1.05e-4 |

Real flows, with the same cells at the body. `WT_LEVELS=N` adds N finer grids to a suite:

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

The wing at Re 6 million with the wall model gets no better past 256 cells along the
chord: at 1024, drag at 10 degrees is 0.043 against 0.014. The model's mixing layer
reaches 4.5 cells from the surface, and with cells that small this no longer covers the
boundary layer.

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

The faint grain in our pressure field is 16-bit rounding: at 128 cells it is 30 times
weaker in FP32, with the same lift and drag.

This is the regime of real wings. The first cell is hundreds of times thicker than the
layer that sets the friction, so **this solver needs its wall model here.** With it, and
256 cells along the chord, lift is within 6% of the experiment from 2 to 17 degrees, and
drag is right at 0 degrees and 8 to 34% high at most other angles.

| Method | Lift | Drag |
|---|---|---|
| XFOIL | 4 to 7% high | within 3.5% up to 12 degrees |
| OpenFOAM, k-omega SST | within 4% from 2 to 16 degrees | 14% below CFL3D at 0 degrees, 21% above experiment at 10 |
| This solver, no wall model | 10 to 19% low from 4 to 16 degrees | 3 to 21 times too high |
| This solver, wall model, 256 cells | within 6% from 2 to 17 degrees | 3% high at 0 degrees, 1% low to 34% high from 2 to 17 |
| Same, wing moved by less than a cell | 1 to 8% high at 4 degrees, 2 to 4% at 10, 2 to 5% at 14 | 8 to 18% high at 4 degrees, 17 to 25% at 10, 16 to 34% at 14 |
| This solver, wall model, 128 cells | 1 to 10% high at 4 degrees, 4 to 7% at 10, 10 to 12% at 14 | 12 to 23% high at 4 and 10 degrees, 27% low to right at 14 |

**Stall comes out too weak.** The real wing stalls between 17 and 18 degrees and loses more
than a third of its lift. At 256 cells ours starts to stall at 18, with lift down 9% from its
peak and drag up 3.4 times. At 128 cells and below it does not stall by 18 degrees, and lift
is 13 to 19% too high at 16.

**At 48 cells, the app's default, take drag as a rough guide only.** Lift is within 14% up to
12 degrees. Drag is 1.5 to 1.7 times too high up to 8 degrees, and at 10 degrees it runs from
0.002 to 0.013, against 0.012, depending on where the wing sits on the grid.

These runs use a tunnel 12 chords long and 10 high, with the wing 5 chords behind the inlet.
A tunnel twice the size changes the result at 10 degrees by 0.2% in lift and 5% in drag.

**Drag depends on one setting.** The model works out the slip at a fixed distance from the
wall, one cell (`WM_REF` in `shaders/stream.glsl`). With half a cell, drag at 0 degrees is
0.0148, with one and a half it is 0.0050, and finer cells do not reduce the difference. We kept
one cell, the grid spacing, everywhere, but have no independent argument for it. We also found
the faults listed below on this same wing, so the table above is not an independent test.
[`wall_model_ablation.csv`](../benchmarks/results/wall_model_ablation.csv) has the results with
each part of the model switched off in turn.

As a check, we ran two Reynolds numbers not used in that work, at 256 cells, against XFOIL
(brackets; transition at 5% chord). Drag there is within 28%, and lift within 7%:

| Reynolds number | Angle | Lift | Drag |
|---|---|---|---|
| 1 million | 4 | 0.434 (0.447) | 0.0146 (0.0115) |
| 1 million | 10 | 0.999 (1.074) | 0.0214 (0.0168) |
| 20 million | 4 | 0.463 (0.463) | 0.0066 (0.0068) |
| 20 million | 10 | 1.112 (1.133) | 0.0105 (0.0093) |

The faults were:

- **Speed at the nose.** The model reads the air speed two cells off the wall. Round the
  nose, whose radius is 2 to 4 cells, air is fastest at the surface, so that reading was too
  low and held the flow back. It is now corrected for the curvature of the wall. On a
  frictionless wing, whose drag should be zero, this cut the false drag at 10 degrees from
  0.0038 to 0.0010.
- **The thin tail.** Where the body is about a cell thick, a solid cell's distance is to the
  nearer surface, which may be the far one. That put walls up to 0.3 cells off and bent the
  tail like a flap (`linkQ` in `shaders/stream.glsl`).
- **Edges of the tunnel.** A lifting wing bends the wind far beyond the tunnel. Holding the
  edges at the undisturbed wind tilts the lift back into drag, so they now carry the field
  of a vortex as strong as the wing's lift (Thomas and Salas 1986).
- **Mixing near the wall.** The turbulence model mixed too little there, and the air gave up
  too little momentum: drag was 0.0059 at 0 degrees. Near the wall it is now Prandtl's
  mixing length, capped at 0.09 of a flat plate's boundary-layer thickness.
- **False separation at 10 degrees.** Cells barely inside the surface counted as solid, and
  the flow over the nose rang. A cell is now solid only when its centre is 0.2 cells deep
  (`shaders/classify.comp`).
- **Drag misread at 0 degrees.** The model switched off abruptly near the stagnation point,
  and one cell flipped on every other step. The slip now fades out.
- **Mass leak.** A body that absorbs fluid feels a false drag, and one that emits it a false
  thrust: uncorrected, drag at 0 degrees and 128 cells is 0.0026. The solver measures the net
  flux through the wall and cancels it (`shaders/leak.comp`).

`WT_DY` sets the wing's position on the grid. The Re 1000 results above predate the thin-tail
fix, which changes them by at most 1.6% at 128 cells and 0.1% at 256 (checked at 4 degrees).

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
| 140 (40 mm) | 252 km/h | on | 1.21 | 2.77 |
| 280 (20 mm) | 252 km/h | on | 1.06 | 2.02 |
| 374 (15 mm) | 252 km/h | on | 1.40 | 1.76 |

With finer grids (`WT_LEVELS`), wall model on, 252 km/h:

| Cells at the car | Finer grids | Gap under the floor | Downforce area (m²) | Drag area (m²) | Time |
|---|---|---|---|---|---|
| 20 mm | 1 | closed | 0.95 | 1.97 | |
| 10 mm | 2 | 75 to 85 mm, open | 2.18 | 1.72 | 9 min |

Opening the floor doubles the downforce. A published simulation of a 2021 car has 5.6 and
1.83, so drag is close and downforce is still under half.

`WT_WALL=1` turns the wall model on. It used to make this case diverge. The rows at 140
cells are not settled: downforce differs by 25 to 44% between the two halves of the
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
  one wing tested is up to 34% high at 256 cells along the chord, and a rough guide only at 48.
  It also depends on the distance at which the model works out the slip.
- **Stall** comes out too weak at 256 cells and is missed on coarser grids.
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
