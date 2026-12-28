# User guide

## Controls

| Input | Action |
|---|---|
| `Space` | run / pause |
| `R` | reset the flow |
| `1` to `4` | velocity / pressure / vorticity / Q-criterion |
| `5` to `7` | Mach number / temperature / density gradient (compressible solver only) |
| `V` | 2D slice / 3D view |
| `[` `]` | move the slice (with Shift: 10 cells) |
| `H` | fit the view |
| `S` | save the viewport as PNG |
| wheel | zoom about the cursor (2D), move closer (3D) |
| drag | pan (2D), orbit (3D); right drag pans in 3D |

The viewport is drawn per screen pixel straight from the simulation. If you zoom
in far enough the cell grid appears, so you can see the resolution you have.

![NACA 0012 wing at 12 degrees, vorticity, zoomed in until the cell grid shows](screenshots/wing-vorticity-zoom.png)

The 3D view colours the body by surface pressure when the pressure field is
selected.

![Sphere in the 3D view, coloured by surface pressure](screenshots/sphere-3d-pressure.png)

## Flow settings

- **Fluid.** Air, CO2 or water at a temperature and pressure you set. These give
  the density and viscosity, and so the Reynolds number and the forces in
  newtons.
- **Solver.** *Auto* (default) uses the lattice Boltzmann solver up to Mach 0.3 and
  the compressible one above it, up to 1700 m/s. The compressible solver shows
  shocks and heating. It is about six times slower and has no finer grids, no
  real-time mode and no turbulence model. Water always uses the low-speed solver.
- **Flow model.** *Auto* (default) adds a turbulence model (Smagorinsky LES) when
  the grid cannot resolve the flow. *Laminar* never adds one. Above the Reynolds
  number the grid can resolve, it simulates that lower number and says so.
- **Lattice speed.** The distance the wind moves per step, 0.1 cells by default.
  Lower is slower and slightly more accurate. Raising it to 0.15 changed drag by
  0.2 to 2% in our tests.

## Finer grid round the body

*Refinement* in the Grid section puts cells 2 or 4 times smaller round the body.
*Size (cells)* still counts the large cells outside. A body 48 cells long with 4x
refinement has 192 cells along it, for a small part of the cost of a grid that fine
everywhere.

You can turn the body and move it a little while the flow runs. If it leaves the fine
region, the app builds a new one and restarts the flow. If there is no room, because
the body is too close to a tunnel wall or the GPU is out of memory, the app says so
and refines less.

## Imported models

- **Orientation.** Models are turned so the wind blows along their length. The up
  axis follows the file format (Y for glTF, FBX, OBJ and Collada; Z for STL, PLY
  and 3MF). Set yaw to 180 if a model faces backwards.
- **Size.** glTF files are in metres, so their real length is used. For other
  formats, set the length in the app.
- **Watertight models** are converted to cells exactly.
- **Open models** (gaps, separate parts, single-sheet wings) are shrink-wrapped.
  This closes gaps but moves every surface outward by 0.87 cells.

`WindTunnel --mesh-info FILE` lists a model's parts and says which case applies.

## Road

*Road (moving ground)* turns the tunnel floor into a road moving at wind speed
and stands the body on it. Turn it on for cars, since the ground strongly affects
their lift. Gaps under the body thinner than four cells are filled, because the
grid cannot resolve them. For a car, use *Refinement*: at 10 mm cells the floor
opens and downforce doubles (see [validation](validation.md#car-on-a-road)).

## Real-time mode

In this mode the air crosses the body at its true speed. The app shrinks the
tunnel around the body and picks the finest grid the GPU can sustain. On an RTX
5070 Ti a 5.6 m car at 30 m/s gets 64 cells along its length. That is enough to
watch a wake form, but too coarse for reliable forces, and the app says so.

## Command line

```
WindTunnel                      interactive wind tunnel
WindTunnel --selftest           GPU solver against the CPU reference
WindTunnel --bench [--grid X Y Z] [--steps N] [--precision fp32|fp16s|fp16c|all] [--peak GBs]
WindTunnel --validate [standard|laminar|bluff|turbulent|plate|stability|airfoil|car|refine|gas|gasbodies|all]
                      [--precision P] [--diameter CELLS]
WindTunnel --validate car --mesh FILE [--diameter CELLS] [--speed M]
WindTunnel --mesh-info FILE     describe a model file
WindTunnel --capture out.png [FRAMES]   run the app, save the window, exit
WindTunnel --ui-test DIR [--mesh FILE]  drive every control and check the result
```

Options for the start state of the app, also used by `--capture`:

```
--preset N   --shape sphere|cube|cylinder|wing   --mesh FILE   --pitch DEG
--speed M    --flow auto|laminar|les   --road   --realtime
--solver auto|low-speed|compressible   --refine 0|1|2
--view 2d|3d   --field speed|pressure|vorticity|q|mach|temperature|schlieren   --zoom X
```

Exit codes are 0 for success, 1 for a failed check and 2 for a bad argument.
