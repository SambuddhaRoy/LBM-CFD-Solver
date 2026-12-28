# Wind Tunnel

**An interactive wind tunnel that runs on one graphics card.**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C)
![Vulkan 1.3](https://img.shields.io/badge/Vulkan-1.3-AD1F1F)
![Platform: Windows](https://img.shields.io/badge/platform-Windows-lightgrey)

Put a body in the tunnel, set the wind, and watch the air move around it. The
body can be a sphere, cube, cylinder, wing or your own 3D model. You can turn
it while the simulation runs, and drag and lift are measured as you watch.

![Air speed around a sphere, with the controls on the left and measured forces on the right](docs/screenshots/sphere-velocity.png)

It covers everything from a breeze to supersonic flow. Above Mach 0.3 it switches to a
second solver that handles shocks and heating.

Most flow simulation needs a mesh built around each shape before anything can
run. This program uses the lattice Boltzmann method (LBM) instead: space is a
regular grid of cells, and every cell repeatedly exchanges small packets of air
with its neighbours. A new shape only changes which cells are solid, and the
method suits GPUs well. Smaller cells can be placed round the body only, where detail
matters. On an RTX 5070 Ti the solver updates 8.5 to 9.3 billion
cells per second.

## Quick start

You need Windows, a GPU with a Vulkan 1.3 driver, Visual Studio 2022 or later
with the C++ tools, CMake 3.24+ and [vcpkg](https://github.com/microsoft/vcpkg).
vcpkg downloads the other libraries on the first run, which takes a while.

```powershell
git clone https://github.com/SambuddhaRoy/LBM-CFD-Solver.git
cd LBM-CFD-Solver
cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE="<path to vcpkg>/scripts/buildsystems/vcpkg.cmake"
cmake --build build --config Release
.\build\Release\WindTunnel.exe
```

Press `Space` to pause, `R` to restart the flow, `V` to switch between slice and
3D view, and `1` to `7` to change what is drawn. Drop an STL, OBJ, glTF, FBX or
PLY file on the window to test your own model.

The code has only been built on Windows. All benchmarks used an NVIDIA card; on an AMD
integrated GPU the self-test passes. Reports from other systems are welcome.

## How far can you trust the numbers?

We compared the solver with experiments and with established codes. OpenFOAM ran
on the 8-core CPU of the same computer. The wall model was
developed and calibrated on a turbulent flat plate and on the Re 6 million wing, so that row is not
an independent test.

| Flow | Accuracy | Time per case |
|---|---|---|
| Cylinder and sphere, Re 10 to 300, large tunnel | drag within 1.2% of published values, shedding frequency within 1% | 15 to 100 s |
| NACA 0012 wing shedding vortices, Re 1000 | lift and drag within 2.3% of OpenFOAM, shedding frequency within 1.1% | 164 s, OpenFOAM 52 min |
| Sphere shedding vortices, Re 300, FP32 storage | drag within 0.2% of OpenFOAM | 321 s, OpenFOAM 6.6 h |
| Steady NACA 0012 wing, Re 1000 | within 1% of a fine OpenFOAM mesh | 11 s, OpenFOAM 10 s with meshing |
| Turbulent cylinder wake, Re 3900 | drag within 3% and base pressure within 8% of experiment, but the wake bubble is 27 to 40% too long | 16 min |
| NACA 0012 wing, Re 6 million, wall model on, 512 cells along the wing | up to 14 degrees, lift within 8% and drag within 14% of OpenFOAM, but both still change with the grid; **stall is not reliable** | 39 to 61 s, OpenFOAM 18 to 70 s |
| Shock waves: wedges at Mach 2 to 4 | shock angle within 0.25 degrees, pressure within 2% of theory | seconds |
| Sphere, Mach 1.5 to 3 | drag within 4% of published values | 30 s |
| NACA 0012 wing, Mach 1.2 | lift within 4% and drag within 3% of published inviscid results | 30 s |
| NACA 0012 wing, Mach 0.8 | lift within 7%, but **drag about 50% high** | 3 min |

In short:

- **Good for** unsteady flow at low and moderate Reynolds number, wakes, shock
  waves, and comparing shapes.
- **Not good for** absolute drag of streamlined bodies at full scale, such as a
  real wing or car, on the grids the app uses by default. The layer of air near the surface is far
  thinner than a cell there, and a wing needs at least 256 cells along its chord.

The app warns you when the grid is too coarse or the tunnel too tight. The full
results, including the failures, are in [docs/validation.md](docs/validation.md).

![Lift and drag of the NACA 0012 at Re 1000 from this solver, OpenFOAM and ANSYS Fluent](docs/figures/polar_re1000.png)

## Speed

![Wall time of this solver and OpenFOAM for six cases](docs/figures/cost.png)

This solver ran on the RTX 5070 Ti and OpenFOAM on the 8 cores of a Ryzen 7 9700X in the same
computer. The gain is large for flows that shed vortices, 9 to 74 times. For steady flows it is small or
none, because OpenFOAM can jump straight to the steady result.

Million cell updates per second (MLUPS) at 256 x 256 x 256 cells on an RTX
5070 Ti, run alternately with [FluidX3D](https://github.com/ProjectPhysX/FluidX3D),
one of the fastest GPU LBM codes:

| Number format | this solver | FluidX3D |
|---|---|---|
| FP32 | 4,798 to 4,831 | 4,649 to 4,690 |
| FP16S | 9,463 to 9,531 | 9,178 to 9,266 |
| FP16C (default) | 8,788 to 8,819 | 9,385 to 9,386 |

A 16 GB card holds 268 million cells (12.2 GiB). More grids and the method are in
[docs/validation.md](docs/validation.md#throughput).

## Check it yourself

Each command exits with 0 if it passed and 1 if it failed.

```
WindTunnel --selftest             GPU results against a CPU reference
WindTunnel --validate laminar     flows with exact solutions
WindTunnel --validate bluff       cylinder and sphere against published values
WindTunnel --validate turbulent   cylinder at Re 3900 (about 15 minutes)
WindTunnel --validate plate       wall model on a turbulent flat plate
WindTunnel --validate stability   default tunnel from 1 to 1700 m/s
WindTunnel --validate refine      finer grids against an exact solution
WindTunnel --validate gas         compressible solver against exact solutions
WindTunnel --validate gasbodies   cylinder and sphere from Mach 0.2 to 3
WindTunnel --bench                throughput
WindTunnel --help                 every option
```

## Documentation

- [User guide](docs/user-guide.md): controls, imported models, road and real-time
  modes, command line
- [How it works](docs/how-it-works.md): the method, the GPU kernel and a map of
  the source code
- [Validation and benchmarks](docs/validation.md): every comparison and known
  limit
- [Benchmark data and scripts](benchmarks/README.md): raw numbers and how to
  rerun them

## Citing

GitHub's *Cite this repository* button gives a reference, taken from
[CITATION.cff](CITATION.cff).

## Acknowledgements

The streaming scheme (Esoteric Pull) and the 16-bit number formats come from
Moritz Lehmann's work on FluidX3D. The collision operator is by Coreixas and
co-workers, the interpolated walls are by Bouzidi and co-workers. References are
in [docs/how-it-works.md](docs/how-it-works.md#references). See also
[CONTRIBUTORS.md](CONTRIBUTORS.md).

## License

[MIT](LICENSE)
