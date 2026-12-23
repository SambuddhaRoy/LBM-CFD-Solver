# How it works

## The method

The tunnel is a regular 3D grid. Each fluid cell stores 19 numbers, one for each
direction in which air can move to a neighbouring cell (the D3Q19 lattice). One
time step does two things:

1. **Collide.** The 19 numbers in each cell relax towards local equilibrium. The
   rate of relaxation sets the viscosity.
2. **Stream.** Each number moves to the neighbour it points at. A number that
   would enter a solid cell bounces back, which makes the wall.

Together these steps reproduce the Navier-Stokes equations for slow flow. Air
speed, pressure and stress are sums over the 19 numbers.

| Part | Choice |
|---|---|
| Collision | recursive regularized BGK [1], which filters out noise that otherwise makes low-viscosity runs unstable |
| Turbulence | Smagorinsky model with constant 0.12, switched on when Re > (2N)^(4/3) for a body N cells long |
| Walls | interpolated bounce-back [2], so a curved wall sits at its true position between cells |
| Wall model | optional, off by default: Spalding's law of the wall [3] through a sliding wall, with the net mass flux through the body held at zero |
| Inlet and sides | fixed wind speed; the sides can also be periodic |
| Outlet | fixed pressure, no backflow, and a damping zone over the last 16 cells |
| Forces | momentum exchanged at the wall [4], in gauge pressure |

The Auto rule for turbulence rests on two measurements. In laminar channel flow
the Smagorinsky model adds 4 to 9% too much viscosity at low relaxation times, so
it should be off when it is not needed. Without it, under-resolved flows diverge
within about 1000 steps.

## What makes it fast

The speed of an LBM code is limited by how fast the GPU can read and write
memory, so most of the design reduces memory traffic.

- **One copy of the data.** The Esoteric Pull scheme [5] streams in place, where
  the simple approach needs two copies.
- **16-bit storage, 32-bit arithmetic** [6]. The solver stores the difference from
  the rest state, which is small, so 16 bits are usually enough. See
  [the cost in accuracy](validation.md#16-bit-storage).
- **Fixed memory bindings.** Odd and even steps use different buffers. Compiling
  one shader for each cut register use from 80 to 47 per thread.
- **No special case at the tunnel faces.** Inlet and outlet cells run the same
  code as the rest with some values replaced. This raised 16-bit throughput from
  52% to 80% of the memory bandwidth.

A cell takes 49 bytes in 16-bit storage and 87 bytes in 32-bit.

While you watch, the app packs up to 40 ms of simulation into each frame. While
you pan, zoom or drag a control it uses 14 ms, so the display stays responsive.

## Geometry

The GPU converts each body to a signed distance field: every cell knows how far it
is from the surface and on which side. Walls, forces and the 3D view all use this
field. Turning the body recomputes it in milliseconds without restarting the flow.

## Source code

```
src/
  main.cpp         command line
  app.*            window, frame loop, user interface
  render.*         viewport
  solver.*         buffers, time stepping, forces, statistics
  geometry.*       shapes, model import, signed distance field
  fluid.*          properties of air, CO2 and water
  vk.*             Vulkan device, memory and compute kernels
  tests.cpp        self-test against the CPU reference, benchmark
  validate.cpp     validation suites
  uitest.cpp       scripted test of the interface
  lattice_cpu.hpp  the lattice in double precision, for the tests
shaders/
  step.comp        the solver kernel: start here
  lattice.glsl     directions, storage formats, equilibrium
  stream.glsl      in-place streaming and bounce-back
  render.comp      viewport
  *.comp           geometry, initial state, sums
benchmarks/        OpenFOAM, XFOIL and FluidX3D comparisons, with results
```

## References

1. Coreixas et al., *Phys. Rev. E* 96, 033306 (2017). [doi](https://doi.org/10.1103/PhysRevE.96.033306)
2. Bouzidi, Firdaouss and Lallemand, *Phys. Fluids* 13, 3452 (2001). [doi](https://doi.org/10.1063/1.1399290)
3. Spalding, *J. Appl. Mech.* 28, 455 (1961). [doi](https://doi.org/10.1115/1.3641728)
4. Ladd, *J. Fluid Mech.* 271, 285 (1994). [doi](https://doi.org/10.1017/S0022112094001771)
5. Lehmann, *Computation* 10, 92 (2022). [doi](https://doi.org/10.3390/computation10060092)
6. Lehmann et al., *Phys. Rev. E* 106, 015308 (2022). [doi](https://doi.org/10.1103/PhysRevE.106.015308)
