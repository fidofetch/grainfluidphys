# grainfluidphys

A standalone prototype of realtime water and granular physics for the voxel planet. Two active-tier
solvers run side by side over the same SDF world, scenes and benchmarks, so the choice between them is made
on measured numbers:

- **Path A: MLS-MPM** (`gfp.sim.mpm`): water as a weakly compressible fluid, sand as Drucker-Prager
  elastoplastic material, one sparse 4×4×4-block grid at 20 cm.
- **Path C: position-based** (`gfp.sim.pbd`): PBF water and PBD grains with static and kinetic friction.

Both fake wet sand (sand touching water gets cohesion and more friction). The research behind the choice is in the
[research report](https://claude.ai/artifact/GpRgPFxXTipkj8TywJ4uYj); the plan of work is in
[docs/plan.md](docs/plan.md) and measured results in [docs/results.md](docs/results.md).

![Cave scene, Path A: the pool drains through a dug shaft into a cave that was dry](docs/img/cave_A.png)

## Running it

Java 21. The viewer needs OpenGL 4.5.

```
./gradlew run --args="cave CG"             # viewer: scene (dambreak, sandpile, cave, sandwater, ..., float, voxel), solver (A, C, or CG = C on the GPU), [scale]
./gradlew run --args="voxel CG"            # the voxel-world test bench (docs/testbench.md)
./gradlew bench --args="--scenes voxel --solvers CG"   # every bench station, 20 s, with its checks
./gradlew bench                            # headless: every scene with both solvers, Markdown table + CSV
./gradlew bench --args="--scenes cave --solvers A,C,CG --scale 2 --seconds 4 --threads 0"
./gradlew test
```

Viewer keys: **1-9** scene (8 float, 9 voxel), **Tab** cycle solver (A, C, CG), **Space** pause, **E** fire the next scene
event (dig the cave shaft early), **D** dig / **B** build a sphere at the orbit centre, **arrows** / **Home** / **End** move the
orbit centre, **PageUp** / **PageDown** jump between a scene's stations, **C** cutaway through the orbit centre (to see
caves), **R** reset; drag to orbit, wheel to zoom. The rigid-body scenes (float, voxel) run on the GPU solver only.
`-Dgfp.screenshot=out.png -Dgfp.screenshotFrame=N` (through `JAVA_OPTS`) saves frame N and exits.

## Layout

```
gfp/sdf     the world as solvers see it: Field (the interface), SdfGrid (one dense grid), SdfFn and bounded Shape
gfp/world   BrickSdf: the engine-like world (sparse 32-cell fp16 bricks, narrow band, material channel)
gfp/sim     Particles (shared SoA storage), RigidBody, ActiveSolver (the interface both paths implement), SimParams, Par
gfp/sim/gpu Path C on the GPU (GpuPbdSolver, PbdKernels), GpuField (dense grid or brick atlas on the GPU)
gfp/sim/mpm Path A: SparseGrid, MlsMpmSolver
gfp/sim/pbd Path C: HashGrid, PbdSolver
gfp/scene   test scenes and their measurements; VoxelWorld is the bench
gfp/bench   the headless benchmark
gfp/app     the viewer
```

## Fit with the engine

The solvers see the world only through `gfp.sdf.Field` (`sample`, `gradient`, `carve`, `build`), and treat the field
as non-exact (they push out by f / |∇f|), so the engine's `SdfField` (raw field, slope up to ~23) can stand in for it.
`BrickSdf` stores the world the way the engine does (bricks, fp16, band, materials) and the GPU solver reads it
through a brick atlas, so the bench runs against the engine's layout rather than a dense grid. Gravity can be radial (`SimParams.radialGravity`). Nothing here reads or copies the engine's
existing physics or fluids code; this is a fresh start by request.
