# Plan of work

Goal: decide between Path A (MLS-MPM) and Path C (PBF + PBD grains) for the active tier on measured numbers,
then build the shared tiers around the winner and package it for the engine. Background and the paths
considered: the [research report](https://claude.ai/artifact/GpRgPFxXTipkj8TywJ4uYj).

## Architecture

| Tier | Region | Representation |
| --- | --- | --- |
| Active | Moving material near the player (30 to 50 m) | Particles: Path A or Path C, behind `ActiveSolver` |
| Resting | Settled sand and still water within 100 m | Part of the world SDF, plus a basin record per water body |
| Far field | Beyond 100 m | Basin graph (sealed cavities are their own bodies) plus shallow water for open sheet flow |

Sealed cavities have no spill point in the basin graph, so a cave stays dry under a lake until a dig or a
breach connects it; the breach wakes the basin into particles near the hole. Rain adds volume to basins and
far-field cells, not particles.

## Milestones

1. **CPU reference of both paths** (done): shared particles, SDF world with dig and build, four scenes
   (dam break, sand pile, cave breach, surge into a sand bank), headless benchmark, viewer.
2. **Validation and fair comparison:** check against known results (dam-break front against Martin and Moyce
   1952, sand-column runout against Lube et al. 2004), a better repose-angle measure, and timing at equal
   accuracy rather than equal particle count. Scale tests to 100k and 1M particles on the CPU.
3. **GPU compute for both paths:** OpenGL 4.5 compute (the engine's API; `NV_shader_atomic_float` is
   available on its NVIDIA target) behind the same interface, checked against the CPU reference.
4. **Shared tiers:** sleeping and settling into the resting tier, the basin graph with spill points and rain,
   and a mass-conserving handoff at the 100 m edge.
5. **Coupling and effects:** two-way rigid-body coupling, breaking waves near the player, waterfall emitters
   at spill points.
5b. **Voxel-world test bench** (built 2026-12-14, docs/testbench.md): the engine's brick layout, radial gravity, a
   100 m zone with a station per required feature, rigid bodies and emitters. Results run 10.
6. **Benchmarks on Pick's PC** at the 100 m budget, then the path decision and packaging for the engine
   (an explainer in the engine's style, `SdfField` adapter, `World.edit` for settled material).
