# Results

## Run 1: CPU reference, first comparison (2026-12-08)

Cloud container, 4 CPU threads, Java 21. 3 s of simulated time per run (4 s for the cave), 60 frames per
second, first frames skipped for JIT warm-up. Same scene and same particle set for both solvers.

| Scene | Solver | Particles | Avg ms/frame | p95 ms/frame | Substeps/frame | Water compression (mean / worst) | Final metrics |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dambreak | A: MLS-MPM | 3990 | 12.4 | 15.9 | 6.9 | 1.005 / 1.013 | penetrating=0; waterFrontX=5.975; waterTopY=0.565 |
| dambreak | C: PBF + PBD grains | 3990 | 16.3 | 20.5 | 3.0 | 1.001 / 1.002 | penetrating=0; waterFrontX=5.950; waterTopY=0.526 |
| sandpile | A: MLS-MPM | 2880 | 11.1 | 13.4 | 6.0 | 1.000 / 1.000 | penetrating=0; pileHeight=0.566 |
| sandpile | C: PBF + PBD grains | 2880 | 9.5 | 10.7 | 3.0 | 1.000 / 1.000 | penetrating=0; pileHeight=0.805 |
| cave | A: MLS-MPM | 29160 | 44.7 | 53.8 | 6.7 | 1.007 / 1.014 | penetrating=0; waterInCaveFrac=0.039 |
| cave | C: PBF + PBD grains | 29160 | 93.6 | 105.4 | 3.0 | 1.001 / 1.001 | penetrating=0; waterInCaveFrac=0.088 |
| sandwater | A: MLS-MPM | 7353 | 18.9 | 22.2 | 6.2 | 1.006 / 1.012 | penetrating=0; sandMovedFrac=0.029; sandTopY=0.761 |
| sandwater | C: PBF + PBD grains | 7353 | 27.1 | 32.8 | 3.0 | 1.001 / 1.002 | penetrating=0; sandMovedFrac=0.009; sandTopY=0.695 |

What it shows so far:

- **Cost.** On the CPU, Path A is about 2× faster than Path C per frame on water-heavy scenes at the same particle
  count (cave: 45 vs 94 ms), even though it takes twice the substeps. PBF's neighbour lists (about 33 neighbours,
  4 iterations, 3 substeps) cost more than MPM's 27-node stencil.
- **Water.** Both keep water within about 1% of rest volume. Path C is stiffer (0.1% vs 0.7% mean).
- **Sand.** The 2 m tall, 1.2 m wide column at 33° settles at 0.57 m (A) and 0.81 m (C). The scaling law of
  Lube et al. (2004) for this aspect ratio gives roughly 0.6 m (from memory; to be checked), so Path A is closer.
  PBD's friction holds a steeper pile than its 33° setting. The repose-angle metric is not reliable yet and is left out.
- **Not yet fair.** Equal particle counts are not equal accuracy, and these are small scenes. Milestone 2 fixes both.

Known fixes made during this run: PBF's anti-clustering term was scaled for other units and exploded the
dam break; MPM sand slid on the floor until boundary nodes within 0.3 dx of the surface got friction.
