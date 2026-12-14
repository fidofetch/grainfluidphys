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

## Run 2: scale test, cave at 4× particles (2026-12-08)

Same machine, cave scene at `--scale 2`, 1.5 s simulated (the dig fires at 1 s).

| Solver | Particles | Avg ms/frame | p95 ms/frame | Substeps/frame | Per particle per frame |
| --- | --- | --- | --- | --- | --- |
| A: MLS-MPM | 129,960 | 120.7 | 148.3 | 6.1 | 0.93 µs |
| C: PBF + PBD grains | 129,960 | 381.1 | 416.4 | 3.0 | 2.93 µs |

From 29k to 130k particles (4.5×), Path A's frame cost grew 2.7× and Path C's 4.1×. A gains from denser
blocks; C's neighbour search does not. At this rate a 60 fps CPU budget of about 8 ms holds roughly 8,000
active particles for A on 4 threads, so the CPU path is for small active zones and for checking the GPU path,
not for the full 100 m zone.

## Run 3: Path C sand fixed and made the main path (2026-12-08)

Pick's review in the viewer: Path C (PBF) looks better everywhere except the sand pile, which slowly crept flat.
Path A's particles keep their starting lattice (rows show), while Path C's jostle naturally. Decision: Path C is
the main path; Path A stays as the accuracy reference for sand.

Cause of the creep, measured over 15 s: the pile compacted layer by layer (top layer sank 5 cm in 4 s, bottom
layer 1 mm), with bursts of a few hundred particles waking and sliding. Fixes, each from Macklin et al. 2014 or Flex:

- **Pre-stabilisation:** overlap present at the start of a substep is projected out of both the current and
  predicted positions, so it never becomes velocity.
- **Shock propagation:** inverse mass scales by exp(1.5 h), so lower particles act heavier and piles hold in few
  iterations.
- **Sleeping with a time condition:** sand slower than 0.05 m/s for 0.1 s is held still. Without the time
  condition, particles that had just started to fall (|v| = g dt) were frozen at higher substep counts.
- **Loose random packing for sand** (jitter 0.4 spacing): a perfect lattice of frictional spheres stacks into a
  column that stands on its own.
- **Defaults:** 4 substeps (3 still crept), friction μs 0.3 and μk 0.2, chosen so the column settles at 0.63 m,
  near Path A (0.57 m) and the rough 0.6 m estimate. Sphere packing interlocks, so PBD needs lower μ than tan φ.

Pile height over time, column collapse, Path C after the fixes: 0.738 m at 2 s, 0.740 m at 4, 6, 8 and 10 s with
the old friction (μs 0.7); 0.628 m at 2, 4 and 6 s with μs 0.3. Before the fixes it fell from 0.80 m to 0.49 m between
3 s and 15 s.

| Scene | Solver | Particles | Avg ms/frame | p95 ms/frame | Substeps/frame | Water compression (mean / worst) | Final metrics |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dambreak | C | 3990 | 25.1 | 29.1 | 4.0 | 1.000 / 1.001 | waterFrontX=5.950; waterTopY=0.547 |
| sandpile | C | 2880 | 18.9 | 21.6 | 4.0 | 1.000 / 1.000 | pileHeight=0.628 |
| cave | C | 29160 | 142.1 | 165.9 | 4.0 | 1.001 / 1.001 | waterInCaveFrac=0.094 |
| sandwater | C | 7353 | 44.7 | 49.7 | 4.0 | 1.000 / 1.001 | sandMovedFrac=0.008; sandTopY=0.697 |

The extra substep and the stabilisation passes cost about 50% more per frame on the CPU. Water does not need the
4th substep, so a later split (fewer substeps for water-only regions) can win most of that back.

## Run 4: Path C on the GPU, checked against the CPU (2026-12-08)

`gfp.sim.gpu.GpuPbdSolver`: the same step as OpenGL 4.5 compute (16 kernels per substep, hashed-grid neighbour
search by atomic count, three-pass prefix scan and scatter). Run here on Mesa llvmpipe (a software GL that runs
on the CPU), so the timings below say nothing about GPU speed; the point is that the kernels give the same physics.

| Scene | CPU reference | GPU kernels |
| --- | --- | --- |
| sandpile: pile height | 0.628 m | 0.617 m |
| dambreak: water top / front | 0.547 m / 5.950 m | 0.551 m / 5.950 m |
| cave: water in cave 3 s after the dig | 9.4% | 9.5% |
| sandwater: sand moved / sand top | 0.8% / 0.697 m | 0.6% / 0.694 m |
| water compression, all scenes | ≤ 0.1% | ≤ 0.1% |

Sums run in a different order on the GPU, so runs diverge particle by particle but agree in every measure.
Real GPU timings need Pick's PC: `./gradlew bench --args="--solvers C,CG"`.

## Run 5: GPU timings on Pick's PC (2026-12-08)

NVIDIA GeForce RTX 3080 Ti, driver 615.78.08, OpenGL 4.5; 16 CPU threads. Commit 4f5128d. Every run through
the jobs tool with `--measure`, and each one ran alone.

| Scene | Particles | CPU ms/frame (16 threads) | GPU ms/frame | Speed-up |
| --- | --- | --- | --- | --- |
| sandpile | 2,880 | 3.8 | 1.49 | 2.6× |
| dambreak | 3,990 | 5.3 | 1.39 | 3.8× |
| sandwater | 7,353 | 9.6 | 1.90 | 5.1× |
| cave | 29,160 | 28.9 | 2.30 | 12.6× |
| cave, scale 2 | 129,960 | - | 21.6 | - |
| cave, scale 4 | 547,560 | - | 97.6 | - |
| cave, scale 8 | 2,246,760 | - | 411.5 | - |

GPU time is about 0.18 µs per particle per frame above ~100k particles (4 substeps × (2 stabilisation + 4
solver iterations)). The GPU results match the CPU on every measure (for example cave water in cave 9.4% both,
pile 0.611 m against 0.628 m). Water in the cave falls at larger scales only because the shaft stays 0.35 m wide
while the pool grows, so less of the water has drained in the shorter runs.

**What it means for the budget.** At 0.18 µs per particle, an 8 ms slice of a 60 fps frame holds about 45,000
moving particles, well short of the 0.5 to 2 million the research estimated. Two things close that gap, in
order of size:

1. **Only moving material is simulated.** Sleeping sand and still water leave the active tier (the resting tier
   and basin graph in the plan), so the budget is for what is moving near the player, not all material.
2. **The kernels are not optimised yet.** No spatial reordering of particles (neighbour reads are scattered
   across memory), 64-entry neighbour lists read 6 times per substep, sleeping particles still run every kernel,
   and water runs the 4th substep that only sand needs. Published PBF implementations report several times
   this throughput on similar hardware; the gap is the next milestone.

Setup note: on Pick's PC, `./gradlew` needs JAVA_HOME (for example `~/.jdks/temurin-24.0.2`); Gradle then uses
the Java 21 toolchain for the build.

## Run 6: reordering, sleeping skips and stage profiling (2026-12-08)

Same PC and setup as run 5. Commit e0599c0 (41c8519 plus `-Dgfp.*` forwarding). Every job through the jobs
tool with `--measure`, and each one ran alone.

| Scene | Particles | Run 5 GPU ms | Run 6 GPU ms | Change |
| --- | --- | --- | --- | --- |
| sandpile | 2,880 | 1.49 | 2.03 | 1.36× slower |
| dambreak | 3,990 | 1.39 | 2.24 | 1.61× slower |
| sandwater | 7,353 | 1.90 | 2.12 | 1.12× slower |
| cave | 29,160 | 2.30 | 2.14 | 1.07× faster |
| cave, scale 2 | 129,960 | 21.6 | 22.5 | 1.04× slower |
| cave, scale 4 | 547,560 | 97.6 | 145.6 | 1.49× slower |
| cave, scale 8 | 2,246,760 | 411.5 | 701.5 | 1.70× slower |

The 548k run without `-Dgfp.profile` gave 145.45 ms, so the timestamp queries cost nothing measurable.

GPU stages at scale 8 (ms per frame): predict + count + scan + scatter 2.97, reorder + neighbours 51.68,
stabilise 2.64, solve 533.51, velocity + XSPH + finish 94.80. The solver iterations (lambda, correct, apply)
are 70 to 76% of the GPU time at every scale.

**Reading.** The speed-ups did not pay off. Reordering every substep adds a full copy of three buffers and the
solve still reads neighbours through `nbr[i*CAP + k]`, so 32 threads of a warp read 32 different 256-byte rows:
the reorder made the particle reads local but left the neighbour-list reads uncoalesced, and the cost per particle
grows with scale (0.17 µs at 130k, 0.31 µs at 2.25M), which points at memory traffic rather than arithmetic.
Next: transpose the list to `nbr[k*N + i]`, reorder once per frame instead of every substep, and give water
fewer substeps than sand.

## Run 7: Z-order cell hash and coalesced neighbour lists (2026-12-08)

Same PC and setup. Commit 4b733ae, with `-Dgfp.profile=true`. Every job through the jobs tool with `--measure`,
and each one ran alone.

| Scene | Particles | Run 5 GPU ms | Run 6 GPU ms | Run 7 GPU ms | Run 7 vs run 5 |
| --- | --- | --- | --- | --- | --- |
| sandpile | 2,880 | 1.49 | 2.03 | 2.66 | 1.8× slower |
| dambreak | 3,990 | 1.39 | 2.24 | 2.44 | 1.8× slower |
| sandwater | 7,353 | 1.90 | 2.12 | 2.86 | 1.5× slower |
| cave | 29,160 | 2.30 | 2.14 | 2.53 | 1.1× slower |
| cave, scale 2 | 129,960 | 21.6 | 22.5 | 7.44 | 2.9× faster |
| cave, scale 4 | 547,560 | 97.6 | 145.6 | 25.36 | 3.8× faster |
| cave, scale 8 | 2,246,760 | 411.5 | 701.5 | 106.68 | 3.9× faster |

GPU stages at scale 8 (ms per frame): predict + count + scan + scatter 2.94, reorder + neighbours 31.80,
stabilise 2.95, solve 54.09, velocity + XSPH + finish 12.70. Physics measures unchanged (water worst 1.001,
no penetration; sandpile 0.596 m against 0.611 m in run 5, within run-to-run spread).

**Reading.** The run 6 slowdown came from the cell hash: a random hash put particles in random-cell order after
the reorder, so each warp's neighbourhoods were spread over memory. A Morton (Z-order) hash keeps nearby cells
nearby, and the neighbour lists are now stored `k*N + i` so a warp reads them coalesced. Cost is now close to
linear in particle count, about 47 ns per particle per frame at 2.25M (was 180 ns in run 5), so an 8 ms slice
holds about 170,000 moving particles. Small scenes pay a fixed ~2.4 ms, mostly per-dispatch overhead and the
minimum 65,536-slot hash table; that matters little at game scale but could be trimmed. Next targets: the neighbour
search (30%) and fewer water substeps.

## Run 8: the sand resting tier (2026-12-09)

Pick's PC (RTX 3080 Ti), jobs tool with `--measure`, each run alone. Scene `sanddig`: a sand column collapses
into a pile, at t = 4 s a 0.3 m shaft is dug into its side. `-Dgfp.resting=true` runs the resting tier
(docs/tiers.md, section 2) after every frame; `-Dgfp.trace=true` prints its state.

What it took to get here, in order (each found from a trace on the PC):

1. **GPU texture filtering.** With hardware trilinear filtering the pile never came to rest on the GPU with the
   tier on (vmax 0.2 to 0.7 m/s) while the CPU went to zero. NVIDIA filters with 8-bit interpolation weights,
   which steps contact distances on the curved settled bed. Sampling by hand with `texelFetch` (commit 91f4b0e)
   matches the CPU sampler exactly, and made the 548k cave slightly faster (25.4 to 21.1 GPU ms).
2. **Wake waves in large piles.** At 46k grains, grains settled while the pile as a whole was still creeping;
   the creep woke them, woken grains dropped a little into the bed and woke their neighbours, and so on. Fixed
   (f05e9ca) by settling after 2 s slow (was 1 s) and only where all active neighbours are asleep, returning
   motion-woken grains asleep, and waking only for movers heading into a grain or leaving from under it.
3. **Tier cost.** Recomputing the sand layer per sample took 17 ms/frame at 11.5k grains; doing it per 4^3
   block (one hash query per block) takes 2.4 ms.

| Run | Grains | ms/frame | GPU ms | Tier ms | Settled before dig | Total wakes |
| --- | --- | --- | --- | --- | --- | --- |
| scale 1, no tier | 2,880 | 2.4 | 2.26 | - | - | - |
| scale 1, tier | 2,880 | 2.6 | 0.97 | 1.18 | 2,119 (74%) | 2,012 |
| scale 4, no tier | 46,080 | 2.8 | 2.27 | - | - | - |
| scale 4, tier, before fix 2 | 46,080 | 120.2 | 11.93 | 93.6 | ~1,000 (churning) | 131,050 |
| scale 4, tier | 46,080 | 25.3 | 3.65 | 16.9 | 40,548 (88%) | 49,919 |

Shape: pile height 1.469 m with the tier against 1.479 m without at scale 4, 0.621 against 0.628 m at scale 1;
sand in the shaft the same (0.008, 0.064). Sand is conserved exactly (checked every frame).

**Reading.** The tier now behaves: a resting pile goes almost entirely into the SDF and stays there until
disturbed. It does not save GPU time yet at this size, because sleeping grains are already cheap and the dig
wakes most of the pile (the shaft cuts the middle of a 1.5 m pile, so much of it really does move). Its own
CPU cost (17 ms at 46k, 12 ms of it the sand-layer rebuild after the dig) has to move to the GPU before it
helps a frame budget. Where it should pay is a 100 m region full of old settled sand, which as particles would
cost neighbour search and memory every frame; that is the next measurement.

## Run 9: where the resting tier pays, a wide bed of old sand (2026-12-09)

Pick's PC, jobs tool with `--measure`, each run alone. Scene `sandfield`: a 10 m x 10 m x 0.6 m bed (scale 1,
60,000 grains; scale 2 is 20 m x 20 m, 240,000) that starts asleep, with a 0.5 m shaft dug at t = 1 s. Tier time
is steady state (after the first half second, which holds the one-off settling of the whole bed).

| Run | ms/frame | p95 | GPU ms | Tier ms (CPU) | Active at end |
| --- | --- | --- | --- | --- | --- |
| 60k, no tier (b0b8031) | 2.5 | 3.3 | 1.92 | - | 60,000 |
| 60k, tier (b3c3da3) | 2.6 | 4.0 | 1.07 | 1.06 | 10,000 |
| 240k, no tier (b0b8031) | 6.4 | 7.4 | 4.40 | - | 240,000 |
| 240k, tier, first version (b0b8031) | 13.6 | 28.0 | 1.78 | 14.3 | 40,000 |
| 240k, tier (b3c3da3) | 5.2 | 7.0 | 1.16 | 2.66 | 40,000 |

The grains left active are the top layer of the bed (100 x 100 and 200 x 200), which stays as sleeping particles
by design so anything landing on the bed touches exact grains. Same shaft and bed measures with and without
the tier.

**Reading.** Sleeping grains are cheap but not free on the GPU: about 18 ns each per frame (4.4 ms for 240k).
With everything below the surface in the SDF, GPU time stops growing with depth: 1.16 ms at 240k. The tier's own
CPU work was the problem in the first version (re-testing the surface grains every frame); testing grains when
they first reach the rest time, and surface grains once a second, brought it to 2.7 ms, so the tier now wins at
240k (5.2 against 6.4 ms) and breaks even at 60k. What is left on the CPU (the active-particle hash, the periodic
surface test, deposits) is the part to move to the GPU when budgets get tight.

## Run 10: fused kernels, the brick world, rigid bodies and the voxel-world bench (2026-12-14)

Cloud container, Mesa llvmpipe (software GL on 4 CPU threads). **Timings here say nothing about GPU speed**; they
are a rough signal at most. The point of this run is that every change keeps the physics, and that the bench's
checks pass. GPU timings need the PC (commands at the end).

### Optimisations (all exact: the same arithmetic, fewer passes and less memory traffic)

| Change | What it removes |
| --- | --- |
| predict + count in one kernel; the cell-count clear is a buffer clear | 2 dispatches per substep |
| pre-stabilisation writes the moved positions to the spare buffers and they are swapped in | the apply pass: 2 dispatches and a read and write of every particle, twice per substep |
| correct + apply in one kernel (pred and delta ping-pong) | the apply pass: 4 dispatches and a read and write of every particle per substep |
| velocity + XSPH + finish in one kernel (neighbour velocities from pred and pos, new positions to posT) | 2 dispatches and a full velocity write and read |
| sleeping grains skip the neighbour search; movers wake them and water marks them wet from the other side of each pair | the 27-cell search for every sleeping grain (run 9: sleeping grains cost 18 ns each) |
| frame statistics reduced on the GPU (a few kB read) instead of copying every particle back each frame | at 2.25M particles, 90 MB of readback per frame; the viewer draws from the GPU buffer |
| unused storage blocks pruned per kernel | nothing at run time; Mesa refused kernels over 16 declared blocks |

Dispatches per substep: 28 before, 18 now (plus one buffer clear). Same physics, measured on the same software GL
(before = commit 25645d2, after = this branch with everything below, both 4 substeps):

| Scene | Before | After |
| --- | --- | --- |
| sandpile | pile 0.618 m | 0.633 m |
| dambreak | front 5.950 m, top 0.543 m | 5.950 m, 0.540 m |
| cave | water in cave 9.5% | 9.5% |
| sandwater | sand moved 0.9%, sand top 0.701 m | 1.2%, 0.691 m |
| sandfield (60k asleep) | sand in shaft 0.8%, bed top 0.550 m | 0.8%, 0.550 m |

No penetration and water within 0.1% compression in every run. Pile heights vary by about ±0.02 m from run to run
(run 7), and sandwater's measures by a similar share. Software-GL frame times for identical code varied from
138 to 197 ms on the cave between runs here, so they are left out; the one large change that stands out of that
noise is sandfield, where 60,000 sleeping grains no longer search for neighbours (190 ms before, 48 to 53 after).

### The brick world

`-Dgfp.bricks=true` runs the old scenes on `BrickSdf` (fp16, 0.5 m band) instead of the dense float grid:
sandpile 0.641 m, cave 9.5%, sandwater 0.8% and 0.697 m, the same as the dense grid within the run-to-run spread. The first try read zeros from the brick index on the GPU: an integer texture with the default
linear filters is incomplete, and `texelFetch` then returns 0, so every brick looked solid. Unit tests
(`BrickSdfTest`) check sampling against the dense grid within fp16 rounding, CSG edits, and that an edit changes
nothing beyond its radius plus the band.

### Rigid bodies: does a crate float at the right depth?

`float` scene: 0.6 m crates in still water. Archimedes gives the depth below the surface as 0.6 × ρ_body / ρ_water.

| Coupling tried | 500 kg/m³ (0.30) | 800 kg/m³ (0.48) |
| --- | --- | --- |
| body takes only λ_j of each water neighbour | 0.395 | 0.595 |
| body takes λ_i + λ_j (bodies get a density constraint too) | 0.370 | 0.549 |
| + the same s_corr pair term water gets, so momentum balances (kept) | 0.325 | 0.505 |
| 1 m crates, same coupling | 0.524 (0.50) | 0.838 (0.80) |
| + hard water-body contact, 4 substeps | 0.324 | 0.505 |
| + hard water-body contact, 8 substeps | 0.352 | 0.521 |

The surface is measured from the top water particles (99.5th percentile plus half a spacing). That reads 3 cm
below the level the particle volume implies at 4 substeps (1.204 against 1.233 m) and 5 cm above it at 8 (1.283 m),
and the drafts move with it, so most of the remaining offset is in how the surface is measured, not in the body. The hard contact
(water kept 0.9 spacing from body particles) was added because pressure pushed water through the 3-particle
wave paddle. A 2600 kg/m³ stone sinks and rests up to 6 cm into the floor: shape matching averages the floor's
push over all its particles, so a heavy body under-resolves contact; more iterations, or a per-body contact
pass, would fix it.

### Waves need 8 substeps

The wave paddle (0.3 m strokes, period 2 s) in a cove 1 m deep with a 1:8.8 beach. Crest heights above still
water, largest seen in 8 to 14 s:

| Setting | Near the paddle | Mid-beach | Run-up past the shoreline | ms/frame (software GL) |
| --- | --- | --- | --- | --- |
| 4 substeps × 4 iterations | 0.58 | 0.02 | 0.01 | 212 |
| 4 substeps × 8 iterations | 0.43 | 0.07 | 0.08 | 358 |
| 8 substeps × 4 iterations | 0.15 | 0.20 | 0.11 | 490 |

At 4 substeps the waves lose most of their height within 4 m and never reach the beach, and the paddle throws water
up its face instead (0.58 m). At 8 substeps they travel, grow as they shoal, and run up the beach. For a rough
scale, Hunt's run-up rule (R ≈ H × Iribarren number, from memory) gives about 0.18 m for a 0.4 m wave on this
slope, so 0.11 m is in the right range but not validated. This reverses run 3's note that water could do with fewer
substeps: compression was fine at 4, but compression does not show wave damping. The bench runs at 8 substeps
(`-Dgfp.substeps` to change it); the small scenes stay at 4 so their numbers compare with earlier runs.

### The voxel-world bench (docs/testbench.md), 8 substeps

One station at a time on the software GL (all together is for the PC):

| Station | Particles | Check | Result |
| --- | --- | --- | --- |
| lake | 41,772 | water in the sealed cave before the dig must be 0; after it, the cave floods | 0 at 5.9 s; 3,266 particles in the cave 3 s after the dig |
| falls | 21,609 + 8,640 from the spring | waterfall into the pool, river to the zone edge, dam built at 14 s backs water up | river 0.69 m deep behind the dam; 28 particles left at the edge; count exact (21,609 + 8,640 − 28 = 30,221) |
| waves | 34,623 | waves reach the beach | mid-beach crest 0.20 m, run-up 0.11 m |
| rain | 2,513 from rain | rain reaches the pond | 83% of all rain in the pond after 10 s; count exact |
| sand | 23,047 | sand slides into a pit dug under the pile | 18.6% of the sand in the pit; no penetration |
| bodies | 39,072 | crates float at the Archimedes depth, the stone sinks | drafts 0.354 and 0.512 m (0.30, 0.48); stone on the floor |

Found on the way: a dig under resting sand left the sleeping grains hanging over the hole until something moving
touched them. The GPU solver now wakes the sand inside an edit's bound (plus two spacings) when the world changes.
The world itself: 1,466 of 32,768 bricks hold data (158 MB on the CPU), baked in 7.5 s on 4 cores.

### To measure on the PC

```
~/IdeaProjects/pick-shared/tools/jobs/job gfp-run10-old  --measure -- ./gradlew bench --args="--scenes sandpile,dambreak,cave,sandwater,sandfield --solvers CG"
~/IdeaProjects/pick-shared/tools/jobs/job gfp-run10-big  --measure -- ./gradlew bench -Dgfp.profile=true --args="--scenes cave --solvers CG --scale 8"
~/IdeaProjects/pick-shared/tools/jobs/job gfp-run10-voxel --measure -- ./gradlew bench --args="--scenes voxel --solvers CG"
```

The first two compare with runs 7 to 9 (same scenes, 4 substeps); the third is the whole bench, about 200,000
particles at 8 substeps.

### Other optimisations considered

- **Fewer substeps for water** (suggested in runs 3 and 6): rejected by the wave result above; water needs more.
- **Neighbour lists kept across substeps with a skin** (build once per frame with radius h + skin): would remove
  most of the neighbour stage (about 30% at scale, run 7), and is exact only while no particle moves more than half
  the skin. It needs a GPU-side check of the largest move and a rebuild when it is exceeded. Next candidate,
  to measure on the PC.
- **Reading statistics a frame late** (fence plus a persistently mapped buffer): removes the CPU wait each frame
  in a game loop. The bench keeps the wait so its timings mean something.
- **Half-precision positions or neighbour indices**: halves the memory traffic, but positions far from the origin
  lose millimetres; not worth the accuracy.
