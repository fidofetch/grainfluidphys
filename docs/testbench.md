# The voxel-world test bench: explainer

The earlier scenes test one effect each in a small box. The bench puts every feature the game needs into one
world built the way the engine builds its world, so the active tier is tested against the real constraints:
bricks instead of a dense grid, radial gravity, a 100 m zone, edits while things move, and several kinds of
material and body touching at once. It is scene `voxel` (all stations) or `voxel-<station>[+<station>...]`.

```
./gradlew run --args="voxel CG"                                    # viewer: PageUp/PageDown between stations, C cutaway
./gradlew bench --args="--scenes voxel --solvers CG"               # all stations, 20 s
./gradlew bench --args="--scenes voxel-lake+bodies --solvers CG --seconds 10"
./gradlew bench --args="--scenes float --solvers CG"               # the buoyancy check on its own
```

![The falls station: spring water crosses the plateau, falls 9 m into the plunge pool and leaves by the river](img/voxel_falls.png)

Options (through `-D`, forwarded by Gradle): `gfp.planetRadius` (default 11000 m; try 500 to make the curvature
visible), `gfp.rain` (mm/h, default 2000), `gfp.substeps` (default 8 here; at 4 waves die out, results run 10),
`gfp.iterations` (default 4), `gfp.bricks=true` (run the old scenes on bricks too).

## 1. What it mimics, and how

| Engine fact (voxel repo docs) | Bench |
| --- | --- |
| World is SDF bricks of 32 cells, fp16 distances, 6.25 cm at the finest level (README, phase3-voxel-data.md) | `gfp.world.BrickSdf`: 32-cell bricks, fp16, 10 cm (the sim's particles are 10 cm, so finer buys little here; `H` in `VoxelWorld` sets it) |
| Values clamped to a narrow band so an edit changes nothing beyond radius + band (phase3 6b) | Band 0.5 m; bricks entirely beyond it store one constant and no samples |
| Material is a separate R8UI channel, read nearest, never interpolated (phase3 2) | One byte per sample (rock, soil, sand, built); `Field.material` reads the nearest sample |
| Edits are CSG: add = min, remove = max(f, −g), and an add paints its material (phase3 4) | `carve` / `build(shape, material)`, applied only to the bricks the shape's bound touches |
| GPU reads bricks through bindless textures, trilinear | An R16F atlas of 33³ bricks plus an R32I brick index; trilinear by hand (`texelFetch`), exactly the CPU's arithmetic |
| Physics sees the world as `SdfField.sdf(x, y, z)`, a raw field with slope up to ~23 | Solvers only call `sample`, `gradient`, `carve`, `build` on `gfp.sdf.Field`, and push out by f / \|∇f\| |
| Radial gravity, 11 km planet, double-precision world positions | Gravity towards a centre 11 km below; shapes are laid out in (x, u, z) with u the height from the centre, so the plain curves 11 cm down at the zone edge |

Layout of the 102.4 m zone (x east, z south; heights u above the plain, which is at world y ≈ 30):

| Station | Where | What happens | What it checks |
| --- | --- | --- | --- |
| `lake` | A 6 × 6 × 1.2 m lake on a 10 m plateau, over a 12 × 12 × 2.6 m sealed cave with 1 m of rock between | At 6 s a 0.8 m shaft is dug from the lake floor into the cave | The cave stays dry under the lake until the dig (water in the cave at 5.9 s must be 0), then floods |
| `falls` | A spring at the head of a channel across the plateau, a 9 m drop into a plunge pool, a river to the zone edge | 0.43 m³/s enters 6 m before the edge; at 14 s a dam is built across the river | Waterfall, a pool overflowing into a river, particles leaving at the zone edge (handed to the far field), a build while water flows |
| `waves` | A 4 m wide cove with a deep end and a 1:8.8 beach; a piston wave maker (kinematic body) | 0.3 m strokes, period 2 s | Waves shoaling and breaking on the beach; the run-up height is monitored |
| `rain` | A bowl 29 m across in a hill, with a pond pit at the bottom | Rain over a 12 m radius at 2000 mm/h (about 40 times a heavy storm, so it fills in seconds) | Rain feeding a catchment: the share of rain that has reached the pond |
| `sand` | A 5 × 5 × 1 m block of sand on the plain, a 1500 kg/m³ crate dropped on it | At 6 s a pit is dug under the pile's east edge | Granular collapse, a body landing on sand, sand sliding into a dug hole |
| `bodies` | A 6 × 6 × 1.2 m harbour pool | Crates at 500 and 800 kg/m³, a 700 kg/m³ log, a 2600 kg/m³ stone dropped in | Floating depth against Archimedes (0.30 m and 0.48 m for 0.6 m crates), a stone sinking to the floor |

Also in the world: a tunnel cave open to the plain in the plateau's east face (to look at with the cutaway), and
the plateau cliffs. Everything starts at once in `voxel`, about 200,000 particles plus what the spring and rain
add; the stations are far enough apart not to interact.

## 2. The pieces that had to be built for it

**Bricks.** `BrickSdf` bakes a world from an analytic field, skipping a brick without sampling it when the field at
its centre is farther from zero than (Lipschitz bound × half diagonal + band), as the engine's baker skips by
Lipschitz bound. The test world has 1,466 of 32,768 bricks with data (158 MB on the CPU at 3 bytes a sample).
Checked: on the old scenes, `-Dgfp.bricks=true` gives the same measures as the dense grid (run 10).

**Rigid bodies (two-way).** A body is a cluster of particles at the sim spacing kept rigid by shape matching:
after each solver pass, the best rigid fit (centre and rotation, from the polar part of
A = Σ (x − c) r₀ᵀ, by the iteration of Müller et al. 2016) is found and every particle is put back on it. Its
particles join the water density constraint like water particles, take their mass share of each pair's
correction (λᵢ + λⱼ + s_corr, the same pair term water gets, so momentum balances), and touch sand and other
bodies with contact and friction weighted by mass. This is the unified-particle approach of Macklin et al. 2014.
A kinematic body has infinite mass and follows a given path: the wave paddle here, and the way an engine rigid
body (integrated by the engine at 120 Hz) would enter the sim. Checked in the `float` scene and the harbour.

What the engine would need from this, later: for each engine body, a particle shell moved kinematically, and the
sum of the corrections its particles received each step returned to the engine as an impulse. The shell and
the path exist; the impulse sum does not yet.

**Emitters and sinks.** A scene can have sources (the spring, the rain), which append particles on the GPU without
re-uploading the rest, and sinks (the zone boundary), which remove particles every quarter second and count them
as water handed to the far field. Conservation is then exact by count: water in the zone = start + emitted −
removed, checked from the bench's measures.

## 3. What is not in it yet

- **Basin to particle handoff** (tiers.md section 4). The lake and the plunge pool start as particles. In the game
  most still water would be a basin level and only the disturbed part particles; the bench is where that seam
  will be tested next, using the lake breach.
- **The resting tier on bricks.** `RestingTier` writes settled sand into a dense grid's sand layer. On bricks it
  would be `build(sphere, SAND)` per settled grain, batched per brick. The sand station runs without it.
- **Wet sand shown in the GPU viewer.** The GPU viewer draws straight from the position buffer and does not read
  the wet flag.
- **Fine field near the player.** The bench uses one 10 cm level. The engine's 6.25 cm level costs 4 times the
  bricks for a surface; worth testing once the resting tier is on bricks (settled grains need a field spacing
  near the grain radius, run 8).

## 4. Order of checks

1. Every station alone on the CPU-hosted software GL (cloud) for correctness: no penetration, water within 0.1%
   compression, the station's own check.
2. All stations together on the PC (RTX 3080 Ti) for timing: ms per frame at ~200k particles, against the 8 ms
   budget, through the jobs tool with `--measure`.
3. Then the basin handoff on the lake, and the resting tier on bricks.
