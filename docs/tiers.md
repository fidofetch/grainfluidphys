# Shared tiers: explainer (draft for review)

This explains how material moves between the three tiers before any code is written. Numbers from runs are
marked with the run; everything else is a design target to be measured.

## 1. What each tier holds

| Tier | Holds | Cost when nothing happens |
| --- | --- | --- |
| Active | Particles (GPU Path C) for material that is moving, or near something that could move it | ~47 ns per particle per frame (run 7) |
| Resting | Settled sand as solid in the world SDF (material channel = sand); still water as a level on its basin | Nothing per frame |
| Basin graph | Every water body in and beyond the 100 m cube: volume, level, spill points, links | A few µs per changed basin |

Detail follows **activity, not geometry**: a still lake, however large, is a level on a basin, and only the
region around a disturbance (a breach, a dig, a falling body, the player wading) becomes particles.

## 2. Sand: active to resting and back

- **Settle.** A sand particle asleep for `T_rest` (start: 1 s, ten times the sleep time) is written into the
  SDF at its position as a sphere of the particle's volume, through the same CSG edit path a player build uses
  (`World.edit` in the engine, `SdfGrid.build` here), then removed from the active set. Writes are batched per
  frame and per brick so the SDF updates once.
- **Volume.** A packed sphere covers less than its cell; the deposit radius is chosen so the deposited solid
  volume equals the particles' volume at the measured packing fraction. Checked by a test: total sand volume
  (particles + deposited) stays within 1% through settle and wake cycles.
- **Wake.** When a dig, a body or moving water touches sand-material SDF within one cell, the SDF there is carved
  and refilled with particles at loose packing, with the velocity of whatever touched it. Only the touched
  shell wakes; the bulk stays solid, which is why sand naturally gets "detail only at the surface".

**As built (run 8).** Grains settle after 2 s slow and only where every active neighbour is asleep and
another grain sits above; the free surface stays as sleeping particles. A grain woken by motion returns asleep
(an obstacle the solver wakes only if a moving neighbour touches it); one woken by a dig returns awake. Movers
wake a settled grain only if heading into it or leaving from under it, at over 0.3 m/s. Woken grains push
active neighbours out by position only. The SDF needs a spacing within about 1.3x the grain radius (5 cm
here; the engine's finest is 6.25 cm, not yet tested), and the GPU must sample it with exact trilinear
weights, not hardware filtering.

## 3. Water: basins

**Building the graph.** Over the 100 m cube plus a margin, sample the SDF on a coarse grid (start: 1 m) and
flood-fill the empty cells. Each connected empty region is split into basins at its saddle points: filling a
region from the bottom, a basin ends where water would first spill over into a neighbouring region. That spill
location and height is the basin's **spill point**, and the link it opens is an edge of the graph.

- A **sealed cavity** (a cave with no opening) is an empty region with no path to any other region, so it has no
  spill point and no edge. Water above it never reaches it: dry caves below lakes come out of the topology, with
  no special case.
- A **dig** changes the SDF, so the graph is rebuilt locally (only the regions whose cells changed). If the dig
  joins a filled basin to an empty one, that is a **breach**.

**Each basin stores** volume, and a level from a precomputed volume-to-level table (built during the flood
fill). Rain adds volume at a catchment rate; evaporation and seepage are optional sinks. When volume passes the
spill level, the excess flows along the edge to the downstream basin. Outside the active region, that transfer
is just a rate; inside it, it becomes a waterfall (below).

**As built (`tier/BasinGraph`, 2026-12-09).** The graph is a merge tree. Cells (open fraction from 8
sub-samples; a face between two cells counts as open only where the SDF at the face centre is open) are visited
from low to high with union-find; cells of equal height are taken together as one flat group, so a flat floor
fills as one layer. A group touching no lower water starts a pocket; a group touching two or more becomes a
saddle node whose children are the pockets it joins, and each child's capacity is its volume at that moment.
Open cells on the grid border drain to an outlet, which hands water to the next tier out. Poured water runs down
steepest-descent pointers to a pocket, fills it, spills over the saddle into the sibling (entering at the lowest
cell across the saddle) and only fills a node's own volume once all its children are full. Height is −y or the
distance from the planet centre, so radial gravity needs no other change.

- **Dents.** A curved or sloped surface cut into cells leaves thousands of pockets about one cell deep (2017 on
  the test planet). With no rule they trapped 9% of the water poured on a flank. Pockets shallower than
  `pitDepth` (default 1.5 cells) hold nothing and their volume counts as their parent's.
- **Edits.** `rebuild(sdf)` builds a new graph and re-pours each old node's water at its lowest cell, lowest
  first. A dig through a pool floor drains the pool into the cave below it; the move is instant, which is right
  for the far field. Inside the live zone the breach becomes particles (section 4), not yet built.
- **Cost** (cloud container, 4 cores, one thread): build 0.5 s for 100³ cells, 4.5 s for 200³; a pour is
  0.02–0.06 ms. A whole rebuild per dig is too slow at 200³ (the 100 m zone at 0.5 m), so a local rebuild of
  the changed region is the next step for edits.
- **Tests** (`BasinGraphTest`, all pass): sealed cave stays dry under a 50 m³ pool and the level is exact; a dig
  floods it and the pool keeps exactly the rest; a small pool drains into the cave; two pockets fill and spill in
  order and then share one level; water leaves through an open edge; a full sealed cave reports the excess;
  400 random pours with 8 random digs conserve water to 1e-9; a bowl on a planet with radial heights holds water
  while its flank sheds it.

## 4. The handoffs (mass conserving)

All handoffs move volume as an exact count: a particle is `m = rho0 * spacing^3` of water, and every
conversion subtracts from one side what it adds to the other, with the remainder carried to the next frame.

| Event | From | To |
| --- | --- | --- |
| Breach, or a body or player enters a basin near the player | Basin volume within a capped region around the disturbance (start: 6 m) | Particles filled to the basin level, with a still, pressure-free surface layer |
| Spill point inside the active region | Basin excess flow rate | Particles emitted at the spill point (a waterfall) |
| Particles slow and pooled in a basin for `T_rest` | Particles | Basin volume (level rises) |
| Particles leave the 100 m cube | Particles | The basin or far-field cell they enter |

A woken region sits inside a still basin, so its edges need a boundary: particles at the region's sides are
held by the basin's hydrostatic level (ghost particles below the level, as a boundary condition) so the woken
patch does not collapse into a hole. This is the same seam a narrow band would need, which is the main risk:
the test is that a woken still patch stays still (surface motion under 1 cm/s) and keeps its volume.

**Settling in after a wake (from Pick's review).** New particles never match rest density exactly, and in PBF
the resulting corrections turn into velocity, which shows up as a pop. For the first few substeps after a wake
(start: 0.1 s), woken particles' constraint corrections move positions but are not counted in velocity, the
same pre-stabilisation the sand already uses. Real motion still acts in full: gravity, the disturbance that
caused the wake, and the saved flow. Saved flow is the basin's flow at the spill or the settled velocity.
Below a threshold (start: 0.05 m/s) it is set to zero; above it, it seeds particle velocities. Blanket velocity
damping was considered and rejected, because it would also slow the digger or the falling rock that caused the
wake. Test: a woken still patch shows no surface motion above 1 cm/s after the settling window.

## 5. Order of work and checks

1. Sand settle and wake, with the volume test. (Viewer scene: a dig into a settled pile.)
2. Basin graph from the SDF, with the sealed-cave test (lake above a cave: no edge until dug, then an edge).
3. Basin to particles and back, with the still-patch and volume tests, then the cave scene run from basins
   instead of a pre-filled pool.
4. Rain and spill: a chain of three basins filling in order, waterfalls at the spill points near the player.
5. The 100 m edge: particles leaving and entering, total water conserved over a long run.

Open questions for review:
- `T_rest` and the 6 m wake region are guesses; both trade cost against visible popping and will be tuned on
  the PC.
- Basin grid resolution: 1 m keeps the graph small, but a shaft narrower than 1 m (the cave test uses 0.7 m) can
  be missed. The flood fill should take openings from the SDF at full resolution where cells are partly empty.
