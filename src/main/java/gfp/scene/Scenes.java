package gfp.scene;

import gfp.sdf.SdfFn;
import gfp.sdf.Field;
import gfp.sdf.SdfGrid;
import gfp.world.BrickSdf;
import gfp.sim.Particles;
import gfp.sim.SimParams;
import gfp.tier.BasinGraph;

import java.util.List;
import java.util.function.Function;

/**
 * The benchmark scenes. Each one targets a feature from the requirements list.
 * All sizes in metres; particle spacing is half the 20 cm cell (10 cm).
 * {@code scale} multiplies the horizontal size of the scene, so particle count grows with scale^2.
 */
public final class Scenes {
    private Scenes() {}

    public static final List<String> NAMES = List.of("dambreak", "sandpile", "cave", "sandwater", "sanddig", "sandfield", "basins", "float");

    /** Scenes with rigid bodies, which only the GPU solver has. */
    public static boolean needsGpu(String name) { return name.equals("float") || name.startsWith("voxel"); }

    public static Scene create(String name, float scale) {
        return switch (name) {
            case "dambreak" -> damBreak(scale);
            case "sandpile" -> sandPile(scale);
            case "cave" -> caveBreach(scale);
            case "sandwater" -> sandWater(scale);
            case "sanddig" -> sandDig(scale);
            case "sandfield" -> sandField(scale);
            case "basins" -> basins();
            case "float" -> floatTest(scale);
            default -> {
                if (name.startsWith("voxel")) yield VoxelWorld.create(name, scale);
                throw new IllegalArgumentException("unknown scene " + name + ", expected one of " + NAMES + " or voxel[-station]");
            }
        };
    }

    /**
     * Rigid bodies in a still tank: two crates (500 and 800 kg/m³) should float with 50% and 80% of their 0.6 m
     * height under the surface (Archimedes), and a 2600 kg/m³ ball should sink to the floor.
     */
    static Scene floatTest(float scale) {
        SimParams prm = new SimParams();
        float L = 4f * scale, W = 3f * scale, D = 1.2f;
        SdfFn solid = SdfFn.walls(0, 0, 0, L, 3, W);
        Field world = bakeWorld(-0.4f, -0.4f, -0.4f, L + 0.4f, 3.4f, W + 0.4f, SDF_H, solid);
        Particles p = new Particles(1024);
        float s = prm.spacing();
        // water everywhere except where the bodies start, which are above the surface
        p.fillBox(0.0f, 0.0f, 0.0f, L, D, W, s, Particles.WATER, 7, 0f);
        float hc = Float.parseFloat(System.getProperty("gfp.crate", "0.3"));   // crate half size
        gfp.sim.RigidBody c5 = p.addBox(L * 0.3f, D + hc + 0.15f, W * 0.3f, hc, hc, hc, s, 500, null);
        gfp.sim.RigidBody c8 = p.addBox(L * 0.7f, D + hc + 0.15f, W * 0.35f, hc, hc, hc, s, 800, null);
        gfp.sim.RigidBody ball = p.addBall(L * 0.5f, D + 0.8f, W * 0.7f, 0.3f, s, 2600);
        Scene sc = new Scene("float", "Two crates float, a stone sinks", world, p, prm, 8f);
        Scene.Metric surface = (q, r) -> {
            float[] ys = new float[r.count];
            int n = 0;
            for (int i = 0; i < r.count; i++) if (r.mat[i] == Particles.WATER) ys[n++] = r.y[i];
            java.util.Arrays.sort(ys, 0, n);
            return n == 0 ? 0 : ys[(int) (0.995 * (n - 1))] + s / 2;
        };
        sc.metric("surfaceY", surface);
        sc.metric("draft500", (q, r) -> surface.measure(q, r) - (c5.cy - hc));
        sc.metric("draft800", (q, r) -> surface.measure(q, r) - (c8.cy - hc));
        sc.metric("ballBottomY", (q, r) -> ball.cy - 0.3f);
        return sc;
    }

    private static final float SDF_H = 0.1f;

    /**
     * The world of a scene: a dense grid, or with -Dgfp.bricks=true the engine-like brick store (fp16,
     * narrow band, sparse), so every scene can check that the bricks give the same physics.
     */
    static Field bakeWorld(float minX, float minY, float minZ, float maxX, float maxY, float maxZ, float h, SdfFn fn) {
        if (!Boolean.getBoolean("gfp.bricks")) return SdfGrid.bake(minX, minY, minZ, maxX, maxY, maxZ, h, fn);
        float bs = BrickSdf.CELLS * h;
        return BrickSdf.bake(minX, minY, minZ, h, (int) Math.ceil((maxX - minX) / bs), (int) Math.ceil((maxY - minY) / bs),
                (int) Math.ceil((maxZ - minZ) / bs), 0.5f, 1f, fn, (x, y, z, f) -> BrickSdf.ROCK);
    }

    /** Classic dam break: water column collapses along a closed tank. Tests splash, waves, walls. */
    static Scene damBreak(float scale) {
        SimParams prm = new SimParams();
        float L = 6f * scale, H = 3f, W = 2f * scale;
        SdfFn solid = SdfFn.walls(0, 0, 0, L, H + 1, W);
        Field world = bakeWorld(-0.4f, -0.4f, -0.4f, L + 0.4f, H + 1.4f, W + 0.4f, SDF_H, solid);
        Particles p = new Particles(1024);
        p.fillBox(0.05f, 0.05f, 0.05f, 1.5f * scale, 1.6f, W - 0.05f, prm.spacing(), Particles.WATER, 1);
        Scene s = new Scene("dambreak", "Water column collapses along a closed tank", world, p, prm, 3f);
        s.metric("waterFrontX", (sc, q) -> {
            float m = 0;
            for (int i = 0; i < q.count; i++) m = Math.max(m, q.x[i]);
            return m;
        });
        s.metric("waterTopY", (sc, q) -> percentileY(q, Particles.WATER, 0.99));
        return s;
    }

    /** Sand column collapse on a flat floor. Tests granular friction: the measured repose angle should be near the friction angle. */
    static Scene sandPile(float scale) {
        SimParams prm = new SimParams();
        float L = 5f * scale;
        SdfFn solid = SdfFn.walls(0, 0, 0, L, 4, L);
        Field world = bakeWorld(-0.4f, -0.4f, -0.4f, L + 0.4f, 4.4f, L + 0.4f, SDF_H, solid);
        Particles p = new Particles(1024);
        float c = L / 2, r = 0.6f * scale;
        p.fillBox(c - r, 0.02f, c - r, c + r, 2.0f, c + r, prm.spacing(), Particles.SAND, 2);
        Scene s = new Scene("sandpile", "Sand column collapses into a pile on a flat floor", world, p, prm, 3f);
        s.metric("reposeAngleDeg", (sc, q) -> reposeAngle(q, c, c));
        s.metric("pileHeight", (sc, q) -> percentileY(q, Particles.SAND, 0.995));
        return s;
    }

    /**
     * The sand column collapses and rests; at t = 4 s a shaft is dug into the side of the pile and the slope
     * above it slides in. Tests the resting tier: settling, waking by a dig and by sliding grains, and that
     * the pile looks the same with and without it. A finer SDF (5 cm) keeps the settled grains' spheres resolved.
     */
    static Scene sandDig(float scale) {
        SimParams prm = new SimParams();
        float L = 5f * scale;
        SdfFn solid = SdfFn.walls(0, 0, 0, L, 4, L);
        Field world = bakeWorld(-0.2f, -0.2f, -0.2f, L + 0.2f, 4.2f, L + 0.2f, 0.05f, solid);
        Particles p = new Particles(1024);
        float c = L / 2, r = 0.6f * scale;
        p.fillBox(c - r, 0.02f, c - r, c + r, 2.0f, c + r, prm.spacing(), Particles.SAND, 2);
        Scene s = new Scene("sanddig", "Sand pile rests, then a shaft is dug into its side", world, p, prm, 7f);
        s.event(4.0f, "dig into the side of the pile", () -> world.carve(SdfFn.cylinderY(c + 0.45f * scale, c, 0.3f, 0.05f, 3f)));
        s.metric("pileHeight", (sc, q) -> percentileY(q, Particles.SAND, 0.995));
        s.metric("sandInShaftFrac", (sc, q) -> {
            int in = 0, all = 0;
            float sx = c + 0.45f * scale;
            for (int i = 0; i < q.count; i++) {
                if (q.mat[i] != Particles.SAND) continue;
                all++;
                float dx = q.x[i] - sx, dz = q.z[i] - c;
                if (dx * dx + dz * dz < 0.3f * 0.3f) in++;
            }
            return all == 0 ? 0 : (double) in / all;
        });
        return s;
    }

    /**
     * A wide bed of old, resting sand (10 m x 10 m x 0.6 m at scale 1) with a shaft dug into it at t = 1 s.
     * Measures what the resting tier saves where most material has long been still: without the tier every
     * grain is a sleeping particle; with it, everything below the surface sits in the SDF. The bed starts on a
     * plain lattice (stable for sleeping grains) and already asleep.
     */
    static Scene sandField(float scale) {
        SimParams prm = new SimParams();
        float L = 10f * scale;
        SdfFn solid = SdfFn.walls(0, 0, 0, L, 3, L);
        Field world = bakeWorld(-0.2f, -0.2f, -0.2f, L + 0.2f, 3.2f, L + 0.2f, 0.05f, solid);
        Particles p = new Particles(1024);
        p.fillBox(0.0f, 0.0f, 0.0f, L, 0.6f, L, prm.spacing(), Particles.SAND, 5, 0f);
        for (int i = 0; i < p.count; i++) p.rest[i] = 2f;   // asleep, and just at the resting tier's settle time
        Scene s = new Scene("sandfield", "Wide resting sand bed, a shaft dug into it at 1 s", world, p, prm, 4f);
        float c = L / 2;
        s.event(1.0f, "dig a shaft into the bed", () -> world.carve(SdfFn.cylinderY(c, c, 0.5f, 0.05f, 3f)));
        s.metric("sandInShaftFrac", (sc, q) -> {
            int in = 0, all = 0;
            for (int i = 0; i < q.count; i++) {
                if (q.mat[i] != Particles.SAND) continue;
                all++;
                float dx = q.x[i] - c, dz = q.z[i] - c;
                if (dx * dx + dz * dz < 0.25f) in++;
            }
            return all == 0 ? 0 : (double) in / all;
        });
        s.metric("bedTopY", (sc, q) -> percentileY(q, Particles.SAND, 0.99));
        return s;
    }

    /**
     * A 1 m deep pool sits above a sealed cave. At t = 1 s a shaft is dug from the pool floor into the
     * cave. Tests: dry cave below water, terrain edits, breach flooding, pressure-driven flow.
     */
    /** Rain toggle for the basin scene (viewer key K). */
    public static volatile boolean rain;
    /** One-shot pour request for the basin scene (viewer key W), m³. */
    public static volatile double pourRequest;

    /**
     * The far-field water on its own (no particles): a pool over a sealed cave, and two pockets joined
     * over a ridge, cut into ground at y = 6 that runs out of the grid on every side. E digs a shaft from
     * the pool into the cave; W pours 5 m³ into the first pocket; K toggles heavy rain (1 cm/s) on the
     * whole area. Water spilling onto the open ground leaves at the edges.
     */
    static Scene basins() {
        float L = 12f, top = 8f, H = 0.25f;
        SdfFn ground = SdfFn.box(L / 2, 2, L / 2, L, 4, L);                       // solid up to y = 6
        SdfFn pool = SdfFn.box(4, 6, 4, 2, 2, 2);                                // floor y = 4, 4 x 4 m
        SdfFn cave = SdfFn.box(4, 1.8f, 4, 1.5f, 1, 1.5f);                         // y 0.8..2.8, sealed
        SdfFn pocketA = SdfFn.box(8.75f, 5.5f, 3.25f, 1.25f, 2.5f, 1.25f);         // floor y = 3
        SdfFn pocketB = SdfFn.box(8.75f, 6, 6.75f, 1.25f, 1.5f, 1.25f);            // floor y = 4.5
        SdfFn channel = SdfFn.box(8.75f, 6.1f, 5, 0.75f, 0.9f, 0.6f);              // ridge at y = 5.2
        SdfFn solid = ground.minus(pool).minus(cave).minus(pocketA).minus(pocketB).minus(channel);
        Field world = bakeWorld(-0.4f, -0.4f, -0.4f, L + 0.4f, top + 0.4f, L + 0.4f, 0.1f, solid);
        SimParams prm = new SimParams();
        Scene s = new Scene("basins", "Basin graph: pool over a sealed cave, two pockets over a ridge", world,
                new Particles(1), prm, 1e9f);
        SdfFn field = world::sample;
        s.basins = BasinGraph.over(field, BasinGraph.flat(), 0, 0, 0, L, top, L, H);
        s.basins.pour(4, 7, 4, 25);
        s.basins.pour(8.75f, 7, 3.25f, 8);
        double[] out = {0}, rained = {0}, poured = {33}, rebuildMs = {0};
        java.util.Random rnd = new java.util.Random(1);
        world.addEditListener((shape, carve) -> {
            long t0 = System.nanoTime();
            s.basins = s.basins.rebuild(field);
            out[0] += s.basins.takeOutflow();
            rebuildMs[0] = (System.nanoTime() - t0) / 1e6;
        });
        s.event(1e8f, "dig shaft from the pool into the cave", () -> world.carve(SdfFn.cylinderY(4, 4, 0.4f, 2.6f, 4.2f)));
        s.tick = dt -> {
            if (pourRequest > 0) { s.basins.pour(8.75f, 7, 3.25f, pourRequest); poured[0] += pourRequest; pourRequest = 0; }
            if (rain) {
                double v = 0.01 * dt * L * L / 64;   // 1 cm/s over the area, in 64 drops a frame
                for (int d = 0; d < 64; d++) {
                    s.basins.pour(rnd.nextFloat() * L, top - 0.1f, rnd.nextFloat() * L, v);
                    rained[0] += v;
                }
            }
            out[0] += s.basins.takeOutflow();
        };
        s.status = () -> String.format(java.util.Locale.ROOT,
                "stored %.1f m3 | in cave %.1f m3 | left at edges %.1f m3 | poured %.1f rain %.1f | rebuild %.0f ms%s",
                s.basins.totalWater(), s.basins.waterBelow(2.8), out[0], poured[0], rained[0], rebuildMs[0],
                rain ? " | RAIN" : "");
        return s;
    }

    static Scene caveBreach(float scale) {
        SimParams prm = new SimParams();
        float L = 6f * scale;
        float c = L / 2;
        float groundTop = 3.6f, poolFloor = 2.6f, caveTop = 1.8f, caveBottom = 0.4f;
        SdfFn box = SdfFn.walls(0, 0, 0, L, 5, L);
        SdfFn ground = SdfFn.box(c, groundTop / 2 - 1, c, L, groundTop / 2 + 1, L);  // solid slab up to groundTop
        SdfFn pool = SdfFn.box(c, (poolFloor + 5) / 2, c, c - 0.3f, (5 - poolFloor) / 2, c - 0.3f);
        SdfFn cave = SdfFn.box(c, (caveTop + caveBottom) / 2, c, c - 0.8f, (caveTop - caveBottom) / 2, c - 0.8f);
        SdfFn solid = box.or(ground.minus(pool).minus(cave));
        Field world = bakeWorld(-0.4f, -0.4f, -0.4f, L + 0.4f, 5.4f, L + 0.4f, SDF_H, solid);
        Particles p = new Particles(1024);
        p.fillBox(0.32f, poolFloor + 0.02f, 0.32f, L - 0.32f, poolFloor + 1.0f, L - 0.32f, prm.spacing(), Particles.WATER, 3);
        Scene s = new Scene("cave", "Pool above a sealed cave; a shaft is dug at t = 1 s", world, p, prm, 4f);
        s.event(1.0f, "dig shaft into cave", () -> world.carve(SdfFn.cylinderY(c, c, 0.35f, caveTop - 0.2f, poolFloor + 0.1f)));
        s.metric("waterInCaveFrac", (sc, q) -> {
            int in = 0, n = 0;
            for (int i = 0; i < q.count; i++) {
                if (q.mat[i] != Particles.WATER) continue;
                n++;
                if (q.y[i] < caveTop + 0.05f) in++;
            }
            return n == 0 ? 0 : (double) in / n;
        });
        return s;
    }

    /** Water dam break into a sand bank. Tests two-way sand-water coupling, erosion and the faked wet sand. */
    static Scene sandWater(float scale) {
        SimParams prm = new SimParams();
        float L = 6f * scale, W = 2f * scale;
        SdfFn solid = SdfFn.walls(0, 0, 0, L, 4, W);
        Field world = bakeWorld(-0.4f, -0.4f, -0.4f, L + 0.4f, 4.4f, W + 0.4f, SDF_H, solid);
        Particles p = new Particles(1024);
        p.fillBox(0.05f, 0.05f, 0.05f, 1.4f * scale, 1.6f, W - 0.05f, prm.spacing(), Particles.WATER, 4);
        p.fillBox(L - 2.4f * scale, 0.02f, 0.05f, L - 0.05f, 0.8f, W - 0.05f, prm.spacing(), Particles.SAND, 5);
        Scene s = new Scene("sandwater", "Water surge hits a sand bank", world, p, prm, 3f);
        float bankStart = L - 2.4f * scale;
        s.metric("sandMovedFrac", (sc, q) -> {
            int moved = 0, n = 0;
            for (int i = 0; i < q.count; i++) {
                if (q.mat[i] != Particles.SAND) continue;
                n++;
                if (q.x[i] < bankStart - 0.1f) moved++;
            }
            return n == 0 ? 0 : (double) moved / n;
        });
        s.metric("sandTopY", (sc, q) -> percentileY(q, Particles.SAND, 0.99));
        return s;
    }

    // ----------------------------------------------------------------- helpers

    static double percentileY(Particles q, byte mat, double pct) {
        float[] ys = new float[q.count];
        int n = 0;
        for (int i = 0; i < q.count; i++) if (q.mat[i] == mat) ys[n++] = q.y[i];
        if (n == 0) return 0;
        java.util.Arrays.sort(ys, 0, n);
        return ys[Math.min(n - 1, (int) (pct * n))];
    }

    /**
     * Repose angle of a pile centred at (cx, cz): fits the slope of surface height against radius over
     * the middle of the pile's flank (25% to 75% of its radius), from the highest particle in each ring.
     */
    static double reposeAngle(Particles q, float cx, float cz) {
        int rings = 40;
        float maxR = 0;
        for (int i = 0; i < q.count; i++) {
            float dx = q.x[i] - cx, dz = q.z[i] - cz;
            maxR = Math.max(maxR, (float) Math.sqrt(dx * dx + dz * dz));
        }
        if (maxR <= 0) return 0;
        float[] top = new float[rings];
        for (int i = 0; i < q.count; i++) {
            float dx = q.x[i] - cx, dz = q.z[i] - cz;
            int r = (int) (Math.sqrt(dx * dx + dz * dz) / maxR * (rings - 1));
            top[r] = Math.max(top[r], q.y[i]);
        }
        // radius of the pile's edge: last ring still above one particle layer
        int edge = rings - 1;
        while (edge > 0 && top[edge] < 0.15f) edge--;
        int a = edge / 4, b = (3 * edge) / 4;
        if (b - a < 2) return 0;
        // least-squares slope of top height against radius
        double sx = 0, sy = 0, sxx = 0, sxy = 0; int n = 0;
        for (int r = a; r <= b; r++) {
            double rad = (r + 0.5) / (rings - 1) * maxR;
            sx += rad; sy += top[r]; sxx += rad * rad; sxy += rad * top[r]; n++;
        }
        double slope = (n * sxy - sx * sy) / (n * sxx - sx * sx);
        return Math.toDegrees(Math.atan(Math.abs(slope)));
    }

    public static Function<Float, Scene> factory(String name) { return sc -> create(name, sc); }
}
