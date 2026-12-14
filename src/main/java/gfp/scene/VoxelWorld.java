package gfp.scene;

import gfp.sdf.SdfFn;
import gfp.sdf.Shape;
import gfp.sim.Particles;
import gfp.sim.RigidBody;
import gfp.sim.SimParams;
import gfp.world.BrickSdf;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Random;

/**
 * The voxel-world test bench: a 102.4 m live zone on the surface of a planet, stored as engine-like bricks
 * ({@link BrickSdf}: 32-cell bricks of fp16 at 10 cm, narrow band, material channel), with radial gravity and a
 * station for each feature the game needs. docs/testbench.md explains the layout and what each station checks.
 *
 * Positions are world metres with the zone from (0, 0, 0) to (102.4, 102.4, 102.4); the plain lies at y ≈ 30 at
 * the zone centre and curves down with the planet (radius 11 km, or -Dgfp.planetRadius). Shapes are written in
 * local (x, u, z) coordinates, where u is the height above the plain measured from the planet centre, so "up" is
 * always against gravity.
 *
 * Scene names: {@code voxel} (all stations) or {@code voxel-a+b} for some of: lake, falls, waves, rain, sand, bodies.
 */
final class VoxelWorld {
    static final float H = 0.1f;            // field spacing; the engine's finest level is 6.25 cm
    static final int BRICKS = 32;           // 32 x 3.2 m = 102.4 m
    static final float ZONE = BRICKS * BrickSdf.CELLS * H;
    static final float BASE_Y = 30f;
    static final float DURATION = 20f;
    static final List<String> STATIONS = List.of("lake", "falls", "waves", "rain", "sand", "bodies");

    final double R, cx, cy, cz;

    private VoxelWorld(double radius) {
        R = radius; cx = ZONE / 2; cz = ZONE / 2; cy = BASE_Y - radius;
    }

    /** Height above the plain (m), measured from the planet centre. */
    float up(float x, float y, float z) {
        double dx = x - cx, dy = y - cy, dz = z - cz;
        return (float) (Math.sqrt(dx * dx + dy * dy + dz * dz) - R);
    }

    /** World y of the point at local (x, u, z). */
    float worldY(float x, float u, float z) {
        double dx = x - cx, dz = z - cz, r = R + u;
        return (float) (cy + Math.sqrt(r * r - dx * dx - dz * dz));
    }

    // ------------------------------------------------------------------ the terrain, in (x, u, z)

    static float box(float x, float u, float z, float bx, float bu, float bz, float hx, float hu, float hz) {
        float qx = Math.abs(x - bx) - hx, qy = Math.abs(u - bu) - hu, qz = Math.abs(z - bz) - hz;
        float ox = Math.max(qx, 0), oy = Math.max(qy, 0), oz = Math.max(qz, 0);
        return (float) Math.sqrt(ox * ox + oy * oy + oz * oz) + Math.min(Math.max(qx, Math.max(qy, qz)), 0);
    }

    static float roundBox(float x, float u, float z, float bx, float bu, float bz, float hx, float hu, float hz, float r) {
        return box(x, u, z, bx, bu, bz, hx - r, hu - r, hz - r) - r;
    }

    static float cylinder(float x, float u, float z, float px, float pz, float r, float u0, float u1) {
        float dr = (float) Math.hypot(x - px, z - pz) - r;
        float du = Math.abs(u - (u0 + u1) / 2) - (u1 - u0) / 2;
        float ox = Math.max(dr, 0), oy = Math.max(du, 0);
        return Math.min(Math.max(dr, du), 0) + (float) Math.sqrt(ox * ox + oy * oy);
    }

    static float smoothstep(float e0, float e1, float v) {
        float t = Math.max(0, Math.min(1, (v - e0) / (e1 - e0)));
        return t * t * (3 - 2 * t);
    }

    // stations (local coordinates)
    static final float LAKE_X = 18, LAKE_Z = 16, LAKE_FLOOR = 8.6f, LAKE_LEVEL = 9.8f, CAVE_TOP = 7.6f, CAVE_BOTTOM = 5f;
    static final float FALLS_Z = 7.5f, POOL_X = 48, POOL_FLOOR = -1.5f, POOL_LEVEL = -0.45f, DAM_X = 58;
    static final float COVE_Z = 74, COVE_LEVEL = -1.2f, PADDLE_X = 89f;
    static final float BOWL_X = 77, BOWL_Z = 33;
    static final float SAND_X = 17, SAND_Z = 70;
    static final float HARBOUR_X = 35, HARBOUR_Z = 53, HARBOUR_FLOOR = -1.4f, HARBOUR_LEVEL = -0.2f;

    static float fallsFloor(float x) { return 9.2f - 0.2f * (x - 26) / 18; }
    static float riverFloor(float x) { return -0.6f - 0.5f * (x - 51) / 51; }
    static float coveFloor(float x) { return Math.max(-2.2f, -2.2f + (84 - x) * (2.5f / 22)); }
    static float bowlFloor(float r) { return -0.5f + 4.5f * (r / 14) * (r / 14); }

    static float terrain(float x, float u, float z) {
        float g = u * 0.95f;                                                          // the plain
        g = Math.min(g, roundBox(x, u, z, 24, 0, 22, 20, 10, 18, 0.5f));              // plateau, top at u = 10
        float r = (float) Math.hypot(x - BOWL_X, z - BOWL_Z);
        g = Math.min(g, (u - 4f * smoothstep(19, 14.5f, r)) * 0.6f);                 // hill around the catchment
        // the lake on the plateau, and the sealed cave under it (1 m of rock between)
        g = Math.max(g, -box(x, u, z, LAKE_X, 10.6f, LAKE_Z, 3, 2, 3));
        g = Math.max(g, -roundBox(x, u, z, LAKE_X, (CAVE_TOP + CAVE_BOTTOM) / 2, LAKE_Z, 6, (CAVE_TOP - CAVE_BOTTOM) / 2, 6, 0.3f));
        // a tunnel cave open to the plain in the plateau's east face
        g = Math.max(g, -roundBox(x, u, z, 39, 1.6f, 34.25f, 7, 1.3f, 1.25f, 0.4f));
        // the falls: a channel across the plateau to its east edge, a plunge pool below, a river to the zone edge
        g = Math.max(g, -Math.max(box(x, u, z, 35.5f, 11, FALLS_Z, 9.5f, 3, 1), fallsFloor(x) - u));
        g = Math.max(g, -box(x, u, z, POOL_X, 0.25f, FALLS_Z, 2.5f, 1.75f, 2.5f));
        g = Math.max(g, -Math.max(box(x, u, z, 77, 1, FALLS_Z, 26.5f, 2.5f, 1), riverFloor(x) - u));
        // the catchment: a bowl in the hill with a pond at the bottom
        g = Math.max(g, -Math.max(Math.max((bowlFloor(r) - u) * 0.8f, r - 14.5f), u - 6));
        g = Math.max(g, -cylinder(x, u, z, BOWL_X, BOWL_Z, 2.5f, -1.5f, 0.5f));
        // the wave cove: a 4 m inlet with a deep end and a beach
        g = Math.max(g, -Math.max(box(x, u, z, 75.25f, 0.5f, COVE_Z, 15.25f, 3.5f, 2), (coveFloor(x) - u) * 0.99f));
        // the harbour pool for floating bodies
        g = Math.max(g, -box(x, u, z, HARBOUR_X, 0.3f, HARBOUR_Z, 3, 1.7f, 3));
        return g;
    }

    SdfFn field() { return (x, y, z) -> terrain(x, up(x, y, z), z); }

    /** A shape given in local coordinates, with a world bound for the brick edit. */
    Shape local(SdfFn localFn, float x0, float u0, float z0, float x1, float u1, float z1) {
        float y0 = Math.min(worldY(x0, u0, z0), Math.min(worldY(x1, u0, z1), Math.min(worldY(x0, u0, z1), worldY(x1, u0, z0)))) - 0.05f;
        float y1 = Math.max(worldY((x0 + x1) / 2, u1, (z0 + z1) / 2), worldY(x0, u1, z0)) + 0.05f;
        return new Shape((x, y, z) -> localFn.eval(x, up(x, y, z), z), x0, y0, z0, x1, y1, z1);
    }

    // ------------------------------------------------------------------ scene

    static Scene create(String name, float scale) {
        List<String> chosen = name.equals("voxel") ? STATIONS : Arrays.asList(name.substring("voxel-".length()).split("\\+"));
        for (String c : chosen) if (!STATIONS.contains(c)) throw new IllegalArgumentException("unknown station " + c + ", expected " + STATIONS);
        VoxelWorld v = new VoxelWorld(Double.parseDouble(System.getProperty("gfp.planetRadius", "11000")));
        return v.build(name, chosen);
    }

    private final Random rnd = new Random(11);

    Scene build(String name, List<String> chosen) {
        long t0 = System.nanoTime();
        BrickSdf world = BrickSdf.bake(0, 0, 0, H, BRICKS, BRICKS, BRICKS, 0.5f, 1.5f, field(),
                (x, y, z, f) -> f > -0.6f && up(x, y, z) < 1.5f ? BrickSdf.SOIL : BrickSdf.ROCK);
        System.err.printf(Locale.ROOT, "  voxel world: %d of %d bricks hold data (%.0f MB), baked in %.1f s%n",
                world.dataBricks(), world.brickCount(), world.bytes() / 1e6, (System.nanoTime() - t0) / 1e9);
        SimParams prm = new SimParams();
        prm.radialGravity = true;
        // 8 substeps, not the 4 of the small scenes: at 4, waves from the paddle lose most of their height within 4 m
        // (run 10); compression alone did not show it
        prm.pbdSubsteps = Integer.getInteger("gfp.substeps", 8);
        prm.centerX = (float) cx; prm.centerY = (float) cy; prm.centerZ = (float) cz;
        Particles p = new Particles(1 << 16);
        Scene s = new Scene(name, "Voxel-world bench: " + String.join(", ", chosen), world, p, prm, DURATION);
        float sp = prm.spacing();

        if (chosen.contains("lake")) {
            fill(p, LAKE_X - 3, LAKE_FLOOR, LAKE_Z - 3, LAKE_X + 3, LAKE_LEVEL, LAKE_Z + 3, sp, Particles.WATER, null);
            Scene.Metric inCave = (sc, q) -> count(q, Particles.WATER, (x, u, z) -> u < CAVE_TOP + 0.05f && Math.abs(x - LAKE_X) < 6.2f && Math.abs(z - LAKE_Z) < 6.2f);
            s.probe(5.9f, "lake.caveWaterBeforeDig", inCave);
            s.event(6f, "lake: dig a shaft from the lake floor into the sealed cave", () ->
                    world.carve(local((x, u, z) -> cylinder(x, u, z, LAKE_X, LAKE_Z, 0.4f, CAVE_TOP - 0.3f, LAKE_FLOOR + 0.2f),
                            LAKE_X - 0.5f, CAVE_TOP - 0.4f, LAKE_Z - 0.5f, LAKE_X + 0.5f, LAKE_FLOOR + 0.3f, LAKE_Z + 0.5f)));
            s.metric("lake.caveWaterEnd", inCave);
            s.view("lake and cave", LAKE_X, BASE_Y + 8, LAKE_Z, 22);
        }
        if (chosen.contains("falls")) {
            fill(p, POOL_X - 2.5f, POOL_FLOOR, FALLS_Z - 2.5f, POOL_X + 2.5f, POOL_LEVEL, FALLS_Z + 2.5f, sp, Particles.WATER, null);
            // a spring at the head of the channel: a sheet 1.8 m wide and 0.2 m deep at 1.2 m/s (0.43 m³/s)
            s.source(spring(38f, FALLS_Z, 1.8f, 0.2f, 1.2f, sp));
            s.event(14f, "falls: build a dam across the river", () ->
                    world.build(local((x, u, z) -> box(x, u, z, DAM_X, -0.2f, FALLS_Z, 0.25f, 0.9f, 1.3f),
                            DAM_X - 0.3f, -1.2f, FALLS_Z - 1.4f, DAM_X + 0.3f, 0.8f, FALLS_Z + 1.4f), BrickSdf.BUILT));
            s.monitor("falls.riverPeakUpstreamOfDam", (sc, q) -> maxUp(q, (x, u, z) -> x > DAM_X - 6 && x < DAM_X - 0.3f && Math.abs(z - FALLS_Z) < 1.1f) - riverFloor(DAM_X - 3));
            s.metric("falls.waterInPool", (sc, q) -> count(q, Particles.WATER, (x, u, z) -> Math.abs(x - POOL_X) < 2.6f && Math.abs(z - FALLS_Z) < 2.6f && u < 0.5f));
            s.view("waterfall", 44, BASE_Y + 5, FALLS_Z + 2, 24);
        }
        if (chosen.contains("waves")) {
            fill(p, 74, -2.2f, COVE_Z - 2, PADDLE_X - 0.4f, COVE_LEVEL, COVE_Z + 2, sp, Particles.WATER, (x, u, z) -> u > coveFloor(x) + sp * 0.5f);
            // a piston wave maker: amplitude ramps up over 2 s to 0.3 m, period 2 s
            // it spans the cove with a gap at the walls and floor smaller than a water particle, so water cannot leak past
            float pu = -1.25f, pxw = PADDLE_X;
            paddle[0] = p.bodies.size();
            p.addBox(PADDLE_X, worldY(PADDLE_X, pu, COVE_Z), COVE_Z, 0.15f, 0.95f, 1.95f, sp, 1000, (t, o) -> {
                float a = 0.3f * Math.min(1, t / 2f);
                float x = pxw + a * (float) Math.sin(2 * Math.PI * t / 2.0);
                o[0] = x; o[1] = worldY(x, pu, COVE_Z); o[2] = COVE_Z; o[3] = 0; o[4] = 0; o[5] = 0; o[6] = 1;
            });
            // particle centres sit half a spacing below the surface, so still water reads -0.05 here
            s.monitor("waves.runupAboveStill", (sc, q) -> maxUp(q, (x, u, z) -> x < 76 && Math.abs(z - COVE_Z) < 2) + sp / 2 - COVE_LEVEL);
            // wave height as it travels: crests near the paddle, mid-beach, and the run-up past the still shoreline (75.2)
            s.monitor("waves.crestNearPaddle", (sc, q) -> maxUp(q, (x, u, z) -> x > 84 && x < PADDLE_X - 1 && Math.abs(z - COVE_Z) < 2) + sp / 2 - COVE_LEVEL);
            s.monitor("waves.crestMidBeach", (sc, q) -> maxUp(q, (x, u, z) -> x > 77 && x < 81 && Math.abs(z - COVE_Z) < 2) + sp / 2 - COVE_LEVEL);
            if (Boolean.getBoolean("gfp.waveTrace")) s.monitor("waves.trace", (sc, q) -> {
                float[] top = new float[16]; java.util.Arrays.fill(top, -9);
                for (int i = 0; i < q.count; i++) {
                    if (q.mat[i] != Particles.WATER) continue;
                    int b = (int) (q.x[i] - 74);
                    if (b >= 0 && b < 16) top[b] = Math.max(top[b], up(q.x[i], q.y[i], q.z[i]) + sp / 2 - COVE_LEVEL);
                }
                StringBuilder sb = new StringBuilder("  wave crest by metre from x=74:");
                for (float v : top) sb.append(String.format(Locale.ROOT, " %5.2f", v));
                System.err.println(sb);
                return 0;
            });
            s.monitor("waves.paddleTravel", (sc, q) -> q.bodies.get(paddle[0]).cx - PADDLE_X);
            s.view("wave cove", 80, BASE_Y, COVE_Z, 22);
        }
        if (chosen.contains("rain")) {
            float mmPerHour = Float.parseFloat(System.getProperty("gfp.rain", "2000"));
            s.source(rain(BOWL_X, BOWL_Z, 12, 8, mmPerHour, sp));
            s.metric("rain.inPondFrac", (sc, q) -> sc.emittedWater == 0 ? 0 :
                    count(q, Particles.WATER, (x, u, z) -> Math.hypot(x - BOWL_X, z - BOWL_Z) < 2.6f && u < 0.6f) / (double) Math.max(1, emittedRain[0]));
            s.metric("rain.emitted", (sc, q) -> emittedRain[0]);
            s.view("rain catchment", BOWL_X, BASE_Y + 2, BOWL_Z, 34);
        }
        if (chosen.contains("sand")) {
            fill(p, SAND_X - 2.5f, 0.02f, SAND_Z - 2.5f, SAND_X + 2.5f, 1.0f, SAND_Z + 2.5f, sp, Particles.SAND, null);
            p.addBox(SAND_X - 1, worldY(SAND_X - 1, 2.6f, SAND_Z - 1), SAND_Z - 1, 0.25f, 0.25f, 0.25f, sp, 1500, null);
            s.event(6f, "sand: dig a pit under the east edge of the pile", () ->
                    world.carve(local((x, u, z) -> box(x, u, z, SAND_X + 2.6f, -0.6f, SAND_Z, 1, 1, 2),
                            SAND_X + 1.5f, -1.7f, SAND_Z - 2.1f, SAND_X + 3.7f, 0.5f, SAND_Z + 2.1f)));
            s.metric("sand.inPitFrac", (sc, q) -> count(q, Particles.SAND, (x, u, z) -> u < -0.05f && Math.abs(x - SAND_X - 2.6f) < 1 && Math.abs(z - SAND_Z) < 2)
                    / (double) Math.max(1, q.count(Particles.SAND)));
            s.view("sand pile and dig", SAND_X, BASE_Y, SAND_Z, 14);
        }
        if (chosen.contains("bodies")) {
            fill(p, HARBOUR_X - 3, HARBOUR_FLOOR, HARBOUR_Z - 3, HARBOUR_X + 3, HARBOUR_LEVEL, HARBOUR_Z + 3, sp, Particles.WATER, null);
            float top = HARBOUR_LEVEL + 0.05f;
            RigidBody c5 = p.addBox(HARBOUR_X - 1.2f, worldY(HARBOUR_X - 1.2f, top + 0.3f, HARBOUR_Z - 1.2f), HARBOUR_Z - 1.2f, 0.3f, 0.3f, 0.3f, sp, 500, null);
            RigidBody c8 = p.addBox(HARBOUR_X + 1.2f, worldY(HARBOUR_X + 1.2f, top + 0.3f, HARBOUR_Z - 1.2f), HARBOUR_Z - 1.2f, 0.3f, 0.3f, 0.3f, sp, 800, null);
            p.addBox(HARBOUR_X, worldY(HARBOUR_X, top + 0.2f, HARBOUR_Z + 1.4f), HARBOUR_Z + 1.4f, 0.8f, 0.2f, 0.2f, sp, 700, null);
            RigidBody stone = p.addBall(HARBOUR_X + 1.2f, worldY(HARBOUR_X + 1.2f, 2.5f, HARBOUR_Z + 0.2f), HARBOUR_Z + 0.2f, 0.35f, sp, 2600);
            Scene.Metric surface = (sc, q) -> percentileUp(q, (x, u, z) -> Math.abs(x - HARBOUR_X) < 2.9f && Math.abs(z - HARBOUR_Z) < 2.9f, 0.995) + sp / 2;
            s.metric("bodies.draft500", (sc, q) -> surface.measure(sc, q) - (up(c5.cx, c5.cy, c5.cz) - 0.3f));
            s.metric("bodies.draft800", (sc, q) -> surface.measure(sc, q) - (up(c8.cx, c8.cy, c8.cz) - 0.3f));
            s.metric("bodies.stoneAboveFloor", (sc, q) -> up(stone.cx, stone.cy, stone.cz) - 0.35f - HARBOUR_FLOOR);
            s.view("floating bodies", HARBOUR_X, BASE_Y, HARBOUR_Z, 12);
        }
        // particles leaving the zone, or going over its edge in the river, go to the far field
        s.sink((x, y, z) -> x < 0.3f || z < 0.3f || x > ZONE - 1.2f || z > ZONE - 0.3f || up(x, y, z) < -20);
        s.metric("water", (sc, q) -> q.count(Particles.WATER));
        System.err.printf(Locale.ROOT, "  voxel world: %d particles, %d bodies%n", p.count, p.bodies.size());
        return s;
    }

    private final long[] emittedRain = {0};
    private final int[] paddle = {0};

    interface LocalTest { boolean at(float x, float u, float z); }

    /** Fills a local box with particles on a lattice (sand jittered), skipping solid and points failing {@code keep}. */
    void fill(Particles p, float x0, float u0, float z0, float x1, float u1, float z1, float sp, byte mat, LocalTest keep) {
        float jitter = mat == Particles.SAND ? 0.4f * sp : 0;
        for (float z = z0 + sp / 2; z < z1; z += sp)
            for (float u = u0 + sp / 2; u < u1; u += sp)
                for (float x = x0 + sp / 2; x < x1; x += sp) {
                    float jx = x + (rnd.nextFloat() - 0.5f) * jitter, ju = u + (rnd.nextFloat() - 0.5f) * jitter, jz = z + (rnd.nextFloat() - 0.5f) * jitter;
                    if (terrain(jx, ju, jz) < sp * 0.5f) continue;
                    if (keep != null && !keep.at(jx, ju, jz)) continue;
                    p.add(jx, worldY(jx, ju, jz), jz, mat);
                }
    }

    /** A spring: a sheet of water entering along +x at the channel head, on a lattice that advances with the flow. */
    Scene.Source spring(float x, float zc, float width, float depth, float speed, float sp) {
        float[] travelled = {0};
        return (t, dt, out) -> {
            travelled[0] += speed * dt;
            while (travelled[0] >= sp) {
                travelled[0] -= sp;
                float off = travelled[0];
                float floor = fallsFloor(x);
                for (float u = floor + sp * 0.6f; u < floor + depth; u += sp)
                    for (float z = zc - width / 2 + sp / 2; z < zc + width / 2; z += sp) {
                        float px = x + off;
                        int i = out.add(px, worldY(px, u, z), z, Particles.WATER);
                        out.vx[i] = speed;
                    }
            }
        };
    }

    /** Rain over a disc, as drops of one particle each, falling from height u at 5 m/s. */
    Scene.Source rain(float xc, float zc, float radius, float u, float mmPerHour, float sp) {
        double perParticle = sp * sp * sp;
        double rate = mmPerHour / 1000.0 / 3600.0 * Math.PI * radius * radius;   // m³/s
        double[] owed = {0};
        return (t, dt, out) -> {
            owed[0] += rate * dt / perParticle;
            while (owed[0] >= 1) {
                owed[0] -= 1;
                double a = rnd.nextDouble() * 2 * Math.PI, r = radius * Math.sqrt(rnd.nextDouble());
                float x = (float) (xc + r * Math.cos(a)), z = (float) (zc + r * Math.sin(a));
                float y = worldY(x, u, z);
                int i = out.add(x, y, z, Particles.WATER);
                double dx = x - cx, dy = y - cy, dz = z - cz, l = Math.sqrt(dx * dx + dy * dy + dz * dz);
                out.vx[i] = (float) (-5 * dx / l); out.vy[i] = (float) (-5 * dy / l); out.vz[i] = (float) (-5 * dz / l);
                emittedRain[0]++;
            }
        };
    }

    int count(Particles q, byte mat, LocalTest t) {
        int n = 0;
        for (int i = 0; i < q.count; i++) if (q.mat[i] == mat && t.at(q.x[i], up(q.x[i], q.y[i], q.z[i]), q.z[i])) n++;
        return n;
    }

    float maxUp(Particles q, LocalTest t) {
        float m = -1e9f;
        for (int i = 0; i < q.count; i++) {
            if (q.mat[i] != Particles.WATER) continue;
            float u = up(q.x[i], q.y[i], q.z[i]);
            if (t.at(q.x[i], u, q.z[i])) m = Math.max(m, u);
        }
        return m;
    }

    float percentileUp(Particles q, LocalTest t, double pct) {
        List<Float> us = new ArrayList<>();
        for (int i = 0; i < q.count; i++) {
            if (q.mat[i] != Particles.WATER) continue;
            float u = up(q.x[i], q.y[i], q.z[i]);
            if (t.at(q.x[i], u, q.z[i])) us.add(u);
        }
        if (us.isEmpty()) return 0;
        us.sort(Float::compare);
        return us.get((int) (pct * (us.size() - 1)));
    }
}
