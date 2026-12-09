package gfp.tier;

import gfp.sdf.SdfFn;
import gfp.sdf.SdfGrid;
import gfp.sim.ActiveSolver;
import gfp.sim.Particles;
import gfp.sim.SimParams;

import java.util.Arrays;

/**
 * The resting tier for sand (docs/tiers.md, section 2).
 *
 * Settle: a sand particle that has been slower than the sleep velocity for {@link #restTime} seconds and is
 * buried (another grain sits above it) leaves the active set. Its exact position goes into a record and a
 * sphere of the particle radius goes into the world SDF's sand layer. Grains on the free surface stay as
 * sleeping particles, so whatever lands on the pile touches exact particle geometry, and the SDF only has to
 * be solid underneath that shell.
 *
 * Wake: a moving particle wakes every settled grain it could reach this frame; a dig removes the grains
 * inside it (counted as dug) and wakes those within {@link #digMargin} of it. A woken grain comes back at its
 * recorded position with zero velocity, so it fits its neighbours exactly and nothing pops.
 *
 * Mass is exact: every grain is in exactly one of active, settled or dug, and {@link #check} verifies it.
 */
public final class RestingTier {
    private final SdfGrid grid;
    private final SimParams prm;
    private final float s, radius;
    /**
     * Radius of a settled grain's sphere in the SDF. A little over the particle radius: the union of spheres is
     * softer in the hollows between grains than the grains were, and a bed that is too soft lets woken grains
     * drop into it (motion that wakes their neighbours), while one slightly too firm is corrected by the
     * solver's pre-stabilisation, which moves positions without adding velocity.
     */
    private final float bedRadius;

    /**
     * Seconds a grain must be slow before it settles. 1 s settled grains of a large pile while the pile as a whole
     * was still creeping; the creep then woke them in waves (11k and 46k grain piles). 2 s waits for the creep.
     */
    public float restTime = Float.parseFloat(System.getProperty("gfp.restTime", "2.0"));
    /** A particle faster than this wakes settled grains it can reach (hysteresis over the sleep velocity). */
    public float wakeSpeed;
    /** Settled grains this close to a dig are woken. */
    public float digMargin;
    /**
     * Moving water wakes settled sand only above this speed: a sand bed under slow water stays put. Roughly the
     * erosion threshold of fine sand on the Hjulstrom curve (0.2 to 0.3 m/s, from memory; to be tuned).
     */
    public float waterWakeSpeed = 0.3f;
    /** If true, a dig removes the settled grains inside it (counted as dug); if false they wake, like active grains. */
    public boolean digRemoves = false;

    // settled record: positions, with free slots reused
    private float[] rx = new float[1024], ry = new float[1024], rz = new float[1024];
    private boolean[] alive = new boolean[1024];
    private int recCount, settled;
    private int[] free = new int[64];
    private int freeCount;
    private final PointHash recHash;
    private final PointHash activeHash;

    // pending work from dig events (edits happen between frames)
    private final java.util.List<SdfFn> pendingDigs = new java.util.ArrayList<>();

    private long settledTotal, wokenTotal, dugTotal;
    /** Wakes by cause, for tracing: dig, moving sand, moving water. */
    public long wokenDig, wokenSand, wokenWater;
    /** Time per phase (ns, cumulative): hash, digs+motion wake, settle test, settle+wake apply, sand rebuild, recombine, reload. */
    public final long[] phaseNs = new long[7];
    private final int initialSand;
    private final float band;

    public RestingTier(SdfGrid grid, SimParams prm, Particles initial) {
        this.grid = grid; this.prm = prm;
        s = prm.spacing();
        radius = 0.5f * s;
        bedRadius = Float.parseFloat(System.getProperty("gfp.bedRadius", "0.5")) * s;
        // well above the ~0.15 m/s a woken grain picks up settling into the hollows of the bed (the blended
        // sand SDF is a little softer there than the grains were); at 0.1 m/s that set off waves of wakes
        wakeSpeed = 0.3f;
        digMargin = 2f * s;
        // the sand layer must be exact wherever a solver can test contact (f < 4 radius) plus its gradient stencil,
        // or its truncation edge reads as a cliff and kicks particles
        band = 4f * radius + 3f * grid.h;
        recHash = new PointHash(2f * s);
        activeHash = new PointHash(2f * s);
        wokenHash = new PointHash(2f * s);
        initialSand = initial.count(Particles.SAND);
        // a settled grain is a sphere of the particle radius in the SDF; a coarser grid blurs the spheres into
        // bumps and holes that kick the particles resting on them (seen at 10 cm with 5 cm grains)
        if (grid.h > radius * 1.3f)
            throw new IllegalArgumentException("resting tier needs an SDF spacing of at most ~1.3x the particle radius ("
                    + radius + " m); this scene's is " + grid.h + " m");
        grid.addEditListener((shape, carve) -> { if (carve) pendingDigs.add(shape); });
    }

    /** Debug: positions settled (w = 1) and woken (w = 0) in the last update. */
    public final java.util.List<float[]> lastEvents = new java.util.ArrayList<>();

    public int settledCount() { return settled; }
    public long settledTotal() { return settledTotal; }
    public long wokenTotal() { return wokenTotal; }
    public long dugTotal() { return dugTotal; }

    /** Runs after each solver frame. Returns true if the particle set changed (the solver has been reloaded). */
    public boolean update(ActiveSolver solver, float frameDt) {
        Particles p = solver.particles();
        int n = p.count;
        long t0 = System.nanoTime();
        frame++;
        activeHash.clear();
        for (int i = 0; i < n; i++) activeHash.insert(i, p.x[i], p.y[i], p.z[i]);

        lastEvents.clear();
        boolean[] wake = new boolean[recCount];
        boolean[] byDig = new boolean[recCount];
        int toWake = 0;

        long t1 = System.nanoTime(); phaseNs[0] += t1 - t0;
        // 1. digs: grains inside are removed (dug), grains near the cut wake
        for (SdfFn dig : pendingDigs) {
            for (int r = 0; r < recCount; r++) {
                if (!alive[r]) continue;
                float f = dig.eval(rx[r], ry[r], rz[r]);
                if (f < 0 && digRemoves) { removeRecord(r); dugTotal++; markDirty(rx[r], ry[r], rz[r]); }
                else if (f < digMargin && !wake[r]) { wake[r] = true; byDig[r] = true; toWake++; wokenDig++; }
            }
        }
        pendingDigs.clear();

        // 2. moving particles wake the settled grains they can reach this frame
        float w2 = wakeSpeed * wakeSpeed, ww2 = waterWakeSpeed * waterWakeSpeed;
        int[] cnt = {0};
        float[] gw = new float[3];
        for (int i = 0; i < n; i++) {
            float v2 = p.vx[i] * p.vx[i] + p.vy[i] * p.vy[i] + p.vz[i] * p.vz[i];
            if (v2 < (p.mat[i] == Particles.WATER ? ww2 : w2)) continue;
            float reach = s + (float) Math.sqrt(v2) * frameDt + radius;
            final float xi = p.x[i], yi = p.y[i], zi = p.z[i], reach2 = reach * reach;
            final boolean water = p.mat[i] == Particles.WATER;
            final float vxi = p.vx[i], vyi = p.vy[i], vzi = p.vz[i], vl = (float) Math.sqrt(v2);
            prm.gravityAt(xi, yi, zi, gw);
            float gl = (float) Math.sqrt(gw[0] * gw[0] + gw[1] * gw[1] + gw[2] * gw[2]);
            final float ux = -gw[0] / gl, uy = -gw[1] / gl, uz = -gw[2] / gl;
            recHash.query(xi, yi, zi, reach, r -> {
                if (!alive[r] || wake[r]) return;
                float dx = rx[r] - xi, dy = ry[r] - yi, dz = rz[r] - zi;
                float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 >= reach2) return;
                // only a mover heading into the grain, or one that was holding it up, disturbs it: flow sliding
                // along the surface of a settled bed leaves the grains beneath it settled
                float dl = (float) Math.sqrt(d2);
                float along = dx * vxi + dy * vyi + dz * vzi;
                boolean approaching = along > 0.3f * dl * vl;
                // a mover below the grain and moving away from it was holding it up
                boolean supported = dx * ux + dy * uy + dz * uz > 0.5f * s && along < -0.3f * dl * vl;
                if (approaching || supported) { wake[r] = true; cnt[0]++; if (water) wokenWater++; else wokenSand++; }
            });
        }
        toWake += cnt[0];

        long t2 = System.nanoTime(); phaseNs[1] += t2 - t1;
        // 3. settle: slow, buried sand
        boolean[] settle = new boolean[n];
        int toSettle = 0;
        float[] g = new float[3];
        float near = 1.6f * s, near2 = near * near;
        for (int i = 0; i < n; i++) {
            if (p.mat[i] != Particles.SAND || p.rest[i] < restTime) continue;
            // test a grain when it first reaches the rest time; after that (surface grains, which never settle)
            // only about once a second, spread over frames, so a still surface costs almost nothing
            boolean justRested = p.rest[i] < restTime + frameDt * 1.5f;
            if (!justRested && ((i + frame) & 63) != 0) continue;
            prm.gravityAt(p.x[i], p.y[i], p.z[i], g);
            float gl = (float) Math.sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
            final float ux = -g[0] / gl, uy = -g[1] / gl, uz = -g[2] / gl;
            final float xi = p.x[i], yi = p.y[i], zi = p.z[i];
            final int self = i;
            boolean[] covered = {false};
            // a grain counts as buried when another sits above it, within 45 degrees of up
            // and every active neighbour is asleep too: settling a grain inside a bed that still creeps freezes
            // it, the creeping neighbours then run into it and wake it, and on a 46k pile that cascaded
            boolean[] calm = {true};
            final float calmRest = prm.pbdSleepTime;
            activeHash.query(xi, yi, zi, near, j -> {
                if (!calm[0] || j == self) return;
                float ex = p.x[j] - xi, ey = p.y[j] - yi, ez = p.z[j] - zi;
                if (ex * ex + ey * ey + ez * ez >= near2) return;
                if (p.rest[j] < calmRest) { calm[0] = false; return; }
                covered[0] |= above(ex, ey, ez, ux, uy, uz, near2);
            });
            if (!calm[0]) continue;
            if (!covered[0]) recHash.query(xi, yi, zi, near, r -> {
                if (covered[0] || !alive[r]) return;
                covered[0] |= above(rx[r] - xi, ry[r] - yi, rz[r] - zi, ux, uy, uz, near2);
            });
            if (covered[0]) { settle[i] = true; toSettle++; }
        }

        long t3 = System.nanoTime(); phaseNs[2] += t3 - t2;
        if (toWake == 0 && toSettle == 0 && dirty.isEmpty()) return false;

        // apply: settled particles leave (swap-remove), woken grains come back
        float minX = Float.MAX_VALUE, minY = minX, minZ = minX, maxX = -minX, maxY = -minX, maxZ = -minX;
        for (int i = n - 1; i >= 0; i--) {
            if (!settle[i]) continue;
            addRecord(p.x[i], p.y[i], p.z[i]);
            lastEvents.add(new float[]{p.x[i], p.y[i], p.z[i], 1});
            depositSphere(p.x[i], p.y[i], p.z[i]);
            minX = Math.min(minX, p.x[i]); minY = Math.min(minY, p.y[i]); minZ = Math.min(minZ, p.z[i]);
            maxX = Math.max(maxX, p.x[i]); maxY = Math.max(maxY, p.y[i]); maxZ = Math.max(maxZ, p.z[i]);
            p.move(p.count - 1, i);
            p.count--;
            settledTotal++;
        }
        int firstWoken = p.count;
        for (int r = 0; r < wake.length; r++) {
            if (!wake[r] || !alive[r]) continue;
            int i = p.add(rx[r], ry[r], rz[r], Particles.SAND);
            lastEvents.add(new float[]{rx[r], ry[r], rz[r], 0});
            // Settling window (docs/tiers.md): a grain woken by nearby motion comes back asleep, as a still
            // obstacle that the solver wakes only if a moving neighbour touches it. Waking it fully let the small
            // overlaps of a packed bed turn into velocity, which woke its neighbours in turn (cascades through
            // a 46k pile on the PC). A dig takes away support, so grains near a dig come back awake.
            p.rest[i] = byDig[r] ? 0 : prm.pbdSleepTime * 1.1f + 0.01f;
            removeRecord(r);
            markDirty(rx[r], ry[r], rz[r]);
            wokenTotal++;
        }
        if (p.count > firstWoken) separateWoken(p, firstWoken);
        long t4 = System.nanoTime(); phaseNs[3] += t4 - t3;
        rebuildDirty();
        long t5 = System.nanoTime(); phaseNs[4] += t5 - t4;
        if (toSettle > 0) {
            int i0 = (int) Math.floor((minX - band - grid.ox) / grid.h), i1 = (int) Math.ceil((maxX + band - grid.ox) / grid.h);
            int j0 = (int) Math.floor((minY - band - grid.oy) / grid.h), j1 = (int) Math.ceil((maxY + band - grid.oy) / grid.h);
            int k0 = (int) Math.floor((minZ - band - grid.oz) / grid.h), k1 = (int) Math.ceil((maxZ + band - grid.oz) / grid.h);
            grid.recombine(i0, j0, k0, i1, j1, k1);
        }
        grid.touch();
        long t6 = System.nanoTime(); phaseNs[5] += t6 - t5;
        solver.reload();
        phaseNs[6] += System.nanoTime() - t6;
        return true;
    }

    private final PointHash wokenHash;
    private int frame;

    /**
     * Settling window, positional part: an active grain may have sunk slightly into the settled bed (the bed is a
     * blended SDF, softer in the hollows between grains than the grains were). When a settled grain comes back,
     * push such neighbours out of it by moving their positions only, so the overlap does not become velocity.
     */
    private void separateWoken(Particles p, int first) {
        wokenHash.clear();
        for (int i = first; i < p.count; i++) wokenHash.insert(i, p.x[i], p.y[i], p.z[i]);
        final float s2 = s * s;
        for (int pass = 0; pass < 2; pass++) {
            for (int i = 0; i < first; i++) {
                if (p.mat[i] != Particles.SAND && p.mat[i] != Particles.WATER) continue;
                final int self = i;
                final float rest = p.mat[i] == Particles.SAND ? s : 0.9f * s, rest2 = rest * rest;
                float[] push = new float[3];
                wokenHash.query(p.x[i], p.y[i], p.z[i], rest, j -> {
                    float dx = p.x[self] - p.x[j], dy = p.y[self] - p.y[j], dz = p.z[self] - p.z[j];
                    float d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 >= rest2 || d2 < 1e-12f) return;
                    float d = (float) Math.sqrt(d2), k = (rest - d) / d;
                    push[0] += k * dx; push[1] += k * dy; push[2] += k * dz;
                });
                p.x[i] += push[0]; p.y[i] += push[1]; p.z[i] += push[2];
            }
        }
    }

    private static boolean above(float dx, float dy, float dz, float ux, float uy, float uz, float near2) {
        float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 >= near2 || d2 < 1e-12f) return false;
        float up = dx * ux + dy * uy + dz * uz;
        return up > 0 && up * up >= 0.5f * d2;
    }

    private void addRecord(float x, float y, float z) {
        int r;
        if (freeCount > 0) r = free[--freeCount];
        else {
            if (recCount == rx.length) {
                int cap = rx.length * 2;
                rx = Arrays.copyOf(rx, cap); ry = Arrays.copyOf(ry, cap); rz = Arrays.copyOf(rz, cap);
                alive = Arrays.copyOf(alive, cap);
            }
            r = recCount++;
        }
        rx[r] = x; ry[r] = y; rz[r] = z; alive[r] = true;
        recHash.insert(r, x, y, z);
        settled++;
    }

    private void removeRecord(int r) {
        alive[r] = false;
        recHash.remove(r, rx[r], ry[r], rz[r]);
        if (freeCount == free.length) free = Arrays.copyOf(free, free.length * 2);
        free[freeCount++] = r;
        settled--;
    }

    /** sand = min(sand, |x - c| - radius) within the band around the grain. */
    private void depositSphere(float cx, float cy, float cz) {
        int i0 = (int) Math.floor((cx - band - grid.ox) / grid.h), i1 = (int) Math.ceil((cx + band - grid.ox) / grid.h);
        int j0 = (int) Math.floor((cy - band - grid.oy) / grid.h), j1 = (int) Math.ceil((cy + band - grid.oy) / grid.h);
        int k0 = (int) Math.floor((cz - band - grid.oz) / grid.h), k1 = (int) Math.ceil((cz + band - grid.oz) / grid.h);
        for (int k = Math.max(k0, 0); k <= Math.min(k1, grid.nz - 1); k++)
            for (int j = Math.max(j0, 0); j <= Math.min(j1, grid.ny - 1); j++)
                for (int i = Math.max(i0, 0); i <= Math.min(i1, grid.nx - 1); i++) {
                    float x = grid.ox + i * grid.h - cx, y = grid.oy + j * grid.h - cy, z = grid.oz + k * grid.h - cz;
                    float v = (float) Math.sqrt(x * x + y * y + z * z) - bedRadius;
                    if (v > band) continue;
                    int id = grid.idx(i, j, k);
                    if (v < grid.sand[id]) grid.sand[id] = v;
                }
    }

    private final java.util.BitSet dirty = new java.util.BitSet();

    /** Marks the sand-layer samples around a removed grain for recomputation. */
    private void markDirty(float cx, float cy, float cz) {
        int i0 = Math.max((int) Math.floor((cx - band - grid.ox) / grid.h), 0), i1 = Math.min((int) Math.ceil((cx + band - grid.ox) / grid.h), grid.nx - 1);
        int j0 = Math.max((int) Math.floor((cy - band - grid.oy) / grid.h), 0), j1 = Math.min((int) Math.ceil((cy + band - grid.oy) / grid.h), grid.ny - 1);
        int k0 = Math.max((int) Math.floor((cz - band - grid.oz) / grid.h), 0), k1 = Math.min((int) Math.ceil((cz + band - grid.oz) / grid.h), grid.nz - 1);
        for (int k = k0; k <= k1; k++)
            for (int j = j0; j <= j1; j++) {
                int b = grid.idx(0, j, k);
                dirty.set(b + i0, b + i1 + 1);
            }
    }

    /**
     * Recomputes every marked sample from the grains still recorded, then recombines it with the rock. Works in
     * blocks of 4^3 samples so one hash query serves 64 samples.
     */
    private void rebuildDirty() {
        final int B = 4;
        int bx = (grid.nx + B - 1) / B, by = (grid.ny + B - 1) / B;
        java.util.BitSet doneBlocks = new java.util.BitSet();
        int nxy = grid.nx * grid.ny;
        float half = 0.5f * B * grid.h * 1.7321f;   // half diagonal of a block
        int[] cand = new int[256];
        for (int id = dirty.nextSetBit(0); id >= 0; id = dirty.nextSetBit(id + 1)) {
            int k = id / nxy, rem = id - k * nxy, j = rem / grid.nx, i = rem - j * grid.nx;
            int bi = i / B, bj = j / B, bk = k / B, blk = bi + bx * (bj + by * bk);
            if (doneBlocks.get(blk)) continue;
            doneBlocks.set(blk);
            int i0 = bi * B, j0 = bj * B, k0 = bk * B;
            int i1 = Math.min(i0 + B, grid.nx) - 1, j1 = Math.min(j0 + B, grid.ny) - 1, k1 = Math.min(k0 + B, grid.nz) - 1;
            float cx = grid.ox + (i0 + i1) * 0.5f * grid.h, cy = grid.oy + (j0 + j1) * 0.5f * grid.h, cz = grid.oz + (k0 + k1) * 0.5f * grid.h;
            float reach = band + radius + half, reach2 = reach * reach;
            int[] nc = {0};
            int[][] cref = {cand};
            recHash.query(cx, cy, cz, reach, r -> {
                float dx = rx[r] - cx, dy = ry[r] - cy, dz = rz[r] - cz;
                if (dx * dx + dy * dy + dz * dz >= reach2) return;
                if (nc[0] == cref[0].length) cref[0] = Arrays.copyOf(cref[0], nc[0] * 2);
                cref[0][nc[0]++] = r;
            });
            cand = cref[0];
            int n = nc[0];
            for (int kk = k0; kk <= k1; kk++)
                for (int jj = j0; jj <= j1; jj++)
                    for (int ii = i0; ii <= i1; ii++) {
                        int q = grid.idx(ii, jj, kk);
                        if (!dirty.get(q)) continue;
                        float x = grid.ox + ii * grid.h, y = grid.oy + jj * grid.h, z = grid.oz + kk * grid.h;
                        float best2 = Float.MAX_VALUE;
                        for (int c = 0; c < n; c++) {
                            int r = cand[c];
                            float dx = x - rx[r], dy = y - ry[r], dz = z - rz[r];
                            float d2 = dx * dx + dy * dy + dz * dz;
                            if (d2 < best2) best2 = d2;
                        }
                        float v = best2 == Float.MAX_VALUE ? SdfGrid.NONE : (float) Math.sqrt(best2) - bedRadius;
                        if (v > band) v = SdfGrid.NONE;
                        grid.sand[q] = v;
                        grid.d[q] = Math.min(grid.rock[q], v);
                    }
            grid.markChanged(i0, j0, k0, i1, j1, k1);
        }
        dirty.clear();
    }

    /** Active + settled + dug sand must equal the sand the scene started with. Returns the difference. */
    public long check(Particles active) {
        return active.count(Particles.SAND) + settled + dugTotal - initialSand;
    }

    /** The active particles plus the settled grains as sand particles, for measurements and drawing. */
    public Particles merged(Particles active) {
        Particles m = active.copy();
        for (int r = 0; r < recCount; r++) if (alive[r]) m.add(rx[r], ry[r], rz[r], Particles.SAND);
        return m;
    }
}
