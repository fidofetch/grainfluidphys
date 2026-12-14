package gfp.sdf;

/**
 * Signed distance field of the solid world, sampled on a regular grid.
 * Convention: negative inside solid, positive in open space (air or water).
 *
 * This stands in for the game's SDF world data. Solvers only use {@link #sample} and
 * {@link #gradient}, plus {@link #carve} and {@link #build} for dynamic terrain, so swapping in the
 * game's own SDF later means implementing those calls.
 */
public final class SdfGrid implements Field {
    public final float ox, oy, oz;   // world position of sample (0,0,0)
    public final float h;            // spacing between samples
    public final int nx, ny, nz;
    /** The field the solvers see: min(rock, sand). */
    public final float[] d;
    /** Solid terrain (dig and build edit it). */
    public final float[] rock;
    /** Settled sand written by the resting tier ({@link #NONE} where there is none). Digging carves it too. */
    public final float[] sand;
    public static final float NONE = 1e3f;
    private final java.util.List<EditListener> listeners = new java.util.concurrent.CopyOnWriteArrayList<>();
    @Override public void addEditListener(EditListener l) { listeners.add(l); }
    @Override public float spacing() { return h; }
    @Override public float minX() { return ox; }
    @Override public float minY() { return oy; }
    @Override public float minZ() { return oz; }
    /** Incremented on every edit, so renderers and caches know to refresh. */
    private volatile int version;

    public SdfGrid(float ox, float oy, float oz, float h, int nx, int ny, int nz) {
        this.ox = ox; this.oy = oy; this.oz = oz; this.h = h;
        this.nx = nx; this.ny = ny; this.nz = nz;
        this.d = new float[nx * ny * nz];
        this.rock = new float[nx * ny * nz];
        this.sand = new float[nx * ny * nz];
        java.util.Arrays.fill(sand, NONE);
    }

    /** Builds a grid covering [min, max] at spacing h from an analytic field. */
    public static SdfGrid bake(float minX, float minY, float minZ, float maxX, float maxY, float maxZ, float h, SdfFn fn) {
        int nx = (int) Math.ceil((maxX - minX) / h) + 1;
        int ny = (int) Math.ceil((maxY - minY) / h) + 1;
        int nz = (int) Math.ceil((maxZ - minZ) / h) + 1;
        SdfGrid g = new SdfGrid(minX, minY, minZ, h, nx, ny, nz);
        g.fill(fn);
        return g;
    }

    public void fill(SdfFn fn) {
        for (int k = 0; k < nz; k++)
            for (int j = 0; j < ny; j++)
                for (int i = 0; i < nx; i++)
                    rock[idx(i, j, k)] = fn.eval(ox + i * h, oy + j * h, oz + k * h);
        java.util.Arrays.fill(sand, NONE);
        for (int q = 0; q < d.length; q++) d[q] = rock[q];
        dirtyAll = true;
        version++;
    }

    public int idx(int i, int j, int k) { return i + nx * (j + ny * k); }

    public int version() { return version; }

    public float maxX() { return ox + (nx - 1) * h; }
    public float maxY() { return oy + (ny - 1) * h; }
    public float maxZ() { return oz + (nz - 1) * h; }

    /** Trilinear sample; positions outside the grid clamp to the border. */
    public float sample(float x, float y, float z) {
        float fx = (x - ox) / h, fy = (y - oy) / h, fz = (z - oz) / h;
        fx = Math.max(0, Math.min(fx, nx - 1.0001f));
        fy = Math.max(0, Math.min(fy, ny - 1.0001f));
        fz = Math.max(0, Math.min(fz, nz - 1.0001f));
        int i = (int) fx, j = (int) fy, k = (int) fz;
        float tx = fx - i, ty = fy - j, tz = fz - k;
        int b = idx(i, j, k);
        int sx = 1, sy = nx, sz = nx * ny;
        float c00 = d[b] + (d[b + sx] - d[b]) * tx;
        float c10 = d[b + sy] + (d[b + sy + sx] - d[b + sy]) * tx;
        float c01 = d[b + sz] + (d[b + sz + sx] - d[b + sz]) * tx;
        float c11 = d[b + sz + sy] + (d[b + sz + sy + sx] - d[b + sz + sy]) * tx;
        float c0 = c00 + (c10 - c00) * ty;
        float c1 = c01 + (c11 - c01) * ty;
        return c0 + (c1 - c0) * tz;
    }

    /**
     * Normalised gradient (outward surface normal) by central differences, written into out[0..2].
     * Returns |grad f|. The game's field is not an exact distance (its slope reaches ~23 on cliffs), so a
     * distance estimate near the surface is f / |grad f|, which is what the solvers use to push particles out.
     */
    public float gradient(float x, float y, float z, float[] out) {
        float e = h * 0.5f;
        float gx = sample(x + e, y, z) - sample(x - e, y, z);
        float gy = sample(x, y + e, z) - sample(x, y - e, z);
        float gz = sample(x, y, z + e) - sample(x, y, z - e);
        float n = (float) Math.sqrt(gx * gx + gy * gy + gz * gz);
        if (n < 1e-12f) { out[0] = 0; out[1] = 1; out[2] = 0; return 1f; }
        out[0] = gx / n; out[1] = gy / n; out[2] = gz / n;
        return n / (2 * e);
    }

    /** Removes solid where {@code shape} is negative (digging). Returns the number of samples changed. */
    public int carve(SdfFn shape) {
        return edit(shape, true);
    }

    /** Adds solid where {@code shape} is negative (building). */
    public int build(SdfFn shape) {
        return edit(shape, false);
    }

    private int edit(SdfFn shape, boolean carve) {
        int changed = 0;
        for (int k = 0; k < nz; k++)
            for (int j = 0; j < ny; j++)
                for (int i = 0; i < nx; i++) {
                    int id = idx(i, j, k);
                    float s = shape.eval(ox + i * h, oy + j * h, oz + k * h);
                    if (carve) {
                        rock[id] = Math.max(rock[id], -s);
                        if (sand[id] < NONE) sand[id] = Math.max(sand[id], -s);
                    } else {
                        rock[id] = Math.min(rock[id], s);
                    }
                    float nv = Math.min(rock[id], sand[id]);
                    if (nv != d[id]) { d[id] = nv; changed++; }
                }
        dirtyAll = true;
        version++;
        for (EditListener l : listeners) l.edited(shape, carve);
        return changed;
    }

    /** Recombines d = min(rock, sand) over a box of sample indices (clamped) after the sand layer changed. */
    public void recombine(int i0, int j0, int k0, int i1, int j1, int k1) {
        i0 = Math.max(i0, 0); j0 = Math.max(j0, 0); k0 = Math.max(k0, 0);
        i1 = Math.min(i1, nx - 1); j1 = Math.min(j1, ny - 1); k1 = Math.min(k1, nz - 1);
        for (int k = k0; k <= k1; k++)
            for (int j = j0; j <= j1; j++)
                for (int i = i0; i <= i1; i++) {
                    int id = idx(i, j, k);
                    d[id] = Math.min(rock[id], sand[id]);
                }
        markChanged(i0, j0, k0, i1, j1, k1);
    }

    /** Marks the grid changed (renderers and GPU copies refresh). */
    public void touch() { version++; }

    // Union of sample boxes changed since the last takeDirty(), so a GPU copy can upload only that part.
    private int di0 = Integer.MAX_VALUE, dj0, dk0, di1 = -1, dj1, dk1;
    private boolean dirtyAll = true;

    /** Records that samples in [i0..i1] x [j0..j1] x [k0..k1] changed (clamped). */
    public void markChanged(int i0, int j0, int k0, int i1, int j1, int k1) {
        i0 = Math.max(i0, 0); j0 = Math.max(j0, 0); k0 = Math.max(k0, 0);
        i1 = Math.min(i1, nx - 1); j1 = Math.min(j1, ny - 1); k1 = Math.min(k1, nz - 1);
        if (i0 > i1 || j0 > j1 || k0 > k1) return;
        if (di1 < 0) { di0 = i0; dj0 = j0; dk0 = k0; di1 = i1; dj1 = j1; dk1 = k1; return; }
        di0 = Math.min(di0, i0); dj0 = Math.min(dj0, j0); dk0 = Math.min(dk0, k0);
        di1 = Math.max(di1, i1); dj1 = Math.max(dj1, j1); dk1 = Math.max(dk1, k1);
    }

    /**
     * The changed box since the last call as {i0, j0, k0, i1, j1, k1}, the whole grid if an edit touched
     * everything, or null if nothing changed. Resets the record. For one consumer (the GPU solver).
     */
    public int[] takeDirty() {
        int[] r;
        if (dirtyAll) r = new int[]{0, 0, 0, nx - 1, ny - 1, nz - 1};
        else if (di1 < 0) r = null;
        else r = new int[]{di0, dj0, dk0, di1, dj1, dk1};
        dirtyAll = false; di1 = -1;
        return r;
    }
}
