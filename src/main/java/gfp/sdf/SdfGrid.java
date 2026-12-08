package gfp.sdf;

/**
 * Signed distance field of the solid world, sampled on a regular grid.
 * Convention: negative inside solid, positive in open space (air or water).
 *
 * This stands in for the game's SDF world data. Solvers only use {@link #sample} and
 * {@link #gradient}, plus {@link #carve} and {@link #build} for dynamic terrain, so swapping in the
 * game's own SDF later means implementing those calls.
 */
public final class SdfGrid {
    public final float ox, oy, oz;   // world position of sample (0,0,0)
    public final float h;            // spacing between samples
    public final int nx, ny, nz;
    public final float[] d;
    /** Incremented on every edit, so renderers and caches know to refresh. */
    private volatile int version;

    public SdfGrid(float ox, float oy, float oz, float h, int nx, int ny, int nz) {
        this.ox = ox; this.oy = oy; this.oz = oz; this.h = h;
        this.nx = nx; this.ny = ny; this.nz = nz;
        this.d = new float[nx * ny * nz];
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
                    d[idx(i, j, k)] = fn.eval(ox + i * h, oy + j * h, oz + k * h);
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
                    float nv = carve ? Math.max(d[id], -s) : Math.min(d[id], s);
                    if (nv != d[id]) { d[id] = nv; changed++; }
                }
        version++;
        return changed;
    }
}
