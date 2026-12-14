package gfp.world;

import gfp.sdf.Field;
import gfp.sdf.SdfFn;
import gfp.sdf.Shape;

import java.util.BitSet;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.stream.IntStream;

/**
 * The world as the engine stores it: sparse bricks of 32 cells per axis, distances in fp16, a material per
 * sample, clamped to a narrow band so a brick far from any surface is one constant and stores nothing.
 *
 * <ul>
 *   <li>A data brick holds 33³ samples (its 32 cells plus the shared far face), so a trilinear lookup never
 *       leaves the brick; the engine's 34³ has a skirt on both sides for the same reason.</li>
 *   <li>Values are clamped to ±{@link #band} and stored as fp16, as the engine's R16F bricks. Solvers only use
 *       the field near the surface (within a few particle radii), so the band only has to cover that.</li>
 *   <li>Edits are CSG (carve: max(f, −g), build: min(f, g)) applied to the bricks the shape's bounds touch, with
 *       the result re-clamped to the band; this is the engine's narrow-band rule (phase3-voxel-data.md 6b),
 *       which keeps an edit from changing anything beyond its radius plus the band.</li>
 *   <li>Material is a category and is read from the nearest sample. Build writes its material where the shape
 *       wins; carve leaves the material (the cut exposes what is inside).</li>
 * </ul>
 *
 * GPU copy: {@link gfp.sim.gpu.BrickGpuField} (an atlas of data bricks plus a brick index).
 */
public final class BrickSdf implements Field {
    public static final int CELLS = 32, S = CELLS + 1, SAMPLES = S * S * S;
    /** Uniform brick codes in the index. */
    public static final int OPEN = -1, SOLID = -2;

    public static final byte AIR = 0, ROCK = 1, SOIL = 2, SAND = 3, BUILT = 4;

    public final float ox, oy, oz, h, band;
    public final int bx, by, bz;
    /** fp16 distances per data brick, or null for a uniform brick. Index b = i + bx (j + by k). */
    final short[][] dist;
    final byte[][] mat;
    /** For a uniform brick: true = solid (−band), false = open (+band). */
    final boolean[] solid;
    final byte[] uniformMat;
    private final BitSet dirty = new BitSet();
    private boolean dirtyAll = true;
    private volatile int version;
    private final List<EditListener> listeners = new CopyOnWriteArrayList<>();

    /** Per-sample material of the generated world (called for solid samples). */
    @FunctionalInterface
    public interface MaterialFn { byte at(float x, float y, float z, float f); }

    public BrickSdf(float ox, float oy, float oz, float h, int bx, int by, int bz, float band) {
        this.ox = ox; this.oy = oy; this.oz = oz; this.h = h; this.band = band;
        this.bx = bx; this.by = by; this.bz = bz;
        int n = bx * by * bz;
        dist = new short[n][];
        mat = new byte[n][];
        solid = new boolean[n];
        uniformMat = new byte[n];
    }

    /**
     * Bakes a generated world. A brick whose centre value is farther from zero than lipschitz × half-diagonal
     * + band is uniform without evaluating its samples (the field changes at most that much inside it), as the
     * engine's baker skips bricks by their Lipschitz bound.
     */
    public static BrickSdf bake(float ox, float oy, float oz, float h, int bx, int by, int bz, float band,
                                float lipschitz, SdfFn fn, MaterialFn materials) {
        BrickSdf w = new BrickSdf(ox, oy, oz, h, bx, by, bz, band);
        float halfDiag = (float) (CELLS * h * 0.5 * Math.sqrt(3));
        IntStream.range(0, bx * by * bz).parallel().forEach(b -> {
            int i = b % bx, j = (b / bx) % by, k = b / (bx * by);
            float x0 = ox + i * CELLS * h, y0 = oy + j * CELLS * h, z0 = oz + k * CELLS * h;
            float c = fn.eval(x0 + CELLS * h / 2, y0 + CELLS * h / 2, z0 + CELLS * h / 2);
            if (c - lipschitz * halfDiag > band) { w.solid[b] = false; return; }
            if (c + lipschitz * halfDiag < -band) {
                w.solid[b] = true;
                w.uniformMat[b] = materials.at(x0 + CELLS * h / 2, y0 + CELLS * h / 2, z0 + CELLS * h / 2, c);
                return;
            }
            short[] d = new short[SAMPLES];
            byte[] m = new byte[SAMPLES];
            for (int kk = 0; kk < S; kk++)
                for (int jj = 0; jj < S; jj++)
                    for (int ii = 0; ii < S; ii++) {
                        float x = x0 + ii * h, y = y0 + jj * h, z = z0 + kk * h;
                        float f = clamp(fn.eval(x, y, z), band);
                        int q = ii + S * (jj + S * kk);
                        d[q] = Float.floatToFloat16(f);
                        m[q] = f <= 0 ? materials.at(x, y, z, f) : AIR;
                    }
            w.dist[b] = d; w.mat[b] = m;
            w.collapse(b);
        });
        return w;
    }

    private static float clamp(float f, float band) { return Math.max(-band, Math.min(band, f)); }

    /** Turns a data brick that is all +band or all −band (one material) back into a uniform brick. */
    private void collapse(int b) {
        short[] d = dist[b];
        if (d == null) return;
        short open = Float.floatToFloat16(band), sol = Float.floatToFloat16(-band);
        short first = d[0];
        if (first != open && first != sol) return;
        byte m0 = mat[b][0];
        for (int q = 1; q < SAMPLES; q++) if (d[q] != first || mat[b][q] != m0) return;
        solid[b] = first == sol;
        uniformMat[b] = m0;
        dist[b] = null; mat[b] = null;
    }

    private void materialize(int b) {
        if (dist[b] != null) return;
        short[] d = new short[SAMPLES];
        byte[] m = new byte[SAMPLES];
        java.util.Arrays.fill(d, Float.floatToFloat16(solid[b] ? -band : band));
        java.util.Arrays.fill(m, solid[b] ? uniformMat[b] : AIR);
        dist[b] = d; mat[b] = m;
    }

    // ------------------------------------------------------------------ queries

    public int brickIndex(int i, int j, int k) { return i + bx * (j + by * k); }
    public int brickCount() { return bx * by * bz; }
    public boolean isData(int b) { return dist[b] != null; }
    public boolean isSolid(int b) { return solid[b]; }
    /** The fp16 samples of data brick b (shared, do not modify), or null. */
    public short[] samples(int b) { return dist[b]; }
    public int dataBricks() { int n = 0; for (short[] d : dist) if (d != null) n++; return n; }

    @Override
    public float sample(float x, float y, float z) {
        float gx = (x - ox) / h, gy = (y - oy) / h, gz = (z - oz) / h;
        gx = Math.max(0, Math.min(gx, bx * CELLS - 1e-4f));
        gy = Math.max(0, Math.min(gy, by * CELLS - 1e-4f));
        gz = Math.max(0, Math.min(gz, bz * CELLS - 1e-4f));
        int ib = Math.min((int) (gx / CELLS), bx - 1), jb = Math.min((int) (gy / CELLS), by - 1), kb = Math.min((int) (gz / CELLS), bz - 1);
        int b = brickIndex(ib, jb, kb);
        short[] d = dist[b];
        if (d == null) return solid[b] ? -band : band;
        float lx = gx - ib * CELLS, ly = gy - jb * CELLS, lz = gz - kb * CELLS;
        int i = Math.min((int) lx, CELLS - 1), j = Math.min((int) ly, CELLS - 1), k = Math.min((int) lz, CELLS - 1);
        float tx = lx - i, ty = ly - j, tz = lz - k;
        int q = i + S * (j + S * k);
        final int sy = S, sz = S * S;
        float c000 = f16(d[q]), c100 = f16(d[q + 1]), c010 = f16(d[q + sy]), c110 = f16(d[q + sy + 1]);
        float c001 = f16(d[q + sz]), c101 = f16(d[q + sz + 1]), c011 = f16(d[q + sz + sy]), c111 = f16(d[q + sz + sy + 1]);
        float c00 = c000 + (c100 - c000) * tx, c10 = c010 + (c110 - c010) * tx;
        float c01 = c001 + (c101 - c001) * tx, c11 = c011 + (c111 - c011) * tx;
        float c0 = c00 + (c10 - c00) * ty, c1 = c01 + (c11 - c01) * ty;
        return c0 + (c1 - c0) * tz;
    }

    private static float f16(short s) { return Float.float16ToFloat(s); }

    @Override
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

    @Override
    public int material(float x, float y, float z) {
        int gi = Math.round((x - ox) / h), gj = Math.round((y - oy) / h), gk = Math.round((z - oz) / h);
        gi = Math.max(0, Math.min(gi, bx * CELLS)); gj = Math.max(0, Math.min(gj, by * CELLS)); gk = Math.max(0, Math.min(gk, bz * CELLS));
        int ib = Math.min(gi / CELLS, bx - 1), jb = Math.min(gj / CELLS, by - 1), kb = Math.min(gk / CELLS, bz - 1);
        int b = brickIndex(ib, jb, kb);
        if (mat[b] == null) return solid[b] ? uniformMat[b] : AIR;
        return mat[b][(gi - ib * CELLS) + S * ((gj - jb * CELLS) + S * (gk - kb * CELLS))];
    }

    // ------------------------------------------------------------------ edits

    @Override public int carve(SdfFn shape) { return edit(shape, true, AIR); }
    @Override public int build(SdfFn shape) { return edit(shape, false, BUILT); }
    public int build(SdfFn shape, byte material) { return edit(shape, false, material); }

    private int edit(SdfFn shape, boolean carve, byte material) {
        int i0 = 0, j0 = 0, k0 = 0, i1 = bx - 1, j1 = by - 1, k1 = bz - 1;
        if (shape instanceof Shape s) {
            float m = band + h;   // the band: CSG changes values up to band away from the shape
            float bs = CELLS * h;
            i0 = Math.max(0, (int) Math.floor((s.minX() - m - ox) / bs)); i1 = Math.min(bx - 1, (int) Math.floor((s.maxX() + m - ox) / bs));
            j0 = Math.max(0, (int) Math.floor((s.minY() - m - oy) / bs)); j1 = Math.min(by - 1, (int) Math.floor((s.maxY() + m - oy) / bs));
            k0 = Math.max(0, (int) Math.floor((s.minZ() - m - oz) / bs)); k1 = Math.min(bz - 1, (int) Math.floor((s.maxZ() + m - oz) / bs));
        }
        int changed = 0;
        for (int k = k0; k <= k1; k++)
            for (int j = j0; j <= j1; j++)
                for (int i = i0; i <= i1; i++) {
                    int b = brickIndex(i, j, k);
                    // a uniform brick the shape cannot change: carving open space or building into solid
                    if (dist[b] == null && (carve ? !solid[b] : solid[b])) continue;
                    changed += editBrick(b, i, j, k, shape, carve, material);
                }
        version++;
        for (EditListener l : listeners) l.edited(shape, carve);
        return changed;
    }

    private int editBrick(int b, int i, int j, int k, SdfFn shape, boolean carve, byte material) {
        float x0 = ox + i * CELLS * h, y0 = oy + j * CELLS * h, z0 = oz + k * CELLS * h;
        boolean wasUniform = dist[b] == null;
        materialize(b);
        short[] d = dist[b];
        byte[] m = mat[b];
        int changed = 0;
        for (int kk = 0; kk < S; kk++)
            for (int jj = 0; jj < S; jj++)
                for (int ii = 0; ii < S; ii++) {
                    int q = ii + S * (jj + S * kk);
                    float f = f16(d[q]);
                    float g = shape.eval(x0 + ii * h, y0 + jj * h, z0 + kk * h);
                    float nf;
                    if (carve) nf = Math.max(f, -g);
                    else {
                        nf = Math.min(f, g);
                        if (g < f && g <= 0) m[q] = material;
                    }
                    nf = clamp(nf, band);
                    short e = Float.floatToFloat16(nf);
                    if (e != d[q]) { d[q] = e; changed++; }
                    if (nf > 0 && carve) m[q] = AIR;
                }
        if (changed == 0 && wasUniform) { dist[b] = null; mat[b] = null; return 0; }
        collapse(b);
        dirty.set(b);
        return changed;
    }

    /** Bricks changed since the last call (data or uniform state), or null if the whole world must be resent. */
    public synchronized BitSet takeDirty() {
        if (dirtyAll) { dirtyAll = false; dirty.clear(); return null; }
        BitSet r = (BitSet) dirty.clone();
        dirty.clear();
        return r;
    }

    // ------------------------------------------------------------------ Field

    @Override public int version() { return version; }
    @Override public float spacing() { return h; }
    @Override public float minX() { return ox; }
    @Override public float minY() { return oy; }
    @Override public float minZ() { return oz; }
    @Override public float maxX() { return ox + bx * CELLS * h; }
    @Override public float maxY() { return oy + by * CELLS * h; }
    @Override public float maxZ() { return oz + bz * CELLS * h; }
    @Override public void addEditListener(EditListener l) { listeners.add(l); }

    /** Memory held by data bricks, bytes (distance + material). */
    public long bytes() { return (long) dataBricks() * SAMPLES * 3; }
}
