package gfp.sim;

import java.util.Arrays;

/**
 * Structure-of-arrays particle storage shared by every active-tier solver.
 * Positions in metres, velocities in m/s. Solver-specific state lives in the solver.
 */
public final class Particles {
    public static final byte WATER = 0;
    public static final byte SAND = 1;

    public int count;
    public float[] x, y, z, vx, vy, vz;
    public byte[] mat;
    /** Seconds this particle has been slower than the sleep velocity (solvers with sleeping keep it; 0 otherwise). */
    public float[] rest;

    public Particles(int capacity) {
        x = new float[capacity]; y = new float[capacity]; z = new float[capacity];
        vx = new float[capacity]; vy = new float[capacity]; vz = new float[capacity];
        mat = new byte[capacity];
        rest = new float[capacity];
    }

    public int add(float px, float py, float pz, byte material) {
        if (count == x.length) grow(Math.max(16, count * 2));
        int i = count++;
        x[i] = px; y[i] = py; z[i] = pz;
        vx[i] = 0; vy[i] = 0; vz[i] = 0;
        mat[i] = material;
        rest[i] = 0;
        return i;
    }

    private void grow(int cap) {
        x = Arrays.copyOf(x, cap); y = Arrays.copyOf(y, cap); z = Arrays.copyOf(z, cap);
        vx = Arrays.copyOf(vx, cap); vy = Arrays.copyOf(vy, cap); vz = Arrays.copyOf(vz, cap);
        mat = Arrays.copyOf(mat, cap);
        rest = Arrays.copyOf(rest, cap);
    }

    /** Moves particle {@code from} into slot {@code to}. */
    public void move(int from, int to) {
        x[to] = x[from]; y[to] = y[from]; z[to] = z[from];
        vx[to] = vx[from]; vy[to] = vy[from]; vz[to] = vz[from];
        mat[to] = mat[from]; rest[to] = rest[from];
    }

    public int count(byte material) {
        int n = 0;
        for (int i = 0; i < count; i++) if (mat[i] == material) n++;
        return n;
    }

    public Particles copy() {
        Particles p = new Particles(Math.max(count, 1));
        p.count = count;
        System.arraycopy(x, 0, p.x, 0, count); System.arraycopy(y, 0, p.y, 0, count); System.arraycopy(z, 0, p.z, 0, count);
        System.arraycopy(vx, 0, p.vx, 0, count); System.arraycopy(vy, 0, p.vy, 0, count); System.arraycopy(vz, 0, p.vz, 0, count);
        System.arraycopy(mat, 0, p.mat, 0, count);
        System.arraycopy(rest, 0, p.rest, 0, count);
        return p;
    }

    /** Fills an axis-aligned box with particles on a jittered lattice of the given spacing. */
    public void fillBox(float x0, float y0, float z0, float x1, float y1, float z1, float spacing, byte material, long seed) {
        fillBox(x0, y0, z0, x1, y1, z1, spacing, material, seed, material == SAND ? 0.4f : 0.1f);
    }

    /**
     * As above with jitter as a fraction of spacing. Sand gets a loose random packing (0.4): a perfect lattice
     * of frictional spheres stacks into a column that stands on its own, which real sand does not.
     */
    public void fillBox(float x0, float y0, float z0, float x1, float y1, float z1, float spacing, byte material, long seed, float jitterFrac) {
        java.util.Random rnd = new java.util.Random(seed);
        float jitter = spacing * jitterFrac;
        for (float pz = z0 + spacing / 2; pz < z1; pz += spacing)
            for (float py = y0 + spacing / 2; py < y1; py += spacing)
                for (float px = x0 + spacing / 2; px < x1; px += spacing)
                    add(px + (rnd.nextFloat() - 0.5f) * jitter, py + (rnd.nextFloat() - 0.5f) * jitter,
                            pz + (rnd.nextFloat() - 0.5f) * jitter, material);
    }
}
