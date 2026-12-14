package gfp.sim;

import java.util.Arrays;

/**
 * Structure-of-arrays particle storage shared by every active-tier solver.
 * Positions in metres, velocities in m/s. Solver-specific state lives in the solver.
 */
public final class Particles {
    public static final byte WATER = 0;
    public static final byte SAND = 1;
    /** A particle of a rigid body ({@link #body} says which). */
    public static final byte BODY = 2;

    public int count;
    public float[] x, y, z, vx, vy, vz;
    public byte[] mat;
    /** Seconds this particle has been slower than the sleep velocity (solvers with sleeping keep it; 0 otherwise). */
    public float[] rest;
    /** Index into {@link #bodies} for body particles, −1 otherwise. */
    public int[] body;
    /** For body particles: the solver's index of the particle in its body's rest shape (−1 until assigned). */
    public int[] bodySlot;
    /** Rigid bodies whose particles are in this set. */
    public final java.util.List<RigidBody> bodies = new java.util.ArrayList<>();

    public Particles(int capacity) {
        x = new float[capacity]; y = new float[capacity]; z = new float[capacity];
        vx = new float[capacity]; vy = new float[capacity]; vz = new float[capacity];
        mat = new byte[capacity];
        rest = new float[capacity];
        body = new int[capacity];
        bodySlot = new int[capacity];
    }

    public int add(float px, float py, float pz, byte material) {
        if (count == x.length) grow(Math.max(16, count * 2));
        int i = count++;
        x[i] = px; y[i] = py; z[i] = pz;
        vx[i] = 0; vy[i] = 0; vz[i] = 0;
        mat[i] = material;
        rest[i] = 0;
        body[i] = -1;
        bodySlot[i] = -1;
        return i;
    }

    private void grow(int cap) {
        x = Arrays.copyOf(x, cap); y = Arrays.copyOf(y, cap); z = Arrays.copyOf(z, cap);
        vx = Arrays.copyOf(vx, cap); vy = Arrays.copyOf(vy, cap); vz = Arrays.copyOf(vz, cap);
        mat = Arrays.copyOf(mat, cap);
        rest = Arrays.copyOf(rest, cap);
        body = Arrays.copyOf(body, cap);
        bodySlot = Arrays.copyOf(bodySlot, cap);
    }

    /** Makes room for at least {@code cap} particles. */
    public void ensureCapacity(int cap) { if (cap > x.length) grow(Math.max(cap, x.length * 3 / 2)); }

    /** Moves particle {@code from} into slot {@code to}. */
    public void move(int from, int to) {
        x[to] = x[from]; y[to] = y[from]; z[to] = z[from];
        vx[to] = vx[from]; vy[to] = vy[from]; vz[to] = vz[from];
        mat[to] = mat[from]; rest[to] = rest[from]; body[to] = body[from]; bodySlot[to] = bodySlot[from];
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
        System.arraycopy(body, 0, p.body, 0, count);
        System.arraycopy(bodySlot, 0, p.bodySlot, 0, count);
        p.bodies.addAll(bodies);
        return p;
    }

    /**
     * A rigid box of the given half sizes, centred at (cx, cy, cz), filled with particles on a lattice whose
     * outer particles touch the faces (so the particle hull is the box). Returns the body.
     */
    public RigidBody addBox(float cx, float cy, float cz, float hx, float hy, float hz, float spacing, float density, RigidBody.Motion motion) {
        RigidBody rb = new RigidBody(density, motion);
        int b = bodies.size();
        bodies.add(rb);
        int nx = Math.max(1, Math.round(2 * hx / spacing)), ny = Math.max(1, Math.round(2 * hy / spacing)), nz = Math.max(1, Math.round(2 * hz / spacing));
        for (int k = 0; k < nz; k++)
            for (int j = 0; j < ny; j++)
                for (int i = 0; i < nx; i++) {
                    int q = add(cx - hx + (i + 0.5f) * 2 * hx / nx, cy - hy + (j + 0.5f) * 2 * hy / ny, cz - hz + (k + 0.5f) * 2 * hz / nz, BODY);
                    body[q] = b;
                    rb.particleCount++;
                }
        rb.cx = cx; rb.cy = cy; rb.cz = cz;
        return rb;
    }

    /** A rigid ball of radius r (particles on a lattice inside it). */
    public RigidBody addBall(float cx, float cy, float cz, float r, float spacing, float density) {
        RigidBody rb = new RigidBody(density, null);
        int b = bodies.size();
        bodies.add(rb);
        int n = (int) Math.ceil(r / spacing);
        float rr = (r - spacing / 2) * (r - spacing / 2);
        for (int k = -n; k <= n; k++)
            for (int j = -n; j <= n; j++)
                for (int i = -n; i <= n; i++) {
                    float dx = i * spacing, dy = j * spacing, dz = k * spacing;
                    if (dx * dx + dy * dy + dz * dz > rr) continue;
                    int q = add(cx + dx, cy + dy, cz + dz, BODY);
                    body[q] = b;
                    rb.particleCount++;
                }
        rb.cx = cx; rb.cy = cy; rb.cz = cz;
        return rb;
    }

    /** Removes particles for which {@code drop} is true (body particles are never removed). Returns the count removed. */
    public int removeIf(java.util.function.IntPredicate drop) {
        int w = 0;
        for (int i = 0; i < count; i++) {
            if (mat[i] != BODY && drop.test(i)) continue;
            if (w != i) move(i, w);
            w++;
        }
        int removed = count - w;
        count = w;
        return removed;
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
