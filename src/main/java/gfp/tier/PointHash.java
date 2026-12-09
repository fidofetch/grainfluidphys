package gfp.tier;

import java.util.Arrays;
import java.util.HashMap;
import java.util.function.IntConsumer;

/** Sparse spatial hash of point ids by cell, for the resting tier's lookups (CPU, prototype scale). */
final class PointHash {
    private final float cell;
    private final HashMap<Long, int[]> cells = new HashMap<>();   // [count, id0, id1, ...]

    PointHash(float cell) { this.cell = cell; }

    private static long key(int i, int j, int k) {
        return ((long) (i & 0x1FFFFF) << 42) | ((long) (j & 0x1FFFFF) << 21) | (k & 0x1FFFFF);
    }

    private int c(float v) { return (int) Math.floor(v / cell); }

    void clear() { cells.clear(); }

    void insert(int id, float x, float y, float z) {
        long k = key(c(x), c(y), c(z));
        int[] a = cells.get(k);
        if (a == null) { a = new int[5]; cells.put(k, a); }
        if (a[0] + 1 == a.length) { a = Arrays.copyOf(a, a.length * 2); cells.put(k, a); }
        a[++a[0]] = id;
    }

    void remove(int id, float x, float y, float z) {
        long k = key(c(x), c(y), c(z));
        int[] a = cells.get(k);
        if (a == null) return;
        for (int q = 1; q <= a[0]; q++) {
            if (a[q] == id) { a[q] = a[a[0]]; a[0]--; break; }
        }
        if (a[0] == 0) cells.remove(k);
    }

    /** Calls {@code f} with every id in the cells overlapping the cube of half-size r around (x, y, z). */
    void query(float x, float y, float z, float r, IntConsumer f) {
        int i0 = c(x - r), i1 = c(x + r), j0 = c(y - r), j1 = c(y + r), k0 = c(z - r), k1 = c(z + r);
        for (int k = k0; k <= k1; k++)
            for (int j = j0; j <= j1; j++)
                for (int i = i0; i <= i1; i++) {
                    int[] a = cells.get(key(i, j, k));
                    if (a == null) continue;
                    for (int q = 1; q <= a[0]; q++) f.accept(a[q]);
                }
    }
}
