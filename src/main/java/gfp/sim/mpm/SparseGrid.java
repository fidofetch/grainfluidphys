package gfp.sim.mpm;

import java.util.Arrays;

/**
 * Sparse background grid made of 4x4x4 node blocks (the GSPGrid / SPGrid layout used by GPU MPM).
 * Only blocks touched by particles are allocated, which is what makes a 100 m zone affordable.
 * Node (i, j, k) sits at world position (i, j, k) * dx.
 */
final class SparseGrid {
    static final int B = 4, B3 = 64;

    // open-addressing hash: block key -> block index
    private long[] keys;
    private int[] vals;
    private int mask;

    int blockCount;
    int[] bx = new int[256], by = new int[256], bz = new int[256];
    float[] mass = new float[256 * B3], msand = new float[256 * B3], mvx = new float[256 * B3], mvy = new float[256 * B3], mvz = new float[256 * B3];

    SparseGrid() {
        keys = new long[1 << 12];
        vals = new int[1 << 12];
        mask = keys.length - 1;
        Arrays.fill(keys, Long.MIN_VALUE);
    }

    static long key(int bi, int bj, int bk) {
        return ((long) (bi & 0x1FFFFF) << 42) | ((long) (bj & 0x1FFFFF) << 21) | (bk & 0x1FFFFF);
    }

    private static int hash(long k) {
        k ^= k >>> 33; k *= 0xff51afd7ed558ccdL; k ^= k >>> 33;
        return (int) k;
    }

    void clear() {
        // only the used slots need clearing, but a fill is cheap relative to a step
        Arrays.fill(keys, Long.MIN_VALUE);
        Arrays.fill(mass, 0, blockCount * B3, 0f);
        Arrays.fill(msand, 0, blockCount * B3, 0f);
        Arrays.fill(mvx, 0, blockCount * B3, 0f);
        Arrays.fill(mvy, 0, blockCount * B3, 0f);
        Arrays.fill(mvz, 0, blockCount * B3, 0f);
        blockCount = 0;
    }

    /** Index of block (bi,bj,bk), or -1. */
    int find(int bi, int bj, int bk) {
        long k = key(bi, bj, bk);
        int h = hash(k) & mask;
        while (true) {
            long kk = keys[h];
            if (kk == k) return vals[h];
            if (kk == Long.MIN_VALUE) return -1;
            h = (h + 1) & mask;
        }
    }

    /** Index of block (bi,bj,bk), allocating it. Not thread-safe; call during the serial touch pass. */
    int touch(int bi, int bj, int bk) {
        if (blockCount * 2 >= keys.length) rehash(keys.length * 2);
        long k = key(bi, bj, bk);
        int h = hash(k) & mask;
        while (true) {
            long kk = keys[h];
            if (kk == k) return vals[h];
            if (kk == Long.MIN_VALUE) {
                int id = blockCount++;
                ensureBlocks(blockCount);
                keys[h] = k; vals[h] = id;
                bx[id] = bi; by[id] = bj; bz[id] = bk;
                return id;
            }
            h = (h + 1) & mask;
        }
    }

    private void ensureBlocks(int n) {
        if (n <= bx.length) return;
        int cap = Math.max(n, bx.length * 2);
        bx = Arrays.copyOf(bx, cap); by = Arrays.copyOf(by, cap); bz = Arrays.copyOf(bz, cap);
        mass = Arrays.copyOf(mass, cap * B3); msand = Arrays.copyOf(msand, cap * B3); mvx = Arrays.copyOf(mvx, cap * B3);
        mvy = Arrays.copyOf(mvy, cap * B3); mvz = Arrays.copyOf(mvz, cap * B3);
    }

    private void rehash(int cap) {
        long[] ok = keys; int[] ov = vals;
        keys = new long[cap]; vals = new int[cap]; mask = cap - 1;
        Arrays.fill(keys, Long.MIN_VALUE);
        for (int s = 0; s < ok.length; s++) {
            if (ok[s] == Long.MIN_VALUE) continue;
            int h = hash(ok[s]) & mask;
            while (keys[h] != Long.MIN_VALUE) h = (h + 1) & mask;
            keys[h] = ok[s]; vals[h] = ov[s];
        }
    }

    /** Flat node index for global node (i,j,k), or -1 if its block is not allocated. */
    int node(int i, int j, int k) {
        int b = find(i >> 2, j >> 2, k >> 2);
        if (b < 0) return -1;
        return b * B3 + ((i & 3) + B * ((j & 3) + B * (k & 3)));
    }
}
