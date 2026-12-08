package gfp.sim.pbd;

import gfp.sim.Par;

import java.util.Arrays;

/**
 * Uniform-grid neighbour search by counting sort on a hashed cell index, the same scheme as a GPU
 * implementation. Builds fixed-capacity neighbour lists (CSR-like, {@link #CAP} per particle).
 */
final class HashGrid {
    static final int CAP = 96;

    private final float cell;
    private int tableSize, tableMask;
    private int[] cellStart = new int[0], cellEnd = new int[0];
    private int[] sorted = new int[0], hashOf = new int[0];
    private int[] cx = new int[0], cy = new int[0], cz = new int[0];

    int[] nbr = new int[0];
    int[] nbrCount = new int[0];

    HashGrid(float cellSize) { this.cell = cellSize; }

    private static int hash(int x, int y, int z) {
        return (x * 73856093) ^ (y * 19349663) ^ (z * 83492791);
    }

    void build(float[] x, float[] y, float[] z, int n, float radius, Par par) {
        if (cx.length < n) {
            int cap = Math.max(n, 16);
            cx = new int[cap]; cy = new int[cap]; cz = new int[cap];
            sorted = new int[cap]; hashOf = new int[cap];
            nbr = new int[cap * CAP]; nbrCount = new int[cap];
        }
        int want = Integer.highestOneBit(Math.max(n * 2, 1024) - 1) << 1;
        if (want != tableSize) {
            tableSize = want; tableMask = want - 1;
            cellStart = new int[tableSize + 1]; cellEnd = new int[tableSize];
        }
        float inv = 1f / cell;
        Arrays.fill(cellStart, 0);
        for (int i = 0; i < n; i++) {
            cx[i] = (int) Math.floor(x[i] * inv); cy[i] = (int) Math.floor(y[i] * inv); cz[i] = (int) Math.floor(z[i] * inv);
            int h = hash(cx[i], cy[i], cz[i]) & tableMask;
            hashOf[i] = h;
            cellStart[h + 1]++;
        }
        for (int h = 0; h < tableSize; h++) cellStart[h + 1] += cellStart[h];
        System.arraycopy(cellStart, 0, cellEnd, 0, tableSize);
        for (int i = 0; i < n; i++) sorted[cellEnd[hashOf[i]]++] = i;

        final float r2 = radius * radius;
        par.forRange(n, (lo, hi) -> {
            for (int i = lo; i < hi; i++) {
                int count = 0, base = i * CAP;
                float xi = x[i], yi = y[i], zi = z[i];
                int ix = cx[i], iy = cy[i], iz = cz[i];
                outer:
                for (int dz = -1; dz <= 1; dz++)
                    for (int dy = -1; dy <= 1; dy++)
                        for (int dxc = -1; dxc <= 1; dxc++) {
                            int qx = ix + dxc, qy = iy + dy, qz = iz + dz;
                            int h = hash(qx, qy, qz) & tableMask;
                            for (int s = cellStart[h]; s < cellEnd[h]; s++) {
                                int j = sorted[s];
                                if (j == i || cx[j] != qx || cy[j] != qy || cz[j] != qz) continue;
                                float ddx = x[j] - xi, ddy = y[j] - yi, ddz = z[j] - zi;
                                if (ddx * ddx + ddy * ddy + ddz * ddz < r2) {
                                    nbr[base + count++] = j;
                                    if (count == CAP) break outer;
                                }
                            }
                        }
                nbrCount[i] = count;
            }
        });
    }
}
