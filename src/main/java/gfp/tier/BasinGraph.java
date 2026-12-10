package gfp.tier;

import gfp.sdf.SdfFn;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * The far-field water model: where still water collects in the terrain, and how much each pocket holds.
 *
 * <p>The open space of the SDF is cut into coarse cells (spacing {@code H}). Each cell keeps its open
 * fraction (8 sub-samples) and its height (−y, or distance from the planet centre when gravity is radial).
 * Cells are joined 6-connected only where the face between them is open, so a sealed cave is its own
 * region even when a pool sits above it.
 *
 * <p>The graph is a merge tree built by visiting cells from low to high with union-find. A cell with no
 * lower open neighbour starts a pocket (a leaf). A cell that touches two or more pockets is a saddle: the
 * pockets become children of a new node whose own volume starts at that saddle. A node's capacity is the
 * volume of its whole subtree when its parent forms. Open cells on the grid border drain to an outlet,
 * so water that rises to the edge of the grid leaves (the caller hands it to the next tier out).
 *
 * <p>Water poured at a point runs down the steepest-descent pointers to a pocket, fills it, and spills
 * over the saddle into the sibling pocket (through the lowest neighbour across the saddle) until all
 * children of a node are full; only then does the node's own volume fill. Volumes are exact sums of
 * open fractions, so water is conserved exactly up to float rounding: every pour ends up in a node,
 * the outlet, or {@link #excess} (a sealed region already full).
 *
 * <p>After the terrain changes, {@link #rebuild} builds a new graph and re-pours each old node's water
 * at that node's lowest cell, so a dig that opens a pool floor into a cave drains the pool into the cave.
 * The redistribution is instant: this is the far field. Near the player the particles carry the flow.
 */
public final class BasinGraph {
    /** Height above "down": flat world uses y, a planet uses distance from its centre. */
    @FunctionalInterface public interface Height { double at(float x, float y, float z); }

    public static Height flat() { return (x, y, z) -> y; }
    public static Height radial(float cx, float cy, float cz) {
        return (x, y, z) -> Math.sqrt((double) (x - cx) * (x - cx) + (double) (y - cy) * (y - cy) + (double) (z - cz) * (z - cz));
    }

    public final float ox, oy, oz, H;
    public final int nx, ny, nz;
    private final Height height;

    // cells
    private final float[] frac;     // open fraction 0..1
    private final double[] hgt;     // height of the cell centre
    private final byte[] links;     // bit f set: face f open (0:-x 1:+x 2:-y 3:+y 4:-z 5:+z)
    private final int[] down;       // steepest-descent pointer (-1 at a pocket bottom or a closed cell)
    private final int[] owner;      // node whose own volume holds the cell (-1 closed, OUT on outlet side)

    // nodes; node 0 is the outlet
    public static final int OUT = 0;
    private int nNodes;
    private int[] parent = new int[64];
    private int[][] children = new int[64][];
    private int[] entry = new int[64];     // leaf that spill over this node's saddle enters, per node as a child
    private int[] lowCell = new int[64];   // lowest own cell (pocket bottom or saddle)
    private double[] cap = new double[64]; // subtree capacity (infinite while no parent)
    private double[] ownCap = new double[64];
    private double[] water = new double[64];   // water in the node's own volume
    private double[] mergeH = new double[64];  // height of the saddle that formed the node (leaf: bottom)
    private double[] spillH = new double[64];  // height of the saddle where the node joins its parent
    private boolean[] pit = new boolean[64];   // too shallow to hold water: a dent in the voxel surface
    private int[][] ownCells = new int[64][];
    private int[] nOwn = new int[64];

    /** Water that left through the outlet since the last {@link #takeOutflow()}. */
    private double outflow;
    /** Water poured into a sealed region that was already full (nowhere for it to go). */
    public double excess;

    /** Pockets shallower than this (from their spill saddle down to their lowest cell) hold no water. */
    public final double pitDepth;

    public BasinGraph(SdfFn sdf, Height height, float ox, float oy, float oz, float H, int nx, int ny, int nz) {
        this(sdf, height, ox, oy, oz, H, nx, ny, nz, 1.5 * H);
    }

    /**
     * @param pitDepth pockets shallower than this are dents in the voxel surface (a sloped or curved
     *                 floor cut into cells leaves dents about one cell deep); water runs through them.
     */
    public BasinGraph(SdfFn sdf, Height height, float ox, float oy, float oz, float H, int nx, int ny, int nz, double pitDepth) {
        this.pitDepth = pitDepth;
        this.ox = ox; this.oy = oy; this.oz = oz; this.H = H;
        this.nx = nx; this.ny = ny; this.nz = nz;
        this.height = height;
        int n = nx * ny * nz;
        frac = new float[n]; hgt = new double[n]; links = new byte[n]; down = new int[n]; owner = new int[n];
        build(sdf);
    }

    /** Covers [min, max] with cells of size H. */
    public static BasinGraph over(SdfFn sdf, Height height, float minX, float minY, float minZ,
                                  float maxX, float maxY, float maxZ, float H) {
        int nx = (int) Math.ceil((maxX - minX) / H), ny = (int) Math.ceil((maxY - minY) / H), nz = (int) Math.ceil((maxZ - minZ) / H);
        return new BasinGraph(sdf, height, minX, minY, minZ, H, nx, ny, nz);
    }

    public int idx(int i, int j, int k) { return i + nx * (j + ny * k); }
    public int cellAt(float x, float y, float z) {
        int i = (int) Math.floor((x - ox) / H), j = (int) Math.floor((y - oy) / H), k = (int) Math.floor((z - oz) / H);
        if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) return -1;
        return idx(i, j, k);
    }
    public float cx(int c) { return ox + (c % nx + 0.5f) * H; }
    public float cy(int c) { return oy + ((c / nx) % ny + 0.5f) * H; }
    public float cz(int c) { return oz + (c / (nx * ny) + 0.5f) * H; }
    public double cellVolume(int c) { return frac[c] * (double) H * H * H; }

    // ------------------------------------------------------------------ build

    private void build(SdfFn sdf) {
        int n = frac.length;
        float sq = H * 0.25f;
        for (int c = 0; c < n; c++) {
            float x = cx(c), y = cy(c), z = cz(c);
            int open = 0;
            for (int s = 0; s < 8; s++)
                if (sdf.eval(x + ((s & 1) == 0 ? -sq : sq), y + ((s & 2) == 0 ? -sq : sq), z + ((s & 4) == 0 ? -sq : sq)) > 0) open++;
            frac[c] = open / 8f;
            hgt[c] = height.at(x, y, z);
        }
        // a face is open when both cells are and the centre of the face is open
        float hh = H * 0.5f;
        for (int k = 0; k < nz; k++) for (int j = 0; j < ny; j++) for (int i = 0; i < nx; i++) {
            int c = idx(i, j, k);
            if (frac[c] == 0) continue;
            float x = cx(c), y = cy(c), z = cz(c);
            if (i + 1 < nx && frac[c + 1] > 0 && sdf.eval(x + hh, y, z) > 0) { links[c] |= 2; links[c + 1] |= 1; }
            if (j + 1 < ny && frac[c + nx] > 0 && sdf.eval(x, y + hh, z) > 0) { links[c] |= 8; links[c + nx] |= 4; }
            if (k + 1 < nz && frac[c + nx * ny] > 0 && sdf.eval(x, y, z + hh) > 0) { links[c] |= 32; links[c + nx * ny] |= 16; }
        }

        // visit open cells from low to high
        int m = 0;
        for (int c = 0; c < n; c++) if (frac[c] > 0) m++;
        Integer[] order = new Integer[m];
        m = 0;
        for (int c = 0; c < n; c++) if (frac[c] > 0) order[m++] = c;
        Arrays.sort(order, (a, b) -> hgt[a] != hgt[b] ? Double.compare(hgt[a], hgt[b]) : Integer.compare(a, b));

        int[] uf = new int[n + 1];          // union-find over cells; n is the outlet
        int[] compNode = new int[n + 1];    // node at the top of a component (valid at its root)
        double[] compVol = new double[n + 1];
        boolean[] seen = new boolean[n];
        for (int c = 0; c <= n; c++) uf[c] = c;
        Arrays.fill(down, -1);
        Arrays.fill(owner, -1);
        nNodes = 0;
        newNode(-1); // the outlet
        compNode[n] = OUT;
        cap[OUT] = Double.POSITIVE_INFINITY;
        ownCap[OUT] = Double.POSITIVE_INFINITY;

        // Cells of equal height are taken together as flat groups (a lake floor, a ledge), so a plateau
        // fills as one layer and a flat spill path merges what it touches in one step.
        int[] mark = new int[n];            // batch number + 1 for cells of the current height
        int[] grp = new int[16];
        int[] roots = new int[16], best = new int[16];
        int[] queue = new int[16];
        int batch = 0;
        for (int o = 0; o < m; ) {
            int e = o;
            while (e < m && hgt[order[e]] == hgt[order[o]]) e++;
            batch++;
            for (int t = o; t < e; t++) mark[order[t]] = batch;
            for (int t = o; t < e; t++) {
                int s0 = order[t];
                if (mark[s0] != batch) continue;      // already in a group
                // flood the group through open faces
                int gn = 0;
                mark[s0] = -batch;
                grp[gn++] = s0;
                for (int q = 0; q < gn; q++) {
                    int c = grp[q];
                    for (int f = 0; f < 6; f++) {
                        if ((links[c] & (1 << f)) == 0) continue;
                        int a = neighbour(c, f);
                        if (mark[a] != batch) continue;
                        mark[a] = -batch;
                        if (gn == grp.length) grp = Arrays.copyOf(grp, gn * 2);
                        grp[gn++] = a;
                    }
                }
                // lower components it touches, and the lowest cell of each
                int nr = 0;
                boolean border = false;
                int outR = find(uf, n);
                if (queue.length < gn) queue = new int[grp.length];
                int qn = 0;
                double v = 0;
                for (int q = 0; q < gn; q++) {
                    int c = grp[q];
                    v += cellVolume(c);
                    int i = c % nx, j = (c / nx) % ny, k = c / (nx * ny);
                    boolean b = i == 0 || j == 0 || k == 0 || i == nx - 1 || j == ny - 1 || k == nz - 1;
                    int lowest = -1;
                    for (int f = 0; f < 6; f++) {
                        if ((links[c] & (1 << f)) == 0) continue;
                        int a = neighbour(c, f);
                        if (!seen[a]) continue;
                        if (lowest < 0 || hgt[a] < hgt[lowest]) lowest = a;
                        int r = find(uf, a);
                        int s = 0;
                        while (s < nr && roots[s] != r) s++;
                        if (s == nr) {
                            if (nr == roots.length) { roots = Arrays.copyOf(roots, nr * 2); best = Arrays.copyOf(best, nr * 2); }
                            roots[nr] = r; best[nr] = a; nr++;
                        } else if (best[s] < 0 || hgt[a] < hgt[best[s]]) best[s] = a;
                    }
                    down[c] = lowest;
                    if (lowest >= 0 || b) { queue[qn++] = c; mark[c] = 0; }
                    if (b) border = true;
                }
                if (border) {
                    int s = 0;
                    while (s < nr && roots[s] != outR) s++;
                    if (s == nr) {
                        if (nr == roots.length) { roots = Arrays.copyOf(roots, nr * 2); best = Arrays.copyOf(best, nr * 2); }
                        roots[nr] = outR; best[nr] = -1; nr++;
                    }
                }
                // descent inside the group: breadth first from the cells that drain (lower neighbour or
                // the border); a closed flat pocket drains to its first cell
                if (qn == 0) { queue[qn++] = s0; mark[s0] = 0; down[s0] = -1; }
                for (int q = 0; q < qn; q++) {
                    int c = queue[q];
                    for (int f = 0; f < 6; f++) {
                        if ((links[c] & (1 << f)) == 0) continue;
                        int a = neighbour(c, f);
                        if (mark[a] != -batch) continue;
                        mark[a] = 0;
                        down[a] = c;
                        queue[qn++] = a;
                    }
                }
                for (int q = 0; q < gn; q++) seen[grp[q]] = true;

                if (nr == 0) {                   // a new pocket
                    int leaf = newNode(queue[0]);
                    mergeH[leaf] = hgt[s0];
                    for (int q = 0; q < gn; q++) { uf[grp[q]] = s0; addOwn(leaf, grp[q]); }
                    compNode[s0] = leaf;
                    compVol[s0] = v;
                    continue;
                }
                int outRoot = -1;
                for (int s = 0; s < nr; s++) if (compNode[roots[s]] == OUT) outRoot = s;
                if (nr == 1) {                   // grows one pocket (or the outlet side)
                    int r = roots[0];
                    for (int q = 0; q < gn; q++) { uf[grp[q]] = r; addOwn(compNode[r], grp[q]); }
                    compVol[r] += v;
                    continue;
                }
                // a saddle: close the capacities of the merging components
                int top;
                int[] kids = null;
                if (outRoot >= 0) top = OUT;
                else {
                    top = newNode(queue[0]);
                    mergeH[top] = hgt[s0];
                    kids = children[top] = new int[nr];
                }
                int ci = 0;
                for (int s = 0; s < nr; s++) {
                    int node = compNode[roots[s]];
                    if (node == OUT) continue;
                    parent[node] = top;
                    cap[node] = compVol[roots[s]];
                    spillH[node] = hgt[s0];
                    entry[node] = leafOf(best[s]);
                    if (kids != null) kids[ci++] = node;
                }
                int root = outRoot >= 0 ? roots[outRoot] : roots[0];
                double vol = v;
                for (int s = 0; s < nr; s++) {
                    vol += compVol[roots[s]];
                    if (roots[s] != root) uf[roots[s]] = root;
                }
                for (int q = 0; q < gn; q++) { uf[grp[q]] = root; addOwn(top, grp[q]); }
                compVol[root] = outRoot >= 0 ? 0 : vol;
                compNode[root] = top;
            }
            o = e;
        }
        // roots of sealed regions: capacity is everything they hold
        for (int c = 0; c < n; c++) {
            if (frac[c] == 0 || find(uf, c) != c) continue;
            int node = compNode[c];
            if (node != OUT && parent[node] < 0) cap[node] = compVol[c];
        }
        // dents: a subtree whose lowest cell sits less than pitDepth below its spill saddle holds nothing;
        // its volume counts as its parent's own volume, filled once the parent's water rises over it.
        // Children are created before their parents, so one pass up and one pass down suffice.
        double[] bottom = new double[nNodes];
        for (int a = 1; a < nNodes; a++) {
            bottom[a] = mergeH[a];
            if (children[a] != null) for (int ch : children[a]) bottom[a] = Math.min(bottom[a], bottom[ch]);
        }
        for (int a = nNodes - 1; a >= 1; a--) {
            int p = parent[a];
            pit[a] = p >= 0 && ((p > 0 && pit[p]) || spillH[a] - bottom[a] < pitDepth);
        }
        for (int a = 1; a < nNodes; a++) {
            if (pit[a]) { cap[a] = 0; ownCap[a] = 0; continue; }
        }
        for (int a = 1; a < nNodes; a++) {
            if (pit[a]) continue;
            double kids = 0;
            if (children[a] != null) for (int ch : children[a]) kids += cap[ch];
            ownCap[a] = cap[a] - kids;
        }
    }

    private int neighbour(int c, int f) {
        switch (f) {
            case 0: return c - 1;
            case 1: return c + 1;
            case 2: return c - nx;
            case 3: return c + nx;
            case 4: return c - nx * ny;
            default: return c + nx * ny;
        }
    }

    private static int find(int[] uf, int a) {
        while (uf[a] != a) { uf[a] = uf[uf[a]]; a = uf[a]; }
        return a;
    }

    private int newNode(int lowest) {
        if (nNodes == parent.length) {
            int sz = nNodes * 2;
            parent = Arrays.copyOf(parent, sz); children = Arrays.copyOf(children, sz); entry = Arrays.copyOf(entry, sz);
            lowCell = Arrays.copyOf(lowCell, sz); cap = Arrays.copyOf(cap, sz); ownCap = Arrays.copyOf(ownCap, sz);
            water = Arrays.copyOf(water, sz); mergeH = Arrays.copyOf(mergeH, sz);
            spillH = Arrays.copyOf(spillH, sz); pit = Arrays.copyOf(pit, sz);
            ownCells = Arrays.copyOf(ownCells, sz); nOwn = Arrays.copyOf(nOwn, sz);
        }
        int a = nNodes++;
        parent[a] = -1; children[a] = null; entry[a] = -1; lowCell[a] = lowest;
        cap[a] = Double.POSITIVE_INFINITY; ownCap[a] = 0; water[a] = 0; mergeH[a] = 0;
        spillH[a] = Double.POSITIVE_INFINITY; pit[a] = false;
        ownCells[a] = new int[4]; nOwn[a] = 0;
        return a;
    }

    private void addOwn(int node, int c) {
        owner[c] = node;
        if (node == OUT) return;
        if (nOwn[node] == ownCells[node].length) ownCells[node] = Arrays.copyOf(ownCells[node], nOwn[node] * 2);
        ownCells[node][nOwn[node]++] = c;
    }

    /** The pocket a drop in cell c runs down to. */
    public int leafOf(int c) {
        while (down[c] >= 0) c = down[c];
        return owner[c];
    }

    // ------------------------------------------------------------------ water

    private boolean full(int node) {
        return node != OUT && water[node] >= ownCap[node] - 1e-9 * Math.max(1, cap[node]);
    }

    /**
     * Pours volume v (m³) at a point. Returns how much stayed in the graph; the rest left through the
     * outlet ({@link #takeOutflow()}) or found a sealed region full ({@link #excess}). A point in rock
     * moves up to the first open cell above it; with none the water is returned to the caller unplaced.
     */
    public double pour(float x, float y, float z, double v) {
        int c = cellAt(x, y, z);
        int i = c < 0 ? -1 : c % nx, k = c < 0 ? -1 : c / (nx * ny);
        int j = c < 0 ? -1 : (c / nx) % ny;
        while (c >= 0 && frac[c] == 0) { j++; c = j < ny ? idx(i, j, k) : -1; }
        if (c < 0) return 0;
        return pourCell(c, v);
    }

    public double pourCell(int c, double v) {
        double kept = v;
        int node = leafOf(c);
        if (node < 0) return 0;
        int guard = 0;
        while (v > 0) {
            if (++guard > 10 * nNodes + 100) throw new IllegalStateException("pour did not settle");
            if (node == OUT) { outflow += v; kept -= v; return kept; }
            int[] kids = children[node];
            int open = -1;
            if (kids != null) for (int ch : kids) if (!full(ch)) { open = ch; break; }
            if (open >= 0) { node = entry[open]; continue; }
            double room = ownCap[node] - water[node];
            double add = Math.min(room, v);
            if (add > 0) { water[node] += add; v -= add; }
            if (v <= 0) break;
            if (parent[node] < 0) { excess += v; kept -= v; return kept; }
            node = parent[node];
        }
        return kept;
    }

    /** Water that left through the outlet since the last call. */
    public double takeOutflow() { double o = outflow; outflow = 0; return o; }

    /** All water held in the graph. */
    public double totalWater() {
        double s = 0;
        for (int a = 1; a < nNodes; a++) s += water[a];
        return s;
    }

    /**
     * Water in the basin that holds the point: the subtree under the highest node above its pocket
     * that is not the outlet. For a sealed cave that is the whole cave; for open ground it is the
     * catchment that drains past the point before spilling out.
     */
    public double waterInRegionOf(float x, float y, float z) {
        int c = cellAt(x, y, z);
        if (c < 0 || frac[c] == 0) return 0;
        int node = leafOf(c);
        if (node == OUT) return 0;
        while (parent[node] > 0) node = parent[node];
        return subtreeWater(node);
    }

    public double subtreeWater(int node) {
        double s = 0;
        int[] stack = new int[16];
        int sp = 0;
        stack[sp++] = node;
        while (sp > 0) {
            int a = stack[--sp];
            s += water[a];
            if (children[a] != null) for (int ch : children[a]) {
                if (sp == stack.length) stack = Arrays.copyOf(stack, sp * 2);
                stack[sp++] = ch;
            }
        }
        return s;
    }

    /** Water under the pocket that a drop at the point runs to, and everything that pocket merged into below its top. */
    public int pocketAt(float x, float y, float z) {
        int c = cellAt(x, y, z);
        return c < 0 || frac[c] == 0 ? -1 : leafOf(c);
    }

    public int nodeCount() { return nNodes; }
    public int parentOf(int node) { return parent[node]; }
    public double capacity(int node) { return cap[node]; }
    public double waterOf(int node) { return water[node]; }

    /**
     * Height of the water surface in a node's own volume, or NaN when its own volume is dry. Own water
     * only exists once every child is full, so the surface is where the subtree's cells, filled from the
     * bottom, hold the subtree's water. Cells at the same height fill together, linearly through the cell
     * (a flat floor split between a pocket and its saddle still gets one level).
     */
    public double level(int node) {
        if (node == OUT || water[node] <= 0) return Double.NaN;
        double w = subtreeWater(node);
        int cnt = 0;
        int[] stack = new int[16];
        int sp = 0;
        stack[sp++] = node;
        int[] cells = new int[64];
        while (sp > 0) {
            int a = stack[--sp];
            if (cnt + nOwn[a] > cells.length) cells = Arrays.copyOf(cells, Math.max(cells.length * 2, cnt + nOwn[a]));
            System.arraycopy(ownCells[a], 0, cells, cnt, nOwn[a]);
            cnt += nOwn[a];
            if (children[a] != null) for (int ch : children[a]) {
                if (sp == stack.length) stack = Arrays.copyOf(stack, sp * 2);
                stack[sp++] = ch;
            }
        }
        Integer[] cs = new Integer[cnt];
        for (int q = 0; q < cnt; q++) cs[q] = cells[q];
        Arrays.sort(cs, (x, y) -> Double.compare(hgt[x], hgt[y]));
        int a = 0;
        while (a < cnt) {
            int b = a;
            double layer = 0;
            while (b < cnt && hgt[cs[b]] == hgt[cs[a]]) layer += cellVolume(cs[b++]);
            if (w <= layer || b == cnt) return hgt[cs[a]] - H * 0.5 + H * Math.min(1, w / layer);
            w -= layer;
            a = b;
        }
        return Double.NaN;
    }

    /** The water surface over the point: the level of the node whose own volume holds its cell, or NaN when dry. */
    public double levelAt(float x, float y, float z) {
        int c = cellAt(x, y, z);
        if (c < 0 || frac[c] == 0 || owner[c] == OUT) return Double.NaN;
        int node = owner[c];
        while (pit[node] && water[node] <= 0 && parent[node] > 0) node = parent[node]; // a dent under a lake
        double l = level(node);
        return l >= hgt[c] - H * 0.5 ? l : Double.NaN;
    }

    /** True when the cell holding the point is under water. */
    public boolean wet(float x, float y, float z) {
        double l = levelAt(x, y, z);
        int c = cellAt(x, y, z);
        return !Double.isNaN(l) && l >= hgt[c];
    }

    // ------------------------------------------------------------------ edits

    /**
     * Builds the graph for the changed terrain and re-pours the old water: each node's water at its
     * lowest own cell, lowest nodes first, so pockets refill in the order they were full. Water whose
     * cell is now rock rises to the first open cell above it. Returns the new graph; its outflow and
     * excess carry what could not stay.
     */
    public BasinGraph rebuild(SdfFn sdf) {
        BasinGraph g = new BasinGraph(sdf, height, ox, oy, oz, H, nx, ny, nz, pitDepth);
        Integer[] nodes = new Integer[Math.max(0, nNodes - 1)];
        for (int a = 1; a < nNodes; a++) nodes[a - 1] = a;
        Arrays.sort(nodes, (a, b) -> Double.compare(mergeH[a], mergeH[b]));
        for (int a : nodes) {
            if (water[a] <= 0) continue;
            int c = lowCell[a];
            g.pour(cx(c), cy(c), cz(c), water[a]);
        }
        g.excess += excess;
        g.outflow += outflow;
        return g;
    }

    /**
     * Points for drawing the stored water, one per wet cell (x, y, z): the cell centre when the cell is
     * under the surface, lowered to sit just under the surface in the top cell. Flat height only; with
     * radial height every point is a cell centre. Returns the number of points written (out grows as needed).
     */
    public float[] waterPoints(float[] out, int[] count) {
        double[] lv = new double[nNodes];
        Arrays.fill(lv, Double.NaN);
        for (int a = 1; a < nNodes; a++) if (water[a] > 0) lv[a] = level(a);
        int k = 0;
        for (int c = 0; c < frac.length; c++) {
            if (frac[c] == 0 || owner[c] <= 0) continue;
            int node = owner[c];
            while (pit[node] && water[node] <= 0 && parent[node] > 0) node = parent[node];
            double l = lv[node];
            if (Double.isNaN(l) || l <= hgt[c] - H * 0.5) continue;
            if (k + 3 > out.length) out = Arrays.copyOf(out, Math.max(1024, out.length * 2));
            float y = cy(c);
            if (l < hgt[c] + H * 0.5 && height.at(0, 1, 0) == 1) y = (float) (l - H * 0.5);
            out[k++] = cx(c); out[k++] = y; out[k++] = cz(c);
        }
        count[0] = k / 3;
        return out;
    }

    /** Water held in cells whose centre is below height h (a partly filled cell counts by its depth). */
    public double waterBelow(double h) {
        double[] lv = new double[nNodes];
        Arrays.fill(lv, Double.NaN);
        for (int a = 1; a < nNodes; a++) if (water[a] > 0) lv[a] = level(a);
        double v = 0;
        for (int c = 0; c < frac.length; c++) {
            if (frac[c] == 0 || owner[c] <= 0 || hgt[c] >= h) continue;
            int node = owner[c];
            while (pit[node] && water[node] <= 0 && parent[node] > 0) node = parent[node];
            double l = lv[node];
            if (Double.isNaN(l)) continue;
            double f = (l - (hgt[c] - H * 0.5)) / H;
            if (f > 0) v += cellVolume(c) * Math.min(1, f);
        }
        return v;
    }

    /** Short description for logs and tests. */
    public String describe() {
        StringBuilder sb = new StringBuilder();
        for (int a = 1; a < nNodes; a++)
            sb.append(String.format("node %d parent %d cap %.3f own %.3f water %.3f mergeH %.2f kids %s%n",
                    a, parent[a], cap[a], ownCap[a], water[a], mergeH[a], children[a] == null ? "-" : Arrays.toString(children[a])));
        return sb.toString();
    }

    /** Leaf nodes (pockets). */
    public List<Integer> pockets() {
        List<Integer> l = new ArrayList<>();
        for (int a = 1; a < nNodes; a++) if (children[a] == null) l.add(a);
        return l;
    }
}
