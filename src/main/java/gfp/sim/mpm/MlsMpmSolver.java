package gfp.sim.mpm;

import gfp.math.Mat3;
import gfp.math.Svd3;
import gfp.sdf.SdfGrid;
import gfp.sim.ActiveSolver;
import gfp.sim.Par;
import gfp.sim.Particles;
import gfp.sim.SimParams;

import java.util.Arrays;

/**
 * Path A: MLS-MPM (Hu et al. 2018) on a sparse block grid.
 *
 * Water: weakly compressible (Tait equation of state on the volume ratio J), no tension.
 * Sand: Drucker-Prager elastoplasticity with Hencky strain (Klar et al. 2016).
 * Wet sand (faked): sand near water gets a higher friction angle and a small tensile (cohesive) limit.
 * Both materials share one grid, so they couple through the grid velocity with no porosity model.
 *
 * The CPU structure mirrors the GPU plan: particles are bucketed by grid block, and P2G runs in
 * eight colour passes so that no two threads write the same node, with no float atomics needed.
 */
public final class MlsMpmSolver implements ActiveSolver {
    private Particles p;
    private SdfGrid world;
    private SimParams prm;
    private Par par;
    private final SparseGrid grid = new SparseGrid();
    private final Stats stats = new Stats();

    private float dx, invDx, vol0, massWater, massSand;
    private float sandMu, sandLambda, waterBulk;

    // per-particle state
    private float[] C;      // affine velocity, 9 per particle
    private float[] F;      // deformation gradient (sand), 9 per particle
    private float[] tau;    // Kirchhoff stress (sand), 9 per particle
    private float[] J;      // volume ratio (water)
    private boolean[] wet;  // sand touching water (fake wet sand)

    // bucketing
    private int[] pBlock = new int[0], order = new int[0], blockStart = new int[0];
    private int[] nbr = new int[0];          // per block: 8 neighbour block ids (+0/+1 per axis)
    private int[][] colorBlocks = new int[8][];
    private int[] colorCount = new int[8];

    @Override public String name() { return "A: MLS-MPM"; }

    @Override
    public void init(Particles particles, SdfGrid world, SimParams params) {
        this.p = particles; this.world = world; this.prm = params;
        this.par = new Par(params.threads);
        dx = params.dx; invDx = 1f / dx;
        float s = params.spacing();
        vol0 = s * s * s;
        massWater = vol0 * params.waterDensity;
        massSand = vol0 * params.sandDensity;
        float E = params.sandYoung, nu = params.sandPoisson;
        sandMu = E / (2 * (1 + nu));
        sandLambda = E * nu / ((1 + nu) * (1 - 2 * nu));
        waterBulk = params.waterDensity * params.waterSoundSpeed * params.waterSoundSpeed;

        int n = p.count;
        C = new float[9 * n];
        F = new float[9 * n];
        tau = new float[9 * n];
        J = new float[n];
        wet = new boolean[n];
        for (int i = 0; i < n; i++) { Mat3.identity(F, 9 * i); J[i] = 1f; }
        for (int c = 0; c < 8; c++) colorBlocks[c] = new int[64];
    }

    /** Path A is the sand accuracy reference only; it has no sleeping, so the resting tier is not wired to it. */
    @Override public void reload() { throw new UnsupportedOperationException("Path A does not support the resting tier"); }

    @Override public Particles particles() { return p; }
    @Override public Stats stats() { return stats; }

    private float waveSpeed() {
        float sandWave = (float) Math.sqrt((sandLambda + 2 * sandMu) / prm.sandDensity);
        return Math.max(prm.waterSoundSpeed, sandWave);
    }

    @Override
    public void stepFrame(float frameDt) {
        long t0 = System.nanoTime();
        float t = 0;
        int steps = 0;
        float c = waveSpeed();
        while (t < frameDt - 1e-7f && steps < prm.maxSubsteps) {
            float vmax = maxSpeed();
            float dt = prm.cfl * dx / (c + vmax);
            dt = Math.min(dt, frameDt - t);
            substep(dt);
            t += dt;
            steps++;
        }
        stats.substeps = steps;
        stats.frameMillis = (System.nanoTime() - t0) / 1e6;
        stats.maxSpeed = maxSpeed();
        stats.activeBlocks = grid.blockCount;
        double sumJ = 0; int nw = 0;
        for (int i = 0; i < p.count; i++) if (p.mat[i] == Particles.WATER) { sumJ += 1.0 / J[i]; nw++; }
        stats.waterCompression = nw == 0 ? 1 : sumJ / nw;
    }

    private float maxSpeed() {
        float m = 0;
        for (int i = 0; i < p.count; i++) {
            float v2 = p.vx[i] * p.vx[i] + p.vy[i] * p.vy[i] + p.vz[i] * p.vz[i];
            if (v2 > m) m = v2;
        }
        return (float) Math.sqrt(m);
    }

    // ------------------------------------------------------------------ substep

    private void substep(float dt) {
        buildBuckets();
        p2g(dt);
        gridUpdate(dt);
        g2p(dt);
    }

    private void buildBuckets() {
        int n = p.count;
        if (pBlock.length < n) { pBlock = new int[n]; order = new int[n]; }
        grid.clear();
        for (int i = 0; i < n; i++) {
            int i0 = (int) Math.floor(p.x[i] * invDx - 0.5f);
            int j0 = (int) Math.floor(p.y[i] * invDx - 0.5f);
            int k0 = (int) Math.floor(p.z[i] * invDx - 0.5f);
            int bi = i0 >> 2, bj = j0 >> 2, bk = k0 >> 2;
            pBlock[i] = grid.touch(bi, bj, bk);
            int bi1 = (i0 + 2) >> 2, bj1 = (j0 + 2) >> 2, bk1 = (k0 + 2) >> 2;
            if (bi1 != bi || bj1 != bj || bk1 != bk) {
                for (int a = bi; a <= bi1; a++)
                    for (int b = bj; b <= bj1; b++)
                        for (int cc = bk; cc <= bk1; cc++) grid.touch(a, b, cc);
            }
        }
        int nb = grid.blockCount;
        // neighbour table
        if (nbr.length < nb * 8) nbr = new int[nb * 16];
        for (int b = 0; b < nb; b++) {
            for (int s = 0; s < 8; s++) {
                nbr[b * 8 + s] = grid.find(grid.bx[b] + (s & 1), grid.by[b] + ((s >> 1) & 1), grid.bz[b] + ((s >> 2) & 1));
            }
        }
        // counting sort of particles by block
        if (blockStart.length < nb + 1) blockStart = new int[nb * 2 + 1];
        Arrays.fill(blockStart, 0, nb + 1, 0);
        for (int i = 0; i < n; i++) blockStart[pBlock[i] + 1]++;
        for (int b = 0; b < nb; b++) blockStart[b + 1] += blockStart[b];
        int[] cursor = Arrays.copyOf(blockStart, nb);
        for (int i = 0; i < n; i++) order[cursor[pBlock[i]]++] = i;
        // colour lists (only blocks that own particles)
        Arrays.fill(colorCount, 0);
        for (int b = 0; b < nb; b++) {
            if (blockStart[b + 1] == blockStart[b]) continue;
            int col = (grid.bx[b] & 1) | ((grid.by[b] & 1) << 1) | ((grid.bz[b] & 1) << 2);
            if (colorCount[col] == colorBlocks[col].length) colorBlocks[col] = Arrays.copyOf(colorBlocks[col], colorCount[col] * 2);
            colorBlocks[col][colorCount[col]++] = b;
        }
    }

    /** Node index for global node (gi,gj,gk) given the particle's base block and base node. */
    private int nodeIndex(int baseBlock, int i0, int j0, int k0, int gi, int gj, int gk) {
        int sx = (gi >> 2) - (i0 >> 2), sy = (gj >> 2) - (j0 >> 2), sz = (gk >> 2) - (k0 >> 2);
        int b = nbr[baseBlock * 8 + sx + 2 * sy + 4 * sz];
        return b * SparseGrid.B3 + ((gi & 3) + 4 * ((gj & 3) + 4 * (gk & 3)));
    }

    private void p2g(float dt) {
        final float stressScale = -dt * vol0 * 4 * invDx * invDx;
        for (int col = 0; col < 8; col++) {
            final int[] blocks = colorBlocks[col];
            par.forEach(colorCount[col], (lo, hi) -> {
                float[] w = new float[9];
                float[] A = new float[9];
                for (int bb = lo; bb < hi; bb++) {
                    int b = blocks[bb];
                    for (int o = blockStart[b]; o < blockStart[b + 1]; o++) {
                        int i = order[o];
                        float m;
                        boolean sand = p.mat[i] == Particles.SAND;
                        // affine momentum matrix A = stressScale * tau + m * C
                        if (sand) {
                            m = massSand;
                            for (int q = 0; q < 9; q++) A[q] = stressScale * tau[9 * i + q] + m * C[9 * i + q];
                        } else {
                            m = massWater;
                            float Ji = J[i];
                            float pres = waterBulk / 7f * ((float) Math.pow(Ji, -7) - 1f);
                            if (pres < 0) pres = 0;
                            float diag = stressScale * (-pres * Ji);
                            for (int q = 0; q < 9; q++) A[q] = m * C[9 * i + q];
                            A[0] += diag; A[4] += diag; A[8] += diag;
                        }
                        float px = p.x[i] * invDx, py = p.y[i] * invDx, pz = p.z[i] * invDx;
                        int i0 = (int) Math.floor(px - 0.5f), j0 = (int) Math.floor(py - 0.5f), k0 = (int) Math.floor(pz - 0.5f);
                        weights(px - i0, w, 0); weights(py - j0, w, 3); weights(pz - k0, w, 6);
                        float mvx = m * p.vx[i], mvy = m * p.vy[i], mvz = m * p.vz[i];
                        for (int c = 0; c < 3; c++) {
                            float dz = (c - (pz - k0)) * dx;
                            for (int bq = 0; bq < 3; bq++) {
                                float dy = (bq - (py - j0)) * dx;
                                for (int a = 0; a < 3; a++) {
                                    float dxp = (a - (px - i0)) * dx;
                                    float wt = w[a] * w[3 + bq] * w[6 + c];
                                    int nd = nodeIndex(b, i0, j0, k0, i0 + a, j0 + bq, k0 + c);
                                    grid.mass[nd] += wt * m;
                                    if (sand) grid.msand[nd] += wt * m;
                                    grid.mvx[nd] += wt * (mvx + A[0] * dxp + A[1] * dy + A[2] * dz);
                                    grid.mvy[nd] += wt * (mvy + A[3] * dxp + A[4] * dy + A[5] * dz);
                                    grid.mvz[nd] += wt * (mvz + A[6] * dxp + A[7] * dy + A[8] * dz);
                                }
                            }
                        }
                    }
                }
            }, 4);
        }
    }

    private static void weights(float f, float[] w, int o) {
        // f in [0.5, 1.5): quadratic B-spline weights for nodes base, base+1, base+2
        float a = 1.5f - f, b = f - 1f, c = f - 0.5f;
        w[o] = 0.5f * a * a;
        w[o + 1] = 0.75f - b * b;
        w[o + 2] = 0.5f * c * c;
    }

    private void gridUpdate(float dt) {
        final float wallMu = prm.sandWallFriction;
        final float boundaryBand = 0.3f * dx;
        par.forEach(grid.blockCount, (lo, hi) -> {
            float[] n = new float[3], gv = new float[3];
            for (int b = lo; b < hi; b++) {
                int bi = grid.bx[b] * 4, bj = grid.by[b] * 4, bk = grid.bz[b] * 4;
                for (int l = 0; l < SparseGrid.B3; l++) {
                    int nd = b * SparseGrid.B3 + l;
                    float m = grid.mass[nd];
                    if (m <= 0) continue;
                    float wx = (bi + (l & 3)) * dx, wy = (bj + ((l >> 2) & 3)) * dx, wz = (bk + (l >> 4)) * dx;
                    prm.gravityAt(wx, wy, wz, gv);
                    float vx = grid.mvx[nd] / m + dt * gv[0], vy = grid.mvy[nd] / m + dt * gv[1], vz = grid.mvz[nd] / m + dt * gv[2];
                    float phi = world.sample(wx, wy, wz);
                    // nodes on or just inside the surface get the boundary condition (a band of 0.3 dx keeps
                    // the layer of nodes the bottom particles rest on from being frictionless)
                    if (phi < boundaryBand) {
                        world.gradient(wx, wy, wz, n);
                        float vn = vx * n[0] + vy * n[1] + vz * n[2];
                        if (vn < 0) {
                            vx -= vn * n[0]; vy -= vn * n[1]; vz -= vn * n[2];
                            float mu = wallMu * (grid.msand[nd] / m);
                            if (mu > 0) {
                                float vt = (float) Math.sqrt(vx * vx + vy * vy + vz * vz);
                                float scale = vt > 1e-9f ? Math.max(0f, 1f + mu * vn / vt) : 0f;
                                vx *= scale; vy *= scale; vz *= scale;
                            }
                        }
                    }
                    grid.mvx[nd] = vx; grid.mvy[nd] = vy; grid.mvz[nd] = vz;   // now velocities
                }
            }
        }, 8);
    }

    private void g2p(float dt) {
        final float sinPhi = (float) Math.sin(Math.toRadians(prm.sandFrictionDeg));
        final float alphaDry = (float) (Math.sqrt(2.0 / 3.0) * 2 * sinPhi / (3 - sinPhi));
        final float sinWet = (float) Math.sin(Math.toRadians(Math.min(prm.sandFrictionDeg + 12, 60)));
        final float alphaWet = (float) (Math.sqrt(2.0 / 3.0) * 2 * sinWet / (3 - sinWet));
        final float wetTension = prm.wetCohesion * 0.02f;
        par.forRange(p.count, (lo, hi) -> {
            float[] w = new float[9];
            float[] nrm = new float[3];
            float[] tmp = new float[9], Fn = new float[9];
            float[] U = new float[9], V = new float[9], S = new float[3];
            for (int i = lo; i < hi; i++) {
                float px = p.x[i] * invDx, py = p.y[i] * invDx, pz = p.z[i] * invDx;
                int i0 = (int) Math.floor(px - 0.5f), j0 = (int) Math.floor(py - 0.5f), k0 = (int) Math.floor(pz - 0.5f);
                weights(px - i0, w, 0); weights(py - j0, w, 3); weights(pz - k0, w, 6);
                int b = pBlock[i];
                float vx = 0, vy = 0, vz = 0;
                float c00 = 0, c01 = 0, c02 = 0, c10 = 0, c11 = 0, c12 = 0, c20 = 0, c21 = 0, c22 = 0;
                float waterW = 0;
                for (int c = 0; c < 3; c++) {
                    float dz = (c - (pz - k0)) * dx;
                    for (int bq = 0; bq < 3; bq++) {
                        float dy = (bq - (py - j0)) * dx;
                        for (int a = 0; a < 3; a++) {
                            float dxp = (a - (px - i0)) * dx;
                            float wt = w[a] * w[3 + bq] * w[6 + c];
                            int nd = nodeIndex(b, i0, j0, k0, i0 + a, j0 + bq, k0 + c);
                            float gx = grid.mvx[nd], gy = grid.mvy[nd], gz = grid.mvz[nd];
                            vx += wt * gx; vy += wt * gy; vz += wt * gz;
                            c00 += wt * gx * dxp; c01 += wt * gx * dy; c02 += wt * gx * dz;
                            c10 += wt * gy * dxp; c11 += wt * gy * dy; c12 += wt * gy * dz;
                            c20 += wt * gz * dxp; c21 += wt * gz * dy; c22 += wt * gz * dz;
                            float m = grid.mass[nd];
                            if (m > 0) waterW += wt * (m - grid.msand[nd]) / m;
                        }
                    }
                }
                float k = 4 * invDx * invDx;
                int o = 9 * i;
                C[o] = k * c00; C[o + 1] = k * c01; C[o + 2] = k * c02;
                C[o + 3] = k * c10; C[o + 4] = k * c11; C[o + 5] = k * c12;
                C[o + 6] = k * c20; C[o + 7] = k * c21; C[o + 8] = k * c22;

                float nx = p.x[i] + dt * vx, ny = p.y[i] + dt * vy, nz = p.z[i] + dt * vz;
                // particle-level SDF projection keeps particles out of thin walls the grid cannot resolve
                float phi = world.sample(nx, ny, nz);
                if (phi < 0) {
                    float gm = world.gradient(nx, ny, nz, nrm);
                    float dist = phi / gm;
                    nx -= dist * nrm[0]; ny -= dist * nrm[1]; nz -= dist * nrm[2];
                    float vn = vx * nrm[0] + vy * nrm[1] + vz * nrm[2];
                    if (vn < 0) { vx -= vn * nrm[0]; vy -= vn * nrm[1]; vz -= vn * nrm[2]; }
                }
                p.x[i] = nx; p.y[i] = ny; p.z[i] = nz;
                p.vx[i] = vx; p.vy[i] = vy; p.vz[i] = vz;

                if (p.mat[i] == Particles.WATER) {
                    float tr = C[o] + C[o + 4] + C[o + 8];
                    float Jn = J[i] * (1 + dt * tr);
                    J[i] = Math.max(0.5f, Math.min(Jn, 1f)); // no tension: free surface stays at rest volume
                } else {
                    boolean isWet = waterW > 0.15f;
                    wet[i] = isWet;
                    // F <- (I + dt C) F
                    for (int q = 0; q < 9; q++) tmp[q] = dt * C[o + q];
                    tmp[0] += 1; tmp[4] += 1; tmp[8] += 1;
                    Mat3.mul(tmp, 0, F, o, Fn, 0);
                    sandReturnMap(Fn, U, S, V, isWet ? alphaWet : alphaDry, isWet ? wetTension : 0f);
                    System.arraycopy(Fn, 0, F, o, 9);
                    // Kirchhoff stress tau = U diag(2 mu eps + lambda tr eps) U^T
                    float e0 = (float) Math.log(S[0]), e1 = (float) Math.log(S[1]), e2 = (float) Math.log(S[2]);
                    float tr = e0 + e1 + e2;
                    float t0 = 2 * sandMu * e0 + sandLambda * tr;
                    float t1 = 2 * sandMu * e1 + sandLambda * tr;
                    float t2 = 2 * sandMu * e2 + sandLambda * tr;
                    for (int r = 0; r < 3; r++)
                        for (int cc = 0; cc < 3; cc++)
                            tau[o + 3 * r + cc] = U[3 * r] * t0 * U[3 * cc] + U[3 * r + 1] * t1 * U[3 * cc + 1] + U[3 * r + 2] * t2 * U[3 * cc + 2];
                }
            }
        });
    }

    /**
     * Drucker-Prager return mapping on the Hencky strain (Klar et al. 2016, section 7.3), with an
     * optional tensile shift for faked cohesion. Rewrites F in place and leaves its SVD in U, S, V.
     */
    private void sandReturnMap(float[] Fm, float[] U, float[] S, float[] V, float alpha, float tensile) {
        Svd3.decompose(Fm, 0, U, 0, S, 0, V, 0);
        float e0 = (float) Math.log(Math.max(S[0], 1e-4f)) - tensile / 3;
        float e1 = (float) Math.log(Math.max(S[1], 1e-4f)) - tensile / 3;
        float e2 = (float) Math.log(Math.max(S[2], 1e-4f)) - tensile / 3;
        float tr = e0 + e1 + e2;
        float m = tr / 3;
        float h0 = e0 - m, h1 = e1 - m, h2 = e2 - m;
        float hn = (float) Math.sqrt(h0 * h0 + h1 * h1 + h2 * h2);
        if (tr >= 0 || hn < 1e-10f) {
            e0 = e1 = e2 = 0;  // expansion: stress-free tip of the cone
        } else {
            float dg = hn + (3 * sandLambda + 2 * sandMu) / (2 * sandMu) * tr * alpha;
            if (dg > 0) {
                float f = dg / hn;
                e0 -= f * h0; e1 -= f * h1; e2 -= f * h2;
            }
        }
        S[0] = (float) Math.exp(e0 + tensile / 3);
        S[1] = (float) Math.exp(e1 + tensile / 3);
        S[2] = (float) Math.exp(e2 + tensile / 3);
        // F = U S V^T
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                Fm[3 * r + c] = U[3 * r] * S[0] * V[3 * c] + U[3 * r + 1] * S[1] * V[3 * c + 1] + U[3 * r + 2] * S[2] * V[3 * c + 2];
    }

    /** True for sand particles that touched water in the last step (for rendering). */
    public boolean isWet(int i) { return wet != null && i < wet.length && wet[i]; }
}
