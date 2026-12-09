package gfp.sim.pbd;

import gfp.sdf.SdfGrid;
import gfp.sim.ActiveSolver;
import gfp.sim.Par;
import gfp.sim.Particles;
import gfp.sim.SimParams;

/**
 * Path C: position-based fluids (Macklin and Mueller 2013) for water and position-based granular
 * contacts with static and kinetic friction (Macklin et al. 2014, "Unified particle physics") for sand.
 *
 * Water: density constraint per particle (unilateral, no tension) with the s_corr term and XSPH viscosity.
 * Sand: contact constraints at particle diameter, with friction; sand counts toward water density,
 * so water rests on and around sand. Wet sand (faked): sand touching water gets cohesion and more friction.
 *
 * All constraint passes are Jacobi-style (read old, write own), which is the form that ports to GL compute.
 */
public final class PbdSolver implements ActiveSolver {
    private Particles p;
    private SdfGrid world;
    private SimParams prm;
    private Par par;
    private HashGrid hash;
    private final Stats stats = new Stats();

    private float s, h, radius;
    private float rho0, eps, wSelf, scorrDen, scorrK;
    private float poly6K, spikyK;
    private float invMassWater = 1f, invMassSand;

    private float[] px, py, pz;      // predicted positions
    private float[] lambda, density;
    private float[] dX, dY, dZ;      // per-iteration corrections
    private boolean[] wet;
    private int[] slow;               // consecutive slow substeps (sleeping)
    private float[] shock;            // per-particle inverse-mass scale from height (shock propagation)
    private float[] sx, sy, sz;       // stabilisation corrections

    @Override public String name() { return "C: PBF + PBD grains"; }

    @Override
    public void init(Particles particles, SdfGrid world, SimParams params) {
        this.p = particles; this.world = world; this.prm = params;
        this.par = new Par(params.threads);
        s = params.spacing();
        h = 2f * s;               // kernel radius: ~33 neighbours at rest
        radius = 0.5f * s;
        hash = new HashGrid(h);
        poly6K = (float) (315.0 / (64.0 * Math.PI * Math.pow(h, 9)));
        spikyK = (float) (-45.0 / (Math.PI * Math.pow(h, 6)));
        wSelf = poly6(0);
        invMassSand = params.waterDensity / params.sandDensity;

        // rest density and constraint-gradient scale from a perfect lattice (unit masses)
        double rho = 0, gsum = 0, gx = 0, gy = 0, gz = 0;
        int r = (int) Math.ceil(h / s);
        for (int k = -r; k <= r; k++)
            for (int j = -r; j <= r; j++)
                for (int i = -r; i <= r; i++) {
                    float dx = i * s, dy = j * s, dz = k * s;
                    float d = (float) Math.sqrt(dx * dx + dy * dy + dz * dz);
                    if (d >= h) continue;
                    rho += poly6(d * d);
                    if (d > 0) {
                        float g = spikyGrad(d);
                        double gxx = g * dx / d, gyy = g * dy / d, gzz = g * dz / d;
                        gsum += gxx * gxx + gyy * gyy + gzz * gzz;
                        gx += gxx; gy += gyy; gz += gzz;
                    }
                }
        rho0 = (float) rho;
        double gradSq = (gsum + gx * gx + gy * gy + gz * gz) / (rho * rho);
        eps = (float) (0.01 * gradSq);
        // s_corr strength expressed like a lambda for ~1% density error, so it is independent of kernel units
        scorrK = (float) (0.01 / gradSq);
        scorrDen = poly6((0.2f * h) * (0.2f * h));

        reload();
    }

    private float lastDt = 1f / 240f;

    @Override
    public void reload() {
        int n = p.count;
        if (px == null || px.length < n) {
            int cap = Math.max(n, px == null ? 0 : px.length * 3 / 2);
            px = new float[cap]; py = new float[cap]; pz = new float[cap];
            lambda = new float[cap]; density = new float[cap];
            dX = new float[cap]; dY = new float[cap]; dZ = new float[cap];
            wet = new boolean[cap];
            shock = new float[cap];
            slow = new int[cap];
            sx = new float[cap]; sy = new float[cap]; sz = new float[cap];
        }
        for (int i = 0; i < n; i++) slow[i] = Math.round(p.rest[i] / lastDt);
    }

    /** Inverse-mass scale exp(-k h), with h the height against gravity relative to the lowest particle. */
    private void computeHeights() {
        float[] gv = new float[3];
        prm.gravityAt(p.x[0], p.y[0], p.z[0], gv);
        float gl = (float) Math.sqrt(gv[0] * gv[0] + gv[1] * gv[1] + gv[2] * gv[2]);
        final float ux = -gv[0] / gl, uy = -gv[1] / gl, uz = -gv[2] / gl;   // "up"
        float lowest = Float.MAX_VALUE;
        for (int i = 0; i < p.count; i++) lowest = Math.min(lowest, p.x[i] * ux + p.y[i] * uy + p.z[i] * uz);
        final float base = lowest, k = prm.pbdShockK;
        par.forRange(p.count, (lo, hi) -> {
            for (int i = lo; i < hi; i++) shock[i] = (float) Math.exp(k * (p.x[i] * ux + p.y[i] * uy + p.z[i] * uz - base));
        });
    }

    /** One Jacobi pass of sand contact projection on the start-of-step positions, applied to both x and x*. */
    private void stabilize() {
        final float rest = s;
        par.forRange(p.count, (lo, hi) -> {
            float[] nrm = new float[3];
            for (int i = lo; i < hi; i++) {
                sx[i] = 0; sy[i] = 0; sz[i] = 0;
                if (p.mat[i] != Particles.SAND || asleep(i)) continue;
                float ax = 0, ay = 0, az = 0; int cnt = 0;
                int base = i * HashGrid.CAP, c = hash.nbrCount[i];
                for (int k = 0; k < c; k++) {
                    int j = hash.nbr[base + k];
                    if (p.mat[j] != Particles.SAND) continue;
                    float dx = p.x[i] - p.x[j], dy = p.y[i] - p.y[j], dz = p.z[i] - p.z[j];
                    float r = (float) Math.sqrt(dx * dx + dy * dy + dz * dz);
                    if (r >= rest || r < 1e-9f) continue;
                    float mi = shock[i], mj = shock[j];
                    float f = (rest - r) * mi / (mi + mj) / r;
                    ax += f * dx; ay += f * dy; az += f * dz; cnt++;
                }
                if (cnt > 0) { float sc = Math.min(1f, 1.5f / cnt); ax *= sc; ay *= sc; az *= sc; }
                float x = p.x[i] + ax, y = p.y[i] + ay, z = p.z[i] + az;
                float f = world.sample(x, y, z);
                if (f < radius * 4) {
                    float gm = world.gradient(x, y, z, nrm);
                    float phi = f / gm - radius;
                    if (phi < 0) { ax -= phi * nrm[0]; ay -= phi * nrm[1]; az -= phi * nrm[2]; }
                }
                sx[i] = ax; sy[i] = ay; sz[i] = az;
            }
        });
        par.forRange(p.count, (lo, hi) -> {
            for (int i = lo; i < hi; i++) {
                p.x[i] += sx[i]; p.y[i] += sy[i]; p.z[i] += sz[i];
                px[i] += sx[i]; py[i] += sy[i]; pz[i] += sz[i];
            }
        });
    }

    private float poly6(float r2) {
        float d = h * h - r2;
        return d > 0 ? poly6K * d * d * d : 0;
    }

    /** Magnitude factor of the spiky gradient (negative); multiply by the unit vector from j to i. */
    private float spikyGrad(float r) {
        float d = h - r;
        return d > 0 ? spikyK * d * d : 0;
    }

    @Override public Particles particles() { return p; }
    @Override public Stats stats() { return stats; }

    @Override
    public void stepFrame(float frameDt) {
        long t0 = System.nanoTime();
        int sub = prm.pbdSubsteps;
        float dt = frameDt / sub;
        lastDt = dt;
        for (int i = 0; i < sub; i++) substep(dt);
        stats.substeps = sub;
        stats.frameMillis = (System.nanoTime() - t0) / 1e6;
        float m = 0;
        double sumRho = 0; int nw = 0;
        for (int i = 0; i < p.count; i++) {
            float v2 = p.vx[i] * p.vx[i] + p.vy[i] * p.vy[i] + p.vz[i] * p.vz[i];
            if (v2 > m) m = v2;
            if (p.mat[i] == Particles.WATER && hash.nbrCount[i] >= 20) { sumRho += Math.max(density[i] / rho0, 1f); nw++; }
        }
        stats.maxSpeed = Math.sqrt(m);
        stats.waterCompression = nw == 0 ? 1 : sumRho / nw;
        stats.activeBlocks = 0;
    }

    private int sleepSteps = Integer.MAX_VALUE;

    /** Sand still for the sleep time: held in place, skips its own updates, still an obstacle (as on the GPU). */
    private boolean asleep(int i) { return p.mat[i] == Particles.SAND && slow[i] >= sleepSteps; }

    private void substep(float dt) {
        final int n = p.count;
        sleepSteps = Math.max(2, Math.round(prm.pbdSleepTime / dt));
        // predict
        par.forRange(n, (lo, hi) -> {
            float[] gv = new float[3];
            for (int i = lo; i < hi; i++) {
                if (asleep(i)) { p.vx[i] = 0; p.vy[i] = 0; p.vz[i] = 0; px[i] = p.x[i]; py[i] = p.y[i]; pz[i] = p.z[i]; continue; }
                prm.gravityAt(p.x[i], p.y[i], p.z[i], gv);
                p.vx[i] += dt * gv[0]; p.vy[i] += dt * gv[1]; p.vz[i] += dt * gv[2];
                px[i] = p.x[i] + dt * p.vx[i];
                py[i] = p.y[i] + dt * p.vy[i];
                pz[i] = p.z[i] + dt * p.vz[i];
            }
        });
        hash.build(px, py, pz, n, h, par);
        // a sleeping grain wakes when a neighbour moving faster than twice the sleep velocity touches it
        final float wake2 = 4f * prm.pbdSleepVelocity * prm.pbdSleepVelocity, s2 = s * s;
        par.forRange(n, (lo, hi) -> {
            for (int i = lo; i < hi; i++) {
                if (!asleep(i)) continue;
                int base = i * HashGrid.CAP, c = hash.nbrCount[i];
                for (int k = 0; k < c; k++) {
                    int j = hash.nbr[base + k];
                    float dx = px[i] - px[j], dy = py[i] - py[j], dz = pz[i] - pz[j];
                    if (dx * dx + dy * dy + dz * dz >= s2) continue;
                    if (p.vx[j] * p.vx[j] + p.vy[j] * p.vy[j] + p.vz[j] * p.vz[j] > wake2) { sx[i] = 1; break; }
                }
            }
        });
        for (int i = 0; i < n; i++) if (sx[i] == 1) { slow[i] = 0; sx[i] = 0; }
        markWet();
        computeHeights();
        // pre-stabilisation (Macklin et al. 2014, 5.2): resolve overlap that already exists at the start of
        // the step on both current and predicted positions, so it is not turned into velocity (jitter, creep)
        for (int it = 0; it < 2; it++) stabilize();
        for (int it = 0; it < prm.pbdIterations; it++) {
            computeLambda();
            computeCorrections();
            applyCorrections();
        }
        // velocities and XSPH viscosity
        par.forRange(n, (lo, hi) -> {
            for (int i = lo; i < hi; i++) {
                p.vx[i] = (px[i] - p.x[i]) / dt;
                p.vy[i] = (py[i] - p.y[i]) / dt;
                p.vz[i] = (pz[i] - p.z[i]) / dt;
            }
        });
        xsph(0.02f);
        // sleeping: sand that has stayed slower than the threshold for a while is held still. The time
        // condition keeps particles that are just starting to fall (|v| = g dt after one substep) awake.
        final float sleep2 = prm.pbdSleepVelocity * prm.pbdSleepVelocity;
        final int needSteps = Math.max(2, Math.round(prm.pbdSleepTime / dt));
        par.forRange(n, (lo, hi) -> {
            for (int i = lo; i < hi; i++) {
                if (p.mat[i] != Particles.SAND) continue;
                float v2 = p.vx[i] * p.vx[i] + p.vy[i] * p.vy[i] + p.vz[i] * p.vz[i];
                if (v2 >= sleep2) { slow[i] = 0; p.rest[i] = 0; continue; }
                if (slow[i] < Integer.MAX_VALUE / 2) slow[i]++;
                p.rest[i] = slow[i] * dt;
                if (slow[i] <= needSteps) continue;
                p.vx[i] = 0; p.vy[i] = 0; p.vz[i] = 0; px[i] = p.x[i]; py[i] = p.y[i]; pz[i] = p.z[i];
            }
        });
        System.arraycopy(px, 0, p.x, 0, n);
        System.arraycopy(py, 0, p.y, 0, n);
        System.arraycopy(pz, 0, p.z, 0, n);
    }

    private void markWet() {
        par.forRange(p.count, (lo, hi) -> {
            for (int i = lo; i < hi; i++) {
                if (p.mat[i] != Particles.SAND) { wet[i] = false; continue; }
                boolean w = false;
                int base = i * HashGrid.CAP, c = hash.nbrCount[i];
                for (int k = 0; k < c && !w; k++) if (p.mat[hash.nbr[base + k]] == Particles.WATER) w = true;
                wet[i] = w;
            }
        });
    }

    private void computeLambda() {
        par.forRange(p.count, (lo, hi) -> {
            for (int i = lo; i < hi; i++) {
                if (p.mat[i] != Particles.WATER) { lambda[i] = 0; continue; }
                float rho = wSelf, gsum = 0, gx = 0, gy = 0, gz = 0;
                int base = i * HashGrid.CAP, c = hash.nbrCount[i];
                for (int k = 0; k < c; k++) {
                    int j = hash.nbr[base + k];
                    float dx = px[i] - px[j], dy = py[i] - py[j], dz = pz[i] - pz[j];
                    float r2 = dx * dx + dy * dy + dz * dz;
                    rho += poly6(r2);
                    float r = (float) Math.sqrt(r2);
                    if (r > 1e-9f) {
                        float gr = spikyGrad(r) / (r * rho0);
                        float ax = gr * dx, ay = gr * dy, az = gr * dz;
                        gsum += ax * ax + ay * ay + az * az;
                        gx += ax; gy += ay; gz += az;
                    }
                }
                density[i] = rho;
                float C = rho / rho0 - 1f;
                if (C < 0) C = 0; // unilateral: no tension at the free surface
                lambda[i] = -C / (gsum + gx * gx + gy * gy + gz * gz + eps);
            }
        });
    }

    private void computeCorrections() {
        final float restSS = s, restSW = 0.9f * s;
        final float muS = prm.pbdStaticFriction, muK = prm.pbdKineticFriction;
        final float coh = prm.wetCohesion;
        final float invMS = invMassSand, invMW = invMassWater;
        par.forRange(p.count, (lo, hi) -> {
            for (int i = lo; i < hi; i++) {
                float ax = 0, ay = 0, az = 0;
                int base = i * HashGrid.CAP, c = hash.nbrCount[i];
                if (p.mat[i] == Particles.WATER) {
                    float li = lambda[i];
                    for (int k = 0; k < c; k++) {
                        int j = hash.nbr[base + k];
                        float dx = px[i] - px[j], dy = py[i] - py[j], dz = pz[i] - pz[j];
                        float r2 = dx * dx + dy * dy + dz * dz;
                        float r = (float) Math.sqrt(r2);
                        if (r < 1e-9f) continue;
                        float ratio = poly6(r2) / scorrDen;
                        float scorr = -scorrK * ratio * ratio * ratio * ratio;
                        float lj = p.mat[j] == Particles.WATER ? lambda[j] : 0f;
                        float f = (li + lj + scorr) * spikyGrad(r) / (r * rho0);
                        ax += f * dx; ay += f * dy; az += f * dz;
                    }
                    // safety clamp: never move more than half a spacing per iteration
                    float len2 = ax * ax + ay * ay + az * az, lim = 0.5f * s;
                    if (len2 > lim * lim) { float k = lim / (float) Math.sqrt(len2); ax *= k; ay *= k; az *= k; }
                    dX[i] = ax; dY[i] = ay; dZ[i] = az;
                } else if (asleep(i)) {
                    dX[i] = 0; dY[i] = 0; dZ[i] = 0;
                } else {
                    int cnt = 0;
                    float dxi = px[i] - p.x[i], dyi = py[i] - p.y[i], dzi = pz[i] - p.z[i];
                    float muSi = wet[i] ? muS * 1.4f : muS, muKi = wet[i] ? muK * 1.4f : muK;
                    for (int k = 0; k < c; k++) {
                        int j = hash.nbr[base + k];
                        boolean jSand = p.mat[j] == Particles.SAND;
                        float rest = jSand ? restSS : restSW;
                        float dx = px[i] - px[j], dy = py[i] - py[j], dz = pz[i] - pz[j];
                        float r = (float) Math.sqrt(dx * dx + dy * dy + dz * dz);
                        if (r < 1e-9f) continue;
                        float nx = dx / r, ny = dy / r, nz = dz / r;
                        float wi;
                        if (jSand) {
                            // shock propagation: lower particles act heavier, so piles stack in few iterations
                            float mi = invMS * shock[i], mj = invMS * shock[j];
                            wi = mi / (mi + mj);
                        } else wi = invMS / (invMS + invMW);
                        if (r < rest) {
                            float pen = rest - r;
                            ax += wi * pen * nx; ay += wi * pen * ny; az += wi * pen * nz;
                            cnt++;
                            if (jSand) {
                                // friction from relative displacement this substep
                                float rx = dxi - (px[j] - p.x[j]), ry = dyi - (py[j] - p.y[j]), rz = dzi - (pz[j] - p.z[j]);
                                float rn = rx * nx + ry * ny + rz * nz;
                                float tx = rx - rn * nx, ty = ry - rn * ny, tz = rz - rn * nz;
                                float tl = (float) Math.sqrt(tx * tx + ty * ty + tz * tz);
                                float scale = tl < muSi * pen ? 1f : Math.min(muKi * pen / Math.max(tl, 1e-12f), 1f);
                                ax -= wi * scale * tx; ay -= wi * scale * ty; az -= wi * scale * tz;
                            }
                        } else if (jSand && wet[i] && wet[j] && r < rest * 1.2f) {
                            float pull = coh * (r - rest) * wi;
                            ax -= pull * nx; ay -= pull * ny; az -= pull * nz;
                            cnt++;
                        }
                    }
                    float sc = cnt > 0 ? 1.5f / cnt : 0f;
                    if (sc > 1f) sc = 1f;
                    dX[i] = ax * sc; dY[i] = ay * sc; dZ[i] = az * sc;
                }
            }
        });
    }

    private void applyCorrections() {
        final float wallMu = prm.sandWallFriction;
        par.forRange(p.count, (lo, hi) -> {
            float[] nrm = new float[3];
            for (int i = lo; i < hi; i++) {
                if (asleep(i)) { px[i] = p.x[i]; py[i] = p.y[i]; pz[i] = p.z[i]; continue; }
                float x = px[i] + dX[i], y = py[i] + dY[i], z = pz[i] + dZ[i];
                float f = world.sample(x, y, z);
                float gm = f < radius * 4 ? world.gradient(x, y, z, nrm) : 1f;
                float phi = f / gm - radius;   // distance estimate, valid for non-exact fields
                if (phi < 0) {
                    x -= phi * nrm[0]; y -= phi * nrm[1]; z -= phi * nrm[2];
                    if (p.mat[i] == Particles.SAND) {
                        // Coulomb friction against the world on this substep's displacement
                        float rx = x - p.x[i], ry = y - p.y[i], rz = z - p.z[i];
                        float rn = rx * nrm[0] + ry * nrm[1] + rz * nrm[2];
                        float tx = rx - rn * nrm[0], ty = ry - rn * nrm[1], tz = rz - rn * nrm[2];
                        float tl = (float) Math.sqrt(tx * tx + ty * ty + tz * tz);
                        float pen = -phi;
                        float scale = tl < wallMu * pen ? 1f : Math.min(wallMu * pen / Math.max(tl, 1e-12f), 1f);
                        x -= scale * tx; y -= scale * ty; z -= scale * tz;
                    }
                }
                px[i] = x; py[i] = y; pz[i] = z;
            }
        });
    }

    private void xsph(float c) {
        final int n = p.count;
        float[] nvx = dX, nvy = dY, nvz = dZ; // reuse scratch
        par.forRange(n, (lo, hi) -> {
            for (int i = lo; i < hi; i++) {
                float vx = p.vx[i], vy = p.vy[i], vz = p.vz[i];
                if (p.mat[i] == Particles.WATER) {
                    float ax = 0, ay = 0, az = 0;
                    int base = i * HashGrid.CAP, cnt = hash.nbrCount[i];
                    for (int k = 0; k < cnt; k++) {
                        int j = hash.nbr[base + k];
                        if (p.mat[j] != Particles.WATER) continue;
                        float dx = px[i] - px[j], dy = py[i] - py[j], dz = pz[i] - pz[j];
                        float w = poly6(dx * dx + dy * dy + dz * dz) / wSelf;
                        ax += (p.vx[j] - vx) * w; ay += (p.vy[j] - vy) * w; az += (p.vz[j] - vz) * w;
                    }
                    vx += c * ax; vy += c * ay; vz += c * az;
                }
                nvx[i] = vx; nvy[i] = vy; nvz[i] = vz;
            }
        });
        System.arraycopy(nvx, 0, p.vx, 0, n);
        System.arraycopy(nvy, 0, p.vy, 0, n);
        System.arraycopy(nvz, 0, p.vz, 0, n);
    }

    public boolean isWet(int i) { return wet != null && i < wet.length && wet[i]; }
}
