package gfp.sim.gpu;

import gfp.sdf.Field;
import gfp.sim.ActiveSolver;
import gfp.sim.Particles;
import gfp.sim.RigidBody;
import gfp.sim.SimParams;
import org.lwjgl.BufferUtils;

import java.nio.ByteBuffer;
import java.nio.FloatBuffer;

import static org.lwjgl.opengl.GL45C.*;

/**
 * Path C on the GPU: the same PBF + PBD-grain step as {@link gfp.sim.pbd.PbdSolver}, as OpenGL 4.5 compute.
 * Neighbour search is a hashed uniform grid built by counting sort (atomic counts, a three-pass prefix scan,
 * scatter). Needs a current GL 4.5 context on the calling thread ({@link GlContext} makes a hidden one).
 *
 * Positions and velocities are read back once per frame so the benchmark and viewer can use them; a renderer
 * that draws straight from the position buffer ({@link #positionBuffer()}) can skip the readback.
 */
public final class GpuPbdSolver implements ActiveSolver {
    private static final int NBR_CAP = 64;

    private Particles p;
    private Field world;
    private GpuField field;
    private SimParams prm;
    private final Stats stats = new Stats();

    private int n, tableSize, blocks;
    private int ubo;
    private final int[] ssbo = new int[22];
    private int pPredictCount, pScanLocal, pScanBlocks, pScanAdd, pScatter, pNbr,
            pReorder, pStab, pLambda, pCorrectApply, pXsphFinish, pStats, pShape;
    /** CPU copy of the particles is stale (the GPU has stepped since the last readback). */
    private boolean cpuStale;
    private FloatBuffer readPart;
    private int timerQuery;
    private FloatBuffer readPos, readVel, readLam;
    private java.nio.IntBuffer readIds;
    /** Rigid bodies: count, first body-particle id of each, total body particles. */
    private int nb, bodyParticles;
    private int[] bodyFirst;
    private float simTime;
    private int pWake;
    private final java.util.List<float[]> wakeBoxes = new java.util.concurrent.CopyOnWriteArrayList<>();
    private FloatBuffer bodyRead;
    private float rho0;
    private float[] uniforms = new float[40];

    @Override public String name() { return "C: PBF + PBD grains (GPU)"; }

    @Override
    public void init(Particles particles, Field world, SimParams params) {
        this.p = particles; this.world = world; this.prm = params;
        field = GpuField.of(world);
        n = p.count;
        pPredictCount = compile(PbdKernels.PREDICT_COUNT);
        pScanLocal = compile(PbdKernels.SCAN_LOCAL);
        pScanBlocks = compile(PbdKernels.SCAN_BLOCKS);
        pScanAdd = compile(PbdKernels.SCAN_ADD);
        pScatter = compile(PbdKernels.SCATTER);
        pReorder = compile(PbdKernels.REORDER);
        pNbr = compile(PbdKernels.NEIGHBOURS);
        pStab = compile(PbdKernels.STABILIZE);
        pLambda = compile(PbdKernels.LAMBDA);
        pCorrectApply = compile(PbdKernels.CORRECT_APPLY);
        pXsphFinish = compile(PbdKernels.XSPH_FINISH);
        pStats = compile(PbdKernels.STATS);
        pShape = compile(PbdKernels.SHAPE_MATCH);
        pWake = compile(PbdKernels.WAKE_BOX);
        world.addEditListener((shape, carve) -> {
            float m = 2 * prm.spacing();
            if (shape instanceof gfp.sdf.Shape b) wakeBoxes.add(new float[]{b.minX() - m, b.minY() - m, b.minZ() - m, b.maxX() + m, b.maxY() + m, b.maxZ() + m});
            else wakeBoxes.add(new float[]{-1e30f, -1e30f, -1e30f, 1e30f, 1e30f, 1e30f});
        });
        initBodies();

        ubo = glCreateBuffers();
        glNamedBufferStorage(ubo, 160, GL_DYNAMIC_STORAGE_BIT);
        glBindBufferBase(GL_UNIFORM_BUFFER, 0, ubo);
        timerQuery = glGenQueries();
        if (PROFILE) { stageQ = new int[6]; glGenQueries(stageQ); }
        computeConstants();
        reload();
    }

    private int capacity;
    private float lastDt = 1f / 240f;

    /** Buffers for up to {@code cap} particles; the hash table is sized from the capacity. */
    private void allocate(int cap) {
        for (int b = 0; b < 19; b++) if (ssbo[b] != 0) glDeleteBuffers(ssbo[b]);
        capacity = cap;
        tableSize = Integer.highestOneBit(Math.max(cap * 2, 1 << 16) - 1) << 1;
        blocks = (tableSize + PbdKernels.SCAN_WG - 1) / PbdKernels.SCAN_WG;
        long n4 = 16L * cap;
        long groups = (cap + PbdKernels.WG - 1) / PbdKernels.WG;
        long bp = Math.max(1, bodyParticles), bodies = Math.max(1, nb);
        long[] sizes = {n4, n4, n4, n4, 8L * cap, 4L * tableSize, 4L * tableSize, 4L * cap, 4L * cap * NBR_CAP, 4L * cap, 4L * cap, 4L * Math.max(blocks, 1), 8L * cap, n4, n4, n4, 16L * groups,
                4L * cap, 4L * cap, 4L * bp, 16L * bp, 96L * bodies};
        for (int b = 0; b < ssbo.length; b++) {
            if (b >= 19 && ssbo[b] != 0) { glBindBufferBase(GL_SHADER_STORAGE_BUFFER, b, ssbo[b]); continue; }   // body data survives a grow
            ssbo[b] = glCreateBuffers();
            glNamedBufferStorage(ssbo[b], sizes[b], GL_DYNAMIC_STORAGE_BIT);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, b, ssbo[b]);
        }
        readPos = BufferUtils.createFloatBuffer(4 * cap);
        readVel = BufferUtils.createFloatBuffer(4 * cap);
        readIds = BufferUtils.createIntBuffer(cap);
        readLam = BufferUtils.createFloatBuffer(2 * cap);
        readPart = BufferUtils.createFloatBuffer((int) (4 * groups));
    }

    /** Uploads the particle set (count, positions, velocities, rest times), growing the buffers if needed. */
    @Override
    public void reload() {
        n = p.count;
        if (n > capacity || capacity == 0) allocate(Math.max(Math.max(n, 1), capacity * 3 / 2));
        upload(p, 0, n, 0);
        cpuStale = false;
    }

    /** Uploads particles [from, from + count) of src to GPU slots starting at {@code at}. */
    private void upload(Particles src, int from, int count, int at) {
        if (count <= 0) return;
        FloatBuffer pos = BufferUtils.createFloatBuffer(4 * count), vel = BufferUtils.createFloatBuffer(4 * count);
        java.nio.IntBuffer ids = BufferUtils.createIntBuffer(count);
        for (int i = from; i < from + count; i++) {
            float w = src.mat[i] == Particles.BODY ? 2 + src.body[i] : src.mat[i];
            pos.put(src.x[i]).put(src.y[i]).put(src.z[i]).put(w);
            vel.put(src.vx[i]).put(src.vy[i]).put(src.vz[i]).put(Math.round(src.rest[i] / lastDt));
            ids.put(src.mat[i] == Particles.BODY ? src.bodySlot[i] : -1);
        }
        glNamedBufferSubData(ssbo[0], 16L * at, pos.flip());
        glNamedBufferSubData(ssbo[1], 16L * at, vel.flip());
        glNamedBufferSubData(ssbo[17], 4L * at, ids.flip());
    }

    /**
     * Adds an emitter's particles at the end of the GPU set without touching the rest (a full reload copies
     * every particle). Grows the buffers through one readback when they are full.
     */
    @Override
    public void append(Particles batch) {
        if (batch.count == 0) return;
        if (n + batch.count > capacity) {
            particles();
            for (int i = 0; i < batch.count; i++) {
                int q = p.add(batch.x[i], batch.y[i], batch.z[i], batch.mat[i]);
                p.vx[q] = batch.vx[i]; p.vy[q] = batch.vy[i]; p.vz[q] = batch.vz[i];
            }
            reload();
            return;
        }
        upload(batch, 0, batch.count, n);
        n += batch.count;
        cpuStale = true;
    }

    /**
     * Rigid bodies: gives each body particle its slot in its body's rest shape (offsets from the centre of mass
     * at the start), and uploads the rest shapes and the body table.
     */
    private void initBodies() {
        nb = p.bodies.size();
        bodyFirst = new int[nb + 1];
        for (int b = 0; b < nb; b++) bodyFirst[b + 1] = bodyFirst[b] + p.bodies.get(b).particleCount;
        bodyParticles = bodyFirst[nb];
        if (nb == 0) return;
        int[] next = new int[nb];
        double[] cx = new double[nb], cy = new double[nb], cz = new double[nb];
        for (int i = 0; i < p.count; i++) {
            if (p.mat[i] != Particles.BODY) continue;
            int b = p.body[i];
            if (p.bodySlot[i] < 0) p.bodySlot[i] = bodyFirst[b] + next[b]++;
            cx[b] += p.x[i]; cy[b] += p.y[i]; cz[b] += p.z[i];
        }
        FloatBuffer rest = BufferUtils.createFloatBuffer(4 * bodyParticles);
        float[] r0 = new float[4 * bodyParticles];
        for (int b = 0; b < nb; b++) { int c = p.bodies.get(b).particleCount; cx[b] /= c; cy[b] /= c; cz[b] /= c; }
        for (int i = 0; i < p.count; i++) {
            if (p.mat[i] != Particles.BODY) continue;
            int b = p.body[i], id = p.bodySlot[i];
            r0[4 * id] = (float) (p.x[i] - cx[b]); r0[4 * id + 1] = (float) (p.y[i] - cy[b]); r0[4 * id + 2] = (float) (p.z[i] - cz[b]);
        }
        rest.put(r0).flip();
        ssbo[19] = glCreateBuffers(); glNamedBufferStorage(ssbo[19], 4L * bodyParticles, GL_DYNAMIC_STORAGE_BIT);
        ssbo[20] = glCreateBuffers(); glNamedBufferStorage(ssbo[20], rest, GL_DYNAMIC_STORAGE_BIT);
        FloatBuffer tab = BufferUtils.createFloatBuffer(24 * nb);
        for (int b = 0; b < nb; b++) {
            RigidBody rb = p.bodies.get(b);
            rb.cx = (float) cx[b]; rb.cy = (float) cy[b]; rb.cz = (float) cz[b];
            float[] t = {rb.cx, rb.cy, rb.cz, 0, 0, 0, 0, 1};
            if (rb.kinematic()) { float[] o = new float[7]; rb.motion.pose(0, o); t = new float[]{o[0], o[1], o[2], 0, o[3], o[4], o[5], o[6]}; }
            tab.put(new float[]{rb.cx, rb.cy, rb.cz, 0, 0, 0, 0, 1});
            tab.put(t);
            tab.put(Float.intBitsToFloat(bodyFirst[b])).put(Float.intBitsToFloat(rb.particleCount)).put(Float.intBitsToFloat(rb.kinematic() ? 1 : 0)).put(0);
            tab.put(rb.inverseMassRel(prm.waterDensity)).put(0).put(0).put(0);
        }
        ssbo[21] = glCreateBuffers(); glNamedBufferStorage(ssbo[21], tab.flip(), GL_DYNAMIC_STORAGE_BIT);
        bodyRead = BufferUtils.createFloatBuffer(24 * nb);
    }

    /** Kinematic bodies: target pose for the end of the coming substep. */
    private void uploadTargets(float t) {
        float[] o = new float[7];
        for (int b = 0; b < nb; b++) {
            RigidBody rb = p.bodies.get(b);
            if (!rb.kinematic()) continue;
            rb.motion.pose(t, o);
            glNamedBufferSubData(ssbo[21], 96L * b + 32, new float[]{o[0], o[1], o[2], 0, o[3], o[4], o[5], o[6]});
        }
    }

    private void readBodies() {
        if (nb == 0) return;
        glGetNamedBufferSubData(ssbo[21], 0, bodyRead.clear());
        for (int b = 0; b < nb; b++) {
            RigidBody rb = p.bodies.get(b);
            rb.cx = bodyRead.get(24 * b); rb.cy = bodyRead.get(24 * b + 1); rb.cz = bodyRead.get(24 * b + 2);
            rb.qx = bodyRead.get(24 * b + 4); rb.qy = bodyRead.get(24 * b + 5); rb.qz = bodyRead.get(24 * b + 6); rb.qw = bodyRead.get(24 * b + 7);
        }
    }

    /** The same constants as the CPU solver, from a perfect lattice. */
    private void computeConstants() {
        float s = prm.spacing(), h = 2f * s, radius = 0.5f * s;
        float poly6K = (float) (315.0 / (64.0 * Math.PI * Math.pow(h, 9)));
        float spikyK = (float) (-45.0 / (Math.PI * Math.pow(h, 6)));
        double rho = 0, gsum = 0, gx = 0, gy = 0, gz = 0;
        int r = (int) Math.ceil(h / s);
        for (int k = -r; k <= r; k++)
            for (int j = -r; j <= r; j++)
                for (int i = -r; i <= r; i++) {
                    float dx = i * s, dy = j * s, dz = k * s;
                    float d = (float) Math.sqrt(dx * dx + dy * dy + dz * dz);
                    if (d >= h) continue;
                    float q = h * h - d * d;
                    rho += poly6K * q * q * q;
                    if (d > 0) {
                        float hd = h - d;
                        float g = spikyK * hd * hd;
                        double a = g * dx / d, b = g * dy / d, c = g * dz / d;
                        gsum += a * a + b * b + c * c; gx += a; gy += b; gz += c;
                    }
                }
        rho0 = (float) rho;
        double gradSq = (gsum + gx * gx + gy * gy + gz * gz) / (rho * rho);
        float q0 = h * h, wSelf = poly6K * q0 * q0 * q0;
        float qd = h * h - (0.2f * h) * (0.2f * h), scorrDen = poly6K * qd * qd * qd;
        float[] g = new float[3];
        prm.gravityAt(0, 0, 0, g);
        float gl = prm.radialGravity ? Math.abs(prm.gravity) : 0;
        float[] u = {
                world.minX(), world.minY(), world.minZ(), world.spacing(),
                0, 0, 0, 0,
                prm.radialGravity ? 0 : g[0], prm.radialGravity ? 0 : g[1], prm.radialGravity ? 0 : g[2], prm.radialGravity ? 1 : 0,
                prm.centerX, prm.centerY, prm.centerZ, gl,
                h, s, radius, 0,                     // dt set per substep
                poly6K, spikyK, rho0, (float) (0.01 * gradSq),
                wSelf, scorrDen, (float) (0.01 / gradSq), prm.wetCohesion,
                prm.pbdStaticFriction, prm.pbdKineticFriction, prm.sandWallFriction, prm.waterDensity / prm.sandDensity,
                prm.pbdSleepVelocity, 0, prm.pbdShockK, 0,
        };
        System.arraycopy(u, 0, uniforms, 0, u.length);
    }

    private void uploadUniforms(float dt) {
        uniforms[19] = dt;
        uniforms[33] = Math.max(2, Math.round(prm.pbdSleepTime / dt));
        ByteBuffer b = BufferUtils.createByteBuffer(160);
        for (int i = 0; i < 36; i++) b.putFloat(uniforms[i]);
        b.putInt(n).putInt(tableSize - 1).putInt(NBR_CAP).putInt(tableSize);
        glNamedBufferSubData(ubo, 0, b.flip());
    }

    /**
     * The particle set on the CPU. Reading it copies every particle back from the GPU if the GPU has stepped
     * since the last copy; a frame that does not ask pays only for a few kilobytes of statistics.
     * -Dgfp.readback=true copies every frame, as before.
     */
    @Override public Particles particles() {
        if (cpuStale) readBack();
        return p;
    }
    private static final boolean ALWAYS_READBACK = Boolean.getBoolean("gfp.readback");

    /** Live particle count on the GPU (no readback). */
    public int count() { return n; }
    @Override public Stats stats() { return stats; }

    /** The GPU position buffer (vec4: xyz, material), for drawing without a readback. */
    public int positionBuffer() { return ssbo[0]; }

    @Override
    public void stepFrame(float frameDt) {
        long t0 = System.nanoTime();
        bindAll();
        field.sync();
        field.bind();
        int sub = prm.pbdSubsteps;
        float dt = frameDt / sub;
        lastDt = dt;
        uploadUniforms(dt);
        for (float[] b : wakeBoxes) {
            glUseProgram(pWake);
            glUniform3f(glGetUniformLocation(pWake, "uMin"), b[0], b[1], b[2]);
            glUniform3f(glGetUniformLocation(pWake, "uMax"), b[3], b[4], b[5]);
            if (n > 0) glDispatchCompute((n + PbdKernels.WG - 1) / PbdKernels.WG, 1, 1);
            barrier();
            wakeBoxes.remove(b);
        }
        glBeginQuery(GL_TIME_ELAPSED, timerQuery);
        for (int s = 0; s < sub; s++) {
            if (nb > 0) uploadTargets(simTime + (s + 1) * dt);
            substep();
            if (PROFILE) {
                long prev = glGetQueryObjecti64(stageQ[0], GL_QUERY_RESULT);
                for (int k = 1; k <= 5; k++) {
                    long t = glGetQueryObjecti64(stageQ[k], GL_QUERY_RESULT);
                    stageMs[k - 1] += (t - prev) / 1e6;
                    prev = t;
                }
            }
        }
        if (PROFILE) profiledFrames++;
        if (n > 0) run(pStats, n);
        glEndQuery(GL_TIME_ELAPSED);
        cpuStale = true;
        readStats();
        readBodies();
        simTime += frameDt;
        if (ALWAYS_READBACK) readBack();
        stats.substeps = sub;
        stats.frameMillis = (System.nanoTime() - t0) / 1e6;
        stats.gpuMillis = glGetQueryObjectui64(timerQuery, GL_QUERY_RESULT) / 1e6;
    }

    private void bindAll() {
        for (int b = 0; b < ssbo.length; b++) glBindBufferBase(GL_SHADER_STORAGE_BUFFER, b, ssbo[b]);
        glBindBufferBase(GL_UNIFORM_BUFFER, 0, ubo);
    }

    private void substep() {
        stage(0);
        // neighbour search: count (with predict), scan, scatter, lists
        glClearNamedBufferData(ssbo[5], GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, (java.nio.ByteBuffer) null);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
        run(pPredictCount, n);
        glUseProgram(pScanLocal);
        glDispatchCompute(blocks, 1, 1);
        barrier();
        glUseProgram(pScanBlocks);
        glUniform1ui(glGetUniformLocation(pScanBlocks, "uBlocks"), blocks);
        glDispatchCompute(1, 1, 1);
        barrier();
        glUseProgram(pScanAdd);
        glDispatchCompute(blocks, 1, 1);
        barrier();
        run(pScatter, n);
        stage(1);
        run(pReorder, n);
        // the reordered copies become the live buffers
        for (int b = 0; b < 3; b++) { int t = ssbo[b]; ssbo[b] = ssbo[13 + b]; ssbo[13 + b] = t; }
        for (int b = 0; b < 3; b++) { glBindBufferBase(GL_SHADER_STORAGE_BUFFER, b, ssbo[b]); glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 13 + b, ssbo[13 + b]); }
        swap(17, 18);
        run(pNbr, n);
        stage(2);
        for (int it = 0; it < 2; it++) { run(pStab, n); swap(0, 13); swap(2, 15); }
        stage(3);
        for (int it = 0; it < prm.pbdIterations; it++) {
            run(pLambda, n);
            run(pCorrectApply, n);
            swap(2, 3);   // the pass wrote the new prediction into delta
            if (nb > 0) { glUseProgram(pShape); glDispatchCompute(nb, 1, 1); barrier(); }
        }
        stage(4);
        run(pXsphFinish, n);
        swap(0, 13);      // the new positions were written to posT
        stage(5);
    }

    private void swap(int a, int b) {
        int t = ssbo[a]; ssbo[a] = ssbo[b]; ssbo[b] = t;
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, a, ssbo[a]);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, b, ssbo[b]);
    }

    // ---- optional per-stage GPU profile (-Dgfp.profile=true): timestamps between stages
    private static final boolean PROFILE = Boolean.getBoolean("gfp.profile");
    public static final String[] STAGES = {"predict+count+scan+scatter", "reorder+neighbours", "stabilise", "solve", "velocity+xsph+finish"};
    private final double[] stageMs = new double[5];
    private int[] stageQ;
    private int profiledFrames;

    private void stage(int k) {
        if (!PROFILE) return;
        glQueryCounter(stageQ[k], GL_TIMESTAMP);
    }

    /** Average GPU ms per frame for each stage, when profiling. */
    public double[] stageMillis() {
        double[] r = new double[5];
        for (int k = 0; k < 5; k++) r[k] = profiledFrames == 0 ? 0 : stageMs[k] / profiledFrames;
        return r;
    }

    private void run(int prog, int count) {
        glUseProgram(prog);
        glDispatchCompute((count + PbdKernels.WG - 1) / PbdKernels.WG, 1, 1);
        barrier();
    }

    private static void barrier() {
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    }

    /** Max speed and water compression from the per-workgroup partials (a few kB, not every particle). */
    private void readStats() {
        if (n == 0) { stats.maxSpeed = 0; stats.waterCompression = 1; return; }
        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
        int groups = (n + PbdKernels.WG - 1) / PbdKernels.WG;
        glGetNamedBufferSubData(ssbo[16], 0, readPart.clear().limit(4 * groups));
        double vmax2 = 0, sum = 0, cnt = 0;
        for (int g = 0; g < groups; g++) {
            vmax2 = Math.max(vmax2, readPart.get(4 * g));
            sum += readPart.get(4 * g + 1);
            cnt += readPart.get(4 * g + 2);
        }
        stats.maxSpeed = vmax2 >= 1e29 ? Double.NaN : Math.sqrt(vmax2);
        stats.waterCompression = cnt == 0 ? 1 : sum / cnt;
    }

    private void readBack() {
        cpuStale = false;
        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
        if (n == 0) return;
        glGetNamedBufferSubData(ssbo[0], 0, readPos.clear().limit(4 * n));
        glGetNamedBufferSubData(ssbo[1], 0, readVel.clear().limit(4 * n));
        glGetNamedBufferSubData(ssbo[17], 0, readIds.clear().limit(n));
        p.ensureCapacity(n);
        p.count = n;
        for (int i = 0; i < n; i++) {
            p.x[i] = readPos.get(4 * i); p.y[i] = readPos.get(4 * i + 1); p.z[i] = readPos.get(4 * i + 2);
            float w = readPos.get(4 * i + 3);   // particles are reordered on the GPU
            if (w > 1.5f) { p.mat[i] = Particles.BODY; p.body[i] = Math.round(w) - 2; p.bodySlot[i] = readIds.get(i); }
            else { p.mat[i] = (byte) Math.round(w); p.body[i] = -1; p.bodySlot[i] = -1; }
            float vx = readVel.get(4 * i), vy = readVel.get(4 * i + 1), vz = readVel.get(4 * i + 2);
            p.vx[i] = vx; p.vy[i] = vy; p.vz[i] = vz;
            p.rest[i] = readVel.get(4 * i + 3) * lastDt;
        }
    }

    private int compile(String src) {
        int sh = glCreateShader(GL_COMPUTE_SHADER);
        src = PbdKernels.prune(src.replace("#FIELD#", field.glsl()));
        glShaderSource(sh, src);
        glCompileShader(sh);
        if (glGetShaderi(sh, GL_COMPILE_STATUS) == 0) {
            String log = glGetShaderInfoLog(sh);
            String[] lines = src.split("\n");
            StringBuilder b = new StringBuilder(log).append('\n');
            for (int i = 0; i < lines.length; i++) b.append(String.format("%4d  %s%n", i + 1, lines[i]));
            throw new IllegalStateException("compute shader failed:\n" + b);
        }
        int prog = glCreateProgram();
        glAttachShader(prog, sh);
        glLinkProgram(prog);
        if (glGetProgrami(prog, GL_LINK_STATUS) == 0) throw new IllegalStateException(glGetProgramInfoLog(prog));
        glDeleteShader(sh);
        return prog;
    }

    public void dispose() {
        for (int b : ssbo) glDeleteBuffers(b);
        glDeleteBuffers(ubo);
        field.dispose();
        glDeleteQueries(timerQuery);
    }
}
