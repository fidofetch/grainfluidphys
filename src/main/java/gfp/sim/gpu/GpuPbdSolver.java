package gfp.sim.gpu;

import gfp.sdf.SdfGrid;
import gfp.sim.ActiveSolver;
import gfp.sim.Particles;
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
    private SdfGrid world;
    private SimParams prm;
    private final Stats stats = new Stats();

    private int n, tableSize, blocks;
    private int sdfTex, sdfVersion = -1;
    private int ubo;
    private final int[] ssbo = new int[17];
    private int pPredictCount, pScanLocal, pScanBlocks, pScanAdd, pScatter, pNbr,
            pReorder, pStab, pStabApply, pLambda, pCorrectApply, pXsphFinish, pStats;
    /** CPU copy of the particles is stale (the GPU has stepped since the last readback). */
    private boolean cpuStale;
    private FloatBuffer readPart;
    private int timerQuery;
    private FloatBuffer readPos, readVel, readLam;
    private float rho0;
    private float[] uniforms = new float[40];

    @Override public String name() { return "C: PBF + PBD grains (GPU)"; }

    @Override
    public void init(Particles particles, SdfGrid world, SimParams params) {
        this.p = particles; this.world = world; this.prm = params;
        n = p.count;
        pPredictCount = compile(PbdKernels.PREDICT_COUNT);
        pScanLocal = compile(PbdKernels.SCAN_LOCAL);
        pScanBlocks = compile(PbdKernels.SCAN_BLOCKS);
        pScanAdd = compile(PbdKernels.SCAN_ADD);
        pScatter = compile(PbdKernels.SCATTER);
        pReorder = compile(PbdKernels.REORDER);
        pNbr = compile(PbdKernels.NEIGHBOURS);
        pStab = compile(PbdKernels.STABILIZE);
        pStabApply = compile(PbdKernels.STABILIZE_APPLY);
        pLambda = compile(PbdKernels.LAMBDA);
        pCorrectApply = compile(PbdKernels.CORRECT_APPLY);
        pXsphFinish = compile(PbdKernels.XSPH_FINISH);
        pStats = compile(PbdKernels.STATS);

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
        for (int b = 0; b < ssbo.length; b++) if (ssbo[b] != 0) glDeleteBuffers(ssbo[b]);
        capacity = cap;
        tableSize = Integer.highestOneBit(Math.max(cap * 2, 1 << 16) - 1) << 1;
        blocks = (tableSize + PbdKernels.SCAN_WG - 1) / PbdKernels.SCAN_WG;
        long n4 = 16L * cap;
        long groups = (cap + PbdKernels.WG - 1) / PbdKernels.WG;
        long[] sizes = {n4, n4, n4, n4, 8L * cap, 4L * tableSize, 4L * tableSize, 4L * cap, 4L * cap * NBR_CAP, 4L * cap, 4L * cap, 4L * Math.max(blocks, 1), 8L * cap, n4, n4, n4, 16L * groups};
        for (int b = 0; b < ssbo.length; b++) {
            ssbo[b] = glCreateBuffers();
            glNamedBufferStorage(ssbo[b], sizes[b], GL_DYNAMIC_STORAGE_BIT);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, b, ssbo[b]);
        }
        readPos = BufferUtils.createFloatBuffer(4 * cap);
        readVel = BufferUtils.createFloatBuffer(4 * cap);
        readLam = BufferUtils.createFloatBuffer(2 * cap);
        readPart = BufferUtils.createFloatBuffer((int) (4 * groups));
    }

    /** Uploads the particle set (count, positions, velocities, rest times), growing the buffers if needed. */
    @Override
    public void reload() {
        n = p.count;
        if (n > capacity || capacity == 0) allocate(Math.max(Math.max(n, 1), capacity * 3 / 2));
        FloatBuffer pos = BufferUtils.createFloatBuffer(4 * Math.max(n, 1)), vel = BufferUtils.createFloatBuffer(4 * Math.max(n, 1));
        for (int i = 0; i < n; i++) {
            pos.put(p.x[i]).put(p.y[i]).put(p.z[i]).put(p.mat[i]);
            vel.put(p.vx[i]).put(p.vy[i]).put(p.vz[i]).put(Math.round(p.rest[i] / lastDt));
        }
        if (n > 0) {
            glNamedBufferSubData(ssbo[0], 0, pos.flip());
            glNamedBufferSubData(ssbo[1], 0, vel.flip());
        }
        cpuStale = false;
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
                world.ox, world.oy, world.oz, world.h,
                world.nx, world.ny, world.nz, 0,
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

    private void uploadSdf() {
        if (world.version() == sdfVersion) return;
        int[] box = world.takeDirty();
        if (sdfTex == 0) box = new int[]{0, 0, 0, world.nx - 1, world.ny - 1, world.nz - 1};
        if (sdfTex == 0) {
            sdfTex = glCreateTextures(GL_TEXTURE_3D);
            glTextureStorage3D(sdfTex, 1, GL_R32F, world.nx, world.ny, world.nz);
            glTextureParameteri(sdfTex, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTextureParameteri(sdfTex, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTextureParameteri(sdfTex, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTextureParameteri(sdfTex, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            glTextureParameteri(sdfTex, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
        }
        if (box != null) {
            // upload only the changed box: rows of the CPU array, with the full grid as the unpack pitch
            int w = box[3] - box[0] + 1, hgt = box[4] - box[1] + 1, dep = box[5] - box[2] + 1;
            int first = world.idx(box[0], box[1], box[2]);
            int span = world.idx(box[3], box[4], box[5]) - first + 1;
            FloatBuffer fb = BufferUtils.createFloatBuffer(span).put(world.d, first, span).flip();
            glPixelStorei(GL_UNPACK_ROW_LENGTH, world.nx);
            glPixelStorei(GL_UNPACK_IMAGE_HEIGHT, world.ny);
            glTextureSubImage3D(sdfTex, 0, box[0], box[1], box[2], w, hgt, dep, GL_RED, GL_FLOAT, fb);
            glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
            glPixelStorei(GL_UNPACK_IMAGE_HEIGHT, 0);
        }
        sdfVersion = world.version();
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
        uploadSdf();
        glBindTextureUnit(0, sdfTex);
        int sub = prm.pbdSubsteps;
        float dt = frameDt / sub;
        lastDt = dt;
        uploadUniforms(dt);
        glBeginQuery(GL_TIME_ELAPSED, timerQuery);
        for (int s = 0; s < sub; s++) {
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
        run(pNbr, n);
        stage(2);
        for (int it = 0; it < 2; it++) { run(pStab, n); run(pStabApply, n); }
        stage(3);
        for (int it = 0; it < prm.pbdIterations; it++) {
            run(pLambda, n);
            run(pCorrectApply, n);
            swap(2, 3);   // the pass wrote the new prediction into delta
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
        for (int i = 0; i < n; i++) {
            p.x[i] = readPos.get(4 * i); p.y[i] = readPos.get(4 * i + 1); p.z[i] = readPos.get(4 * i + 2);
            p.mat[i] = (byte) Math.round(readPos.get(4 * i + 3));   // particles are reordered on the GPU
            float vx = readVel.get(4 * i), vy = readVel.get(4 * i + 1), vz = readVel.get(4 * i + 2);
            p.vx[i] = vx; p.vy[i] = vy; p.vz[i] = vz;
            p.rest[i] = readVel.get(4 * i + 3) * lastDt;
        }
    }

    private static int compile(String src) {
        int sh = glCreateShader(GL_COMPUTE_SHADER);
        src = PbdKernels.prune(src);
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
        if (sdfTex != 0) glDeleteTextures(sdfTex);
        glDeleteQueries(timerQuery);
    }
}
