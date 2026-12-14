package gfp.app;

import gfp.bench.Bench;
import gfp.scene.Scene;
import gfp.scene.Scenes;
import gfp.sdf.Field;
import gfp.sim.gpu.GpuField;
import gfp.sim.ActiveSolver;
import gfp.sim.Particles;
import gfp.sim.mpm.MlsMpmSolver;
import gfp.sim.pbd.PbdSolver;
import org.lwjgl.BufferUtils;
import org.lwjgl.glfw.GLFWErrorCallback;
import org.lwjgl.opengl.GL;

import java.nio.FloatBuffer;
import java.util.Locale;

import static org.lwjgl.glfw.GLFW.*;
import static org.lwjgl.opengl.GL45C.*;

/**
 * Interactive viewer: the SDF world is ray-marched from a 3D texture, particles are drawn as sphere sprites.
 *
 * Keys: 1-9 scene (8 float, 9 voxel), TAB cycle solver (A, C, CG = C on the GPU), SPACE pause, E fire next scene event,
 * R reset, D dig / B build at the look point, arrows move the look point, PageUp / PageDown jump between a scene's
 * stations, C cutaway through the look point (see caves), mouse drag to orbit, wheel to zoom.
 * Basin scene (7): W pour 5 m³ into the first pocket, K toggle rain, X see water through the ground.
 * Args: [scene] [A|C|CG] [scale]
 */
public final class Viewer {
    private long win;
    private int width = 1600, height = 900;
    private int sdfProg = 0, partProg, vao, vbo;
    private GpuField field;
    private FloatBuffer partBuf;

    private String sceneName = "cave";
    private String solverId = "A";
    private float scale = 1f;
    private Scene scene;
    private ActiveSolver solver;
    private boolean paused, xray, cutaway;
    private int view = -1;
    private float[] basinPts = new float[3 * 4096];
    private final int[] basinCount = new int[1];
    private float simTime;

    // -Dgfp.screenshot=file.png [-Dgfp.screenshotFrame=N] saves frame N and exits (for docs and checks)
    private final String shotPath = System.getProperty("gfp.screenshot");
    private final int shotFrame = Integer.getInteger("gfp.screenshotFrame", 120);
    private int frame;

    private float yaw = 0.8f, pitch = 0.45f, dist = 10f;
    private float tx, ty, tz;
    private double lastX, lastY;
    private boolean dragging;

    public static void main(String[] args) {
        Viewer v = new Viewer();
        if (args.length > 0) v.sceneName = args[0];
        if (args.length > 1) v.solverId = args[1];
        if (args.length > 2) v.scale = Float.parseFloat(args[2]);
        v.run();
    }

    private void run() {
        GLFWErrorCallback.createPrint(System.err).set();
        if (!glfwInit()) throw new IllegalStateException("GLFW init failed");
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 5);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        win = glfwCreateWindow(width, height, "grainfluidphys", 0, 0);
        if (win == 0) throw new IllegalStateException("window creation failed (needs OpenGL 4.5)");
        glfwMakeContextCurrent(win);
        glfwSwapInterval(1);
        GL.createCapabilities();
        installInput();
        initGl();
        load();
        while (!glfwWindowShouldClose(win)) {
            if (!paused) {
                if (solver != null) { for (String e : scene.step(solver, simTime, 1f / 60f)) System.out.println("event: " + e); }
                else for (String e : scene.fireEvents(simTime)) System.out.println("event: " + e);
                if (scene.tick != null) scene.tick.accept(1f / 60f);
                simTime += 1f / 60f;
            }
            draw();
            if (solver != null) {
                ActiveSolver.Stats st = solver.stats();
                int count = solver instanceof gfp.sim.gpu.GpuPbdSolver g ? g.count() : solver.particles().count;
                glfwSetWindowTitle(win, String.format(Locale.ROOT, "%s | %s | %d particles | %.1f ms/frame | %d substeps | t=%.2f s%s%s%s",
                        scene.name, solver.name(), count, st.frameMillis, st.substeps, simTime,
                        view >= 0 ? " | " + scene.viewNames.get(view) : "", cutaway ? " | cutaway" : "", paused ? " | paused" : ""));
            } else {
                glfwSetWindowTitle(win, String.format(Locale.ROOT, "%s | %s | t=%.1f s%s%s", scene.name,
                        scene.status != null ? scene.status.get() : "", simTime, xray ? " | x-ray" : "", paused ? " | paused" : ""));
            }
            if (shotPath != null && ++frame == shotFrame) { screenshot(shotPath); break; }
            glfwSwapBuffers(win);
            glfwPollEvents();
        }
        glfwTerminate();
    }

    private void load() {
        if (solver instanceof gfp.sim.gpu.GpuPbdSolver g) g.dispose();
        scene = Scenes.create(sceneName, scale);
        if (scene.particles.count > 0) {
            solver = Bench.solver(solverId);
            solver.init(scene.particles, scene.world, scene.params);
        } else solver = null;
        simTime = 0;
        Field w = scene.world;
        tx = (w.minX() + w.maxX()) / 2; ty = scene.basins != null ? 4f : 1.5f; tz = (w.minZ() + w.maxZ()) / 2;
        dist = Math.max(w.maxX() - w.minX(), w.maxZ() - w.minZ()) * 1.3f;
        view = -1;
        if (!scene.views.isEmpty()) jump(0);
        if (field != null) field.dispose();
        field = GpuField.of(w);
        if (sdfProg != 0) glDeleteProgram(sdfProg);
        sdfProg = program(Shaders.FULLSCREEN_VS, Shaders.SDF_FS.replace("#FIELD#", field.glsl()));
    }

    private void jump(int v) {
        int n = scene.views.size();
        view = ((v % n) + n) % n;
        float[] q = scene.views.get(view);
        tx = q[0]; ty = q[1]; tz = q[2]; dist = q[3];
        System.out.println("view: " + scene.viewNames.get(view));
    }

    private void installInput() {
        glfwSetKeyCallback(win, (w, key, sc, action, mods) -> {
            if (action == GLFW_PRESS || action == GLFW_REPEAT) {
                float step = Math.max(0.2f, dist * 0.03f);
                float fx = -(float) Math.sin(yaw), fz = -(float) Math.cos(yaw);   // horizontal forward
                switch (key) {
                    case GLFW_KEY_UP -> { tx += fx * step; tz += fz * step; }
                    case GLFW_KEY_DOWN -> { tx -= fx * step; tz -= fz * step; }
                    case GLFW_KEY_LEFT -> { tx += fz * step; tz -= fx * step; }
                    case GLFW_KEY_RIGHT -> { tx -= fz * step; tz += fx * step; }
                    case GLFW_KEY_HOME -> ty += step;
                    case GLFW_KEY_END -> ty -= step;
                    default -> {}
                }
            }
            if (action != GLFW_PRESS) return;
            switch (key) {
                case GLFW_KEY_ESCAPE -> glfwSetWindowShouldClose(w, true);
                case GLFW_KEY_SPACE -> paused = !paused;
                case GLFW_KEY_TAB -> { solverId = switch (solverId) { case "A" -> "C"; case "C" -> "CG"; default -> "A"; }; load(); }
                case GLFW_KEY_R -> load();
                case GLFW_KEY_E -> { String e = scene.fireNextEvent(); if (e != null) System.out.println("event: " + e); }
                case GLFW_KEY_D -> scene.world.carve(gfp.sdf.SdfFn.sphere(tx, ty, tz, 0.6f));
                case GLFW_KEY_B -> scene.world.build(gfp.sdf.SdfFn.sphere(tx, ty, tz, 0.6f));
                case GLFW_KEY_C -> cutaway = !cutaway;
                case GLFW_KEY_PAGE_UP -> { if (!scene.views.isEmpty()) jump(view + 1); }
                case GLFW_KEY_PAGE_DOWN -> { if (!scene.views.isEmpty()) jump(view - 1); }
                case GLFW_KEY_8 -> { sceneName = "float"; load(); }
                case GLFW_KEY_9 -> { sceneName = "voxel"; load(); }
                case GLFW_KEY_W -> Scenes.pourRequest += 5;
                case GLFW_KEY_K -> Scenes.rain = !Scenes.rain;
                case GLFW_KEY_X -> xray = !xray;
                case GLFW_KEY_5, GLFW_KEY_6, GLFW_KEY_7 -> { sceneName = Scenes.NAMES.get(key - GLFW_KEY_1); load(); }
                case GLFW_KEY_1, GLFW_KEY_2, GLFW_KEY_3, GLFW_KEY_4 -> {
                    sceneName = Scenes.NAMES.get(key - GLFW_KEY_1); load();
                }
                default -> {}
            }
        });
        glfwSetMouseButtonCallback(win, (w, b, action, mods) -> {
            if (b == GLFW_MOUSE_BUTTON_LEFT) dragging = action == GLFW_PRESS;
        });
        glfwSetCursorPosCallback(win, (w, x, y) -> {
            if (dragging) {
                yaw += (float) (x - lastX) * 0.005f;
                pitch = Math.max(-1.4f, Math.min(1.4f, pitch + (float) (y - lastY) * 0.005f));
            }
            lastX = x; lastY = y;
        });
        glfwSetScrollCallback(win, (w, dx, dy) -> dist = Math.max(1f, dist * (float) Math.pow(0.9, dy)));
        glfwSetFramebufferSizeCallback(win, (w, fw, fh) -> { width = fw; height = fh; });
    }

    // ------------------------------------------------------------------ GL

    private void initGl() {
        partProg = program(Shaders.PARTICLE_VS, Shaders.PARTICLE_FS);
        vao = glCreateVertexArrays();
        vbo = glCreateBuffers();
        glEnable(GL_PROGRAM_POINT_SIZE);
        glEnable(GL_DEPTH_TEST);
    }

    private void draw() {
        field.sync();
        glViewport(0, 0, width, height);
        glClearColor(0.62f, 0.72f, 0.82f, 1);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        float[] eye = {tx + dist * (float) (Math.cos(pitch) * Math.sin(yaw)), ty + dist * (float) Math.sin(pitch),
                tz + dist * (float) (Math.cos(pitch) * Math.cos(yaw))};
        float[] view = lookAt(eye, new float[]{tx, ty, tz});
        float aspect = (float) width / height, fov = (float) Math.toRadians(55), near = 0.05f, far = 500f;
        float[] proj = perspective(fov, aspect, near, far);
        float[] vp = mul(proj, view);
        float[] inv = invert(vp);

        // terrain
        Field w = scene.world;
        glUseProgram(sdfProg);
        field.bind();
        glUniformMatrix4fv(glGetUniformLocation(sdfProg, "uInvViewProj"), false, inv);
        glUniformMatrix4fv(glGetUniformLocation(sdfProg, "uViewProj"), false, vp);
        glUniform3f(glGetUniformLocation(sdfProg, "uEye"), eye[0], eye[1], eye[2]);
        glUniform3f(glGetUniformLocation(sdfProg, "uOrigin"), w.minX(), w.minY(), w.minZ());
        glUniform3f(glGetUniformLocation(sdfProg, "uSize"), w.maxX() - w.minX(), w.maxY() - w.minY(), w.maxZ() - w.minZ());
        glUniform1f(glGetUniformLocation(sdfProg, "uBrick"), w instanceof gfp.world.BrickSdf ? gfp.world.BrickSdf.CELLS * w.spacing() : 0f);
        glUniform4f(glGetUniformLocation(sdfProg, "uCut"), tx, ty, tz, cutaway ? 1 : 0);
        glUniform3f(glGetUniformLocation(sdfProg, "uFwd"), tx - eye[0], ty - eye[1], tz - eye[2]);
        glBindVertexArray(vao);
        glDrawArrays(GL_TRIANGLES, 0, 3);

        if (scene.basins != null) drawBasins(vp, view, fov);
        if (solver == null) return;
        if (solver instanceof gfp.sim.gpu.GpuPbdSolver g) {
            // draw straight from the solver's position buffer: no copy back to the CPU
            glVertexArrayVertexBuffer(vao, 0, g.positionBuffer(), 0, 16);
            glEnableVertexArrayAttrib(vao, 0);
            glVertexArrayAttribFormat(vao, 0, 4, GL_FLOAT, false, 0);
            glVertexArrayAttribBinding(vao, 0, 0);
            glUseProgram(partProg);
            glUniformMatrix4fv(glGetUniformLocation(partProg, "uViewProj"), false, vp);
            glUniformMatrix4fv(glGetUniformLocation(partProg, "uView"), false, view);
            glUniform1f(glGetUniformLocation(partProg, "uRadius"), scene.params.spacing() * 0.6f);
            glUniform1f(glGetUniformLocation(partProg, "uScale"), height / (2f * (float) Math.tan(fov / 2)));
            glMemoryBarrier(GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT);
            glDrawArrays(GL_POINTS, 0, g.count());
            glDisableVertexArrayAttrib(vao, 0);
            return;
        }
        // particles
        Particles p = solver.particles();
        if (partBuf == null || partBuf.capacity() < p.count * 4) partBuf = BufferUtils.createFloatBuffer(Math.max(1024, p.count * 8));
        partBuf.clear();
        for (int i = 0; i < p.count; i++) {
            float m = p.mat[i];
            if (m == Particles.SAND && isWet(i)) m = 1.25f;
            else if (m == Particles.BODY) m = 2 + p.body[i];
            partBuf.put(p.x[i]).put(p.y[i]).put(p.z[i]).put(m);
        }
        partBuf.flip();
        glNamedBufferData(vbo, partBuf, GL_STREAM_DRAW);
        glVertexArrayVertexBuffer(vao, 0, vbo, 0, 16);
        glEnableVertexArrayAttrib(vao, 0);
        glVertexArrayAttribFormat(vao, 0, 4, GL_FLOAT, false, 0);
        glVertexArrayAttribBinding(vao, 0, 0);
        glUseProgram(partProg);
        glUniformMatrix4fv(glGetUniformLocation(partProg, "uViewProj"), false, vp);
        glUniformMatrix4fv(glGetUniformLocation(partProg, "uView"), false, view);
        glUniform1f(glGetUniformLocation(partProg, "uRadius"), scene.params.spacing() * 0.6f);
        glUniform1f(glGetUniformLocation(partProg, "uScale"), height / (2f * (float) Math.tan(fov / 2)));
        glDrawArrays(GL_POINTS, 0, p.count);
        glDisableVertexArrayAttrib(vao, 0);
    }

    /** The basin graph's stored water, one water sprite per wet cell. */
    private void drawBasins(float[] vp, float[] view, float fov) {
        basinPts = scene.basins.waterPoints(basinPts, basinCount);
        int n = basinCount[0];
        if (n == 0) return;
        if (partBuf == null || partBuf.capacity() < n * 4) partBuf = BufferUtils.createFloatBuffer(n * 8);
        partBuf.clear();
        for (int i = 0; i < n; i++) partBuf.put(basinPts[3 * i]).put(basinPts[3 * i + 1]).put(basinPts[3 * i + 2]).put(0f);
        partBuf.flip();
        glNamedBufferData(vbo, partBuf, GL_STREAM_DRAW);
        glVertexArrayVertexBuffer(vao, 0, vbo, 0, 16);
        glEnableVertexArrayAttrib(vao, 0);
        glVertexArrayAttribFormat(vao, 0, 4, GL_FLOAT, false, 0);
        glVertexArrayAttribBinding(vao, 0, 0);
        glUseProgram(partProg);
        glUniformMatrix4fv(glGetUniformLocation(partProg, "uViewProj"), false, vp);
        glUniformMatrix4fv(glGetUniformLocation(partProg, "uView"), false, view);
        glUniform1f(glGetUniformLocation(partProg, "uRadius"), scene.basins.H * 0.6f);
        glUniform1f(glGetUniformLocation(partProg, "uScale"), height / (2f * (float) Math.tan(fov / 2)));
        if (xray) glDisable(GL_DEPTH_TEST);
        glDrawArrays(GL_POINTS, 0, n);
        if (xray) glEnable(GL_DEPTH_TEST);
        glDisableVertexArrayAttrib(vao, 0);
    }

    private void screenshot(String path) {
        java.nio.ByteBuffer px = BufferUtils.createByteBuffer(width * height * 4);
        glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, px);
        java.awt.image.BufferedImage img = new java.awt.image.BufferedImage(width, height, java.awt.image.BufferedImage.TYPE_INT_RGB);
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++) {
                int i = ((height - 1 - y) * width + x) * 4;
                img.setRGB(x, y, ((px.get(i) & 255) << 16) | ((px.get(i + 1) & 255) << 8) | (px.get(i + 2) & 255));
            }
        try { javax.imageio.ImageIO.write(img, "png", new java.io.File(path)); } catch (java.io.IOException e) { throw new RuntimeException(e); }
        System.out.println("screenshot: " + path);
    }

    private boolean isWet(int i) {
        if (solver instanceof MlsMpmSolver m) return m.isWet(i);
        if (solver instanceof PbdSolver c) return c.isWet(i);
        return false;
    }

    private static int program(String vs, String fs) {
        int v = shader(GL_VERTEX_SHADER, vs), f = shader(GL_FRAGMENT_SHADER, fs);
        int p = glCreateProgram();
        glAttachShader(p, v); glAttachShader(p, f); glLinkProgram(p);
        if (glGetProgrami(p, GL_LINK_STATUS) == 0) throw new IllegalStateException(glGetProgramInfoLog(p));
        return p;
    }

    private static int shader(int type, String src) {
        int s = glCreateShader(type);
        glShaderSource(s, src); glCompileShader(s);
        if (glGetShaderi(s, GL_COMPILE_STATUS) == 0) throw new IllegalStateException(glGetShaderInfoLog(s));
        return s;
    }

    // ------------------------------------------------------------------ column-major 4x4 math

    private static float[] lookAt(float[] eye, float[] at) {
        float fx = at[0] - eye[0], fy = at[1] - eye[1], fz = at[2] - eye[2];
        float fl = (float) Math.sqrt(fx * fx + fy * fy + fz * fz); fx /= fl; fy /= fl; fz /= fl;
        float sx = fy * 0 - fz * 1, sy = fz * 0 - fx * 0, sz = fx * 1 - fy * 0;
        float sl = (float) Math.sqrt(sx * sx + sy * sy + sz * sz); sx /= sl; sy /= sl; sz /= sl;
        float ux = sy * fz - sz * fy, uy = sz * fx - sx * fz, uz = sx * fy - sy * fx;
        return new float[]{sx, ux, -fx, 0, sy, uy, -fy, 0, sz, uz, -fz, 0,
                -(sx * eye[0] + sy * eye[1] + sz * eye[2]), -(ux * eye[0] + uy * eye[1] + uz * eye[2]), fx * eye[0] + fy * eye[1] + fz * eye[2], 1};
    }

    private static float[] perspective(float fov, float aspect, float n, float f) {
        float t = (float) (1 / Math.tan(fov / 2));
        return new float[]{t / aspect, 0, 0, 0, 0, t, 0, 0, 0, 0, (f + n) / (n - f), -1, 0, 0, 2 * f * n / (n - f), 0};
    }

    private static float[] mul(float[] a, float[] b) {
        float[] r = new float[16];
        for (int c = 0; c < 4; c++)
            for (int rr = 0; rr < 4; rr++) {
                float s = 0;
                for (int k = 0; k < 4; k++) s += a[k * 4 + rr] * b[c * 4 + k];
                r[c * 4 + rr] = s;
            }
        return r;
    }

    private static float[] invert(float[] m) {
        double[] a = new double[16];
        for (int i = 0; i < 16; i++) a[i] = m[i];
        double[] inv = new double[16];
        inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15] + a[9] * a[7] * a[14] + a[13] * a[6] * a[11] - a[13] * a[7] * a[10];
        inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15] - a[8] * a[7] * a[14] - a[12] * a[6] * a[11] + a[12] * a[7] * a[10];
        inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15] + a[8] * a[7] * a[13] + a[12] * a[5] * a[11] - a[12] * a[7] * a[9];
        inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14] - a[8] * a[6] * a[13] - a[12] * a[5] * a[10] + a[12] * a[6] * a[9];
        inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15] - a[9] * a[3] * a[14] - a[13] * a[2] * a[11] + a[13] * a[3] * a[10];
        inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15] + a[8] * a[3] * a[14] + a[12] * a[2] * a[11] - a[12] * a[3] * a[10];
        inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15] - a[8] * a[3] * a[13] - a[12] * a[1] * a[11] + a[12] * a[3] * a[9];
        inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14] + a[8] * a[2] * a[13] + a[12] * a[1] * a[10] - a[12] * a[2] * a[9];
        inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15] + a[5] * a[3] * a[14] + a[13] * a[2] * a[7] - a[13] * a[3] * a[6];
        inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15] - a[4] * a[3] * a[14] - a[12] * a[2] * a[7] + a[12] * a[3] * a[6];
        inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15] + a[4] * a[3] * a[13] + a[12] * a[1] * a[7] - a[12] * a[3] * a[5];
        inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14] - a[4] * a[2] * a[13] - a[12] * a[1] * a[6] + a[12] * a[2] * a[5];
        inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11] - a[5] * a[3] * a[10] - a[9] * a[2] * a[7] + a[9] * a[3] * a[6];
        inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11] + a[4] * a[3] * a[10] + a[8] * a[2] * a[7] - a[8] * a[3] * a[6];
        inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11] - a[4] * a[3] * a[9] - a[8] * a[1] * a[7] + a[8] * a[3] * a[5];
        inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10] + a[4] * a[2] * a[9] + a[8] * a[1] * a[6] - a[8] * a[2] * a[5];
        double det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
        float[] r = new float[16];
        for (int i = 0; i < 16; i++) r[i] = (float) (inv[i] / det);
        return r;
    }
}
