package gfp.bench;

import gfp.scene.Scene;
import gfp.scene.Scenes;
import gfp.sim.ActiveSolver;
import gfp.sim.mpm.MlsMpmSolver;
import gfp.sim.pbd.PbdSolver;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Headless side-by-side benchmark of the active-tier paths.
 *
 * Usage: gradle bench --args="--scenes dambreak,cave --solvers A,C --scale 1 --threads 0 --seconds 3"
 * Writes a Markdown table to stdout and CSV to bench-results/.
 */
public final class Bench {
    /** -Dgfp.resting=true: run the resting tier (sand settles into the SDF and wakes) after every frame. */
    static final boolean RESTING = Boolean.getBoolean("gfp.resting");
    /** -Dgfp.trace=true: with the resting tier, print its state every quarter second. */
    static final boolean TRACE = Boolean.getBoolean("gfp.trace");

    public static void main(String[] args) throws IOException {
        List<String> scenes = new ArrayList<>(Scenes.NAMES);
        scenes.remove("basins"); // no particles: a viewer scene for the far field
        List<String> solvers = List.of("A", "C");
        float scale = 1f;
        int threads = 0;
        float seconds = -1;
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--scenes" -> scenes = Arrays.asList(args[++i].split(","));
                case "--solvers" -> solvers = Arrays.asList(args[++i].split(","));
                case "--scale" -> scale = Float.parseFloat(args[++i]);
                case "--threads" -> threads = Integer.parseInt(args[++i]);
                case "--seconds" -> seconds = Float.parseFloat(args[++i]);
                default -> throw new IllegalArgumentException("unknown arg " + args[i]);
            }
        }
        gfp.sim.gpu.GlContext gl = solvers.stream().anyMatch(x -> x.equalsIgnoreCase("CG")) ? new gfp.sim.gpu.GlContext() : null;
        if (gl != null) System.out.println("GPU: " + gl.renderer);
        System.out.printf(Locale.ROOT, "CPU threads: %d, scale %.2f%n%n",
                threads <= 0 ? Runtime.getRuntime().availableProcessors() : threads, scale);
        StringBuilder csv = new StringBuilder("scene,solver,particles,frames,avgFrameMs,p95FrameMs,gpuFrameMs,avgSubsteps,meanCompression,maxCompression,metrics\n");
        System.out.println("| Scene | Solver | Particles | Avg ms/frame | p95 ms/frame | GPU ms/frame | Substeps/frame | Water compression (mean / worst) | Final metrics |");
        System.out.println("| --- | --- | --- | --- | --- | --- | --- | --- | --- |");
        for (String sceneName : scenes) {
            for (String sv : solvers) {
                if (Scenes.needsGpu(sceneName) && !sv.equalsIgnoreCase("CG")) { System.err.println("  skip " + sceneName + "/" + sv + ": GPU only"); continue; }
                Result r = run(sceneName, sv, scale, threads, seconds, true);
                System.out.printf(Locale.ROOT, "| %s | %s | %d | %.1f | %.1f | %s | %.1f | %.3f / %.3f | %s |%n",
                        sceneName, r.solver, r.particles, r.avgMs, r.p95Ms, r.gpuMs > 0 ? String.format(Locale.ROOT, "%.2f", r.gpuMs) : "-",
                        r.avgSubsteps, r.meanCompression, r.maxCompression, fmt(r.metrics));
                csv.append(String.format(Locale.ROOT, "%s,%s,%d,%d,%.3f,%.3f,%.3f,%.2f,%.4f,%.4f,\"%s\"%n",
                        sceneName, r.solver, r.particles, r.frames, r.avgMs, r.p95Ms, r.gpuMs, r.avgSubsteps, r.meanCompression, r.maxCompression, fmt(r.metrics)));
            }
        }
        Path out = Path.of("bench-results");
        Files.createDirectories(out);
        Path f = out.resolve("bench-" + System.currentTimeMillis() + ".csv");
        Files.writeString(f, csv);
        System.out.println("\nCSV: " + f.toAbsolutePath());
        if (gl != null) gl.close();
    }

    public static ActiveSolver solver(String id) {
        return switch (id.toUpperCase(Locale.ROOT)) {
            case "A" -> new MlsMpmSolver();
            case "C" -> new PbdSolver();
            case "CG" -> new gfp.sim.gpu.GpuPbdSolver();
            default -> throw new IllegalArgumentException("solver must be A, C or CG (C on the GPU)");
        };
    }

    public record Result(String solver, int particles, int frames, double avgMs, double p95Ms, double gpuMs, double avgSubsteps,
                         double meanCompression, double maxCompression, Map<String, Double> metrics) {}

    public static Result run(String sceneName, String solverId, float scale, int threads, float seconds, boolean log) {
        Scene scene = Scenes.create(sceneName, scale);
        scene.params.threads = threads;
        if (scene.hasBodies() && !solverId.equalsIgnoreCase("CG"))
            throw new IllegalArgumentException(sceneName + " has rigid bodies, which only the GPU solver (CG) has");
        ActiveSolver s = solver(solverId);
        s.init(scene.particles, scene.world, scene.params);
        gfp.tier.RestingTier tier = RESTING ? new gfp.tier.RestingTier((gfp.sdf.SdfGrid) scene.world, scene.params, scene.particles) : null;
        double tierMs = 0, activeSum = 0;
        int startCount = scene.particles.count;
        float dur = seconds > 0 ? seconds : scene.duration;
        int frames = Math.round(dur * 60);
        float dt = 1f / 60f;
        double[] ms = new double[frames];
        double sub = 0, comp = 0, compMax = 0, gpu = 0;
        float t = 0;
        for (int f = 0; f < frames; f++) {
            long f0 = System.nanoTime();
            for (String e : scene.step(s, t, dt)) if (log) System.err.printf(Locale.ROOT, "  [%s/%s t=%.2f] %s%n", sceneName, solverId, t, e);
            double stepMs = (System.nanoTime() - f0) / 1e6 - scene.lastEventMs;
            t += dt;
            ms[f] = stepMs;   // the solver frame plus emitters, sinks and probes
            if (tier != null) {
                long t0 = System.nanoTime();
                tier.update(s, dt);
                double tm = (System.nanoTime() - t0) / 1e6;
                ms[f] += tm;
                if (f >= Math.min(frames / 5, 30)) tierMs += tm;   // steady state, like the frame timings
                activeSum += s.particles().count;
                if (TRACE && f % 15 == 0) {
                    gfp.sim.Particles q = s.particles();
                    int slow = 0, asleepish = 0; float vmax = 0;
                    for (int i = 0; i < q.count; i++) {
                        float v2 = q.vx[i] * q.vx[i] + q.vy[i] * q.vy[i] + q.vz[i] * q.vz[i];
                        vmax = Math.max(vmax, v2);
                        if (q.rest[i] > 0) slow++;
                        if (q.rest[i] >= 0.1f) asleepish++;
                    }
                    System.err.printf(Locale.ROOT, "  trace t=%.2f active=%d settled=%d slow=%d rest>=0.1s=%d vmax=%.3f settledTotal=%d woken dig/sand/water=%d/%d/%d%n",
                            t, q.count, tier.settledCount(), slow, asleepish, Math.sqrt(vmax), tier.settledTotal(), tier.wokenDig, tier.wokenSand, tier.wokenWater);
                }
                if (tier.check(s.particles()) != 0) throw new IllegalStateException("sand not conserved at frame " + f + ": " + tier.check(s.particles()));
            }
            if (f >= Math.min(frames / 5, 30)) gpu += s.stats().gpuMillis;
            sub += s.stats().substeps;
            comp += s.stats().waterCompression;
            compMax = Math.max(compMax, s.stats().waterCompression);
            if (!Double.isFinite(s.stats().maxSpeed)) throw new IllegalStateException(sceneName + "/" + solverId + " blew up at frame " + f);
        }
        // skip the first frames (JIT warm-up) for timing
        int skip = Math.min(frames / 5, 30);
        double[] timed = Arrays.copyOfRange(ms, skip, frames);
        Arrays.sort(timed);
        double avg = Arrays.stream(timed).average().orElse(0);
        double p95 = timed.length == 0 ? 0 : timed[(int) (0.95 * (timed.length - 1))];
        s.particles();   // final copy back from the GPU before it is released
        if (s instanceof gfp.sim.gpu.GpuPbdSolver g) {
            if (Boolean.getBoolean("gfp.profile")) {
                double[] st = g.stageMillis();
                StringBuilder b = new StringBuilder("  GPU stages (ms/frame):");
                for (int k = 0; k < st.length; k++) b.append(String.format(Locale.ROOT, " %s %.2f;", gfp.sim.gpu.GpuPbdSolver.STAGES[k], st[k]));
                System.err.println(b);
            }
            g.dispose();
        }
        Map<String, Double> metrics;
        if (tier != null) {
            metrics = new java.util.LinkedHashMap<>(scene.measure(tier.merged(s.particles())));
            metrics.put("activeEnd", (double) s.particles().count);
            metrics.put("activeMean", activeSum / frames);
            metrics.put("settled", (double) tier.settledCount());
            metrics.put("woken", (double) tier.wokenTotal());
            metrics.put("dug", (double) tier.dugTotal());
            metrics.put("tierMs", tierMs / Math.max(1, frames - Math.min(frames / 5, 30)));
            if (TRACE) {
                StringBuilder b = new StringBuilder("  tier phases (ms/frame): hash, wake, settle-test, apply, rebuild, recombine, reload =");
                for (long ns : tier.phaseNs) b.append(String.format(Locale.ROOT, " %.2f", ns / 1e6 / frames));
                System.err.println(b);
            }
        } else metrics = scene.measure(s.particles());
        return new Result(s.name(), startCount, frames, avg, p95, gpu / Math.max(1, timed.length), sub / frames, comp / frames, compMax, metrics);
    }

    static String fmt(Map<String, Double> m) {
        StringBuilder b = new StringBuilder();
        for (var e : m.entrySet()) {
            if (b.length() > 0) b.append("; ");
            b.append(e.getKey()).append('=').append(String.format(Locale.ROOT, "%.3f", e.getValue()));
        }
        return b.toString();
    }
}
