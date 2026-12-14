package gfp.scene;

import gfp.sdf.Field;
import gfp.sim.Particles;
import gfp.sim.SimParams;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * A test scene: an SDF world, initial particles, timed world edits (digging, breaches) and
 * scene-specific measurements. Scenes are rebuilt fresh for each solver so runs are comparable.
 */
public final class Scene {
    public final String name;
    public final String description;
    public final Field world;
    public final Particles particles;
    public final SimParams params;
    public final float duration;
    final List<Event> events = new ArrayList<>();
    final List<Metric> metrics = new ArrayList<>();
    private int nextEvent;
    /** Far-field water (the basin graph), for scenes that show it; rebuilt by the scene on every world edit. */
    public gfp.tier.BasinGraph basins;
    /** Called each frame with dt by viewers (rain and similar sources for the basin scene). */
    public java.util.function.DoubleConsumer tick;
    /** Scene-specific status for the window title. */
    public java.util.function.Supplier<String> status;

    Scene(String name, String description, Field world, Particles particles, SimParams params, float duration) {
        this.name = name; this.description = description; this.world = world;
        this.particles = particles; this.params = params; this.duration = duration;
    }

    public interface Metric { double measure(Scene s, Particles p); }
    record Event(float time, String label, Runnable action) {}
    record NamedMetric(String name, Metric m) {}

    private final Map<String, Metric> named = new LinkedHashMap<>();

    Scene event(float t, String label, Runnable a) { events.add(new Event(t, label, a)); return this; }
    Scene metric(String name, Metric m) { named.put(name, m); return this; }

    /** Runs any events due at or before time t. Returns the labels of events fired. */
    public List<String> fireEvents(float t) {
        List<String> fired = new ArrayList<>();
        while (nextEvent < events.size() && events.get(nextEvent).time() <= t) {
            Event e = events.get(nextEvent++);
            e.action().run();
            fired.add(e.label());
        }
        return fired;
    }

    /** Fires the next pending event immediately (viewer hotkey). */
    public String fireNextEvent() {
        if (nextEvent >= events.size()) return null;
        Event e = events.get(nextEvent++);
        e.action().run();
        return e.label();
    }

    // ------------------------------------------------------------------ sources, sinks, probes

    /** Adds particles to {@code out} for the frame starting at t (springs, rain). */
    public interface Source { void emit(float t, float dt, Particles out); }
    /** A region where particles leave the simulation (handed to the far field). */
    public interface Sink { boolean drop(float x, float y, float z); }
    final List<Source> sources = new ArrayList<>();
    final List<Sink> sinks = new ArrayList<>();
    record Probe(float time, String name, Metric m) {}
    record Monitor(String name, Metric m) {}
    final List<Probe> probes = new ArrayList<>();
    final List<Monitor> monitors = new ArrayList<>();
    /** Probe results and monitor maxima, by name. */
    public final Map<String, Double> recorded = new LinkedHashMap<>();
    /** Water particles emitted and removed by sinks so far. */
    public long emittedWater, removedWater;
    private int nextProbe;
    private float lastCheck = -1;
    private final Particles batch = new Particles(256);
    /** How often sinks and monitors run (s): each run copies the particles back from the GPU. */
    public float checkInterval = 0.25f;
    /** Time the last step spent in scene events (digs, builds), which the benchmark leaves out of frame times. */
    public double lastEventMs;

    Scene source(Source s) { sources.add(s); return this; }
    Scene sink(Sink s) { sinks.add(s); return this; }
    /** A measure taken once at time t. */
    Scene probe(float t, String name, Metric m) { probes.add(new Probe(t, name, m)); probes.sort((a, b) -> Float.compare(a.time, b.time)); return this; }
    /** A measure taken every check interval; the largest value is kept. */
    Scene monitor(String name, Metric m) { monitors.add(new Monitor(name, m)); return this; }

    /** Named camera spots for the viewer (PageUp / PageDown): x, y, z of the target and the distance. */
    public final List<String> viewNames = new ArrayList<>();
    public final List<float[]> views = new ArrayList<>();
    Scene view(String name, float x, float y, float z, float dist) { viewNames.add(name); views.add(new float[]{x, y, z, dist}); return this; }

    public boolean hasBodies() { return !particles.bodies.isEmpty(); }

    /**
     * One frame of the scene around a solver: events due at t, emitters, the solver step, then (every check
     * interval) sinks and monitors, and probes that came due. Returns the labels of events fired.
     */
    public List<String> step(gfp.sim.ActiveSolver s, float t, float dt) {
        long e0 = System.nanoTime();
        List<String> fired = fireEvents(t);
        lastEventMs = (System.nanoTime() - e0) / 1e6;
        if (!sources.isEmpty()) {
            batch.count = 0;
            for (Source src : sources) src.emit(t, dt, batch);
            if (batch.count > 0) {
                for (int i = 0; i < batch.count; i++) if (batch.mat[i] == Particles.WATER) emittedWater++;
                s.append(batch);
            }
        }
        s.stepFrame(dt);
        float tn = t + dt;
        boolean probeDue = nextProbe < probes.size() && probes.get(nextProbe).time <= tn;
        if (tn - lastCheck >= checkInterval || probeDue) {
            lastCheck = tn;
            Particles q = s.particles();
            if (!sinks.isEmpty()) {
                long[] water = {0};
                s.removeIf(i -> {
                    for (Sink k : sinks) if (k.drop(q.x[i], q.y[i], q.z[i])) { if (q.mat[i] == Particles.WATER) water[0]++; return true; }
                    return false;
                });
                removedWater += water[0];
            }
            for (Monitor m : monitors) recorded.merge(m.name, m.m.measure(this, q), Math::max);
            while (nextProbe < probes.size() && probes.get(nextProbe).time <= tn) {
                Probe pr = probes.get(nextProbe++);
                recorded.put(pr.name, pr.m.measure(this, q));
            }
        }
        return fired;
    }

    public Map<String, Double> measure(Particles p) {
        Map<String, Double> out = new LinkedHashMap<>();
        out.put("penetrating", (double) penetrating(p));
        for (var e : named.entrySet()) out.put(e.getKey(), e.getValue().measure(this, p));
        out.putAll(recorded);
        if (emittedWater > 0 || removedWater > 0) {
            out.put("emittedWater", (double) emittedWater);
            out.put("removedWater", (double) removedWater);
        }
        return out;
    }

    /** Particles more than half a spacing inside solid. */
    public int penetrating(Particles p) {
        float lim = -0.5f * params.spacing();
        int n = 0;
        for (int i = 0; i < p.count; i++) if (world.sample(p.x[i], p.y[i], p.z[i]) < lim) n++;
        return n;
    }
}
