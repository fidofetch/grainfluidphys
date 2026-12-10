package gfp.scene;

import gfp.sdf.SdfGrid;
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
    public final SdfGrid world;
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

    Scene(String name, String description, SdfGrid world, Particles particles, SimParams params, float duration) {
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

    public Map<String, Double> measure(Particles p) {
        Map<String, Double> out = new LinkedHashMap<>();
        out.put("penetrating", (double) penetrating(p));
        for (var e : named.entrySet()) out.put(e.getKey(), e.getValue().measure(this, p));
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
