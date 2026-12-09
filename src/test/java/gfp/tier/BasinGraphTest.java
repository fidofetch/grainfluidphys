package gfp.tier;

import gfp.sdf.SdfFn;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * The basin graph on small SDF scenes with exact volumes (boxes on the cell lattice, H = 0.25 m).
 * Rock is everywhere except the open boxes.
 */
class BasinGraphTest {
    static final float H = 0.25f;

    /** Solid everywhere outside the union of the open boxes. */
    static SdfFn rockExcept(SdfFn... open) {
        return (x, y, z) -> {
            float d = Float.MAX_VALUE;
            for (SdfFn o : open) d = Math.min(d, o.eval(x, y, z));
            return -d;
        };
    }

    /** Box from min to max corners. */
    static SdfFn box(float x0, float y0, float z0, float x1, float y1, float z1) {
        return SdfFn.box((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2, (x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2);
    }

    static BasinGraph graph(SdfFn sdf) {
        return BasinGraph.over(sdf, BasinGraph.flat(), 0, 0, 0, 10, 12, 10, H);
    }

    // pool open to the sky (6 x 6 m floor at y = 6), sealed cave 4 x 3 x 4 m below it, 2 m of rock between
    static final SdfFn POOL = box(2, 6, 2, 8, 12, 8);
    static final SdfFn CAVE = box(3, 1, 3, 7, 4, 7);
    static final SdfFn SHAFT = box(4.5f, 3.5f, 4.5f, 5.5f, 6.5f, 5.5f);

    @Test
    void sealedCaveStaysDryUnderAPool() {
        BasinGraph g = graph(rockExcept(POOL, CAVE));
        double kept = g.pour(5, 11, 5, 50);
        assertEquals(50, kept, 1e-9);
        assertEquals(0, g.waterInRegionOf(5, 2, 5), 0, "cave stays dry");
        assertEquals(50, g.waterInRegionOf(5, 6.5f, 5), 1e-9);
        assertEquals(6 + 50 / 36.0, g.levelAt(5, 6.5f, 5), 1e-9, "level = floor + volume / area");
        assertTrue(g.wet(5, 7.1f, 5));
        assertFalse(g.wet(5, 7.6f, 5));
        assertFalse(g.wet(5, 2, 5));
        assertEquals(0, g.takeOutflow(), 0);
    }

    @Test
    void caveFloodsAfterADigThroughThePoolFloor() {
        SdfFn before = rockExcept(POOL, CAVE);
        BasinGraph g = graph(before);
        g.pour(5, 11, 5, 80);
        assertEquals(0, g.waterInRegionOf(5, 2, 5), 0);

        SdfFn after = before.minus(SHAFT);
        BasinGraph g2 = g.rebuild(after);
        double cave = 4 * 3 * 4 + 1 * 2 * 1; // cave plus the shaft through 2 m of rock
        assertEquals(80, g2.totalWater(), 1e-9, "water conserved");
        assertEquals(0, g2.takeOutflow(), 0);
        assertEquals(0, g2.excess, 0);
        assertTrue(g2.wet(5, 2, 5), "cave flooded");
        assertTrue(g2.wet(5, 5, 5), "shaft flooded");
        assertEquals(6 + (80 - cave) / 36.0, g2.levelAt(5, 6.5f, 5), 1e-9, "pool keeps the rest");
    }

    @Test
    void smallPoolDrainsIntoTheCaveAndLeavesItPartlyFull() {
        SdfFn before = rockExcept(POOL, CAVE);
        BasinGraph g = graph(before);
        g.pour(5, 11, 5, 20);
        BasinGraph g2 = g.rebuild(before.minus(SHAFT));
        assertEquals(20, g2.totalWater(), 1e-9);
        assertEquals(1 + 20 / 16.0, g2.levelAt(5, 1.5f, 5), 1e-9, "cave level = floor + volume / area");
        assertFalse(g2.wet(5, 6.1f, 5), "pool floor dry");
    }

    // two pockets: A floor at y = 2 (2 x 2 m), B floor at y = 3 (2 x 2 m), the ridge between them tops
    // out at y = 5 (B's wall), above it one shared room
    static final SdfFn A = box(1, 2, 4, 3, 12, 6);
    static final SdfFn B = box(5, 3, 4, 7, 12, 6);
    static final SdfFn ROOM = box(1, 5, 4, 7, 12, 6);

    @Test
    void twoPocketsFillAndSpillInOrder() {
        BasinGraph g = graph(rockExcept(A, B, ROOM));
        // A holds 4 m² x 3 m = 12 m³ up to the ridge, B holds 4 m² x 2 m = 8 m³
        g.pour(2, 9, 5, 10);
        assertEquals(10, g.waterInRegionOf(2, 2.5f, 5), 1e-9);
        assertEquals(2 + 10 / 4.0, g.levelAt(2, 2.5f, 5), 1e-9);
        assertFalse(g.wet(6, 3.1f, 5), "B dry until A spills");

        g.pour(2, 9, 5, 6); // A full (12), 4 spills into B
        assertEquals(5, g.levelAt(2, 2.5f, 5), 1e-9);
        assertEquals(3 + 4 / 4.0, g.levelAt(6, 3.5f, 5), 1e-9, "spill fills B from its floor");

        g.pour(6, 9, 5, 4 + 12 * 0.5); // fills B (4 more), then the shared room (12 m² floor) by 0.5 m
        assertEquals(5.5, g.levelAt(4, 5.1f, 5), 1e-9, "one level once the pockets join");
        assertEquals(12 + 8 + 6, g.totalWater(), 1e-9);
    }

    @Test
    void waterLeavesThroughAnOpenEdge() {
        // a trough 4 m deep open at x = 10 above y = 4: everything poured above its 4 m³ x 2 leaves
        SdfFn trough = rockExcept(box(1, 2, 4, 3, 12, 6), box(1, 4, 4, 10.5f, 12, 6));
        BasinGraph g = graph(trough);
        double kept = g.pour(2, 9, 5, 20);
        assertEquals(8, kept, 1e-9);
        assertEquals(12, g.takeOutflow(), 1e-9);
        assertEquals(8, g.totalWater(), 1e-9);
    }

    @Test
    void sealedRegionOverflowsIntoExcess() {
        SdfFn s = rockExcept(CAVE);
        BasinGraph g = graph(s);
        double kept = g.pour(5, 2, 5, 60);
        assertEquals(48, kept, 1e-9);
        assertEquals(12, g.excess, 1e-9);
    }

    @Test
    void conservedUnderRandomPoursAndEdits() {
        java.util.Random rnd = new java.util.Random(7);
        SdfFn terrain = rockExcept(POOL, CAVE, A, B, ROOM, box(7, 8, 1, 10.5f, 12, 3));
        BasinGraph g = graph(terrain);
        double out = 0, placed = 0;
        int refused = 0, spilled = 0;
        for (int t = 0; t < 400; t++) {
            float x = rnd.nextFloat() * 10, y = rnd.nextFloat() * 12, z = rnd.nextFloat() * 10;
            double v = rnd.nextDouble() * 3;
            double stored = g.totalWater();
            double before = stored + g.excess;
            double kept = g.pour(x, y, z, v);
            double o = g.takeOutflow();
            double after = g.totalWater() + g.excess;
            assertEquals(kept, g.totalWater() - stored, 1e-9 * (1 + after), "pour returns what stayed");
            double moved = (after - before) + o;
            if (moved == 0) refused++;
            else { assertEquals(v, moved, 1e-9 * (1 + after), "a pour is placed whole or refused whole"); placed += v; }
            if (o > 0) spilled++;
            out += o;
            if (t % 50 == 49) {
                float cx = 1 + rnd.nextFloat() * 8, cz = 1 + rnd.nextFloat() * 8;
                terrain = terrain.minus(SdfFn.sphere(cx, 3 + rnd.nextFloat() * 4, cz, 1.2f));
                double held = g.totalWater() + g.excess;
                g = g.rebuild(terrain);
                double o2 = g.takeOutflow();
                out += o2;
                assertEquals(held, g.totalWater() + g.excess + o2, 1e-9 * (1 + held), "rebuild keeps the water");
            }
        }
        assertEquals(placed, g.totalWater() + g.excess + out, 1e-9 * placed);
        assertTrue(refused > 0 && spilled > 0 && placed > 100, "the run exercised refusals, spills and storage");
    }

    @Test
    void radialGravityBowlOnAPlanet() {
        // a 5.5 m planet cut by the grid (its flanks run out of the grid like a hillside out of the live
        // zone), with a bowl on top; heights are distances from the centre
        SdfFn planet = SdfFn.sphere(5, 5, 5, 5.5f).minus(SdfFn.sphere(5, 10.9f, 5, 1.6f));
        BasinGraph g = BasinGraph.over(planet, BasinGraph.radial(5, 5, 5), 0, 0, 0, 10, 12, 10, H);
        double kept = g.pour(5, 11.5f, 5, 1.0);
        assertEquals(1.0, kept, 1e-9, "the bowl holds it");
        assertTrue(g.wet(5, 9.45f, 5), "bowl bottom under water");
        double side = g.pour(5 + 4.0f, 5 + 4.0f, 5, 1.0);
        assertEquals(0, side, 1e-9, "water on the flank runs off: the voxel dents hold none");
        assertEquals(1.0, g.takeOutflow(), 1e-9);
        double l = g.levelAt(5, 9.45f, 5);
        assertTrue(l > 4.3 && l < 5.5, "level is a distance from the centre: " + l);
    }
}
