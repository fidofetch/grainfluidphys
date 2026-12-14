package gfp.world;

import gfp.sdf.SdfFn;
import gfp.sdf.SdfGrid;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

class BrickSdfTest {
    static final float H = 0.1f, BAND = 0.5f;
    // ground at y = 3 with a sealed cave and a pool, inside a 9.6 m cube (3 x 3 x 3 bricks of 3.2 m)
    static final SdfFn WORLD = SdfFn.box(4.8f, 1.5f, 4.8f, 10, 1.5f, 10)
            .minus(SdfFn.box(4.8f, 1.2f, 4.8f, 2, 0.6f, 2))
            .minus(SdfFn.box(4.8f, 3.2f, 4.8f, 1.5f, 0.6f, 1.5f));

    static BrickSdf bricks() {
        return BrickSdf.bake(0, 0, 0, H, 3, 3, 3, BAND, 1f, WORLD, (x, y, z, f) -> y > 2.5f ? BrickSdf.SOIL : BrickSdf.ROCK);
    }

    @Test void matchesDenseGridNearTheSurface() {
        BrickSdf b = bricks();
        SdfGrid g = SdfGrid.bake(0, 0, 0, 9.6f, 9.6f, 9.6f, H, WORLD);
        Random r = new Random(1);
        int near = 0;
        for (int t = 0; t < 200_000; t++) {
            float x = r.nextFloat() * 9.6f, y = r.nextFloat() * 9.6f, z = r.nextFloat() * 9.6f;
            float d = g.sample(x, y, z), e = b.sample(x, y, z);
            if (Math.abs(d) < BAND - 2 * H) {   // next to the band edge a corner may be clamped
                near++;
                // fp16 near |f| < 0.5 m has a step of at most 2^-12 m; trilinear of rounded corners stays within it
                assertEquals(d, e, 3e-4f, "at " + x + "," + y + "," + z);
            } else {
                assertEquals(Math.signum(d), Math.signum(e), "sign at " + x + "," + y + "," + z);
            }
        }
        assertTrue(near > 10_000);
    }

    @Test void farBricksStoreNothing() {
        BrickSdf b = bricks();
        // 27 bricks: the top layer above y = 6.4 is all open air (the pool top reaches 3.8 m)
        assertTrue(b.dataBricks() < 27, "data bricks " + b.dataBricks());
        assertFalse(b.isData(b.brickIndex(1, 2, 1)));
        assertFalse(b.isSolid(b.brickIndex(1, 2, 1)));
    }

    @Test void carveAndBuildMatchDenseCsg() {
        BrickSdf b = bricks();
        SdfGrid g = SdfGrid.bake(0, 0, 0, 9.6f, 9.6f, 9.6f, H, WORLD);
        SdfFn shaft = SdfFn.cylinderY(4.8f, 4.8f, 0.35f, 1.5f, 2.8f);
        SdfFn wall = SdfFn.box(1.5f, 3.4f, 4.8f, 0.2f, 0.4f, 1.0f);
        b.carve(shaft); g.carve(shaft);
        b.build(wall); g.build(wall);
        Random r = new Random(2);
        for (int t = 0; t < 100_000; t++) {
            float x = r.nextFloat() * 9.6f, y = r.nextFloat() * 9.6f, z = r.nextFloat() * 9.6f;
            float d = Math.max(-BAND, Math.min(BAND, g.sample(x, y, z))), e = b.sample(x, y, z);
            // near the band edge the dense trilinear of unclamped values differs from trilinear of clamped ones
            if (Math.abs(d) < BAND - 2 * H) assertEquals(d, e, 3e-4f, "at " + x + "," + y + "," + z);
        }
        assertTrue(b.sample(4.8f, 2.2f, 4.8f) > 0.2f, "shaft is open");
        assertTrue(b.sample(1.5f, 3.4f, 4.8f) < -0.1f, "wall is solid");
        assertEquals(BrickSdf.BUILT, b.material(1.5f, 3.4f, 4.8f));
        assertEquals(BrickSdf.SOIL, b.material(4.8f, 2.9f, 0.5f));
        assertEquals(BrickSdf.ROCK, b.material(0.5f, 0.3f, 0.5f));
    }

    @Test void editOutsideBoundsChangesNothing() {
        BrickSdf b = bricks();
        BrickSdf ref = bricks();
        b.carve(SdfFn.sphere(1, 2, 1, 0.5f));
        b.takeDirty(); b.takeDirty();
        // samples farther than radius + band from the sphere are unchanged
        Random r = new Random(3);
        for (int t = 0; t < 50_000; t++) {
            float x = r.nextFloat() * 9.6f, y = r.nextFloat() * 9.6f, z = r.nextFloat() * 9.6f;
            float dx = x - 1, dy = y - 2, dz = z - 1;
            if (Math.sqrt(dx * dx + dy * dy + dz * dz) > 0.5 + BAND + 2 * H) assertEquals(ref.sample(x, y, z), b.sample(x, y, z), 0f);
        }
    }
}
