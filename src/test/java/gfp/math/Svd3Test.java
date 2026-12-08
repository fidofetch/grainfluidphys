package gfp.math;

import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

class Svd3Test {
    @Test
    void reconstructsRandomMatrices() {
        Random r = new Random(7);
        float[] f = new float[9], u = new float[9], s = new float[3], v = new float[9];
        for (int t = 0; t < 2000; t++) {
            for (int i = 0; i < 9; i++) f[i] = (i % 4 == 0 ? 1 : 0) + (r.nextFloat() - 0.5f) * (t % 2 == 0 ? 0.5f : 3f);
            Svd3.decompose(f, 0, u, 0, s, 0, v, 0);
            assertEquals(1f, Mat3.det(u, 0), 1e-3f, "U must be a rotation");
            assertEquals(1f, Mat3.det(v, 0), 1e-3f, "V must be a rotation");
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++) {
                    float rec = u[3 * a] * s[0] * v[3 * b] + u[3 * a + 1] * s[1] * v[3 * b + 1] + u[3 * a + 2] * s[2] * v[3 * b + 2];
                    assertEquals(f[3 * a + b], rec, 2e-3f, "reconstruction at trial " + t);
                }
            assertTrue(Math.abs(s[0]) >= Math.abs(s[1]) - 1e-4f && Math.abs(s[1]) >= Math.abs(s[2]) - 1e-4f);
            if (Mat3.det(f, 0) < 0) assertTrue(s[2] < 0, "inversion goes into the last singular value");
        }
    }

    @Test
    void handlesDegenerate() {
        float[] f = {1, 0, 0, 0, 1, 0, 0, 0, 0};
        float[] u = new float[9], s = new float[3], v = new float[9];
        Svd3.decompose(f, 0, u, 0, s, 0, v, 0);
        assertEquals(1f, s[0], 1e-5f);
        assertEquals(1f, s[1], 1e-5f);
        assertEquals(0f, s[2], 1e-5f);
    }
}
