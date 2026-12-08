package gfp.math;

/**
 * Small helpers for row-major 3x3 matrices stored in a float[] at an offset.
 * Element (r, c) lives at {@code off + 3 * r + c}.
 */
public final class Mat3 {
    private Mat3() {}

    public static void identity(float[] m, int off) {
        m[off] = 1; m[off + 1] = 0; m[off + 2] = 0;
        m[off + 3] = 0; m[off + 4] = 1; m[off + 5] = 0;
        m[off + 6] = 0; m[off + 7] = 0; m[off + 8] = 1;
    }

    /** out = a * b. out must not alias a or b. */
    public static void mul(float[] a, int ao, float[] b, int bo, float[] out, int oo) {
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                out[oo + 3 * r + c] = a[ao + 3 * r] * b[bo + c]
                        + a[ao + 3 * r + 1] * b[bo + 3 + c]
                        + a[ao + 3 * r + 2] * b[bo + 6 + c];
            }
        }
    }

    /** out = a^T * b. */
    public static void mulTA(float[] a, int ao, float[] b, int bo, float[] out, int oo) {
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                out[oo + 3 * r + c] = a[ao + r] * b[bo + c]
                        + a[ao + 3 + r] * b[bo + 3 + c]
                        + a[ao + 6 + r] * b[bo + 6 + c];
            }
        }
    }

    public static float det(float[] m, int o) {
        return m[o] * (m[o + 4] * m[o + 8] - m[o + 5] * m[o + 7])
                - m[o + 1] * (m[o + 3] * m[o + 8] - m[o + 5] * m[o + 6])
                + m[o + 2] * (m[o + 3] * m[o + 7] - m[o + 4] * m[o + 6]);
    }
}
