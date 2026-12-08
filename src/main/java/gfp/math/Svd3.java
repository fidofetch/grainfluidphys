package gfp.math;

/**
 * 3x3 singular value decomposition F = U * diag(s) * V^T with U and V proper rotations.
 * The smallest singular value carries the sign of det(F), so an inverted F gives s[2] &lt; 0.
 *
 * Method: cyclic Jacobi eigen-decomposition of F^T F (in double precision) for V and s^2,
 * then U columns from F v_i / s_i, with Gram-Schmidt and a cross product for robustness.
 * Not the fastest SVD, but simple and accurate; it is the CPU reference.
 */
public final class Svd3 {
    private Svd3() {}

    /**
     * @param f   input, row-major 3x3 at fo
     * @param u   output rotation, row-major at uo
     * @param s   output singular values (descending magnitude), at so
     * @param v   output rotation, row-major at vo
     */
    public static void decompose(float[] f, int fo, float[] u, int uo, float[] s, int so, float[] v, int vo) {
        double[] a = new double[9];
        // a = F^T F
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                a[3 * r + c] = (double) f[fo + r] * f[fo + c]
                        + (double) f[fo + 3 + r] * f[fo + 3 + c]
                        + (double) f[fo + 6 + r] * f[fo + 6 + c];
            }
        }
        double[] q = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        jacobiEigen(a, q);
        double[] ev = {a[0], a[4], a[8]};
        // sort eigenvalues descending, permuting columns of q
        int[] idx = {0, 1, 2};
        for (int i = 0; i < 2; i++) {
            for (int j = i + 1; j < 3; j++) {
                if (ev[idx[j]] > ev[idx[i]]) { int t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
            }
        }
        double[] vv = new double[9];
        double[] sv = new double[3];
        for (int c = 0; c < 3; c++) {
            int k = idx[c];
            vv[c] = q[k]; vv[3 + c] = q[3 + k]; vv[6 + c] = q[6 + k];
            sv[c] = Math.sqrt(Math.max(ev[k], 0.0));
        }
        // make V a proper rotation
        if (det(vv) < 0) { vv[2] = -vv[2]; vv[5] = -vv[5]; vv[8] = -vv[8]; }

        // U columns: u_i = F v_i / s_i
        double[] uu = new double[9];
        double[][] fv = new double[3][3];
        for (int c = 0; c < 3; c++) {
            for (int r = 0; r < 3; r++) {
                fv[c][r] = f[fo + 3 * r] * vv[c] + f[fo + 3 * r + 1] * vv[3 + c] + f[fo + 3 * r + 2] * vv[6 + c];
            }
        }
        double[] u0 = normalizedOr(fv[0], new double[]{1, 0, 0});
        double[] u1 = fv[1].clone();
        double d01 = dot(u1, u0);
        for (int r = 0; r < 3; r++) u1[r] -= d01 * u0[r];
        u1 = normalizedOr(u1, anyPerp(u0));
        double[] u2 = cross(u0, u1);
        for (int r = 0; r < 3; r++) { uu[3 * r] = u0[r]; uu[3 * r + 1] = u1[r]; uu[3 * r + 2] = u2[r]; }
        // singular values consistent with this U: s_i = u_i . (F v_i)
        sv[0] = dot(u0, fv[0]);
        sv[1] = dot(u1, fv[1]);
        sv[2] = dot(u2, fv[2]);

        for (int i = 0; i < 9; i++) { u[uo + i] = (float) uu[i]; v[vo + i] = (float) vv[i]; }
        s[so] = (float) sv[0]; s[so + 1] = (float) sv[1]; s[so + 2] = (float) sv[2];
    }

    private static void jacobiEigen(double[] a, double[] q) {
        for (int sweep = 0; sweep < 12; sweep++) {
            double off = a[1] * a[1] + a[2] * a[2] + a[5] * a[5];
            double diag = a[0] * a[0] + a[4] * a[4] + a[8] * a[8];
            if (off <= 1e-24 * Math.max(diag, 1e-300)) return;
            rotate(a, q, 0, 1);
            rotate(a, q, 0, 2);
            rotate(a, q, 1, 2);
        }
    }

    /** One Jacobi rotation zeroing a[p][r]. */
    private static void rotate(double[] a, double[] q, int p, int r) {
        double apr = a[3 * p + r];
        if (Math.abs(apr) < 1e-300) return;
        double app = a[3 * p + p], arr = a[3 * r + r];
        double theta = (arr - app) / (2 * apr);
        double t = Math.signum(theta) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        if (theta == 0) t = 1;
        double c = 1 / Math.sqrt(t * t + 1), s = t * c;
        // A' = J^T A J with J rotation in (p, r) plane
        for (int k = 0; k < 3; k++) {
            double akp = a[3 * k + p], akr = a[3 * k + r];
            a[3 * k + p] = c * akp - s * akr;
            a[3 * k + r] = s * akp + c * akr;
        }
        for (int k = 0; k < 3; k++) {
            double apk = a[3 * p + k], ark = a[3 * r + k];
            a[3 * p + k] = c * apk - s * ark;
            a[3 * r + k] = s * apk + c * ark;
        }
        for (int k = 0; k < 3; k++) {
            double qkp = q[3 * k + p], qkr = q[3 * k + r];
            q[3 * k + p] = c * qkp - s * qkr;
            q[3 * k + r] = s * qkp + c * qkr;
        }
    }

    private static double det(double[] m) {
        return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
    }

    private static double dot(double[] a, double[] b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

    private static double[] cross(double[] a, double[] b) {
        return new double[]{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
    }

    private static double[] normalizedOr(double[] x, double[] fallback) {
        double n = Math.sqrt(dot(x, x));
        if (n < 1e-12) return fallback;
        return new double[]{x[0] / n, x[1] / n, x[2] / n};
    }

    private static double[] anyPerp(double[] a) {
        double[] t = Math.abs(a[0]) < 0.9 ? new double[]{1, 0, 0} : new double[]{0, 1, 0};
        double[] c = cross(a, t);
        double n = Math.sqrt(dot(c, c));
        return new double[]{c[0] / n, c[1] / n, c[2] / n};
    }
}
