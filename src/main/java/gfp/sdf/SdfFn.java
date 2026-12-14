package gfp.sdf;

/** An analytic signed distance function: negative inside the shape. */
@FunctionalInterface
public interface SdfFn {
    float eval(float x, float y, float z);

    static SdfFn box(float cx, float cy, float cz, float hx, float hy, float hz) {
        return new Shape((x, y, z) -> {
            float qx = Math.abs(x - cx) - hx, qy = Math.abs(y - cy) - hy, qz = Math.abs(z - cz) - hz;
            float ox = Math.max(qx, 0), oy = Math.max(qy, 0), oz = Math.max(qz, 0);
            float outside = (float) Math.sqrt(ox * ox + oy * oy + oz * oz);
            float inside = Math.min(Math.max(qx, Math.max(qy, qz)), 0);
            return outside + inside;
        }, cx - hx, cy - hy, cz - hz, cx + hx, cy + hy, cz + hz);
    }

    static SdfFn sphere(float cx, float cy, float cz, float r) {
        return new Shape((x, y, z) -> {
            float dx = x - cx, dy = y - cy, dz = z - cz;
            return (float) Math.sqrt(dx * dx + dy * dy + dz * dz) - r;
        }, cx - r, cy - r, cz - r, cx + r, cy + r, cz + r);
    }

    /** Vertical capped cylinder. */
    static SdfFn cylinderY(float cx, float cz, float r, float y0, float y1) {
        return new Shape((x, y, z) -> {
            float dx = x - cx, dz = z - cz;
            float dr = (float) Math.sqrt(dx * dx + dz * dz) - r;
            float cy = (y0 + y1) * 0.5f, hy = (y1 - y0) * 0.5f;
            float dy = Math.abs(y - cy) - hy;
            float ox = Math.max(dr, 0), oy = Math.max(dy, 0);
            return Math.min(Math.max(dr, dy), 0) + (float) Math.sqrt(ox * ox + oy * oy);
        }, cx - r, y0, cz - r, cx + r, y1, cz + r);
    }

    /** Solid half-space below the plane y = h(x, z); exact only for flat ground, a bound otherwise. */
    static SdfFn ground(HeightFn height) {
        return (x, y, z) -> (y - height.at(x, z)) * 0.8f; // 0.8: conservative for gentle slopes
    }

    /** Solid everywhere outside the box (the walls of a closed domain). */
    static SdfFn walls(float minX, float minY, float minZ, float maxX, float maxY, float maxZ) {
        SdfFn inner = box((minX + maxX) / 2, (minY + maxY) / 2, (minZ + maxZ) / 2,
                (maxX - minX) / 2, (maxY - minY) / 2, (maxZ - minZ) / 2);
        return (x, y, z) -> -inner.eval(x, y, z);
    }

    /** Union of solids. */
    default SdfFn or(SdfFn o) { return (x, y, z) -> Math.min(eval(x, y, z), o.eval(x, y, z)); }

    /** Solid minus a carved shape. */
    default SdfFn minus(SdfFn o) { return (x, y, z) -> Math.max(eval(x, y, z), -o.eval(x, y, z)); }

    @FunctionalInterface
    interface HeightFn { float at(float x, float z); }
}
