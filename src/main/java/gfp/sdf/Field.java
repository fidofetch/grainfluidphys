package gfp.sdf;

/**
 * The solid world as the solvers see it: a signed field (negative in solid, positive in open space) that need
 * not be an exact distance, with dig and build as CSG. {@link SdfGrid} (one dense grid) and
 * {@link gfp.world.BrickSdf} (sparse bricks like the engine's clipmap) both implement it; the engine's
 * {@code SdfField} plus {@code World.edit} is the third.
 */
public interface Field {
    /** Field value at a point (trilinear between samples). Points outside the domain clamp to its border. */
    float sample(float x, float y, float z);

    /** Outward normal into out[0..2]; returns |grad f|, so f / |grad f| estimates the distance near the surface. */
    float gradient(float x, float y, float z, float[] out);

    /** Removes solid where the shape is negative. A {@link Shape} limits the work to its bounds. */
    int carve(SdfFn shape);

    /** Adds solid where the shape is negative. */
    int build(SdfFn shape);

    /** Incremented on every change, so GPU copies and caches know to refresh. */
    int version();

    /** Sample spacing (m). */
    float spacing();

    float minX(); float minY(); float minZ();
    float maxX(); float maxY(); float maxZ();

    /** Material at a point (nearest sample, never interpolated): 0 = none or air. */
    default int material(float x, float y, float z) { return sample(x, y, z) < 0 ? 1 : 0; }

    /** Called after every carve or build. */
    interface EditListener { void edited(SdfFn shape, boolean carve); }

    void addEditListener(EditListener l);
}
