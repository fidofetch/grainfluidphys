package gfp.sim.gpu;

import gfp.sdf.Field;
import gfp.sdf.SdfGrid;
import gfp.world.BrickSdf;

/**
 * The world field on the GPU. {@link #glsl()} defines {@code float sdf(vec3 p)} (exact trilinear from
 * texelFetch, matching the CPU sampler bit for bit) and {@code int brickAt(vec3 p)} (−1 where a whole brick
 * is open, for empty-space skipping; dense grids return 0). Needs a current GL 4.5 context.
 */
public interface GpuField {
    String glsl();
    /** Uploads whatever changed since the last call. */
    void sync();
    /** Binds textures (units 0 and 1) and the field's uniform block (binding 1). */
    void bind();
    void dispose();

    static GpuField of(Field f) {
        if (f instanceof SdfGrid g) return new DenseGpuField(g);
        if (f instanceof BrickSdf b) return new BrickGpuField(b);
        throw new IllegalArgumentException("no GPU copy for " + f.getClass());
    }
}
