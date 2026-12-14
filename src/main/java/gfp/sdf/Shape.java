package gfp.sdf;

/** An analytic shape with an axis-aligned bound, so an edit only touches the part of the world it can change. */
public record Shape(SdfFn fn, float minX, float minY, float minZ, float maxX, float maxY, float maxZ) implements SdfFn {
    @Override public float eval(float x, float y, float z) { return fn.eval(x, y, z); }
}
