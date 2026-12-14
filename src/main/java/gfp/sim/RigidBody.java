package gfp.sim;

/**
 * A rigid body made of particles at the simulation spacing, kept rigid by shape matching (Müller et al. 2005,
 * "Meshless deformations based on shape matching"; as a constraint inside the solver loop as in Macklin et al.
 * 2014, "Unified particle physics for real-time applications", section 5). Because its particles take part
 * in the same contacts as water and sand, coupling is two-way with no extra code: water pushes on it through
 * the density constraint, sand through contact and friction, and it pushes back in proportion to mass.
 *
 * A kinematic body (infinite mass) follows {@link #motion} and only pushes: a wave paddle, or the stand-in for an
 * engine rigid body that the engine integrates itself.
 */
public final class RigidBody {
    /** kg/m³. Water is 1000; a body lighter than that floats. */
    public final float density;
    public final Motion motion;
    /** Particles of this body (set when built). */
    public int particleCount;

    /** State, updated from the solver each frame: centre of mass and orientation (quaternion x, y, z, w). */
    public float cx, cy, cz, qx, qy, qz, qw = 1;

    /** Prescribed pose of a kinematic body at time t: writes centre (0..2) and quaternion x, y, z, w (3..6). */
    @FunctionalInterface
    public interface Motion { void pose(float t, float[] out); }

    public RigidBody(float density, Motion motion) { this.density = density; this.motion = motion; }

    public boolean kinematic() { return motion != null; }

    /** Inverse mass of one particle relative to a water particle (water = 1). */
    public float inverseMassRel(float waterDensity) { return kinematic() ? 0 : waterDensity / density; }
}
