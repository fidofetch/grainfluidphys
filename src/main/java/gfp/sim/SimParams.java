package gfp.sim;

/** Physical and numerical parameters shared by both active-tier paths. SI units. */
public final class SimParams {
    /** Simulation cell size: the 20 cm target resolution. */
    public float dx = 0.2f;
    /** Particle spacing at rest: two particles per cell per axis. */
    public float spacing() { return dx * 0.5f; }

    public float gravity = -9.81f;
    /**
     * Radial gravity towards a planet centre, as in the game (11 km planet). When false, gravity is
     * along -y. Writes the acceleration at (x, y, z) into out[0..2].
     */
    public boolean radialGravity = false;
    public float centerX, centerY, centerZ;

    public void gravityAt(float x, float y, float z, float[] out) {
        if (!radialGravity) { out[0] = 0; out[1] = gravity; out[2] = 0; return; }
        float dx = x - centerX, dy = y - centerY, dz = z - centerZ;
        float inv = (float) (1.0 / Math.sqrt(dx * dx + dy * dy + dz * dz));
        float g = -gravity * inv; // gravity is negative: pull towards the centre
        out[0] = -dx * g; out[1] = -dy * g; out[2] = -dz * g;
    }

    // water
    public float waterDensity = 1000f;
    /** Artificial speed of sound for weakly compressible water (Path A). Higher = stiffer, smaller steps. */
    public float waterSoundSpeed = 25f;

    // sand (dry, bulk)
    public float sandDensity = 1600f;
    public float sandYoung = 3.5e5f;
    public float sandPoisson = 0.3f;
    public float sandFrictionDeg = 33f;
    /** Coulomb friction between sand and the SDF world. */
    public float sandWallFriction = 0.6f;

    // faked wet sand (both paths): extra cohesion when sand touches water
    public float wetCohesion = 0.15f;

    /** Courant number for adaptive sub-steps. */
    public float cfl = 0.4f;
    public int maxSubsteps = 64;

    // Path C
    public int pbdSubsteps = Integer.getInteger("gfp.substeps", 4);
    public int pbdIterations = Integer.getInteger("gfp.iterations", 4);
    public float pbdStaticFriction = 0.3f;
    public float pbdKineticFriction = 0.2f;
    /** Sand slower than this (m/s) is held still for the substep. */
    public float pbdSleepVelocity = 0.05f;
    /** ... after staying that slow for this long (s). */
    public float pbdSleepTime = 0.1f;
    /** Shock propagation strength (1/m): inverse mass scales by exp(k * height). */
    public float pbdShockK = 1.5f;

    /** Worker threads for the CPU path; 0 = all cores. */
    public int threads = 0;
}
