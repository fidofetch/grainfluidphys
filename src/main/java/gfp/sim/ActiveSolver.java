package gfp.sim;

import gfp.sdf.SdfGrid;

/**
 * The active tier: full 3D simulation of moving water and granular material near the player.
 * Path A (MLS-MPM) and Path C (position-based) both implement this, so the scene, the SDF world,
 * the benchmarks and later the resting and far-field tiers are shared.
 */
public interface ActiveSolver {
    String name();

    /** Takes ownership of the particle set and the world SDF. Particle velocities may be non-zero. */
    void init(Particles particles, SdfGrid world, SimParams params);

    /** Advances one rendered frame of {@code frameDt} seconds, sub-stepping as the method needs. */
    void stepFrame(float frameDt);

    Particles particles();

    /**
     * The particle set was changed from outside (particles added, removed or moved, for example by the resting
     * tier). Picks up the new count, positions, velocities and rest times, keeping the solver's set-up.
     */
    void reload();

    /** Diagnostics for the last frame. */
    Stats stats();

    final class Stats {
        public int substeps;
        public double frameMillis;
        /** GPU solvers: time the GPU spent on the frame's dispatches (timer query). 0 on the CPU. */
        public double gpuMillis;
        /** Mean density ratio of water, rho / rho0 (1 = exactly incompressible; 1.01 = 1% compressed). */
        public double waterCompression;
        public double maxSpeed;
        public int activeBlocks;
    }
}
