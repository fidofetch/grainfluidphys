package gfp.sim;

import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.RecursiveAction;

/** Minimal parallel-for over index ranges, used by the CPU paths. Mirrors a GPU dispatch. */
public final class Par {
    private final ForkJoinPool pool;
    private final int threads;

    public Par(int threads) {
        this.threads = threads <= 0 ? Runtime.getRuntime().availableProcessors() : threads;
        this.pool = this.threads == 1 ? null : new ForkJoinPool(this.threads);
    }

    public int threads() { return threads; }

    @FunctionalInterface
    public interface Range { void run(int start, int end); }

    public void forRange(int n, Range body) {
        if (n <= 0) return;
        if (pool == null || n < 256) { body.run(0, n); return; }
        int chunks = threads * 4;
        int size = Math.max(64, (n + chunks - 1) / chunks);
        pool.invoke(new Task(body, 0, n, size));
    }

    /** Parallel over items, one item per task granule (for coarse work such as grid blocks). */
    public void forEach(int n, Range body, int grain) {
        if (n <= 0) return;
        if (pool == null) { body.run(0, n); return; }
        pool.invoke(new Task(body, 0, n, Math.max(1, grain)));
    }

    public void shutdown() { if (pool != null) pool.shutdown(); }

    private static final class Task extends RecursiveAction {
        final Range body; final int lo, hi, grain;
        Task(Range body, int lo, int hi, int grain) { this.body = body; this.lo = lo; this.hi = hi; this.grain = grain; }
        @Override protected void compute() {
            if (hi - lo <= grain) { body.run(lo, hi); return; }
            int mid = (lo + hi) >>> 1;
            invokeAll(new Task(body, lo, mid, grain), new Task(body, mid, hi, grain));
        }
    }
}
