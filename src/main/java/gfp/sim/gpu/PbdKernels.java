package gfp.sim.gpu;

/**
 * GLSL 4.50 compute kernels for Path C on the GPU. Each kernel mirrors one Jacobi pass of
 * {@link gfp.sim.pbd.PbdSolver}; the CPU solver is the reference they are checked against.
 */
final class PbdKernels {
    private PbdKernels() {}

    static final int WG = 128;
    static final int SCAN_WG = 1024;

    static final String HEADER = """
            #version 450
            layout(std140, binding = 0) uniform Params {
                vec4 sdfOrigin;   // xyz origin, w sample spacing
                vec4 sdfDims;     // xyz sample counts
                vec4 gravity;     // xyz flat gravity, w = 1 for radial
                vec4 center;      // radial centre xyz, w = |g|
                vec4 k0;          // kernel h, spacing s, particle radius, dt
                vec4 k1;          // poly6K, spikyK, rho0, eps
                vec4 k2;          // wSelf, scorrDen, scorrK, wet cohesion
                vec4 k3;          // muS, muK, wall mu, inverse mass of sand (water = 1)
                vec4 k4;          // sleep velocity, sleep substeps, shock k, unused
                uvec4 u0;         // particle count, hash table mask, neighbour cap, table size
            };
            layout(std430, binding = 0) buffer Pos   { vec4 pos[]; };    // xyz, material (0 water, 1 sand)
            layout(std430, binding = 1) buffer Vel   { vec4 vel[]; };    // xyz, slow substep count
            layout(std430, binding = 2) buffer Pred  { vec4 pred[]; };   // xyz, height against gravity (shock propagation)
            layout(std430, binding = 3) buffer Delta { vec4 delta[]; };  // per-pass correction / scratch velocity
            layout(std430, binding = 4) buffer Lam   { vec2 lamRho[]; }; // lambda, density
            layout(std430, binding = 5) buffer Cells { uint cellCount[]; };
            layout(std430, binding = 6) buffer Start { uint cellStart[]; };
            layout(std430, binding = 7) buffer Sorted { uint sorted[]; };
            layout(std430, binding = 8) buffer Nbr   { uint nbr[]; };    // transposed: k-th neighbour of i at k*N + i
            layout(std430, binding = 9) buffer NCnt  { uint nbrCount[]; };
            layout(std430, binding = 10) buffer Flags { uint flags[]; };  // bit 0: wet sand
            layout(std430, binding = 11) buffer Blocks { uint blockSums[]; };
            layout(std430, binding = 12) buffer PHash { uvec2 pHash[]; }; // hash slot, offset in slot
            layout(std430, binding = 13) buffer PosT  { vec4 posT[]; };   // reorder targets
            layout(std430, binding = 14) buffer VelT  { vec4 velT[]; };
            layout(std430, binding = 15) buffer PredT { vec4 predT[]; };
            layout(binding = 0) uniform sampler3D uSdf;

            #define N        u0.x
            #define MASK     u0.y
            #define CAP      u0.z
            #define TABLE    u0.w
            #define KH       k0.x
            #define SPACING  k0.y
            #define RADIUS   k0.z
            #define DT       k0.w

            // Trilinear by hand from texelFetch: hardware filtering on NVIDIA uses 8-bit interpolation weights
            // (CUDA C Programming Guide, texture fetching appendix), which steps a 5 cm field by ~0.2 mm and
            // jitters grains resting on curved surfaces above the sleep velocity. This matches the CPU exactly.
            float sdf(vec3 p) {
                vec3 g = clamp((p - sdfOrigin.xyz) / sdfOrigin.w, vec3(0.0), sdfDims.xyz - 1.0001);
                ivec3 i = ivec3(floor(g));
                vec3 t = g - vec3(i);
                float c000 = texelFetch(uSdf, i, 0).r,                  c100 = texelFetch(uSdf, i + ivec3(1, 0, 0), 0).r;
                float c010 = texelFetch(uSdf, i + ivec3(0, 1, 0), 0).r, c110 = texelFetch(uSdf, i + ivec3(1, 1, 0), 0).r;
                float c001 = texelFetch(uSdf, i + ivec3(0, 0, 1), 0).r, c101 = texelFetch(uSdf, i + ivec3(1, 0, 1), 0).r;
                float c011 = texelFetch(uSdf, i + ivec3(0, 1, 1), 0).r, c111 = texelFetch(uSdf, i + ivec3(1, 1, 1), 0).r;
                float c00 = mix(c000, c100, t.x), c10 = mix(c010, c110, t.x);
                float c01 = mix(c001, c101, t.x), c11 = mix(c011, c111, t.x);
                return mix(mix(c00, c10, t.y), mix(c01, c11, t.y), t.z);
            }
            // outward normal in n, returns |grad f| (the field need not be an exact distance)
            float sdfGrad(vec3 p, out vec3 n) {
                float e = sdfOrigin.w * 0.5;
                vec3 g = vec3(sdf(p + vec3(e, 0, 0)) - sdf(p - vec3(e, 0, 0)),
                              sdf(p + vec3(0, e, 0)) - sdf(p - vec3(0, e, 0)),
                              sdf(p + vec3(0, 0, e)) - sdf(p - vec3(0, 0, e)));
                float l = length(g);
                if (l < 1e-12) { n = vec3(0, 1, 0); return 1.0; }
                n = g / l;
                return l / (2.0 * e);
            }
            vec3 gravityAt(vec3 p) {
                if (gravity.w < 0.5) return gravity.xyz;
                return -normalize(p - center.xyz) * center.w;
            }
            vec3 upDir(vec3 p) { return -normalize(gravityAt(p)); }
            ivec3 cellOf(vec3 p) { return ivec3(floor(p / KH)); }
            // Locality-preserving hash: the Morton (Z-order) code of the cell, 10 bits per axis, masked to the table.
            // Counting sort then leaves particles in Z order, so a warp's neighbours share cache lines; cells that
            // alias (far apart) are told apart by the cellOf check in the neighbour search.
            uint spread3(uint v) {
                v &= 1023u;
                v = (v | (v << 16)) & 0x030000FFu;
                v = (v | (v << 8))  & 0x0300F00Fu;
                v = (v | (v << 4))  & 0x030C30C3u;
                v = (v | (v << 2))  & 0x09249249u;
                return v;
            }
            uint hashCell(ivec3 c) {
                uvec3 u = uvec3(c + ivec3(1 << 20));
                return (spread3(u.x) | (spread3(u.y) << 1) | (spread3(u.z) << 2)) & MASK;
            }
            float poly6(float r2) { float d = KH * KH - r2; return d > 0.0 ? k1.x * d * d * d : 0.0; }
            float spikyGrad(float r) { float d = KH - r; return d > 0.0 ? k1.y * d * d : 0.0; }
            bool isSand(uint i) { return pos[i].w > 0.5; }
            // sand that has been still for the sleep time: it stays put and skips its own updates,
            // but still acts as an obstacle for its neighbours
            bool asleep(uint i) { return vel[i].w >= k4.y; }
            // shock propagation: share of a sand-sand correction taken by i, with inverse mass exp(k h).
            // Written as a logistic of the height difference so it never overflows on a planet.
            float shockShare(uint i, uint j) { return 1.0 / (1.0 + exp(k4.z * (pred[j].w - pred[i].w))); }
            """;

    private static final java.util.regex.Pattern BUFFER_DECL =
            java.util.regex.Pattern.compile("(?m)^\\s*layout\\(std430, binding = \\d+\\) buffer \\w+\\s*\\{\\s*\\w+ (\\w+)\\[\\];\\s*\\};.*$\\n?");

    /**
     * Drops storage-buffer declarations a kernel never uses: some drivers count every declared block against
     * the limit of 16 per compute shader (Mesa does), and the header declares more than that.
     */
    static String prune(String src) {
        java.util.regex.Matcher m = BUFFER_DECL.matcher(src);
        StringBuilder out = new StringBuilder();
        while (m.find()) {
            String name = m.group(1);
            String rest = src.substring(0, m.start()) + src.substring(m.end());
            boolean used = java.util.regex.Pattern.compile("\\b" + name + "\\[").matcher(rest).find();
            m.appendReplacement(out, used ? java.util.regex.Matcher.quoteReplacement(m.group()) : "");
        }
        m.appendTail(out);
        return out.toString();
    }

    private static String kernel(String body) {
        return HEADER + "layout(local_size_x = " + WG + ") in;\n" + body;
    }

    /**
     * v += g dt, predicted position, shock scale; then the particle's hash slot (counting sort, first pass).
     * Also clears the wet flag, which NEIGHBOURS sets from both sides of a sand-water pair.
     */
    static final String PREDICT_COUNT = kernel("""
            void main() {
                uint i = gl_GlobalInvocationID.x; if (i >= N) return;
                vec3 x = pos[i].xyz;
                vec4 pr;
                if (isSand(i) && asleep(i)) { vel[i].xyz = vec3(0); pr = vec4(x, dot(x - sdfOrigin.xyz, upDir(x))); }
                else {
                    vec3 v = vel[i].xyz + DT * gravityAt(x);
                    vel[i].xyz = v;
                    // height relative to the SDF origin; only differences between neighbours matter
                    pr = vec4(x + DT * v, dot(x - sdfOrigin.xyz, upDir(x)));
                }
                pred[i] = pr;
                flags[i] = 0u;
                uint h = hashCell(cellOf(pr.xyz));
                uint off = atomicAdd(cellCount[h], 1u);
                pHash[i] = uvec2(h, off);
            }
            """);

    /** Exclusive scan of cellCount within blocks of 1024; block totals to blockSums. */
    static final String SCAN_LOCAL = HEADER + """
            layout(local_size_x = 1024) in;
            shared uint tmp[1024];
            void main() {
                uint gid = gl_GlobalInvocationID.x, lid = gl_LocalInvocationID.x;
                uint v = gid < TABLE ? cellCount[gid] : 0u;
                tmp[lid] = v;
                barrier();
                for (uint o = 1u; o < 1024u; o <<= 1) {
                    uint add = lid >= o ? tmp[lid - o] : 0u;
                    barrier();
                    tmp[lid] += add;
                    barrier();
                }
                if (gid < TABLE) cellStart[gid] = tmp[lid] - v;
                if (lid == 1023u) blockSums[gl_WorkGroupID.x] = tmp[1023];
            }
            """;

    /** Exclusive scan of the block totals by one workgroup, chunk by chunk with a running carry. */
    static final String SCAN_BLOCKS = HEADER + """
            layout(local_size_x = 1024) in;
            shared uint tmp[1024];
            shared uint carry;
            uniform uint uBlocks;
            void main() {
                uint lid = gl_LocalInvocationID.x;
                if (lid == 0u) carry = 0u;
                barrier();
                for (uint base = 0u; base < uBlocks; base += 1024u) {
                    uint idx = base + lid;
                    uint v = idx < uBlocks ? blockSums[idx] : 0u;
                    tmp[lid] = v;
                    barrier();
                    for (uint o = 1u; o < 1024u; o <<= 1) {
                        uint add = lid >= o ? tmp[lid - o] : 0u;
                        barrier();
                        tmp[lid] += add;
                        barrier();
                    }
                    uint c = carry;
                    if (idx < uBlocks) blockSums[idx] = c + tmp[lid] - v;
                    barrier();
                    if (lid == 1023u) carry = c + tmp[1023];
                    barrier();
                }
            }
            """;

    static final String SCAN_ADD = HEADER + """
            layout(local_size_x = 1024) in;
            void main() {
                uint gid = gl_GlobalInvocationID.x;
                if (gid < TABLE) cellStart[gid] += blockSums[gl_WorkGroupID.x];
            }
            """;

    static final String SCATTER = kernel("""
            void main() {
                uint i = gl_GlobalInvocationID.x; if (i >= N) return;
                uvec2 h = pHash[i];
                sorted[cellStart[h.x] + h.y] = i;
            }
            """);

    /**
     * Spatial reordering: copies particles into cell order (the counting-sort order), so neighbours sit
     * next to each other in memory. After this, the sorted index of a particle is its index.
     */
    static final String REORDER = kernel("""
            void main() {
                uint k = gl_GlobalInvocationID.x; if (k >= N) return;
                uint src = sorted[k];
                posT[k] = pos[src];
                velT[k] = vel[src];
                predT[k] = pred[src];
            }
            """);

    /**
     * Neighbour lists within the kernel radius, from predicted positions. A sleeping grain needs no list (its
     * own corrections are zero; it is still in the lists of the particles around it), so it skips the search.
     * What the search used to find for it comes from the other side of each pair: a mover touching it wakes it,
     * and water near it marks it wet. Both relations are symmetric, so the result is the same as before.
     */
    static final String NEIGHBOURS = kernel("""
            void main() {
                uint i = gl_GlobalInvocationID.x; if (i >= N) return;
                bool sandI = isSand(i);
                if (sandI && asleep(i)) { nbrCount[i] = 0u; return; }
                vec3 xi = pred[i].xyz;
                ivec3 ci = cellOf(xi);
                uint count = 0u;
                bool wet = false;
                vec3 vi = vel[i].xyz;
                bool mover = dot(vi, vi) > 4.0 * k4.x * k4.x;   // fast enough to wake a sleeping grain it touches
                float r2max = KH * KH, touch2 = SPACING * SPACING;
                for (int dz = -1; dz <= 1; dz++)
                for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++) {
                    ivec3 q = ci + ivec3(dx, dy, dz);
                    uint h = hashCell(q);
                    uint s0 = cellStart[h], s1 = s0 + cellCount[h];
                    for (uint s = s0; s < s1; s++) {
                        uint j = s;          // particles are in cell order after REORDER
                        if (j == i) continue;
                        vec3 xj = pred[j].xyz;
                        if (cellOf(xj) != q) continue;
                        vec3 d = xj - xi;
                        float r2 = dot(d, d);
                        if (r2 < r2max && count < CAP) {
                            nbr[count * N + i] = j; count++;
                            bool sandJ = isSand(j);
                            if (sandI && !sandJ) wet = true;
                            if (!sandI && sandJ) atomicOr(flags[j], 1u);
                            if (mover && sandJ && r2 < touch2 && asleep(j)) vel[j].w = 0.0;
                        }
                    }
                }
                nbrCount[i] = count;
                if (wet) atomicOr(flags[i], 1u);
            }
            """);

    /** Pre-stabilisation: sand overlap at the start of the step, projected out of x and x*. Writes delta. */
    static final String STABILIZE = kernel("""
            void main() {
                uint i = gl_GlobalInvocationID.x; if (i >= N) return;
                vec3 a = vec3(0);
                if (isSand(i) && !asleep(i)) {
                    vec3 xi = pos[i].xyz;
                    uint c = nbrCount[i], cnt = 0u;
                    for (uint k = 0u; k < c; k++) {
                        uint j = nbr[k * N + i];
                        if (!isSand(j)) continue;
                        vec3 d = xi - pos[j].xyz;
                        float r = length(d);
                        if (r >= SPACING || r < 1e-9) continue;
                        a += (SPACING - r) * shockShare(i, j) / r * d;
                        cnt++;
                    }
                    if (cnt > 0u) a *= min(1.0, 1.5 / float(cnt));
                    vec3 x = xi + a;
                    float f = sdf(x);
                    if (f < RADIUS * 4.0) {
                        vec3 n; float gm = sdfGrad(x, n);
                        float phi = f / gm - RADIUS;
                        if (phi < 0.0) a -= phi * n;
                    }
                }
                delta[i] = vec4(a, 0);
            }
            """);

    static final String STABILIZE_APPLY = kernel("""
            void main() {
                uint i = gl_GlobalInvocationID.x; if (i >= N) return;
                vec3 a = delta[i].xyz;
                pos[i].xyz += a;
                pred[i].xyz += a;
            }
            """);

    static final String LAMBDA = kernel("""
            void main() {
                uint i = gl_GlobalInvocationID.x; if (i >= N) return;
                if (isSand(i)) { lamRho[i] = vec2(0, 0); return; }
                vec3 xi = pred[i].xyz;
                float rho = k2.x, gsum = 0.0;
                vec3 gi = vec3(0);
                uint c = nbrCount[i];
                for (uint k = 0u; k < c; k++) {
                    uint j = nbr[k * N + i];
                    vec3 d = xi - pred[j].xyz;
                    float r2 = dot(d, d);
                    rho += poly6(r2);
                    float r = sqrt(r2);
                    if (r > 1e-9) {
                        vec3 g = spikyGrad(r) / (r * k1.z) * d;
                        gsum += dot(g, g);
                        gi += g;
                    }
                }
                float C = max(rho / k1.z - 1.0, 0.0);
                lamRho[i] = vec2(-C / (gsum + dot(gi, gi) + k1.w), rho);
            }
            """);

    /**
     * One Jacobi pass: density (water) or contact and friction (sand) corrections, then collision with the
     * world SDF, as one kernel. It reads pred and writes the new prediction to delta, and the host swaps the two
     * buffers, so the separate apply pass and its read and write of every particle are gone.
     */
    static final String CORRECT_APPLY = kernel("""
            void main() {
                uint i = gl_GlobalInvocationID.x; if (i >= N) return;
                if (isSand(i) && asleep(i)) { delta[i] = vec4(pos[i].xyz, pred[i].w); return; }
                vec3 xi = pred[i].xyz;
                vec3 a = vec3(0);
                uint c = nbrCount[i];
                if (!isSand(i)) {
                    float li = lamRho[i].x;
                    for (uint k = 0u; k < c; k++) {
                        uint j = nbr[k * N + i];
                        vec3 d = xi - pred[j].xyz;
                        float r2 = dot(d, d), r = sqrt(r2);
                        if (r < 1e-9) continue;
                        float ratio = poly6(r2) / k2.y;
                        float scorr = -k2.z * ratio * ratio * ratio * ratio;
                        float lj = isSand(j) ? 0.0 : lamRho[j].x;
                        a += (li + lj + scorr) * spikyGrad(r) / (r * k1.z) * d;
                    }
                    float lim = 0.5 * SPACING, l = length(a);
                    if (l > lim) a *= lim / l;
                } else {
                    uint cnt = 0u;
                    bool wetI = (flags[i] & 1u) != 0u;
                    float muS = wetI ? k3.x * 1.4 : k3.x, muK = wetI ? k3.y * 1.4 : k3.y;
                    vec3 dxi = xi - pos[i].xyz;
                    float invMS = k3.w;
                    for (uint k = 0u; k < c; k++) {
                        uint j = nbr[k * N + i];
                        bool jSand = isSand(j);
                        float rest = jSand ? SPACING : 0.9 * SPACING;
                        vec3 d = xi - pred[j].xyz;
                        float r = length(d);
                        if (r < 1e-9) continue;
                        vec3 n = d / r;
                        float wi;
                        if (jSand) wi = shockShare(i, j);
                        else wi = invMS / (invMS + 1.0);
                        if (r < rest) {
                            float pen = rest - r;
                            a += wi * pen * n;
                            cnt++;
                            if (jSand) {
                                vec3 rel = dxi - (pred[j].xyz - pos[j].xyz);
                                vec3 t = rel - dot(rel, n) * n;
                                float tl = length(t);
                                float sc = tl < muS * pen ? 1.0 : min(muK * pen / max(tl, 1e-12), 1.0);
                                a -= wi * sc * t;
                            }
                        } else if (jSand && wetI && (flags[j] & 1u) != 0u && r < rest * 1.2) {
                            a -= k2.w * (r - rest) * wi * n;
                            cnt++;
                        }
                    }
                    a *= cnt > 0u ? min(1.0, 1.5 / float(cnt)) : 0.0;
                }
                // collision with the world SDF (Coulomb friction for sand)
                vec3 x = xi + a;
                float f = sdf(x);
                if (f < RADIUS * 4.0) {
                    vec3 n; float gm = sdfGrad(x, n);
                    float phi = f / gm - RADIUS;
                    if (phi < 0.0) {
                        x -= phi * n;
                        if (isSand(i)) {
                            vec3 rel = x - pos[i].xyz;
                            vec3 t = rel - dot(rel, n) * n;
                            float tl = length(t), pen = -phi;
                            float sc = tl < k3.z * pen ? 1.0 : min(k3.z * pen / max(tl, 1e-12), 1.0);
                            x -= sc * t;
                        }
                    }
                }
                delta[i] = vec4(x, pred[i].w);   // the new prediction; the host swaps pred and delta after each pass
            }
            """);

    /**
     * Velocity from the step, XSPH viscosity for water, sleeping for slow sand, and x = x*, as one kernel.
     * Neighbour velocities are (pred - pos) / dt computed on the fly, and the new position goes to posT (the
     * host swaps pos and posT), so no thread overwrites what another still reads.
     */
    static final String XSPH_FINISH = kernel("""
            void main() {
                uint i = gl_GlobalInvocationID.x; if (i >= N) return;
                vec3 xi = pred[i].xyz, x0 = pos[i].xyz;
                vec3 v = (xi - x0) / DT;
                bool sandI = isSand(i);
                if (!sandI) {
                    vec3 acc = vec3(0);
                    uint c = nbrCount[i];
                    for (uint k = 0u; k < c; k++) {
                        uint j = nbr[k * N + i];
                        if (isSand(j)) continue;
                        vec3 pj = pred[j].xyz;
                        vec3 d = xi - pj;
                        acc += ((pj - pos[j].xyz) / DT - v) * (poly6(dot(d, d)) / k2.x);
                    }
                    v += 0.02 * acc;
                }
                float slow = vel[i].w;
                vec3 x = xi;
                if (sandI) {
                    // slow counts on past the sleep threshold: it is also the rest time the resting tier reads
                    if (dot(v, v) >= k4.x * k4.x) slow = 0.0;
                    else if (slow < k4.y) slow += 1.0;
                    else { v = vec3(0); x = x0; slow = min(slow + 1.0, 1e7); }
                }
                vel[i] = vec4(v, slow);
                posT[i] = vec4(x, pos[i].w);
            }
            """);

    /**
     * Per-workgroup frame statistics, so the host reads a few kilobytes instead of every particle:
     * x = max speed squared, y = sum of water compression (rho / rho0, at least 1, for water above 0.9 rho0),
     * z = count of that water.
     */
    static final String STATS = HEADER + """
            layout(local_size_x = 128) in;
            layout(std430, binding = 16) buffer Part { vec4 part[]; };
            shared vec3 red[128];
            void main() {
                uint i = gl_GlobalInvocationID.x, lid = gl_LocalInvocationID.x;
                vec3 r = vec3(0);
                if (i < N) {
                    vec3 v = vel[i].xyz;
                    r.x = dot(v, v);
                    if (isnan(r.x) || isinf(r.x)) r.x = 1e30;
                    float rho = lamRho[i].y;
                    if (!isSand(i) && rho > 0.9 * k1.z) { r.y = max(rho / k1.z, 1.0); r.z = 1.0; }
                }
                red[lid] = r;
                barrier();
                for (uint o = 64u; o > 0u; o >>= 1) {
                    if (lid < o) { vec3 a = red[lid], b = red[lid + o]; red[lid] = vec3(max(a.x, b.x), a.y + b.y, a.z + b.z); }
                    barrier();
                }
                if (lid == 0u) part[gl_WorkGroupID.x] = vec4(red[0], 0);
            }
            """;
}
