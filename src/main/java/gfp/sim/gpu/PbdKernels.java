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
                vec4 sdfOrigin;   // xyz world origin (heights are measured from it), w field sample spacing
                vec4 sdfDims;     // unused
                vec4 gravity;     // xyz flat gravity, w = 1 for radial
                vec4 center;      // radial centre xyz, w = |g|
                vec4 k0;          // kernel h, spacing s, particle radius, dt
                vec4 k1;          // poly6K, spikyK, rho0, eps
                vec4 k2;          // wSelf, scorrDen, scorrK, wet cohesion
                vec4 k3;          // muS, muK, wall mu, inverse mass of sand (water = 1)
                vec4 k4;          // sleep velocity, sleep substeps, shock k, unused
                uvec4 u0;         // particle count, hash table mask, neighbour cap, table size
            };
            // a rigid body: centre and orientation (solved), kinematic target, particle range, inverse mass
            struct Body { vec4 c; vec4 q; vec4 tc; vec4 tq; uvec4 info; vec4 m; };   // info: first id, count, kinematic
            layout(std430, binding = 0) buffer Pos   { vec4 pos[]; };    // xyz, material (0 water, 1 sand, 2 + b body b)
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
            layout(std430, binding = 17) buffer Ids   { uint ids[]; };    // body particle id (its rest-shape slot), or ~0
            layout(std430, binding = 18) buffer IdsT  { uint idsT[]; };
            layout(std430, binding = 19) buffer Where { uint where[]; };  // current index of each body particle id
            layout(std430, binding = 20) buffer Rest0 { vec4 rest0[]; };  // body-frame offset of each body particle id
            layout(std430, binding = 21) buffer Bodies { Body bodies[]; };

            #define N        u0.x
            #define MASK     u0.y
            #define CAP      u0.z
            #define TABLE    u0.w
            #define KH       k0.x
            #define SPACING  k0.y
            #define RADIUS   k0.z
            #define DT       k0.w

            #FIELD#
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
            bool isWater(uint i) { return pos[i].w < 0.5; }
            bool isSand(uint i) { float w = pos[i].w; return w > 0.5 && w < 1.5; }
            bool isBody(uint i) { return pos[i].w > 1.5; }
            uint bodyOf(uint i) { return uint(pos[i].w - 1.5); }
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
                uint id = ids[src];
                idsT[k] = id;
                if (id != 0xFFFFFFFFu) where[id] = k;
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
                bool sandI = isSand(i), waterI = isWater(i);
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
                            if (sandI && isWater(j)) wet = true;
                            if (waterI && sandJ) atomicOr(flags[j], 1u);
                            if (mover && sandJ && r2 < touch2 && asleep(j)) vel[j].w = 0.0;
                        }
                    }
                }
                nbrCount[i] = count;
                if (wet) atomicOr(flags[i], 1u);
            }
            """);

    /**
     * Pre-stabilisation: sand overlap at the start of the step, projected out of x and x*. Writes the moved
     * positions to posT and predT (free at this point) and the host swaps them in, so no apply pass is needed.
     */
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
                vec4 x0 = pos[i], p0 = pred[i];
                posT[i] = vec4(x0.xyz + a, x0.w);
                predT[i] = vec4(p0.xyz + a, p0.w);
            }
            """);

    static final String LAMBDA = kernel("""
            void main() {
                uint i = gl_GlobalInvocationID.x; if (i >= N) return;
                if (isSand(i)) { lamRho[i] = vec2(0, 0); return; }   // water and body particles have a density constraint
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
                float wI = pos[i].w;
                bool sandI = wI > 0.5 && wI < 1.5, bodyI = wI > 1.5;
                if (sandI && asleep(i)) { delta[i] = vec4(pos[i].xyz, pred[i].w); return; }
                vec3 xi = pred[i].xyz;
                vec3 a = vec3(0);
                uint c = nbrCount[i];
                uint bI = 0u;
                float invMI = sandI ? k3.w : 1.0;   // inverse mass relative to water
                if (bodyI) {
                    bI = bodyOf(i);
                    invMI = bodies[bI].m.x;
                    if (invMI == 0.0) { delta[i] = pred[i]; return; }   // kinematic: shape matching sets it
                }
                if (!sandI && !bodyI) {
                    float li = lamRho[i].x;
                    vec3 ac = vec3(0);   // hard contact with bodies, so pressure cannot push water through a thin wall
                    for (uint k = 0u; k < c; k++) {
                        uint j = nbr[k * N + i];
                        vec3 d = xi - pred[j].xyz;
                        float r2 = dot(d, d), r = sqrt(r2);
                        if (r < 1e-9) continue;
                        float ratio = poly6(r2) / k2.y;
                        float scorr = -k2.z * ratio * ratio * ratio * ratio;
                        float wj = pos[j].w;
                        float lj = (wj > 0.5 && wj < 1.5) ? 0.0 : lamRho[j].x;
                        a += (li + lj + scorr) * spikyGrad(r) / (r * k1.z) * d;
                        if (wj > 1.5 && r < 0.9 * SPACING) {
                            float invMJ = bodies[bodyOf(j)].m.x;
                            ac += (0.9 * SPACING - r) / (1.0 + invMJ) / r * d;
                        }
                    }
                    float lim = 0.5 * SPACING, l = length(a);
                    if (l > lim) a *= lim / l;
                    a += ac;
                } else {
                    uint cnt = 0u;
                    vec3 ap = vec3(0);   // water pressure on a body particle (not averaged with contacts)
                    bool wetI = sandI && (flags[i] & 1u) != 0u;
                    float muS = wetI ? k3.x * 1.4 : k3.x, muK = wetI ? k3.y * 1.4 : k3.y;
                    vec3 dxi = xi - pos[i].xyz;
                    for (uint k = 0u; k < c; k++) {
                        uint j = nbr[k * N + i];
                        float wJ = pos[j].w;
                        bool jSand = wJ > 0.5 && wJ < 1.5, jBody = wJ > 1.5, jWater = wJ < 0.5;
                        if (bodyI && jBody && bodyOf(j) == bI) continue;   // own particles: shape matching
                        vec3 d = xi - pred[j].xyz;
                        float r = length(d);
                        if (r < 1e-9) continue;
                        if (bodyI && jWater) {
                            // two-way coupling: the body particle takes its mass share of water j's density
                            // correction (Macklin et al. 2014, section 7.1: solids join the fluid density constraint)
                            float ratio = poly6(r * r) / k2.y;
                            float scorr = -k2.z * ratio * ratio * ratio * ratio;   // the same pair term water gets, so momentum balances
                            ap += invMI * (lamRho[i].x + lamRho[j].x + scorr) * spikyGrad(r) / (r * k1.z) * d;
                        }
                        vec3 n = d / r;
                        float rest = jWater ? 0.9 * SPACING : SPACING;
                        float wi;
                        if (sandI && jSand) wi = shockShare(i, j);
                        else {
                            // a sleeping grain or a kinematic body does not move: i takes the whole correction
                            float invMJ = jWater ? 1.0 : (jSand ? (asleep(j) ? 0.0 : k3.w) : bodies[bodyOf(j)].m.x);
                            wi = invMI / (invMI + invMJ);
                        }
                        if (r < rest) {
                            float pen = rest - r;
                            a += wi * pen * n;
                            cnt++;
                            if (!jWater) {
                                vec3 rel = dxi - (pred[j].xyz - pos[j].xyz);
                                vec3 t = rel - dot(rel, n) * n;
                                float tl = length(t);
                                float sc = tl < muS * pen ? 1.0 : min(muK * pen / max(tl, 1e-12), 1.0);
                                a -= wi * sc * t;
                            }
                        } else if (sandI && jSand && wetI && (flags[j] & 1u) != 0u && r < rest * 1.2) {
                            a -= k2.w * (r - rest) * wi * n;
                            cnt++;
                        }
                    }
                    a *= cnt > 0u ? min(1.0, 1.5 / float(cnt)) : 0.0;
                    float lim = 0.5 * SPACING, l = length(ap);
                    if (l > lim) ap *= lim / l;
                    a += ap;
                }
                // collision with the world SDF (Coulomb friction for sand and bodies)
                vec3 x = xi + a;
                float f = sdf(x);
                if (f < RADIUS * 4.0) {
                    vec3 n; float gm = sdfGrad(x, n);
                    float phi = f / gm - RADIUS;
                    if (phi < 0.0) {
                        x -= phi * n;
                        if (sandI || bodyI) {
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
                if (isWater(i)) {
                    vec3 acc = vec3(0);
                    uint c = nbrCount[i];
                    for (uint k = 0u; k < c; k++) {
                        uint j = nbr[k * N + i];
                        if (!isWater(j)) continue;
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
                    if (isWater(i) && rho > 0.9 * k1.z) { r.y = max(rho / k1.z, 1.0); r.z = 1.0; }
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

    /**
     * Shape matching, one workgroup per rigid body: the best rigid fit (centre c, rotation R) to the body's
     * corrected particles, then every particle goes to c + R r0. The rotation is extracted from
     * A = sum (x - c) r0^T with the iteration of Müller et al. 2016 ("A robust method to extract the rotational
     * part of deformations"), warm-started from the last one. A kinematic body goes to its target pose instead.
     */
    static final String SHAPE_MATCH = HEADER + """
            layout(local_size_x = 256) in;
            shared vec3 red3[256];
            shared float redA[256 * 9];
            shared vec3 sc;
            shared vec4 sq;
            mat3 quatToMat(vec4 q) {
                float x = q.x, y = q.y, z = q.z, w = q.w;
                return mat3(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w),
                            2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w),
                            2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y));
            }
            vec4 quatMul(vec4 a, vec4 b) { return vec4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz)); }
            vec4 extractRotation(mat3 A, vec4 q) {
                for (int it = 0; it < 20; it++) {
                    mat3 R = quatToMat(q);
                    vec3 om = (cross(R[0], A[0]) + cross(R[1], A[1]) + cross(R[2], A[2]))
                            / (abs(dot(R[0], A[0]) + dot(R[1], A[1]) + dot(R[2], A[2])) + 1e-9);
                    float w = length(om);
                    if (w < 1e-9) break;
                    q = normalize(quatMul(vec4(om / w * sin(0.5 * w), cos(0.5 * w)), q));
                }
                return q;
            }
            void main() {
                uint b = gl_WorkGroupID.x, lid = gl_LocalInvocationID.x;
                uint first = bodies[b].info.x, count = bodies[b].info.y, end = first + count;
                vec3 c; vec4 q;
                if (bodies[b].info.z != 0u) {
                    c = bodies[b].tc.xyz; q = bodies[b].tq;
                    if (lid == 0u) { bodies[b].c = vec4(c, 0.0); bodies[b].q = q; }
                }
                else {
                    vec3 cPrev = bodies[b].c.xyz;   // sums are taken relative to it, for float precision far from the origin
                    vec3 s = vec3(0);
                    for (uint id = first + lid; id < end; id += 256u) s += pred[where[id]].xyz - cPrev;
                    red3[lid] = s;
                    barrier();
                    for (uint o = 128u; o > 0u; o >>= 1) { if (lid < o) red3[lid] += red3[lid + o]; barrier(); }
                    c = cPrev + red3[0] / float(count);
                    mat3 A = mat3(0.0);
                    for (uint id = first + lid; id < end; id += 256u) A += outerProduct(pred[where[id]].xyz - c, rest0[id].xyz);
                    for (int e = 0; e < 9; e++) redA[lid * 9u + uint(e)] = A[e / 3][e % 3];
                    barrier();
                    for (uint o = 128u; o > 0u; o >>= 1) {
                        if (lid < o) for (int e = 0; e < 9; e++) redA[lid * 9u + uint(e)] += redA[(lid + o) * 9u + uint(e)];
                        barrier();
                    }
                    if (lid == 0u) {
                        mat3 S;
                        for (int e = 0; e < 9; e++) S[e / 3][e % 3] = redA[e];
                        vec4 qn = extractRotation(S, bodies[b].q);
                        bodies[b].c = vec4(c, 0.0);
                        bodies[b].q = qn;
                        sq = qn;
                    }
                    barrier();
                    q = sq;
                }
                mat3 R = quatToMat(q);
                for (uint id = first + lid; id < end; id += 256u) {
                    uint k = where[id];
                    pred[k].xyz = c + R * rest0[id].xyz;
                }
            }
            """;

    /**
     * Wakes sleeping grains inside a box (an edit's bound plus a margin): a dig or build changes what holds them
     * up, and a sleeping grain would otherwise hang over a hole until something moving touched it.
     */
    static final String WAKE_BOX = kernel("""
            uniform vec3 uMin, uMax;
            void main() {
                uint i = gl_GlobalInvocationID.x; if (i >= N) return;
                vec3 x = pos[i].xyz;
                if (isSand(i) && all(greaterThanEqual(x, uMin)) && all(lessThanEqual(x, uMax))) vel[i].w = 0.0;
            }
            """);
}
