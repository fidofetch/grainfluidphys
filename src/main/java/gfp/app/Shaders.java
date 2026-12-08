package gfp.app;

/** GLSL for the viewer. Kept in Java so the prototype is one jar with no resource lookup. */
final class Shaders {
    private Shaders() {}

    static final String FULLSCREEN_VS = """
            #version 450 core
            out vec2 vNdc;
            void main() {
                vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2.0 - 1.0;
                vNdc = p;
                gl_Position = vec4(p, 0.0, 1.0);
            }
            """;

    /**
     * Ray-marches the world SDF. The ray first skips the solid it starts in (the domain walls and the
     * cut face of the ground), so you see a cutaway of the inside, including caves.
     */
    static final String SDF_FS = """
            #version 450 core
            in vec2 vNdc;
            out vec4 color;
            layout(binding = 0) uniform sampler3D uSdf;
            uniform mat4 uInvViewProj, uViewProj;
            uniform vec3 uEye, uOrigin, uSize, uDims;

            float sdf(vec3 p) {
                vec3 t = (p - uOrigin) / uSize;
                vec3 uvw = t * (uDims - 1.0) / uDims + 0.5 / uDims;
                return texture(uSdf, uvw).r;
            }
            vec3 normalAt(vec3 p) {
                float e = 0.05;
                return normalize(vec3(sdf(p + vec3(e,0,0)) - sdf(p - vec3(e,0,0)),
                                      sdf(p + vec3(0,e,0)) - sdf(p - vec3(0,e,0)),
                                      sdf(p + vec3(0,0,e)) - sdf(p - vec3(0,0,e))));
            }
            void main() {
                vec4 a = uInvViewProj * vec4(vNdc, -1.0, 1.0);
                vec4 b = uInvViewProj * vec4(vNdc, 1.0, 1.0);
                vec3 ro = a.xyz / a.w, rd = normalize(b.xyz / b.w - ro);
                vec3 lo = uOrigin, hi = uOrigin + uSize;
                vec3 inv = 1.0 / rd;
                vec3 t0 = (lo - ro) * inv, t1 = (hi - ro) * inv;
                float tn = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
                float tf = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
                if (tf < max(tn, 0.0)) discard;
                float t = max(tn, 0.0) + 1e-3;
                // skip the solid shell the ray starts in
                int guard = 0;
                while (sdf(ro + rd * t) < 0.0 && t < tf && guard++ < 512) t += 0.05;
                bool hit = false;
                for (int i = 0; i < 512 && t < tf; i++) {
                    float d = sdf(ro + rd * t);
                    if (d < 0.002) { hit = true; break; }
                    t += max(d * 0.8, 0.01);
                }
                if (!hit) discard;
                vec3 p = ro + rd * t;
                vec3 n = normalAt(p);
                vec3 L = normalize(vec3(0.4, 0.9, 0.3));
                float diff = max(dot(n, L), 0.0);
                vec3 base = mix(vec3(0.45, 0.42, 0.38), vec3(0.55, 0.53, 0.47), step(0.7, n.y));
                vec3 c = base * (0.35 + 0.65 * diff);
                // 1 m grid lines to judge scale
                vec3 g = abs(fract(p) - 0.5);
                float line = step(0.48, max(max(g.x * (1.0 - abs(n.x)), g.y * (1.0 - abs(n.y))), g.z * (1.0 - abs(n.z))));
                c *= 1.0 - 0.15 * line;
                color = vec4(pow(c, vec3(1.0 / 2.2)), 1.0);
                vec4 clip = uViewProj * vec4(p, 1.0);
                gl_FragDepth = clip.z / clip.w * 0.5 + 0.5;
            }
            """;

    static final String PARTICLE_VS = """
            #version 450 core
            layout(location = 0) in vec4 aPos;   // xyz, material (0 water, 1 sand, 2 wet sand)
            uniform mat4 uViewProj, uView;
            uniform float uRadius, uScale;
            flat out int vMat;
            void main() {
                vec4 v = uView * vec4(aPos.xyz, 1.0);
                gl_Position = uViewProj * vec4(aPos.xyz, 1.0);
                gl_PointSize = max(1.5, uRadius * 2.0 * uScale / -v.z);
                vMat = int(aPos.w + 0.5);
            }
            """;

    static final String PARTICLE_FS = """
            #version 450 core
            flat in int vMat;
            out vec4 color;
            void main() {
                vec2 q = gl_PointCoord * 2.0 - 1.0;
                float r2 = dot(q, q);
                if (r2 > 1.0) discard;
                vec3 n = vec3(q.x, -q.y, sqrt(1.0 - r2));
                float diff = max(dot(n, normalize(vec3(0.3, 0.8, 0.5))), 0.0);
                vec3 base = vMat == 0 ? vec3(0.15, 0.4, 0.85) : (vMat == 1 ? vec3(0.85, 0.72, 0.45) : vec3(0.55, 0.42, 0.25));
                vec3 c = base * (0.4 + 0.6 * diff);
                color = vec4(pow(c, vec3(1.0 / 2.2)), 1.0);
            }
            """;
}
