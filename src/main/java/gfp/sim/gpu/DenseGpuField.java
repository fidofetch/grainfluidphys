package gfp.sim.gpu;

import gfp.sdf.SdfGrid;
import org.lwjgl.BufferUtils;

import java.nio.ByteBuffer;
import java.nio.FloatBuffer;

import static org.lwjgl.opengl.GL45C.*;

/** One dense R32F 3D texture of an {@link SdfGrid}; uploads only the changed box after an edit. */
final class DenseGpuField implements GpuField {
    private final SdfGrid world;
    private int tex, ubo, version = -1;

    DenseGpuField(SdfGrid world) { this.world = world; }

    @Override public String glsl() {
        return """
                layout(std140, binding = 1) uniform FieldP { vec4 fOrigin; vec4 fDims; };   // origin, spacing; sample counts
                layout(binding = 0) uniform sampler3D uSdf;
                // Trilinear by hand from texelFetch: hardware filtering on NVIDIA uses 8-bit interpolation weights
                // (CUDA C Programming Guide, texture fetching appendix), which steps a 5 cm field by ~0.2 mm and
                // jitters grains resting on curved surfaces above the sleep velocity. This matches the CPU exactly.
                float sdf(vec3 p) {
                    vec3 g = clamp((p - fOrigin.xyz) / fOrigin.w, vec3(0.0), fDims.xyz - 1.0001);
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
                int brickAt(vec3 p) { return 0; }
                """;
    }

    @Override public void sync() {
        if (world.version() == version) return;
        int[] box = world.takeDirty();
        if (tex == 0) {
            box = new int[]{0, 0, 0, world.nx - 1, world.ny - 1, world.nz - 1};
            tex = glCreateTextures(GL_TEXTURE_3D);
            glTextureStorage3D(tex, 1, GL_R32F, world.nx, world.ny, world.nz);
            ubo = glCreateBuffers();
            ByteBuffer b = BufferUtils.createByteBuffer(32);
            b.putFloat(world.ox).putFloat(world.oy).putFloat(world.oz).putFloat(world.h)
                    .putFloat(world.nx).putFloat(world.ny).putFloat(world.nz).putFloat(0).flip();
            glNamedBufferStorage(ubo, b, 0);
        }
        if (box != null) {
            // upload only the changed box: rows of the CPU array, with the full grid as the unpack pitch
            int w = box[3] - box[0] + 1, hgt = box[4] - box[1] + 1, dep = box[5] - box[2] + 1;
            int first = world.idx(box[0], box[1], box[2]);
            int span = world.idx(box[3], box[4], box[5]) - first + 1;
            FloatBuffer fb = BufferUtils.createFloatBuffer(span).put(world.d, first, span).flip();
            glPixelStorei(GL_UNPACK_ROW_LENGTH, world.nx);
            glPixelStorei(GL_UNPACK_IMAGE_HEIGHT, world.ny);
            glTextureSubImage3D(tex, 0, box[0], box[1], box[2], w, hgt, dep, GL_RED, GL_FLOAT, fb);
            glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
            glPixelStorei(GL_UNPACK_IMAGE_HEIGHT, 0);
        }
        version = world.version();
    }

    @Override public void bind() {
        glBindTextureUnit(0, tex);
        glBindBufferBase(GL_UNIFORM_BUFFER, 1, ubo);
    }

    @Override public void dispose() {
        if (tex != 0) glDeleteTextures(tex);
        if (ubo != 0) glDeleteBuffers(ubo);
        tex = 0; ubo = 0;
    }
}
