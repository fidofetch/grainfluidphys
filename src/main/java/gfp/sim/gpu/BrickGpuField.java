package gfp.sim.gpu;

import gfp.world.BrickSdf;
import org.lwjgl.BufferUtils;

import java.nio.ByteBuffer;
import java.nio.IntBuffer;
import java.nio.ShortBuffer;
import java.util.ArrayDeque;
import java.util.Arrays;
import java.util.BitSet;

import static org.lwjgl.opengl.GL45C.*;

/**
 * A {@link BrickSdf} on the GPU, laid out like the engine's bricks: an R16F atlas of 33³ data bricks and an
 * R32I brick index (atlas slot, or −1 open / −2 solid for uniform bricks). Only bricks an edit changed are
 * re-uploaded. The engine uses one bindless texture per brick instead of an atlas; the lookup is the same.
 */
public final class BrickGpuField implements GpuField {
    private static final int SLOTS_XY = 16;   // atlas is 16 x 16 x n slots of 33³
    private final BrickSdf w;
    private int atlas, index, ubo, version = -1;
    private int slotsZ;
    private int[] slotOf;
    private final ArrayDeque<Integer> free = new ArrayDeque<>();
    private int nextSlot;

    public BrickGpuField(BrickSdf w) { this.w = w; }

    @Override public String glsl() {
        return """
                layout(std140, binding = 1) uniform FieldP { vec4 fOrigin; ivec4 fBricks; vec4 fBand; };   // origin, spacing; brick counts; band
                layout(binding = 0) uniform sampler3D uAtlas;
                layout(binding = 1) uniform isampler3D uBrickIdx;
                int brickAt(vec3 p) {
                    vec3 g = clamp((p - fOrigin.xyz) / fOrigin.w, vec3(0.0), vec3(fBricks.xyz * 32) - 1e-4);
                    return texelFetch(uBrickIdx, min(ivec3(g / 32.0), fBricks.xyz - 1), 0).r;
                }
                float sdf(vec3 p) {
                    vec3 g = clamp((p - fOrigin.xyz) / fOrigin.w, vec3(0.0), vec3(fBricks.xyz * 32) - 1e-4);
                    ivec3 b = min(ivec3(g / 32.0), fBricks.xyz - 1);
                    int slot = texelFetch(uBrickIdx, b, 0).r;
                    if (slot < 0) return slot == -1 ? fBand.x : -fBand.x;
                    vec3 l = g - vec3(b * 32);
                    ivec3 i = min(ivec3(floor(l)), ivec3(31));
                    vec3 t = l - vec3(i);
                    ivec3 s = ivec3(slot % 16, (slot / 16) % 16, slot / 256) * 33 + i;
                    float c000 = texelFetch(uAtlas, s, 0).r,                  c100 = texelFetch(uAtlas, s + ivec3(1, 0, 0), 0).r;
                    float c010 = texelFetch(uAtlas, s + ivec3(0, 1, 0), 0).r, c110 = texelFetch(uAtlas, s + ivec3(1, 1, 0), 0).r;
                    float c001 = texelFetch(uAtlas, s + ivec3(0, 0, 1), 0).r, c101 = texelFetch(uAtlas, s + ivec3(1, 0, 1), 0).r;
                    float c011 = texelFetch(uAtlas, s + ivec3(0, 1, 1), 0).r, c111 = texelFetch(uAtlas, s + ivec3(1, 1, 1), 0).r;
                    float c00 = mix(c000, c100, t.x), c10 = mix(c010, c110, t.x);
                    float c01 = mix(c001, c101, t.x), c11 = mix(c011, c111, t.x);
                    return mix(mix(c00, c10, t.y), mix(c01, c11, t.y), t.z);
                }
                """;
    }

    @Override public void sync() {
        if (w.version() == version && atlas != 0) return;
        BitSet dirty = w.takeDirty();
        int n = w.brickCount();
        if (atlas == 0 || dirty == null) { rebuildAll(); version = w.version(); return; }
        boolean indexChanged = false;
        for (int b = dirty.nextSetBit(0); b >= 0; b = dirty.nextSetBit(b + 1)) {
            if (w.isData(b)) {
                if (slotOf[b] < 0) {
                    int s = allocSlot();
                    if (s < 0) { rebuildAll(); version = w.version(); return; }
                    slotOf[b] = s; indexChanged = true;
                }
                uploadBrick(b);
            } else if (slotOf[b] >= 0) {
                free.push(slotOf[b]); slotOf[b] = -1; indexChanged = true;
            } else indexChanged = true;   // uniform state may have flipped
        }
        if (indexChanged) uploadIndex();
        version = w.version();
    }

    private int allocSlot() {
        if (!free.isEmpty()) return free.pop();
        if (nextSlot >= SLOTS_XY * SLOTS_XY * slotsZ) return -1;
        return nextSlot++;
    }

    private void rebuildAll() {
        dispose();
        int data = w.dataBricks();
        slotsZ = Math.max(1, (int) Math.ceil(data * 1.5 / (SLOTS_XY * SLOTS_XY)) + 1);
        int maxSize = glGetInteger(GL_MAX_3D_TEXTURE_SIZE);
        slotsZ = Math.min(slotsZ, maxSize / BrickSdf.S);
        if (data > SLOTS_XY * SLOTS_XY * slotsZ) throw new IllegalStateException("brick atlas too small for " + data + " bricks");
        atlas = glCreateTextures(GL_TEXTURE_3D);
        glTextureStorage3D(atlas, 1, GL_R16F, SLOTS_XY * BrickSdf.S, SLOTS_XY * BrickSdf.S, slotsZ * BrickSdf.S);
        index = glCreateTextures(GL_TEXTURE_3D);
        glTextureStorage3D(index, 1, GL_R32I, w.bx, w.by, w.bz);
        // an integer texture with the default linear filters is incomplete, and texelFetch then reads 0
        glTextureParameteri(index, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTextureParameteri(index, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        ubo = glCreateBuffers();
        ByteBuffer u = BufferUtils.createByteBuffer(48);
        u.putFloat(w.ox).putFloat(w.oy).putFloat(w.oz).putFloat(w.h)
                .putInt(w.bx).putInt(w.by).putInt(w.bz).putInt(0)
                .putFloat(w.band).putFloat(0).putFloat(0).putFloat(0).flip();
        glNamedBufferStorage(ubo, u, 0);
        slotOf = new int[w.brickCount()];
        Arrays.fill(slotOf, -1);
        free.clear(); nextSlot = 0;
        for (int b = 0; b < w.brickCount(); b++) if (w.isData(b)) { slotOf[b] = nextSlot++; uploadBrick(b); }
        uploadIndex();
    }

    private ShortBuffer staging;

    private void uploadBrick(int b) {
        if (staging == null) staging = BufferUtils.createShortBuffer(BrickSdf.SAMPLES);
        staging.clear().put(w.samples(b)).flip();
        int s = slotOf[b];
        int x = (s % SLOTS_XY) * BrickSdf.S, y = ((s / SLOTS_XY) % SLOTS_XY) * BrickSdf.S, z = (s / (SLOTS_XY * SLOTS_XY)) * BrickSdf.S;
        glPixelStorei(GL_UNPACK_ALIGNMENT, 2);   // rows of 33 halves are not 4-byte aligned
        glTextureSubImage3D(atlas, 0, x, y, z, BrickSdf.S, BrickSdf.S, BrickSdf.S, GL_RED, GL_HALF_FLOAT, staging);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    }

    private void uploadIndex() {
        IntBuffer ib = BufferUtils.createIntBuffer(w.brickCount());
        for (int b = 0; b < w.brickCount(); b++)
            ib.put(slotOf[b] >= 0 ? slotOf[b] : (w.isSolid(b) ? BrickSdf.SOLID : BrickSdf.OPEN));
        ib.flip();
        glTextureSubImage3D(index, 0, 0, 0, 0, w.bx, w.by, w.bz, GL_RED_INTEGER, GL_INT, ib);
    }

    @Override public void bind() {
        glBindTextureUnit(0, atlas);
        glBindTextureUnit(1, index);
        glBindBufferBase(GL_UNIFORM_BUFFER, 1, ubo);
    }

    @Override public void dispose() {
        if (atlas != 0) glDeleteTextures(atlas);
        if (index != 0) glDeleteTextures(index);
        if (ubo != 0) glDeleteBuffers(ubo);
        atlas = index = ubo = 0;
    }

    /** GPU memory of the atlas, bytes. */
    public long atlasBytes() { return (long) SLOTS_XY * SLOTS_XY * slotsZ * BrickSdf.SAMPLES * 2; }
}
