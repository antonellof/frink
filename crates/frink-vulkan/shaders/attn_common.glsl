// Shared interface for attn_scores and attn_values. The f16 KV cache
// is one buffer: K and V each hold [ctx, n_kv_heads, head_dim] in
// halves, two per word, so head_dim is even. Query head h reads KV head
// h / (n_heads / n_kv_heads). One workgroup per query head.
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer Kv { uint kv[]; };
layout(push_constant) uniform Push {
    // n_heads in the low half, n_kv_heads in the high half: the block
    // is eight words and the window needed one.
    uint heads;
    uint window;
    uint head_dim;
    uint seq_len;
    uint k_off;
    // V word offset in attn_values; f32 softcap bits in attn_scores.
    uint v_off_or_softcap_bits;
    uint scale_bits;
    uint seq_stride;
} p;

#define N_HEADS (p.heads & 0xffffu)
#define N_KV_HEADS (p.heads >> 16)

// THE GRID'S z IS THE BATCH POSITION (a prefill; a decode token is
// z = 0). Position z's query is the z-th [n_heads, head_dim] of q, it
// attends over seq_len + z cached positions (its own K and V are
// already stored), and its scores are rows of `seq_stride`.
uint attn_seq() {
    return p.seq_len + gl_WorkGroupID.z;
}
// Both passes use the same mask. The high bit selects a chunk whose
// start is aligned to its width in the absolute KV positions.
uint attn_start() {
    uint seq = attn_seq();
    uint width = p.window & 0x7fffffffu;
    if ((p.window & 0x80000000u) != 0u) {
        uint pos = seq - 1u;
        return pos - pos % width;
    }
    return (width != 0u && seq > width) ? seq - width : 0u;
}
uint attn_row(uint h) {
    return gl_WorkGroupID.z * N_HEADS + h;
}
shared float red[64];

uint attn_head() {
    return gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
}

// The word index of channel d of KV head `kvh` at position t, from the
// region starting at `off`.
uint kv_word(uint off, uint t, uint kvh, uint d) {
    return off + ((t * N_KV_HEADS + kvh) * p.head_dim + d) / 2u;
}

float kv_at(uint off, uint t, uint kvh, uint d) {
    vec2 two = unpackHalf2x16(kv[kv_word(off, t, kvh, d)]);
    return (d & 1u) == 0u ? two.x : two.y;
}
