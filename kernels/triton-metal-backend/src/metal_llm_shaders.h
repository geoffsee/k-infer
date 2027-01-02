#pragma once

// Metal Shading Language source for the LLM engine. It lives in its own header so
// the engine and the native kernel tests compile from a single copy of the source.
namespace triton::backend::metal {

inline constexpr const char* kMetalShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

inline float decode_16(ushort raw, int is_f16) {
    return (is_f16 != 0) ? float(as_type<half>(raw))
                         : as_type<float>(uint(raw) << 16);
}

kernel void embed_dense(
    device const int* token_ids [[buffer(0)]],
    device const ushort* embed_w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int& hidden_size [[buffer(3)]],
    constant int& M [[buffer(4)]],
    constant int& is_f16 [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    int col = int(gid.x);
    int m = int(gid.y);
    if (col >= hidden_size || m >= M) return;
    int tok = token_ids[m];
    ushort raw = embed_w[ulong(tok) * ulong(hidden_size) + ulong(col)];
    out[ulong(m) * ulong(hidden_size) + ulong(col)] = decode_16(raw, is_f16);
}

kernel void embed_q4(
    device const int* token_ids [[buffer(0)]],
    device const uint* embed_u32 [[buffer(1)]],
    device const ushort* scales [[buffer(2)]],
    device const ushort* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant int& hidden_size [[buffer(5)]],
    constant int& M [[buffer(6)]],
    constant int& sb_is_f16 [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    int col = int(gid.x);
    int m = int(gid.y);
    if (col >= hidden_size || m >= M) return;
    int tok = token_ids[m];
    uint cols_u32 = uint(hidden_size) >> 3;
    uint groups = uint(hidden_size) >> 6;
    uint u_idx = uint(col) >> 3;
    uint shift = (uint(col) & 7u) * 4u;
    uint word = embed_u32[ulong(tok) * ulong(cols_u32) + ulong(u_idx)];
    float q = float((word >> shift) & 0xFu);
    ulong sb_idx = ulong(tok) * ulong(groups) + ulong(uint(col) >> 6);
    float s = decode_16(scales[sb_idx], sb_is_f16);
    float b = decode_16(biases[sb_idx], sb_is_f16);
    out[ulong(m) * ulong(hidden_size) + ulong(col)] = q * s + b;
}

kernel void embed_q8(
    device const int* token_ids [[buffer(0)]],
    device const uint* embed_u32 [[buffer(1)]],
    device const ushort* scales [[buffer(2)]],
    device const ushort* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant int& hidden_size [[buffer(5)]],
    constant int& M [[buffer(6)]],
    constant int& sb_is_f16 [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    int col = int(gid.x);
    int m = int(gid.y);
    if (col >= hidden_size || m >= M) return;
    int tok = token_ids[m];
    uint cols_u32 = uint(hidden_size) >> 2;
    uint groups = uint(hidden_size) >> 6;
    uint u_idx = uint(col) >> 2;
    uint shift = (uint(col) & 3u) * 8u;
    uint word = embed_u32[ulong(tok) * ulong(cols_u32) + ulong(u_idx)];
    float q = float((word >> shift) & 0xFFu);
    ulong sb_idx = ulong(tok) * ulong(groups) + ulong(uint(col) >> 6);
    float s = decode_16(scales[sb_idx], sb_is_f16);
    float b = decode_16(biases[sb_idx], sb_is_f16);
    out[ulong(m) * ulong(hidden_size) + ulong(col)] = q * s + b;
}

kernel void rms_norm(
    device const float* x [[buffer(0)]],
    device const ushort* weight_16 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int& n [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    constant int& is_f16 [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    device const float* x_row = x + ulong(tgid) * ulong(n);
    device float* out_row = out + ulong(tgid) * ulong(n);

    float local_sq = 0.0f;
    for (int i = int(tid); i < n; i += 256) {
        float v = x_row[i];
        local_sq += v * v;
    }
    local_sq = simd_sum(local_sq);

    threadgroup float warp_sums[8];
    if (simd_lane == 0) {
        warp_sums[simd_id] = local_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3]
                   + warp_sums[4] + warp_sums[5] + warp_sums[6] + warp_sums[7];
    float inv_rms = rsqrt(total_sq / float(n) + eps);
    for (int i = int(tid); i < n; i += 256) {
        float w = decode_16(weight_16[i], is_f16);
        out_row[i] = (x_row[i] * inv_rms) * w;
    }
}

// Per-head in-place RMSNorm for Qwen3 q_norm / k_norm (1 SIMD group per head)
kernel void head_rms_norm(
    device float* vec [[buffer(0)]],
    device const ushort* weight_16 [[buffer(1)]],
    constant int& num_heads [[buffer(2)]],
    constant int& head_dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    constant int& is_f16 [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    int h = int(tgid.x);
    int m = int(tgid.y);
    if (h >= num_heads) return;

    device float* head_ptr = vec + (ulong(m) * ulong(num_heads) + ulong(h)) * ulong(head_dim);
    float local_sq = 0.0f;
    for (int d = int(simd_lane); d < head_dim; d += 32) {
        float v = head_ptr[d];
        local_sq += v * v;
    }
    float total_sq = simd_sum(local_sq);
    float inv_rms = rsqrt(total_sq / float(head_dim) + eps);
    for (int d = int(simd_lane); d < head_dim; d += 32) {
        head_ptr[d] = (head_ptr[d] * inv_rms) * decode_16(weight_16[d], is_f16);
    }
}

// 4 rows per threadgroup (4 SIMD groups of 32 threads), zero barriers
kernel void matvec_dense(
    device const ushort* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant int& rows [[buffer(3)]],
    constant int& cols [[buffer(4)]],
    constant int& is_f16 [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int row = int(tgid * 4u + simd_id);
    if (row >= rows) return;

    int cols4 = cols >> 2;
    device const ushort4* row_w4 = reinterpret_cast<device const ushort4*>(W + ulong(row) * ulong(cols));
    device const float4* x4 = reinterpret_cast<device const float4*>(x);

    float acc = 0.0f;
    if (is_f16 != 0) {
        for (int c4 = int(simd_lane); c4 < cols4; c4 += 32) {
            ushort4 rw = row_w4[c4];
            float4 wv = float4(float(as_type<half>(rw.x)), float(as_type<half>(rw.y)),
                               float(as_type<half>(rw.z)), float(as_type<half>(rw.w)));
            acc += dot(wv, x4[c4]);
        }
    } else {
        for (int c4 = int(simd_lane); c4 < cols4; c4 += 32) {
            ushort4 rw = row_w4[c4];
            float4 wv = float4(as_type<float>(uint(rw.x) << 16), as_type<float>(uint(rw.y) << 16),
                               as_type<float>(uint(rw.z) << 16), as_type<float>(uint(rw.w) << 16));
            acc += dot(wv, x4[c4]);
        }
    }
    acc = simd_sum(acc);
    if (simd_lane == 0) {
        y[row] = acc;
    }
}

kernel void matvec_q4(
    device const uint* W_u32 [[buffer(0)]],
    device const ushort* scales [[buffer(1)]],
    device const ushort* biases [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant int& rows [[buffer(5)]],
    constant int& cols [[buffer(6)]],
    constant int& sb_is_f16 [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int row = int(tgid * 4u + simd_id);
    if (row >= rows) return;

    int cols_u32 = cols >> 3;
    int groups = cols >> 6;
    device const uint* row_u32 = W_u32 + ulong(row) * ulong(cols_u32);
    device const ushort* row_s = scales + ulong(row) * ulong(groups);
    device const ushort* row_b = biases + ulong(row) * ulong(groups);
    device const float4* x4 = reinterpret_cast<device const float4*>(x);

    float acc = 0.0f;
    for (int u = int(simd_lane); u < cols_u32; u += 32) {
        int g = u >> 3;
        float s = decode_16(row_s[g], sb_is_f16);
        float b = decode_16(row_b[g], sb_is_f16);
        uint w = row_u32[u];
        float4 x_lo = x4[u * 2];
        float4 x_hi = x4[u * 2 + 1];

        float q_dot = float((w >>  0) & 0xFu) * x_lo.x
                    + float((w >>  4) & 0xFu) * x_lo.y
                    + float((w >>  8) & 0xFu) * x_lo.z
                    + float((w >> 12) & 0xFu) * x_lo.w
                    + float((w >> 16) & 0xFu) * x_hi.x
                    + float((w >> 20) & 0xFu) * x_hi.y
                    + float((w >> 24) & 0xFu) * x_hi.z
                    + float((w >> 28) & 0xFu) * x_hi.w;
        float x_sum = (x_lo.x + x_lo.y + x_lo.z + x_lo.w)
                    + (x_hi.x + x_hi.y + x_hi.z + x_hi.w);
        acc += s * q_dot + b * x_sum;
    }

    acc = simd_sum(acc);
    if (simd_lane == 0) {
        y[row] = acc;
    }
}

kernel void matvec_q8(
    device const uint* W_u32 [[buffer(0)]],
    device const ushort* scales [[buffer(1)]],
    device const ushort* biases [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant int& rows [[buffer(5)]],
    constant int& cols [[buffer(6)]],
    constant int& sb_is_f16 [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int row = int(tgid * 4u + simd_id);
    if (row >= rows) return;

    int cols_u32 = cols >> 2;
    int groups = cols >> 6;
    device const uint* row_u32 = W_u32 + ulong(row) * ulong(cols_u32);
    device const ushort* row_s = scales + ulong(row) * ulong(groups);
    device const ushort* row_b = biases + ulong(row) * ulong(groups);
    device const float4* x4 = reinterpret_cast<device const float4*>(x);

    float acc = 0.0f;
    for (int u = int(simd_lane); u < cols_u32; u += 32) {
        int g = u >> 4;
        float s = decode_16(row_s[g], sb_is_f16);
        float b = decode_16(row_b[g], sb_is_f16);
        uint w = row_u32[u];
        float4 xv = x4[u];

        float q_dot = float((w >>  0) & 0xFFu) * xv.x
                    + float((w >>  8) & 0xFFu) * xv.y
                    + float((w >> 16) & 0xFFu) * xv.z
                    + float((w >> 24) & 0xFFu) * xv.w;
        float x_sum = xv.x + xv.y + xv.z + xv.w;
        acc += s * q_dot + b * x_sum;
    }

    acc = simd_sum(acc);
    if (simd_lane == 0) {
        y[row] = acc;
    }
}

// Batched prefill GEMM kernels: tile TM=8 tokens x 4 rows per threadgroup
// Uses explicit scalar accumulators (acc0..acc7) so Metal keeps all 8 in registers
// without dynamic-index array stack spills.
kernel void matmul_dense_tm8(
    device const ushort* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant int& rows [[buffer(3)]],
    constant int& cols [[buffer(4)]],
    constant int& M [[buffer(5)]],
    constant int& is_f16 [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int row = int(tgid.x * 4u + simd_id);
    int m_base = int(tgid.y * 8u);
    if (row >= rows || m_base >= M) return;
    int tm = min(8, M - m_base);

    int cols4 = cols >> 2;
    device const ushort4* row_w4 = reinterpret_cast<device const ushort4*>(W + ulong(row) * ulong(cols));
    device const float4* x0 = reinterpret_cast<device const float4*>(X + ulong(m_base + 0) * ulong(cols));
    device const float4* x1 = reinterpret_cast<device const float4*>(X + ulong(m_base + min(1, tm - 1)) * ulong(cols));
    device const float4* x2 = reinterpret_cast<device const float4*>(X + ulong(m_base + min(2, tm - 1)) * ulong(cols));
    device const float4* x3 = reinterpret_cast<device const float4*>(X + ulong(m_base + min(3, tm - 1)) * ulong(cols));
    device const float4* x4 = reinterpret_cast<device const float4*>(X + ulong(m_base + min(4, tm - 1)) * ulong(cols));
    device const float4* x5 = reinterpret_cast<device const float4*>(X + ulong(m_base + min(5, tm - 1)) * ulong(cols));
    device const float4* x6 = reinterpret_cast<device const float4*>(X + ulong(m_base + min(6, tm - 1)) * ulong(cols));
    device const float4* x7 = reinterpret_cast<device const float4*>(X + ulong(m_base + min(7, tm - 1)) * ulong(cols));

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    for (int c4 = int(simd_lane); c4 < cols4; c4 += 32) {
        ushort4 rw = row_w4[c4];
        float4 wv = (is_f16 != 0)
            ? float4(float(as_type<half>(rw.x)), float(as_type<half>(rw.y)),
                     float(as_type<half>(rw.z)), float(as_type<half>(rw.w)))
            : float4(as_type<float>(uint(rw.x) << 16), as_type<float>(uint(rw.y) << 16),
                     as_type<float>(uint(rw.z) << 16), as_type<float>(uint(rw.w) << 16));
        acc0 += dot(wv, x0[c4]);
        if (tm > 1) acc1 += dot(wv, x1[c4]);
        if (tm > 2) acc2 += dot(wv, x2[c4]);
        if (tm > 3) acc3 += dot(wv, x3[c4]);
        if (tm > 4) acc4 += dot(wv, x4[c4]);
        if (tm > 5) acc5 += dot(wv, x5[c4]);
        if (tm > 6) acc6 += dot(wv, x6[c4]);
        if (tm > 7) acc7 += dot(wv, x7[c4]);
    }

    float s0 = simd_sum(acc0); if (simd_lane == 0) Y[ulong(m_base + 0) * ulong(rows) + ulong(row)] = s0;
    if (tm > 1) { float s1 = simd_sum(acc1); if (simd_lane == 0) Y[ulong(m_base + 1) * ulong(rows) + ulong(row)] = s1; }
    if (tm > 2) { float s2 = simd_sum(acc2); if (simd_lane == 0) Y[ulong(m_base + 2) * ulong(rows) + ulong(row)] = s2; }
    if (tm > 3) { float s3 = simd_sum(acc3); if (simd_lane == 0) Y[ulong(m_base + 3) * ulong(rows) + ulong(row)] = s3; }
    if (tm > 4) { float s4 = simd_sum(acc4); if (simd_lane == 0) Y[ulong(m_base + 4) * ulong(rows) + ulong(row)] = s4; }
    if (tm > 5) { float s5 = simd_sum(acc5); if (simd_lane == 0) Y[ulong(m_base + 5) * ulong(rows) + ulong(row)] = s5; }
    if (tm > 6) { float s6 = simd_sum(acc6); if (simd_lane == 0) Y[ulong(m_base + 6) * ulong(rows) + ulong(row)] = s6; }
    if (tm > 7) { float s7 = simd_sum(acc7); if (simd_lane == 0) Y[ulong(m_base + 7) * ulong(rows) + ulong(row)] = s7; }
}

kernel void matmul_q4_tm8(
    device const uint* W_u32 [[buffer(0)]],
    device const ushort* scales [[buffer(1)]],
    device const ushort* biases [[buffer(2)]],
    device const float* X [[buffer(3)]],
    device float* Y [[buffer(4)]],
    constant int& rows [[buffer(5)]],
    constant int& cols [[buffer(6)]],
    constant int& M [[buffer(7)]],
    constant int& sb_is_f16 [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int row = int(tgid.x * 4u + simd_id);
    int m_base = int(tgid.y * 8u);
    if (row >= rows || m_base >= M) return;
    int tm = min(8, M - m_base);

    int cols_u32 = cols >> 3;
    int groups = cols >> 6;
    device const uint* row_u32 = W_u32 + ulong(row) * ulong(cols_u32);
    device const ushort* row_s = scales + ulong(row) * ulong(groups);
    device const ushort* row_b = biases + ulong(row) * ulong(groups);

    device const float4* x0 = reinterpret_cast<device const float4*>(X + ulong(m_base + 0) * ulong(cols));
    device const float4* x1 = reinterpret_cast<device const float4*>(X + ulong(m_base + min(1, tm - 1)) * ulong(cols));
    device const float4* x2 = reinterpret_cast<device const float4*>(X + ulong(m_base + min(2, tm - 1)) * ulong(cols));
    device const float4* x3 = reinterpret_cast<device const float4*>(X + ulong(m_base + min(3, tm - 1)) * ulong(cols));
    device const float4* x4 = reinterpret_cast<device const float4*>(X + ulong(m_base + min(4, tm - 1)) * ulong(cols));
    device const float4* x5 = reinterpret_cast<device const float4*>(X + ulong(m_base + min(5, tm - 1)) * ulong(cols));
    device const float4* x6 = reinterpret_cast<device const float4*>(X + ulong(m_base + min(6, tm - 1)) * ulong(cols));
    device const float4* x7 = reinterpret_cast<device const float4*>(X + ulong(m_base + min(7, tm - 1)) * ulong(cols));

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    for (int u = int(simd_lane); u < cols_u32; u += 32) {
        int g = u >> 3;
        float s = decode_16(row_s[g], sb_is_f16);
        float b = decode_16(row_b[g], sb_is_f16);
        uint w = row_u32[u];

        float4 w_lo = float4(float((w >>  0) & 0xFu), float((w >>  4) & 0xFu),
                             float((w >>  8) & 0xFu), float((w >> 12) & 0xFu)) * s + b;
        float4 w_hi = float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu),
                             float((w >> 24) & 0xFu), float((w >> 28) & 0xFu)) * s + b;

        int i0 = u * 2, i1 = u * 2 + 1;
        acc0 += dot(w_lo, x0[i0]) + dot(w_hi, x0[i1]);
        if (tm > 1) acc1 += dot(w_lo, x1[i0]) + dot(w_hi, x1[i1]);
        if (tm > 2) acc2 += dot(w_lo, x2[i0]) + dot(w_hi, x2[i1]);
        if (tm > 3) acc3 += dot(w_lo, x3[i0]) + dot(w_hi, x3[i1]);
        if (tm > 4) acc4 += dot(w_lo, x4[i0]) + dot(w_hi, x4[i1]);
        if (tm > 5) acc5 += dot(w_lo, x5[i0]) + dot(w_hi, x5[i1]);
        if (tm > 6) acc6 += dot(w_lo, x6[i0]) + dot(w_hi, x6[i1]);
        if (tm > 7) acc7 += dot(w_lo, x7[i0]) + dot(w_hi, x7[i1]);
    }

    float s0 = simd_sum(acc0); if (simd_lane == 0) Y[ulong(m_base + 0) * ulong(rows) + ulong(row)] = s0;
    if (tm > 1) { float s1 = simd_sum(acc1); if (simd_lane == 0) Y[ulong(m_base + 1) * ulong(rows) + ulong(row)] = s1; }
    if (tm > 2) { float s2 = simd_sum(acc2); if (simd_lane == 0) Y[ulong(m_base + 2) * ulong(rows) + ulong(row)] = s2; }
    if (tm > 3) { float s3 = simd_sum(acc3); if (simd_lane == 0) Y[ulong(m_base + 3) * ulong(rows) + ulong(row)] = s3; }
    if (tm > 4) { float s4 = simd_sum(acc4); if (simd_lane == 0) Y[ulong(m_base + 4) * ulong(rows) + ulong(row)] = s4; }
    if (tm > 5) { float s5 = simd_sum(acc5); if (simd_lane == 0) Y[ulong(m_base + 5) * ulong(rows) + ulong(row)] = s5; }
    if (tm > 6) { float s6 = simd_sum(acc6); if (simd_lane == 0) Y[ulong(m_base + 6) * ulong(rows) + ulong(row)] = s6; }
    if (tm > 7) { float s7 = simd_sum(acc7); if (simd_lane == 0) Y[ulong(m_base + 7) * ulong(rows) + ulong(row)] = s7; }
}

kernel void matmul_q8_tm8(
    device const uint* W_u32 [[buffer(0)]],
    device const ushort* scales [[buffer(1)]],
    device const ushort* biases [[buffer(2)]],
    device const float* X [[buffer(3)]],
    device float* Y [[buffer(4)]],
    constant int& rows [[buffer(5)]],
    constant int& cols [[buffer(6)]],
    constant int& M [[buffer(7)]],
    constant int& sb_is_f16 [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    int row = int(tgid.x * 4u + simd_id);
    int m_base = int(tgid.y * 8u);
    if (row >= rows || m_base >= M) return;
    int tm = min(8, M - m_base);

    int cols_u32 = cols >> 2;
    int groups = cols >> 6;
    device const uint* row_u32 = W_u32 + ulong(row) * ulong(cols_u32);
    device const ushort* row_s = scales + ulong(row) * ulong(groups);
    device const ushort* row_b = biases + ulong(row) * ulong(groups);

    device const float4* x0 = reinterpret_cast<device const float4*>(X + ulong(m_base + 0) * ulong(cols));
    device const float4* x1 = reinterpret_cast<device const float4*>(X + ulong(m_base + min(1, tm - 1)) * ulong(cols));
    device const float4* x2 = reinterpret_cast<device const float4*>(X + ulong(m_base + min(2, tm - 1)) * ulong(cols));
    device const float4* x3 = reinterpret_cast<device const float4*>(X + ulong(m_base + min(3, tm - 1)) * ulong(cols));
    device const float4* x4 = reinterpret_cast<device const float4*>(X + ulong(m_base + min(4, tm - 1)) * ulong(cols));
    device const float4* x5 = reinterpret_cast<device const float4*>(X + ulong(m_base + min(5, tm - 1)) * ulong(cols));
    device const float4* x6 = reinterpret_cast<device const float4*>(X + ulong(m_base + min(6, tm - 1)) * ulong(cols));
    device const float4* x7 = reinterpret_cast<device const float4*>(X + ulong(m_base + min(7, tm - 1)) * ulong(cols));

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    for (int u = int(simd_lane); u < cols_u32; u += 32) {
        int g = u >> 4;
        float s = decode_16(row_s[g], sb_is_f16);
        float b = decode_16(row_b[g], sb_is_f16);
        uint w = row_u32[u];

        float4 wv = float4(float((w >>  0) & 0xFFu), float((w >>  8) & 0xFFu),
                           float((w >> 16) & 0xFFu), float((w >> 24) & 0xFFu)) * s + b;

        acc0 += dot(wv, x0[u]);
        if (tm > 1) acc1 += dot(wv, x1[u]);
        if (tm > 2) acc2 += dot(wv, x2[u]);
        if (tm > 3) acc3 += dot(wv, x3[u]);
        if (tm > 4) acc4 += dot(wv, x4[u]);
        if (tm > 5) acc5 += dot(wv, x5[u]);
        if (tm > 6) acc6 += dot(wv, x6[u]);
        if (tm > 7) acc7 += dot(wv, x7[u]);
    }

    float s0 = simd_sum(acc0); if (simd_lane == 0) Y[ulong(m_base + 0) * ulong(rows) + ulong(row)] = s0;
    if (tm > 1) { float s1 = simd_sum(acc1); if (simd_lane == 0) Y[ulong(m_base + 1) * ulong(rows) + ulong(row)] = s1; }
    if (tm > 2) { float s2 = simd_sum(acc2); if (simd_lane == 0) Y[ulong(m_base + 2) * ulong(rows) + ulong(row)] = s2; }
    if (tm > 3) { float s3 = simd_sum(acc3); if (simd_lane == 0) Y[ulong(m_base + 3) * ulong(rows) + ulong(row)] = s3; }
    if (tm > 4) { float s4 = simd_sum(acc4); if (simd_lane == 0) Y[ulong(m_base + 4) * ulong(rows) + ulong(row)] = s4; }
    if (tm > 5) { float s5 = simd_sum(acc5); if (simd_lane == 0) Y[ulong(m_base + 5) * ulong(rows) + ulong(row)] = s5; }
    if (tm > 6) { float s6 = simd_sum(acc6); if (simd_lane == 0) Y[ulong(m_base + 6) * ulong(rows) + ulong(row)] = s6; }
    if (tm > 7) { float s7 = simd_sum(acc7); if (simd_lane == 0) Y[ulong(m_base + 7) * ulong(rows) + ulong(row)] = s7; }
}

kernel void rope_kv_append(
    device float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* k_cache [[buffer(3)]],
    device float* v_cache [[buffer(4)]],
    device const float* inv_freqs [[buffer(5)]],
    constant int& num_q_heads [[buffer(6)]],
    constant int& num_kv_heads [[buffer(7)]],
    constant int& head_dim [[buffer(8)]],
    constant int& start_pos [[buffer(9)]],
    constant int& M [[buffer(10)]],
    constant ulong& kv_layer_offset [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]])
{
    int pair_idx = int(gid.x);
    int m = int(gid.y);
    if (m >= M) return;

    int half_dim = head_dim >> 1;
    int total_q_pairs = num_q_heads * half_dim;
    int total_kv_pairs = num_kv_heads * half_dim;
    int pos = start_pos + m;

    if (pair_idx < total_q_pairs) {
        int h = pair_idx / half_dim;
        int i = pair_idx % half_dim;
        float angle = float(pos) * inv_freqs[i];
        float c = cos(angle);
        float s = sin(angle);
        ulong base = (ulong(m) * ulong(num_q_heads) + ulong(h)) * ulong(head_dim);
        float q0 = q[base + ulong(i)];
        float q1 = q[base + ulong(i + half_dim)];
        q[base + ulong(i)] = q0 * c - q1 * s;
        q[base + ulong(i + half_dim)] = q1 * c + q0 * s;
    }

    if (pair_idx < total_kv_pairs) {
        int h = pair_idx / half_dim;
        int i = pair_idx % half_dim;
        float angle = float(pos) * inv_freqs[i];
        float c = cos(angle);
        float s = sin(angle);
        int kv_dim = num_kv_heads * head_dim;
        ulong src_base = (ulong(m) * ulong(num_kv_heads) + ulong(h)) * ulong(head_dim);
        ulong dst_base = kv_layer_offset + ulong(pos) * ulong(kv_dim) + ulong(h * head_dim);

        float k0 = k[src_base + ulong(i)];
        float k1 = k[src_base + ulong(i + half_dim)];
        k_cache[dst_base + ulong(i)] = k0 * c - k1 * s;
        k_cache[dst_base + ulong(i + half_dim)] = k1 * c + k0 * s;
        v_cache[dst_base + ulong(i)] = v[src_base + ulong(i)];
        v_cache[dst_base + ulong(i + half_dim)] = v[src_base + ulong(i + half_dim)];
    }
}

// Streaming grouped-query attention with an online softmax. One threadgroup per
// (query head, query row); four SIMD-groups split the KV range and merge their
// (max, sum, output) partials at the end. Nothing is sized by sequence length,
// so the context limit is the KV allocation, not a threadgroup array.
kernel void gqa_attention_tiled(
    device const float* q [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device const float* v_cache [[buffer(2)]],
    device float* attn_out [[buffer(3)]],
    constant int& num_q_heads [[buffer(4)]],
    constant int& num_kv_heads [[buffer(5)]],
    constant int& head_dim [[buffer(6)]],
    constant int& start_pos [[buffer(7)]],
    constant ulong& kv_layer_offset [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const int h = int(tgid.x);
    const int m = int(tgid.y);
    if (h >= num_q_heads) return;

    const int seq_len = start_pos + m + 1;
    const int group_size = num_q_heads / num_kv_heads;
    const int kv_h = h / group_size;
    const int kv_dim = num_kv_heads * head_dim;
    const float scale = rsqrt(float(head_dim));
    const ulong q_base = (ulong(m) * ulong(num_q_heads) + ulong(h)) * ulong(head_dim);

    // One query slice per lane stripe; head_dim <= 256 keeps this in registers.
    float q_reg[8];
    for (int r = 0; r < 8; ++r) {
        const int d = int(simd_lane) + r * 32;
        q_reg[r] = (d < head_dim) ? q[q_base + ulong(d)] * scale : 0.0f;
    }

    float o_reg[8];
    for (int r = 0; r < 8; ++r) o_reg[r] = 0.0f;
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    // Each SIMD-group owns every fourth key, accumulate online softmax state.
    for (int t = int(simd_id); t < seq_len; t += 4) {
        device const float* k_t = k_cache + kv_layer_offset + ulong(t) * ulong(kv_dim) +
                                  ulong(kv_h * head_dim);
        float dot_val = 0.0f;
        for (int r = 0; r < 8; ++r) {
            const int d = int(simd_lane) + r * 32;
            if (d < head_dim) dot_val += q_reg[r] * k_t[d];
        }
        const float s = simd_sum(dot_val);
        const float new_max = max(running_max, s);
        const float alpha = exp(running_max - new_max);
        const float p = exp(s - new_max);
        running_sum = running_sum * alpha + p;

        device const float* v_t = v_cache + kv_layer_offset + ulong(t) * ulong(kv_dim) +
                                  ulong(kv_h * head_dim);
        for (int r = 0; r < 8; ++r) {
            const int d = int(simd_lane) + r * 32;
            if (d < head_dim) o_reg[r] = o_reg[r] * alpha + p * v_t[d];
        }
        running_max = new_max;
    }

    threadgroup float part_out[4][256];
    threadgroup float part_max[4];
    threadgroup float part_sum[4];
    threadgroup float merge[2];

    if (simd_lane == 0) {
        part_max[simd_id] = running_max;
        part_sum[simd_id] = running_sum;
    }
    for (int r = 0; r < 8; ++r) {
        const int d = int(simd_lane) + r * 32;
        if (d < head_dim) part_out[simd_id][d] = o_reg[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float global_max = part_max[0];
        for (int i = 1; i < 4; ++i) global_max = max(global_max, part_max[i]);
        float global_sum = 0.0f;
        for (int i = 0; i < 4; ++i) global_sum += exp(part_max[i] - global_max) * part_sum[i];
        merge[0] = global_max;
        merge[1] = 1.0f / max(global_sum, 1e-30f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* out_hm = attn_out + q_base;
    for (int d = int(tid); d < head_dim; d += 128) {
        float acc = 0.0f;
        for (int i = 0; i < 4; ++i) acc += exp(part_max[i] - merge[0]) * part_out[i][d];
        out_hm[d] = acc * merge[1];
    }
}

kernel void swiglu(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int& total_elems [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) >= total_elems) return;
    float g = gate[gid];
    float silu = g / (1.0f + exp(-g));
    out[gid] = silu * up[gid];
}

kernel void residual_add(
    device float* x [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    constant int& total_elems [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) >= total_elems) return;
    x[gid] += delta[gid];
}

kernel void argmax_f32(
    device const float* logits [[buffer(0)]],
    device int* out_idx [[buffer(1)]],
    constant int& n [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float shared_val[256];
    threadgroup int shared_idx[256];

    float best_v = -INFINITY;
    int best_i = 0;
    for (int i = int(tid); i < n; i += 256) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    shared_val[tid] = best_v;
    shared_idx[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (shared_val[tid + stride] > shared_val[tid]) {
                shared_val[tid] = shared_val[tid + stride];
                shared_idx[tid] = shared_idx[tid + stride];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        out_idx[0] = shared_idx[0];
    }
}

// Tensor-unit attention with 8 query rows per threadgroup and 32-key blocks per
// SIMD-group: four independent score fragments per block keep the matrix pipeline
// fed instead of draining one dependent 8-key chain at a time. Probabilities
// round-trip through threadgroup memory, so masking and softmax stay layout-free.
// head_dim must be a multiple of 8 and at most 128.
kernel void attn_flash_q8k32(
    device const float* q [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device const float* v_cache [[buffer(2)]],
    device float* attn_out [[buffer(3)]],
    constant int& num_q_heads [[buffer(4)]],
    constant int& num_kv_heads [[buffer(5)]],
    constant int& head_dim [[buffer(6)]],
    constant int& start_pos [[buffer(7)]],
    constant ulong& kv_layer_offset [[buffer(8)]],
    constant int& num_rows [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const int h = int(tgid.x);
    const int row0 = int(tgid.y) * 8;
    if (h >= num_q_heads || row0 >= num_rows) return;

    const int kv_dim = num_kv_heads * head_dim;
    const int group_size = num_q_heads / num_kv_heads;
    const int kv_h = h / group_size;
    const int local_rows = min(8, num_rows - row0);
    const ulong q_stride = ulong(num_q_heads) * ulong(head_dim);
    const ulong q_base = ulong(row0) * q_stride + ulong(h) * ulong(head_dim);
    const int key_end = start_pos + row0 + local_rows - 1;
    const int nblocks = (key_end + 32) / 32;
    const int dtiles = head_dim / 8;
    const float scale = rsqrt(float(head_dim));

    threadgroup float tile_p[4][8][32];
    threadgroup float row_max[4][8];
    threadgroup float row_sum[4][8];
    threadgroup float merged_max[8];
    threadgroup float merged_inv_sum[8];
    threadgroup float out_merge[4][8][128];

    simdgroup_float8x8 q_frag[16];
    for (int t = 0; t < dtiles; ++t) {
        simdgroup_load(q_frag[t], q + q_base + ulong(t) * 8, q_stride);
    }
    for (int r = 0; r < 8; ++r) {
        row_max[simd_id][r] = -INFINITY;
        row_sum[simd_id][r] = 0.0f;
    }

    // Pass 1: per-SIMD-group row maxima over 32-key blocks.
    for (int b = int(simd_id); b < nblocks; b += 4) {
        const ulong base = kv_layer_offset + ulong(b) * 32 * ulong(kv_dim) +
                           ulong(kv_h) * ulong(head_dim);
        simdgroup_float8x8 s_frag[4];
        for (int k = 0; k < 4; ++k) s_frag[k] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int k = 0; k < 4; ++k) {
            for (int t = 0; t < dtiles; ++t) {
                simdgroup_float8x8 k_frag;
                simdgroup_load(k_frag, k_cache + base + ulong(k) * 8 * ulong(kv_dim) +
                                              ulong(t) * 8,
                               kv_dim, 0, true);
                simdgroup_multiply_accumulate(s_frag[k], q_frag[t], k_frag, s_frag[k]);
            }
        }
        for (int k = 0; k < 4; ++k) {
            simdgroup_store(s_frag[k], &tile_p[simd_id][0][k * 8], 32);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_lane < 8) {
            const int r = int(simd_lane);
            if (r < local_rows) {
                const int limit = start_pos + row0 + r;
                float best = row_max[simd_id][r];
                for (int c = 0; c < 32; ++c) {
                    if (b * 32 + c <= limit) best = max(best, tile_p[simd_id][r][c] * scale);
                }
                row_max[simd_id][r] = best;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8) {
        float m = -INFINITY;
        for (int w = 0; w < 4; ++w) m = max(m, row_max[w][int(tid)]);
        merged_max[int(tid)] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: masked probabilities and weighted value accumulation.
    simdgroup_float8x8 o_frag[16];
    for (int t = 0; t < dtiles; ++t) {
        o_frag[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (int b = int(simd_id); b < nblocks; b += 4) {
        const ulong base = kv_layer_offset + ulong(b) * 32 * ulong(kv_dim) +
                           ulong(kv_h) * ulong(head_dim);
        simdgroup_float8x8 s_frag[4];
        for (int k = 0; k < 4; ++k) s_frag[k] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int k = 0; k < 4; ++k) {
            for (int t = 0; t < dtiles; ++t) {
                simdgroup_float8x8 k_frag;
                simdgroup_load(k_frag, k_cache + base + ulong(k) * 8 * ulong(kv_dim) +
                                              ulong(t) * 8,
                               kv_dim, 0, true);
                simdgroup_multiply_accumulate(s_frag[k], q_frag[t], k_frag, s_frag[k]);
            }
        }
        for (int k = 0; k < 4; ++k) {
            simdgroup_store(s_frag[k], &tile_p[simd_id][0][k * 8], 32);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_lane < 8) {
            const int r = int(simd_lane);
            float sum = 0.0f;
            if (r < local_rows) {
                const int limit = start_pos + row0 + r;
                const float m = merged_max[r];
                for (int c = 0; c < 32; ++c) {
                    const float p = (b * 32 + c <= limit)
                                        ? exp(tile_p[simd_id][r][c] * scale - m)
                                        : 0.0f;
                    tile_p[simd_id][r][c] = p;
                    sum += p;
                }
            } else {
                for (int c = 0; c < 32; ++c) tile_p[simd_id][r][c] = 0.0f;
            }
            row_sum[simd_id][r] += sum;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (int k = 0; k < 4; ++k) {
            simdgroup_float8x8 p_frag;
            simdgroup_load(p_frag, &tile_p[simd_id][0][k * 8], 32);
            for (int t = 0; t < dtiles; ++t) {
                simdgroup_float8x8 v_frag;
                simdgroup_load(v_frag, v_cache + base + ulong(k) * 8 * ulong(kv_dim) +
                                             ulong(t) * 8,
                               kv_dim);
                simdgroup_multiply_accumulate(o_frag[t], p_frag, v_frag, o_frag[t]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int t = 0; t < dtiles; ++t) {
        simdgroup_store(o_frag[t], &out_merge[simd_id][0][t * 8], 128);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 8) {
        float s = 0.0f;
        for (int w = 0; w < 4; ++w) s += row_sum[w][int(tid)];
        merged_inv_sum[int(tid)] = (s > 0.0f) ? (1.0f / s) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < local_rows * head_dim; i += 128) {
        const int r = i / head_dim;
        const int d = i % head_dim;
        float acc = 0.0f;
        for (int w = 0; w < 4; ++w) acc += out_merge[w][r][d];
        attn_out[(ulong(row0 + r) * ulong(num_q_heads) + ulong(h)) * ulong(head_dim) + ulong(d)] =
            acc * merged_inv_sum[r];
    }
}

)MSL";

}  // namespace triton::backend::metal
