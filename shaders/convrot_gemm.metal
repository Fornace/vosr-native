// convrot_gemm.metal - H256 ConvRot activation quantization + Metal 4.1 tensor GEMMs.
//
// The activation layout is identical to the reference ConvRot kernels: every activation row is a
// 256-point Hadamard block transform H256 = H4 (x) H4 (x) H4 (x) H4 (not the Sylvester/Walsh
// transform), pre-scaled by 1/16 = 0.0625f, then quantized to int8 with one scale per row:
//     dst_q[row][c] = int8(round(rot[row][c] / s[row])),  s[row] = max|rot[row]| / 127.
// The GEMM dequantizes with (acc * act_scale[row]) * weight_scale[col], exactly as convrot.metal.
//
// KArgsConvRotQuant / KArgsGemmI8ConvRot / KArgsGemmF16 mirror src/vosr_model.h byte for byte.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

// The H256 butterflies are exactness-critical: keep the reference expression order and refuse
// contraction/reassociation.
#pragma clang fp contract(off) reassociate(off)

#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)

struct KArgsConvRotQuant {
    int k;
    int rows;
    uint row_stride;  // floats (or halves); 0 = broadcast f0/f1, else per-row-block [B, k] tables
    float eps;
};

struct KArgsGemmI8ConvRot {
    int k;
    int n;
    int rows;
    int has_bias;
    int has_gate;
    int has_residual;
    int gate_stride;        // 0 => gate is [1, n], n => gate is [B, n] with B = rows / tokens_per_batch
    int tokens_per_batch;   // 1024
};

struct KArgsGemmF16 {
    int k;
    int n;
    int rows;
    int has_bias;
    int has_gate;
    int has_residual;
    int gate_stride;
    int tokens_per_batch;
};

// ---------------------------------------------------------------------------------------------
// H256 = H4 (x) H4 (x) H4 (x) H4.  256 threads per threadgroup, 16 contiguous values per thread.
// ---------------------------------------------------------------------------------------------

template <ushort S>
static inline void convrot_h4_local(thread float (&v)[16]) {
    FOR_UNROLL (ushort base = 0; base < 16; base += 4 * S) {
        FOR_UNROLL (ushort j = 0; j < S; ++j) {
            const float a = v[base + j], b = v[base + S + j];
            const float c = v[base + 2 * S + j], d = v[base + 3 * S + j];
            v[base + j]         =  a + b + c - d;
            v[base + S + j]     =  a + b - c + d;
            v[base + 2 * S + j] =  a - b + c + d;
            v[base + 3 * S + j] = -a + b + c + d;
        }
    }
}

template <ushort S>
static inline void convrot_h4_lanes(thread float (&v)[16]) {
    // Same H4 as convrot_h4_local, but the four operands live in lanes (d, d + 1, d + 2, d + 3)
    // of a 4*S stride group, with d = (lane / S) & 3.  Every output row of the H4 has the shape
    //     h[d] = (a + b + c + d) - 2 * x[3 - d]
    // because row d of H4 is all ones except a single -1 at column 3 - d.  That turns the four
    // way `switch (digit)` (divergent inside a warp, so it used to execute all four arms under
    // a mask) into one 4-lane total, one cross-lane fetch of x[3 - d] and one FMA, and it drops
    // the four simd_shuffle calls per value to three.
    const float two = 2.0f;
    FOR_UNROLL (ushort j = 0; j < 16; ++j) {
        const float x = v[j];
        const float pair = x + simd_shuffle_xor(x, S);
        const float total = pair + simd_shuffle_xor(pair, ushort(2 * S));
        const float flipped = simd_shuffle_xor(x, ushort(3 * S));   // x[3 - d]
        v[j] = total - two * flipped;
    }
}

static inline void convrot_h256(thread float (&v)[16]) {
    convrot_h4_local<1>(v);
    convrot_h4_local<4>(v);
    convrot_h4_lanes<1>(v);
    convrot_h4_lanes<4>(v);
}

// ---------------------------------------------------------------------------------------------
// Packed rotate+quantize.
//
// A threadgroup is 8 simdgroups (256 threads) = 16 lane-groups of 16 lanes. Each lane-group owns
// one 256-value block of one row: a k <= 4096 row spans nb = ceil(k/256) <= 16 blocks, so
// ROWS = 16/nb rows share the threadgroup and every thread carries data. The one-row kernel this
// replaces left 160 of 256 threads idle at k = 1536 (96 active) and 192 at k = 1024, which is why
// those shapes moved 7.9 MB at ~110 GB/s. The H256 lane butterflies stay inside a 16 lane group,
// which is exactly the stride-1 (4 lanes) and stride-4 (16 lanes) pairs the transform needs, and
// the int8 codes and per-row scales are bit identical to the one-row version.
//
// The grid is still (rows, 1, 1): threadgroup tg owns rows [tg*ROWS, tg*ROWS+ROWS) and the
// surplus threadgroups return immediately, so no host change is involved.
// ---------------------------------------------------------------------------------------------

struct ConvRotLane {
    ulong row;        // row this lane-group works on
    uint col;         // first of this thread's 16 values
    uint nb;          // 256-value blocks per row
    uint rows_per_tg; // rows packed into this threadgroup
    uint grp;         // lane-group index 0..15 (slot written by this group)
    uint grp_in_row;  // lane-group index inside its row 0..nb-1
    uint base;        // first slot of this thread's row (clamped for surplus groups)
    uint n_grp;       // slots to combine for one row
    bool live;        // this lane-group carries a real row
};

static inline ConvRotLane convrot_lane(constant KArgsConvRotQuant & p, uint tg, ushort tid) {
    ConvRotLane l;
    const uint k = uint(p.k);
    l.nb = (k + 255u) / 256u;
    l.rows_per_tg = l.nb >= 16u ? 1u : 16u / l.nb;
    const uint groups_per_row = l.nb >= 16u ? 16u : l.nb;
    l.grp = uint(tid) >> 4;
    const uint lane16 = uint(tid) & 15u;
    const uint rr = l.grp / groups_per_row;
    l.grp_in_row = l.grp - rr * groups_per_row;
    l.row = ulong(tg) * l.rows_per_tg + rr;
    l.col = l.grp_in_row * 256u + lane16 * 16u;
    l.live = rr < l.rows_per_tg;
    l.n_grp = min(l.nb, 16u);
    // surplus lane-groups (k not a divisor of 4096) and k > 4096 rows must not read past slot[15]
    l.base = l.live ? (l.grp - l.grp_in_row) : 0u;
    return l;
}

// 16-lane reduction inside the lane-group, then across the row's nb lane-groups. `slot` is a
// 16-float threadgroup scratch (one float per lane-group) and must be distinct per reduction so a
// single barrier per reduction is enough.
static inline float convrot_group_reduce(float a, thread const ConvRotLane & l, ushort tid,
                                        threadgroup float * slot, bool is_max) {
    FOR_UNROLL (ushort m = 1; m < 16; m <<= 1) {
        const float o = simd_shuffle_xor(a, m);
        a = is_max ? max(a, o) : a + o;
    }
    if ((tid & 15u) == 0u) slot[l.grp] = a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = slot[l.base];
    for (uint i = 1; i < l.n_grp; ++i) {
        const float o = slot[l.base + i];
        r = is_max ? max(r, o) : r + o;
    }
    return r;
}

// One row of the 16 x 4 8-bit codes, written where this thread's 16 values live.
static inline void convrot_store_block(thread float const (&v)[16], uint k, uint col, float inv_scale,
                                       device int8_t * qr) {
    if (col >= k) return;
    FOR_UNROLL (ushort i = 0; i < 4; ++i) {
        char4 q;
        FOR_UNROLL (ushort j = 0; j < 4; ++j) {
            q[j] = char(clamp(rint(v[4 * i + j] * inv_scale), -127.0f, 127.0f));
        }
        ((device char4 *) (qr + col))[i] = q;
    }
}

// 16 contiguous activation values at `p` as floats. The W8A8 pipeline keeps every non-residual
// intermediate activation in half (half the store and re-read traffic of the f32 buffer it
// replaced), so the row kernels read either `float` or `half` with the same body.
template <typename TA>
static inline void convrot_load16(device const TA * p, thread float (&v)[16]);

template <>
inline void convrot_load16<float>(device const float * p, thread float (&v)[16]) {
    FOR_UNROLL (ushort i = 0; i < 4; ++i) {
        const float4 x = ((device const float4 *) p)[i];
        FOR_UNROLL (ushort j = 0; j < 4; ++j) v[4 * i + j] = x[j];
    }
}

template <>
inline void convrot_load16<half>(device const half * p, thread float (&v)[16]) {
    FOR_UNROLL (ushort i = 0; i < 4; ++i) {
        const half4 x = ((device const half4 *) p)[i];
        FOR_UNROLL (ushort j = 0; j < 4; ++j) v[4 * i + j] = float(x[j]);
    }
}

// ---------------------------------------------------------------------------------------------
// Quantize kernels. NC = 1 for k <= 4096, NC = 2 for k in (4096, 8192] (the second chunk is the
// 16 blocks at 4096 plus the row tail, exactly the layout the one-row kernel used).
// TA is the activation dtype: `kernel_quantize_i8_convrot` reads f32, `..._f16in` reads the half
// buffer the W8A8 GEMM epilogue writes.
// ---------------------------------------------------------------------------------------------

template <typename TA>
kernel void kernel_quantize_i8_convrot(
        constant KArgsConvRotQuant & p [[buffer(0)]],
        device const TA * src [[buffer(1)]],
        device int8_t * dst_q [[buffer(2)]],
        device float * dst_scale [[buffer(3)]],
        uint tg [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const uint k = uint(p.k);
    const uint rows = uint(p.rows);
    const ConvRotLane l = convrot_lane(p, tg, tid);
    threadgroup float slot[16];
    if (ulong(tg) * l.rows_per_tg >= rows) return;
    const bool live = l.live && l.row < rows;
    const uint nc = k > 4096u ? 2u : 1u;
    device const TA * xr = src + l.row * k;
    float v[2][16];
    FOR_UNROLL (ushort c = 0; c < 2; ++c) {
        const uint col = l.col + c * 4096u;
        if (live && c < nc && col < k) {
            convrot_load16(xr + col, v[c]);
            FOR_UNROLL (ushort j = 0; j < 16; ++j) v[c][j] *= 0.0625f;
        } else {
            FOR_UNROLL (ushort j = 0; j < 16; ++j) v[c][j] = 0.0f;
        }
        if (c == 0 || nc > 1) convrot_h256(v[c]);
    }
    float amax = 0.0f;
    FOR_UNROLL (ushort c = 0; c < 2; ++c) {
        FOR_UNROLL (ushort j = 0; j < 16; ++j) amax = max(amax, abs(v[c][j]));
    }
    amax = convrot_group_reduce(amax, l, tid, slot, true);
    const float scale = amax / 127.0f;
    const float inv_scale = scale == 0.0f ? 0.0f : 1.0f / scale;
    if (live && l.grp_in_row == 0u && (tid & 15u) == 0u) dst_scale[l.row] = scale;
    device int8_t * qr = dst_q + l.row * k;
    if (!live) return;
    convrot_store_block(v[0], k, l.col, inv_scale, qr);
    if (nc > 1) convrot_store_block(v[1], k, l.col + 4096u, inv_scale, qr);
}

template [[host_name("kernel_quantize_i8_convrot")]] kernel void
kernel_quantize_i8_convrot<float>(constant KArgsConvRotQuant &, device const float *,
                                  device int8_t *, device float *, uint, ushort);

template [[host_name("kernel_quantize_i8_convrot_f16in")]] kernel void
kernel_quantize_i8_convrot<half>(constant KArgsConvRotQuant &, device const half *,
                                 device int8_t *, device float *, uint, ushort);

// RMSNorm + mul + add + H256 + int8: y = ((x * rsqrt(mean(x^2) + eps)) * f0 + f1) * 1/16.
kernel void kernel_rms_mul_add_quantize_i8_convrot(
        constant KArgsConvRotQuant & p [[buffer(0)]],
        device const float * src [[buffer(1)]],
        device const float * f0 [[buffer(2)]],
        device const float * f1 [[buffer(3)]],
        device int8_t * dst_q [[buffer(4)]],
        device float * dst_scale [[buffer(5)]],
        uint tg [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const uint k = uint(p.k);
    const uint rows = uint(p.rows);
    const ConvRotLane l = convrot_lane(p, tg, tid);
    threadgroup float slot[32];
    if (ulong(tg) * l.rows_per_tg >= rows) return;
    const bool live = l.live && l.row < rows;
    const int b = p.row_stride ? int(l.row / p.row_stride) : 0;
    float v[16];
    float ss = 0.0f;
    {
        const bool on = live && l.col < k;
        const uint c4 = l.col >> 2;
        if (on) {
            device const float4 * xr =
                ((device const float4 *) (src + l.row * k)) + c4;
            FOR_UNROLL (ushort i = 0; i < 4; ++i) {
                const float4 x = xr[i];
                FOR_UNROLL (ushort j = 0; j < 4; ++j) {
                    v[4 * i + j] = x[j];
                    ss += x[j] * x[j];
                }
            }
        } else {
            FOR_UNROLL (ushort j = 0; j < 16; ++j) v[j] = 0.0f;
        }
    }
    float total = convrot_group_reduce(ss, l, tid, slot, false);
    const float scale = 1.0f / sqrt(total / float(k) + p.eps);
    {
        const bool on = live && l.col < k;
        const uint c4 = l.col >> 2;
        if (on) {
            device const float4 * f0v = ((device const float4 *) (f0 + ulong(b) * k)) + c4;
            device const float4 * f1v = ((device const float4 *) (f1 + ulong(b) * k)) + c4;
            FOR_UNROLL (ushort i = 0; i < 4; ++i) {
                const float4 a = f0v[i];
                const float4 c = f1v[i];
                FOR_UNROLL (ushort j = 0; j < 4; ++j) {
                    v[4 * i + j] = ((v[4 * i + j] * scale) * a[j] + c[j]) * 0.0625f;
                }
            }
        }
    }
    convrot_h256(v);
    float amax = 0.0f;
    FOR_UNROLL (ushort j = 0; j < 16; ++j) amax = max(amax, abs(v[j]));
    amax = convrot_group_reduce(amax, l, tid, slot + 16, true);
    if (!live) return;
    const float qscale = amax / 127.0f;
    const float inv_scale = qscale == 0.0f ? 0.0f : 1.0f / qscale;
    if (l.grp_in_row == 0u && (tid & 15u) == 0u) dst_scale[l.row] = qscale;
    convrot_store_block(v, k, l.col, inv_scale, dst_q + l.row * k);
}

kernel void kernel_rms_mul_add_f32(
        constant KArgsConvRotQuant & p [[buffer(0)]],
        device const float * src [[buffer(1)]],
        device const float * f0 [[buffer(2)]],
        device const float * f1 [[buffer(3)]],
        device float * dst [[buffer(4)]],
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    if (row >= uint(p.rows)) return;
    const uint k = uint(p.k);
    const uint b = p.row_stride ? (row / p.row_stride) : 0u;
    device const float * xr = src + ulong(row) * k;
    device const float * f0r = f0 + ulong(b) * k;
    device const float * f1r = f1 + ulong(b) * k;
    threadgroup float sums[8];
    float ss = 0.0f;
    for (uint col = tid * 16; col < k; col += 256 * 16) {
        const uint n = min(16u, k - col);
        for (uint j = 0; j < n; ++j) ss += xr[col + j] * xr[col + j];
    }
    ss = simd_sum(ss);
    if (lane == 0) sums[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = simd_sum(lane < 8 ? sums[lane] : 0.0f);
    const float scale = 1.0f / sqrt(ss / float(k) + p.eps);
    device float * dr = dst + ulong(row) * k;
    for (uint col = tid * 16; col < k; col += 256 * 16) {
        const uint n = min(16u, k - col);
        for (uint j = 0; j < n; ++j) dr[col + j] = xr[col + j] * scale * f0r[col + j] + f1r[col + j];
    }
}

// LayerNorm (no bias, folded into the linear bias) + mul + H256 + int8, k = 1024.
// LayerNorm (no bias, folded into the linear bias) + mul + H256 + int8, k = 1024.
kernel void kernel_layernorm_mul_quantize_i8_convrot(
        constant KArgsConvRotQuant & p [[buffer(0)]],
        device const float * src [[buffer(1)]],
        device const float * f0 [[buffer(2)]],
        device int8_t * dst_q [[buffer(3)]],
        device float * dst_scale [[buffer(4)]],
        uint tg [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const uint k = uint(p.k);
    const uint rows = uint(p.rows);
    const ConvRotLane l = convrot_lane(p, tg, tid);
    threadgroup float slot[48];
    if (ulong(tg) * l.rows_per_tg >= rows) return;
    const bool live = l.live && l.row < rows;
    const bool on = live && l.col < k;
    const uint c4 = l.col >> 2;
    float v[16];
    float s1 = 0.0f;
    if (on) {
        device const float4 * xr = ((device const float4 *) (src + l.row * k)) + c4;
        FOR_UNROLL (ushort i = 0; i < 4; ++i) {
            const float4 x = xr[i];
            FOR_UNROLL (ushort j = 0; j < 4; ++j) {
                v[4 * i + j] = x[j];
                s1 += x[j];
            }
        }
    } else {
        FOR_UNROLL (ushort j = 0; j < 16; ++j) v[j] = 0.0f;
    }
    const float mean = convrot_group_reduce(s1, l, tid, slot, false) / float(k);
    float s2 = 0.0f;
    if (on) {
        FOR_UNROLL (ushort j = 0; j < 16; ++j) {
            const float dc = v[j] - mean;
            s2 += dc * dc;
        }
    }
    const float var = convrot_group_reduce(s2, l, tid, slot + 16, false) / float(k);
    const float rstd = rsqrt(var + p.eps);
    if (on) {
        device const float4 * f0v = ((device const float4 *) (f0)) + c4;
        FOR_UNROLL (ushort i = 0; i < 4; ++i) {
            const float4 a = f0v[i];
            FOR_UNROLL (ushort j = 0; j < 4; ++j) {
                v[4 * i + j] = ((v[4 * i + j] - mean) * rstd * a[j]) * 0.0625f;
            }
        }
    }
    convrot_h256(v);
    float amax = 0.0f;
    FOR_UNROLL (ushort j = 0; j < 16; ++j) amax = max(amax, abs(v[j]));
    amax = convrot_group_reduce(amax, l, tid, slot + 32, true);
    if (!live) return;
    const float qscale = amax / 127.0f;
    const float inv_scale = qscale == 0.0f ? 0.0f : 1.0f / qscale;
    if (l.grp_in_row == 0u && (tid & 15u) == 0u) dst_scale[l.row] = qscale;
    convrot_store_block(v, k, l.col, inv_scale, dst_q + l.row * k);
}

kernel void kernel_layernorm_mul_f32(
        constant KArgsConvRotQuant & p [[buffer(0)]],
        device const float * src [[buffer(1)]],
        device const float * f0 [[buffer(2)]],
        device float * dst [[buffer(3)]],
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    if (row >= uint(p.rows)) return;
    const uint k = uint(p.k);
    device const float * xr = src + ulong(row) * k;
    threadgroup float sums[8];
    threadgroup float sums2[8];
    float s1 = 0.0f;
    for (uint col = tid * 16; col < k; col += 256 * 16) {
        const uint n = min(16u, k - col);
        for (uint j = 0; j < n; ++j) s1 += xr[col + j];
    }
    s1 = simd_sum(s1);
    if (lane == 0) sums[sg] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = simd_sum(lane < 8 ? sums[lane] : 0.0f) / float(k);
    float s2 = 0.0f;
    for (uint col = tid * 16; col < k; col += 256 * 16) {
        const uint n = min(16u, k - col);
        for (uint j = 0; j < n; ++j) {
            const float dc = xr[col + j] - mean;
            s2 += dc * dc;
        }
    }
    s2 = simd_sum(s2);
    if (lane == 0) sums2[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rstd = rsqrt(simd_sum(lane < 8 ? sums2[lane] : 0.0f) / float(k) + p.eps);
    device float * dr = dst + ulong(row) * k;
    for (uint col = tid * 16; col < k; col += 256 * 16) {
        const uint n = min(16u, k - col);
        for (uint j = 0; j < n; ++j) {
            dr[col + j] = (xr[col + j] - mean) * rstd * f0[col + j];
        }
    }
}

// SwiGLU + H256 + int8: silu(x1) * x2 with x1 = row[0, k), x2 = row[k, 2k).
// The W8A8 path passes the f16-in variant: the w12 GEMM writes the half activation.
template <typename TA>
kernel void kernel_swiglu_quantize_i8_convrot(
        constant KArgsConvRotQuant & p [[buffer(0)]],
        device const TA * src_x12 [[buffer(1)]],
        device int8_t * dst_q [[buffer(2)]],
        device float * dst_scale [[buffer(3)]],
        uint tg [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const uint k = uint(p.k);
    const uint rows = uint(p.rows);
    const ConvRotLane l = convrot_lane(p, tg, tid);
    threadgroup float slot[16];
    if (ulong(tg) * l.rows_per_tg >= rows) return;
    const bool live = l.live && l.row < rows;
    const bool on = live && l.col < k;
    float v[16];
    if (on) {
        device const TA * x1 = src_x12 + l.row * p.row_stride + l.col;
        float a[16];
        float c[16];
        convrot_load16(x1, a);
        convrot_load16(x1 + k, c);
        FOR_UNROLL (ushort j = 0; j < 16; ++j) {
            v[j] = (a[j] / (1.0f + exp(-a[j]))) * c[j] * 0.0625f;
        }
    } else {
        FOR_UNROLL (ushort j = 0; j < 16; ++j) v[j] = 0.0f;
    }
    convrot_h256(v);
    float amax = 0.0f;
    FOR_UNROLL (ushort j = 0; j < 16; ++j) amax = max(amax, abs(v[j]));
    amax = convrot_group_reduce(amax, l, tid, slot, true);
    if (!live) return;
    const float qscale = amax / 127.0f;
    const float inv_scale = qscale == 0.0f ? 0.0f : 1.0f / qscale;
    if (l.grp_in_row == 0u && (tid & 15u) == 0u) dst_scale[l.row] = qscale;
    convrot_store_block(v, k, l.col, inv_scale, dst_q + l.row * k);
}

template [[host_name("kernel_swiglu_quantize_i8_convrot")]] kernel void
kernel_swiglu_quantize_i8_convrot<float>(constant KArgsConvRotQuant &, device const float *,
                                         device int8_t *, device float *, uint, ushort);

template [[host_name("kernel_swiglu_quantize_i8_convrot_f16in")]] kernel void
kernel_swiglu_quantize_i8_convrot<half>(constant KArgsConvRotQuant &, device const half *,
                                        device int8_t *, device float *, uint, ushort);

static inline float convrot_erf_approx(float x) {
    const float sx = sign(x);
    const float ax = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
                             - 0.284496736f) * t + 0.254829592f) * t * exp(-ax * ax);
    return sx * y;
}

static inline float convrot_gelu(float x, bool tanh_approx) {
    if (tanh_approx) {
        return 0.5f * x * (1.0f + precise::tanh(0.79788456080286535588f
                                                * (x + 0.044715f * x * x * x)));
    }
    return 0.5f * x * (1.0f + convrot_erf_approx(x * 0.70710678118654752440f));
}

// tanh_approx is selected by `row_stride != 0` (a flag here, not a stride).
template <typename TA>
kernel void kernel_gelu_quantize_i8_convrot(
        constant KArgsConvRotQuant & p [[buffer(0)]],
        device const TA * src [[buffer(1)]],
        device int8_t * dst_q [[buffer(2)]],
        device float * dst_scale [[buffer(3)]],
        uint tg [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const uint k = uint(p.k);
    const uint rows = uint(p.rows);
    const bool tanh_approx = p.row_stride != 0;
    const ConvRotLane l = convrot_lane(p, tg, tid);
    threadgroup float slot[16];
    if (ulong(tg) * l.rows_per_tg >= rows) return;
    const bool live = l.live && l.row < rows;
    const uint nc = k > 4096u ? 2u : 1u;
    device const TA * xr = src + l.row * k;
    float v[2][16];
    FOR_UNROLL (ushort c = 0; c < 2; ++c) {
        const uint col = l.col + c * 4096u;
        if (live && c < nc && col < k) {
            float x[16];
            convrot_load16(xr + col, x);
            FOR_UNROLL (ushort j = 0; j < 16; ++j) {
                v[c][j] = convrot_gelu(x[j], tanh_approx) * 0.0625f;
            }
        } else {
            FOR_UNROLL (ushort j = 0; j < 16; ++j) v[c][j] = 0.0f;
        }
        if (c == 0 || nc > 1) convrot_h256(v[c]);
    }
    float amax = 0.0f;
    FOR_UNROLL (ushort c = 0; c < 2; ++c) {
        FOR_UNROLL (ushort j = 0; j < 16; ++j) amax = max(amax, abs(v[c][j]));
    }
    amax = convrot_group_reduce(amax, l, tid, slot, true);
    const float qscale = amax / 127.0f;
    const float inv_scale = qscale == 0.0f ? 0.0f : 1.0f / qscale;
    if (!live) return;
    if (l.grp_in_row == 0u && (tid & 15u) == 0u) dst_scale[l.row] = qscale;
    device int8_t * qr = dst_q + l.row * k;
    convrot_store_block(v[0], k, l.col, inv_scale, qr);
    if (nc > 1) convrot_store_block(v[1], k, l.col + 4096u, inv_scale, qr);
}

template [[host_name("kernel_gelu_quantize_i8_convrot")]] kernel void
kernel_gelu_quantize_i8_convrot<float>(constant KArgsConvRotQuant &, device const float *,
                                       device int8_t *, device float *, uint, ushort);

template [[host_name("kernel_gelu_quantize_i8_convrot_f16in")]] kernel void
kernel_gelu_quantize_i8_convrot<half>(constant KArgsConvRotQuant &, device const half *,
                                      device int8_t *, device float *, uint, ushort);

// FP16-mode GELU: dst = gelu(src).
kernel void kernel_gelu_f32(
        constant KArgsConvRotQuant & p [[buffer(0)]],
        device const float * src [[buffer(1)]],
        device float * dst [[buffer(2)]],
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    if (row >= uint(p.rows)) return;
    const uint k = uint(p.k);
    const bool tanh_approx = p.row_stride != 0;
    device const float * xr = src + ulong(row) * k;
    device float * dr = dst + ulong(row) * k;
    for (uint col = tid; col < k; col += 256) {
        dr[col] = convrot_gelu(xr[col], tanh_approx);
    }
}

// ---------------------------------------------------------------------------------------------
// Metal 4.1 tensor GEMMs: TM activation rows x TN output channels on NSG simdgroups.
//   64x128 (4 simdgroups, 128 threads, 16 rows per simdgroup) and
//   128x128 (8 simdgroups, 256 threads, 16 rows per simdgroup).
// ---------------------------------------------------------------------------------------------

using namespace mpp::tensor_ops;

template <typename T>
using convrot_no_as = __tensor_ops_detail::__remove_addrspace_t<T>;

// ---------------------------------------------------------------------------------------------
// L2/SLC tile swizzle.
//
// The dispatch order is x fastest, so an unswizzled (ceil(n/TN), ceil(rows/TM)) grid puts one
// whole row of N tiles on the GPU at a time: the 40 core wave shares a single activation panel
// and streams every weight block, so the weight matrix is re-read ceil(rows/TM) times. With
// B = 8 DiT tiles (rows = 8192, n = 4608) that is 128 reads of 7 MB per GEMM and the kernel
// measures DRAM bound (25 TOPS against 90 TOPS at rows = 1024), which is the "batching is slower
// per tile" effect.
//
// This maps the linear tile id onto GROUP_M x GROUP_N super tiles (40 tiles = one wave) so a wave
// covers 8 activation panels x 5 weight panels instead of 1 x 40: for rows = 8192, n = 4608 the
// weight traffic drops from 128 to 16 re-reads and the activation traffic rises from 1 to ~7.
// The mapping is exact (every (m, n) tile is produced once) for any nN; the nN % GROUP_N tail is
// walked column major, and a rows count that leaves a partial GROUP_M group keeps the plain
// row-major order.
struct ConvRotTile { int n0, m0; };

static inline ConvRotTile convrot_swizzle(uint2 tile, int nN, int nM, int TM, int TN) {
    constexpr uint G_M = 8;
    constexpr uint G_N = 5;
    ConvRotTile t;
    if (nM % int(G_M) != 0) {              // no full super-tile groups along M
        t.m0 = int(tile.y) * TM;
        t.n0 = int(tile.x) * TN;
        return t;
    }
    const uint gid = uint(tile.y) * uint(nN) + uint(tile.x);
    const uint nfull = (uint(nN) / G_N) * G_N;
    const uint regionA = nfull * uint(nM);
    uint m, n;
    if (gid < regionA) {
        constexpr uint per = G_M * G_N;
        const uint super = gid / per;
        const uint r = gid - super * per;
        const uint sc = uint(nN) / G_N;
        m = (super / sc) * G_M + (r / G_N);
        n = (super % sc) * G_N + (r % G_N);
    } else {                                // nN % GROUP_N tail, column major over M
        const uint id = gid - regionA;
        n = nfull + id / uint(nM);
        m = id % uint(nM);
    }
    t.m0 = int(m) * TM;
    t.n0 = int(n) * TN;
    return t;
}

template <short TM, short TN, short NSG, typename DstT>
kernel void kernel_mul_mm_i8_convrot(
        constant KArgsGemmI8ConvRot & p [[buffer(0)]],
        device int8_t * weight [[buffer(1)]],
        device int8_t * activation [[buffer(2)]],
        device const float * act_scale [[buffer(3)]],
        device const float * weight_scale [[buffer(4)]],
        device const float * bias [[buffer(5)]],
        device DstT * dst [[buffer(6)]],
        device const float * gate [[buffer(7)]],
        device const float * residual [[buffer(8)]],
        uint2 tile [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const int k = p.k;
    auto a = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        activation, dextents<int32_t, 2>(k, p.rows));
    auto w = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>(k, p.n));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>,
                                              false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    const ConvRotTile sw = convrot_swizzle(tile, (p.n + TN - 1) / TN, (p.rows + TM - 1) / TM,
                                           TM, TN);
    auto at = a.slice(0, sw.m0);
    auto wt = w.slice(0, sw.n0);
    auto acc = op.template get_destination_cooperative_tensor<
        convrot_no_as<decltype(at)>, convrot_no_as<decltype(wt)>, int32_t>();
    FOR_UNROLL (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0;
    }
    op.run(at, wt, acc);

    const int n0 = sw.n0;
    const int m0 = sw.m0;
    // The int8 tensor op hands every thread its accumulators in runs of 4 contiguous output columns
    // of one row (verified on the M5 Max for both instantiations), so the half epilogue of a run is
    // one float4 weight scale, one float4 bias and one float4 gate read instead of three scalar
    // reads per element, and the scaled result leaves as one 8-byte store. Staging the same tile
    // through threadgroup memory measured 14 to 23% slower on the DiT shapes and 19% on DINOv2;
    // a fully unrolled run loop is slower than this plain one, which keeps the 16 runs out of the
    // register file. The f32 destination keeps the tensor store and the per element loop: a run
    // vectorised variant of it measured 3 to 10% slower.
    if constexpr (sizeof(DstT) == 4) {
        // f32 destination: the residual stream and the final layer read this buffer directly.
        const int tn = min(int(TN), p.n - n0);
        const int tm = min(int(TM), p.rows - m0);
        auto out = op.template get_destination_cooperative_tensor<
            convrot_no_as<decltype(at)>, convrot_no_as<decltype(wt)>, float>();
        auto res = op.template get_destination_cooperative_tensor<
            convrot_no_as<decltype(at)>, convrot_no_as<decltype(wt)>, float>();
        if (p.has_residual) {
            auto rt = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
                (device float *) residual + ulong(m0) * p.n + n0,
                dextents<int32_t, 2>(tn, tm), array<int32_t, 2>({1, p.n}));
            res.load(rt);
        }
        FOR_UNROLL (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            const auto coord = acc.get_multidimensional_index(i);
            const int n = min(n0 + int(coord[0]), p.n - 1);
            const int m = min(m0 + int(coord[1]), p.rows - 1);
            float value = (float(acc[i]) * act_scale[m]) * weight_scale[n];
            if (p.has_bias) value += bias[n];
            if (p.has_gate) {
                const int gb = p.gate_stride ? (m / p.tokens_per_batch) * p.gate_stride : 0;
                value *= gate[gb + n];
            }
            if (p.has_residual) value += res[i];
            out[i] = value;
        }
        auto dt = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
            dst + ulong(m0) * p.n + n0, dextents<int32_t, 2>(tn, tm), array<int32_t, 2>({1, p.n}));
        out.store(dt);
    } else {
        // half destination (no residual in this pipeline): the cooperative tile store cannot retype
        // its elements, so each run converts in place and leaves as one 8-byte store.
        constexpr uint16_t CAP = uint16_t(TM) * uint16_t(TN) / (uint16_t(NSG) * 32u);
        static_assert(CAP % 4 == 0, "the accumulator hand-out is a multiple of 4 per thread");
        for (uint16_t i = 0; i < CAP; i += 4) {
            const auto c0 = acc.get_multidimensional_index(i);
            const auto c3 = acc.get_multidimensional_index(i + 3);
            const int n = n0 + int(c0[0]);
            const int m = m0 + int(c0[1]);
            // usable only when all four slots are valid, contiguous, in bounds, and the destination
            // row start is 4-half aligned (every pipeline shape is)
            const bool run = acc.is_valid_element(i) && acc.is_valid_element(i + 3) &&
                             int(c3[0]) == int(c0[0]) + 3 && int(c3[1]) == int(c0[1]) &&
                             (int(c0[0]) & 3) == 0 && (p.n & 3) == 0 && n + 3 < p.n &&
                             m < p.rows;
            if (run) {
                const float as = act_scale[m];
                const float4 ws4 = *(device const float4 *) (weight_scale + n);
                const int gb = p.has_gate && p.gate_stride
                                   ? (m / p.tokens_per_batch) * p.gate_stride
                                   : 0;
                const float4 b4 = p.has_bias ? *(device const float4 *) (bias + n) : float4(0.0f);
                const float4 g4 = p.has_gate ? *(device const float4 *) (gate + gb + n)
                                             : float4(1.0f);
                half4 v;
                FOR_UNROLL (uint16_t j = 0; j < 4; ++j) {
                    float value = (float(acc[i + j]) * as) * ws4[j];
                    if (p.has_bias) value += b4[j];
                    if (p.has_gate) value *= g4[j];
                    v[j] = DstT(value);
                }
                *(device half4 *) (dst + ulong(m) * p.n + n) = v;
            } else {
                FOR_UNROLL (uint16_t j = 0; j < 4; ++j) {
                    if (!acc.is_valid_element(i + j)) continue;
                    const auto cj = acc.get_multidimensional_index(i + j);
                    const int nj = n0 + int(cj[0]);
                    const int mj = m0 + int(cj[1]);
                    if (nj >= p.n || mj >= p.rows) continue;
                    float value = (float(acc[i + j]) * act_scale[mj]) * weight_scale[nj];
                    if (p.has_bias) value += bias[nj];
                    if (p.has_gate) {
                        const int gbj = p.gate_stride
                                           ? (mj / p.tokens_per_batch) * p.gate_stride
                                           : 0;
                        value *= gate[gbj + nj];
                    }
                    dst[ulong(mj) * p.n + nj] = DstT(value);
                }
            }
        }
    }
}

template [[host_name("kernel_mul_mm_i8_convrot_64x128")]] kernel void
kernel_mul_mm_i8_convrot<64, 128, 4, float>(
    constant KArgsGemmI8ConvRot &, device int8_t *, device int8_t *, device const float *,
    device const float *, device const float *, device float *, device const float *,
    device const float *, uint2, ushort);

// 128 rows x 128 output channels on 8 simdgroups (threadgroup 256 x 1 x 1): half the weight
// re-reads per activation row for large row counts. Measured slower than 64x128 on the M5 Max at
// every DiT and DINOv2 shape (a 256-thread threadgroup occupies a whole core, so two 128-thread
// groups no longer co-reside), so the host dispatches 64x128; kept for the A/B record.
template [[host_name("kernel_mul_mm_i8_convrot_128x128")]] kernel void
kernel_mul_mm_i8_convrot<128, 128, 8, float>(
    constant KArgsGemmI8ConvRot &, device int8_t *, device int8_t *, device const float *,
    device const float *, device const float *, device float *, device const float *,
    device const float *, uint2, ushort);

// Half destination: the whole W8A8 activation chain (qkv, cross-attn q/kv, SwiGLU w12, attention
// output) is read only by one row kernel, so it is stored as half and each of those kernels reads
// it as half. Only the residual stream is f32.
template [[host_name("kernel_mul_mm_i8_convrot_f16out_64x128")]] kernel void
kernel_mul_mm_i8_convrot<64, 128, 4, half>(
    constant KArgsGemmI8ConvRot &, device int8_t *, device int8_t *, device const float *,
    device const float *, device const float *, device half *, device const float *,
    device const float *, uint2, ushort);

// FP16 weights x F32 activations, same tiling and epilogue.
kernel void kernel_mul_mm_f16_64x128(
        constant KArgsGemmF16 & p [[buffer(0)]],
        device half * weight [[buffer(1)]],
        device float * activation [[buffer(2)]],
        device const float * bias [[buffer(3)]],
        device float * dst [[buffer(4)]],
        device const float * gate [[buffer(5)]],
        device const float * residual [[buffer(6)]],
        uint2 tile [[threadgroup_position_in_grid]]) {
    constexpr int TM = 64, TN = 128;
    const int k = p.k;
    auto a = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        activation, dextents<int32_t, 2>(k, p.rows));
    auto w = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>(k, p.n));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>,
                                              false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    const ConvRotTile sw = convrot_swizzle(tile, (p.n + TN - 1) / TN, (p.rows + TM - 1) / TM,
                                           TM, TN);
    auto at = a.slice(0, sw.m0);
    auto wt = w.slice(0, sw.n0);
    auto acc = op.template get_destination_cooperative_tensor<
        convrot_no_as<decltype(at)>, convrot_no_as<decltype(wt)>, float>();
    FOR_UNROLL (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    op.run(at, wt, acc);

    const int n0 = sw.n0;
    const int m0 = sw.m0;
    const int tn = min(TN, p.n - n0);
    const int tm = min(TM, p.rows - m0);
    auto out = op.template get_destination_cooperative_tensor<
        convrot_no_as<decltype(at)>, convrot_no_as<decltype(wt)>, float>();
    auto res = op.template get_destination_cooperative_tensor<
        convrot_no_as<decltype(at)>, convrot_no_as<decltype(wt)>, float>();
    if (p.has_residual) {
        auto rt = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
            (device float *) residual + ulong(m0) * p.n + n0,
            dextents<int32_t, 2>(tn, tm), array<int32_t, 2>({1, p.n}));
        res.load(rt);
    }
    FOR_UNROLL (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto coord = acc.get_multidimensional_index(i);
        const int n = min(n0 + int(coord[0]), p.n - 1);
        const int m = min(m0 + int(coord[1]), p.rows - 1);
        float value = acc[i];
        if (p.has_bias) value += bias[n];
        if (p.has_gate) {
            const int gb = p.gate_stride ? (m / p.tokens_per_batch) * p.gate_stride : 0;
            value *= gate[gb + n];
        }
        if (p.has_residual) value += res[i];
        out[i] = value;
    }
    auto dt = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        dst + ulong(m0) * p.n + n0, dextents<int32_t, 2>(tn, tm), array<int32_t, 2>({1, p.n}));
    out.store(dt);
}

// ---------------------------------------------------------------------------------------------
// FP16-mode SwiGLU: dst = silu(x1) * x2 over a [rows, 2k] f32 row with stride p.row_stride.
//
// This kernel is part of the `vosr2_fp16` path (`kernel_rms_mul_add_f32` +
// `kernel_mul_mm_f16_64x128` + this + `kernel_mul_mm_f16_64x128`), which src/dit.cpp selects
// from the F16 weight dtype and which `src/kernel_abi.md` documents as the parity cross check.
// It is one row per threadgroup like the other `_f32` row kernels (`kernel_rms_mul_add_f32`,
// `kernel_layernorm_mul_f32`, `kernel_gelu_f32`), so its grid stays `rows`.
// ---------------------------------------------------------------------------------------------
kernel void kernel_swiglu_f32(
        constant KArgsConvRotQuant & p [[buffer(0)]],
        device const float * src_x12 [[buffer(1)]],
        device float * dst [[buffer(2)]],
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    if (row >= uint(p.rows)) return;
    const uint k = uint(p.k);
    device const float * x1 = src_x12 + ulong(row) * p.row_stride;
    device const float * x2 = x1 + k;
    device float * dr = dst + ulong(row) * k;
    for (uint col = tid; col < k; col += 256) {
        const float a = x1[col];
        dr[col] = (a / (1.0f + exp(-a))) * x2[col];
    }
}
