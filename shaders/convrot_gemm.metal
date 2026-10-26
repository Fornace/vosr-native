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
static inline void convrot_h4_lanes(thread float (&v)[16], ushort lane) {
    const ushort first = lane & ~(3 * S);
    const ushort digit = (lane / S) & 3;
    FOR_UNROLL (ushort j = 0; j < 16; ++j) {
        const float a = simd_shuffle(v[j], ushort(first));
        const float b = simd_shuffle(v[j], ushort(first + S));
        const float c = simd_shuffle(v[j], ushort(first + 2 * S));
        const float d = simd_shuffle(v[j], ushort(first + 3 * S));
        switch (digit) {
            case 0: v[j] =  a + b + c - d; break;
            case 1: v[j] =  a + b - c + d; break;
            case 2: v[j] =  a - b + c + d; break;
            case 3: v[j] = -a + b + c + d; break;
        }
    }
}

static inline void convrot_h256(thread float (&v)[16], ushort lane) {
    convrot_h4_local<1>(v);
    convrot_h4_local<4>(v);
    convrot_h4_lanes<1>(v, lane);
    convrot_h4_lanes<4>(v, lane);
}

// Rotates NC 4096-value chunks held in registers, then writes the int8 row and its scale.
static inline void convrot_rotate_quantize(thread float (&v)[1][16], uint k, uint row,
                                           device int8_t * dst_q, device float * dst_scale,
                                           ushort tid, ushort sg, ushort lane,
                                           threadgroup float * maxima) {
    float amax = 0.0f;
    convrot_h256(v[0], lane);
    FOR_UNROLL (ushort j = 0; j < 16; ++j) amax = max(amax, abs(v[0][j]));
    amax = simd_max(amax);
    if (lane == 0) maxima[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    amax = simd_max(lane < 8 ? maxima[lane] : 0.0f);
    const float scale = amax / 127.0f;
    const float inv_scale = scale == 0.0f ? 0.0f : 1.0f / scale;
    if (tid == 0) dst_scale[row] = scale;
    const uint col = tid * 16;
    device int8_t * qr = dst_q + ulong(row) * k;
    if (col < k) {
        FOR_UNROLL (ushort i = 0; i < 4; ++i) {
            char4 q;
            FOR_UNROLL (ushort j = 0; j < 4; ++j) {
                q[j] = char(clamp(rint(v[0][4 * i + j] * inv_scale), -127.0f, 127.0f));
            }
            ((device char4 *) (qr + col))[i] = q;
        }
    }
}

static inline void convrot_rotate_quantize(thread float (&v)[2][16], uint k, uint row,
                                           device int8_t * dst_q, device float * dst_scale,
                                           ushort tid, ushort sg, ushort lane,
                                           threadgroup float * maxima) {
    float amax = 0.0f;
    FOR_UNROLL (ushort c = 0; c < 2; ++c) {
        convrot_h256(v[c], lane);
        FOR_UNROLL (ushort j = 0; j < 16; ++j) amax = max(amax, abs(v[c][j]));
    }
    amax = simd_max(amax);
    if (lane == 0) maxima[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    amax = simd_max(lane < 8 ? maxima[lane] : 0.0f);
    const float scale = amax / 127.0f;
    const float inv_scale = scale == 0.0f ? 0.0f : 1.0f / scale;
    if (tid == 0) dst_scale[row] = scale;
    device int8_t * qr = dst_q + ulong(row) * k;
    FOR_UNROLL (ushort c = 0; c < 2; ++c) {
        const uint col = c * 4096 + tid * 16;
        if (col < k) {
            FOR_UNROLL (ushort i = 0; i < 4; ++i) {
                char4 q;
                FOR_UNROLL (ushort j = 0; j < 4; ++j) {
                    q[j] = char(clamp(rint(v[c][4 * i + j] * inv_scale), -127.0f, 127.0f));
                }
                ((device char4 *) (qr + col))[i] = q;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Quantize kernels: 256 threads per row, 16 contiguous values per thread (k <= 8192 in registers).
// ---------------------------------------------------------------------------------------------

// Pure H256 + int8: k <= 4096 (NC=1) and k == 4608 (NC=2, 4608 = 18*256).
kernel void kernel_quantize_i8_convrot(
        constant KArgsConvRotQuant & p [[buffer(0)]],
        device const float * src [[buffer(1)]],
        device int8_t * dst_q [[buffer(2)]],
        device float * dst_scale [[buffer(3)]],
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    if (row >= uint(p.rows)) return;
    const uint k = uint(p.k);
    device const float * xr = src + ulong(row) * k;
    threadgroup float maxima[8];
    const uint col1 = 4096 + tid * 16;
    if (k <= 4096) {
        float v[1][16];
        const uint col = tid * 16;
        if (col < k) {
            FOR_UNROLL (ushort j = 0; j < 16; ++j) v[0][j] = xr[col + j] * 0.0625f;
        } else {
            FOR_UNROLL (ushort j = 0; j < 16; ++j) v[0][j] = 0.0f;
        }
        convrot_rotate_quantize(v, k, row, dst_q, dst_scale, tid, sg, lane, maxima);
        return;
    }
    float v[2][16];
    const uint col0 = tid * 16;
    if (col0 < k) {
        FOR_UNROLL (ushort j = 0; j < 16; ++j) v[0][j] = xr[col0 + j] * 0.0625f;
    } else {
        FOR_UNROLL (ushort j = 0; j < 16; ++j) v[0][j] = 0.0f;
    }
    if (col1 < k) {
        FOR_UNROLL (ushort j = 0; j < 16; ++j) v[1][j] = xr[col1 + j] * 0.0625f;
    } else {
        FOR_UNROLL (ushort j = 0; j < 16; ++j) v[1][j] = 0.0f;
    }
    convrot_rotate_quantize(v, k, row, dst_q, dst_scale, tid, sg, lane, maxima);
}

// RMSNorm + mul + add + H256 + int8: y = ((x * rsqrt(mean(x^2) + eps)) * f0 + f1) * 1/16.
kernel void kernel_rms_mul_add_quantize_i8_convrot(
        constant KArgsConvRotQuant & p [[buffer(0)]],
        device const float * src [[buffer(1)]],
        device const float * f0 [[buffer(2)]],
        device const float * f1 [[buffer(3)]],
        device int8_t * dst_q [[buffer(4)]],
        device float * dst_scale [[buffer(5)]],
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    if (row >= uint(p.rows)) return;
    const uint k = uint(p.k);
    const uint col = tid * 16;
    const bool active = col < k;
    const uint b = p.row_stride ? (row / p.row_stride) : 0u;
    device const float4 * xr = ((device const float4 *) (src + ulong(row) * k)) + (col >> 2);
    device const float4 * f0v = ((device const float4 *) (f0 + ulong(b) * k)) + (col >> 2);
    device const float4 * f1v = ((device const float4 *) (f1 + ulong(b) * k)) + (col >> 2);
    float v[1][16];
    float ss = 0.0f;
    if (active) {
        FOR_UNROLL (ushort i = 0; i < 4; ++i) {
            const float4 x = xr[i];
            FOR_UNROLL (ushort j = 0; j < 4; ++j) {
                v[0][4 * i + j] = x[j];
                ss += x[j] * x[j];
            }
        }
    } else {
        FOR_UNROLL (ushort j = 0; j < 16; ++j) v[0][j] = 0.0f;
    }
    threadgroup float sums[8];
    threadgroup float maxima[8];
    ss = simd_sum(ss);
    if (lane == 0) sums[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = simd_sum(lane < 8 ? sums[lane] : 0.0f);
    const float scale = 1.0f / sqrt(ss / float(k) + p.eps);
    if (active) {
        FOR_UNROLL (ushort i = 0; i < 4; ++i) {
            const float4 a = f0v[i];
            const float4 c = f1v[i];
            FOR_UNROLL (ushort j = 0; j < 4; ++j) {
                v[0][4 * i + j] = ((v[0][4 * i + j] * scale) * a[j] + c[j]) * 0.0625f;
            }
        }
    }
    convrot_rotate_quantize(v, k, row, dst_q, dst_scale, tid, sg, lane, maxima);
}

// FP16-mode variant of the same fused norm: y = x * rsqrt(mean(x^2) + eps) * f0 + f1 (no rotate).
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
kernel void kernel_layernorm_mul_quantize_i8_convrot(
        constant KArgsConvRotQuant & p [[buffer(0)]],
        device const float * src [[buffer(1)]],
        device const float * f0 [[buffer(2)]],
        device int8_t * dst_q [[buffer(3)]],
        device float * dst_scale [[buffer(4)]],
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    if (row >= uint(p.rows)) return;
    const uint k = uint(p.k);
    const uint col = tid * 16;
    const bool active = col < k;
    device const float4 * xr = ((device const float4 *) (src + ulong(row) * k)) + (col >> 2);
    device const float4 * f0v = ((device const float4 *) (f0)) + (col >> 2);
    float v[1][16];
    float s1 = 0.0f;
    if (active) {
        FOR_UNROLL (ushort i = 0; i < 4; ++i) {
            const float4 x = xr[i];
            FOR_UNROLL (ushort j = 0; j < 4; ++j) {
                v[0][4 * i + j] = x[j];
                s1 += x[j];
            }
        }
    } else {
        FOR_UNROLL (ushort j = 0; j < 16; ++j) v[0][j] = 0.0f;
    }
    threadgroup float sums[8];
    threadgroup float sums2[8];
    threadgroup float maxima[8];
    s1 = simd_sum(s1);
    if (lane == 0) sums[sg] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = simd_sum(lane < 8 ? sums[lane] : 0.0f) / float(k);
    float s2 = 0.0f;
    if (active) {
        FOR_UNROLL (ushort j = 0; j < 16; ++j) {
            const float dc = v[0][j] - mean;
            s2 += dc * dc;
        }
    }
    s2 = simd_sum(s2);
    if (lane == 0) sums2[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float var = simd_sum(lane < 8 ? sums2[lane] : 0.0f) / float(k);
    const float rstd = rsqrt(var + p.eps);
    if (active) {
        FOR_UNROLL (ushort i = 0; i < 4; ++i) {
            const float4 a = f0v[i];
            FOR_UNROLL (ushort j = 0; j < 4; ++j) {
                v[0][4 * i + j] = ((v[0][4 * i + j] - mean) * rstd * a[j]) * 0.0625f;
            }
        }
    }
    convrot_rotate_quantize(v, k, row, dst_q, dst_scale, tid, sg, lane, maxima);
}

// FP16-mode LayerNorm: y = (x - mean) * rstd * f0.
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
kernel void kernel_swiglu_quantize_i8_convrot(
        constant KArgsConvRotQuant & p [[buffer(0)]],
        device const float * src_x12 [[buffer(1)]],
        device int8_t * dst_q [[buffer(2)]],
        device float * dst_scale [[buffer(3)]],
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    if (row >= uint(p.rows)) return;
    const uint k = uint(p.k);
    const uint col = tid * 16;
    threadgroup float maxima[8];
    float v[1][16];
    if (col < k) {
        device const float4 * x1 = ((device const float4 *) (src_x12 + ulong(row) * p.row_stride)) + (col >> 2);
        device const float4 * x2 = x1 + (k >> 2);
        FOR_UNROLL (ushort i = 0; i < 4; ++i) {
            const float4 a = x1[i];
            const float4 c = x2[i];
            FOR_UNROLL (ushort j = 0; j < 4; ++j) {
                v[0][4 * i + j] = (a[j] / (1.0f + exp(-a[j]))) * c[j] * 0.0625f;
            }
        }
    } else {
        FOR_UNROLL (ushort j = 0; j < 16; ++j) v[0][j] = 0.0f;
    }
    convrot_rotate_quantize(v, k, row, dst_q, dst_scale, tid, sg, lane, maxima);
}

// FP16-mode SwiGLU: dst = silu(x1) * x2 for [rows, 2k] -> [rows, k].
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

// GELU + H256 + int8.  p.row_stride == 0 -> exact (erf) GELU, 1 -> tanh approximation.
// Metal has no erf(); Abramowitz & Stegun 7.1.26 has max error 1.5e-7.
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

kernel void kernel_gelu_quantize_i8_convrot(
        constant KArgsConvRotQuant & p [[buffer(0)]],
        device const float * src [[buffer(1)]],
        device int8_t * dst_q [[buffer(2)]],
        device float * dst_scale [[buffer(3)]],
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    if (row >= uint(p.rows)) return;
    const uint k = uint(p.k);
    const bool tanh_approx = p.row_stride != 0;
    device const float * xr = src + ulong(row) * k;
    threadgroup float maxima[8];
    if (k <= 4096) {
        float v[1][16];
        const uint col = tid * 16;
        if (col < k) {
            FOR_UNROLL (ushort j = 0; j < 16; ++j) {
                v[0][j] = convrot_gelu(xr[col + j], tanh_approx) * 0.0625f;
            }
        } else {
            FOR_UNROLL (ushort j = 0; j < 16; ++j) v[0][j] = 0.0f;
        }
        convrot_rotate_quantize(v, k, row, dst_q, dst_scale, tid, sg, lane, maxima);
        return;
    }
    float v[2][16];
    FOR_UNROLL (ushort c = 0; c < 2; ++c) {
        const uint col = c * 4096 + tid * 16;
        if (col < k) {
            FOR_UNROLL (ushort j = 0; j < 16; ++j) {
                v[c][j] = convrot_gelu(xr[col + j], tanh_approx) * 0.0625f;
            }
        } else {
            FOR_UNROLL (ushort j = 0; j < 16; ++j) v[c][j] = 0.0f;
        }
    }
    convrot_rotate_quantize(v, k, row, dst_q, dst_scale, tid, sg, lane, maxima);
}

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

template <short TM, short TN, short NSG>
kernel void kernel_mul_mm_i8_convrot(
        constant KArgsGemmI8ConvRot & p [[buffer(0)]],
        device int8_t * weight [[buffer(1)]],
        device int8_t * activation [[buffer(2)]],
        device const float * act_scale [[buffer(3)]],
        device const float * weight_scale [[buffer(4)]],
        device const float * bias [[buffer(5)]],
        device float * dst [[buffer(6)]],
        device const float * gate [[buffer(7)]],
        device const float * residual [[buffer(8)]],
        uint2 tile [[threadgroup_position_in_grid]]) {
    const int k = p.k;
    auto a = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        activation, dextents<int32_t, 2>(k, p.rows));
    auto w = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>(k, p.n));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>,
                                              false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto at = a.slice(0, int(tile.y * TM));
    auto wt = w.slice(0, int(tile.x * TN));
    auto acc = op.template get_destination_cooperative_tensor<
        convrot_no_as<decltype(at)>, convrot_no_as<decltype(wt)>, int32_t>();
    FOR_UNROLL (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0;
    }
    op.run(at, wt, acc);

    const int n0 = int(tile.x * TN);
    const int m0 = int(tile.y * TM);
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
}

template [[host_name("kernel_mul_mm_i8_convrot_64x128")]] kernel void
kernel_mul_mm_i8_convrot<64, 128, 4>(
    constant KArgsGemmI8ConvRot &, device int8_t *, device int8_t *, device const float *,
    device const float *, device const float *, device float *, device const float *,
    device const float *, uint2);

// 128 rows x 128 output channels on 8 simdgroups (threadgroup 256 x 1 x 1): half the weight
// re-reads per activation row for large row counts.
template [[host_name("kernel_mul_mm_i8_convrot_128x128")]] kernel void
kernel_mul_mm_i8_convrot<128, 128, 8>(
    constant KArgsGemmI8ConvRot &, device int8_t *, device int8_t *, device const float *,
    device const float *, device const float *, device float *, device const float *,
    device const float *, uint2);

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
    auto at = a.slice(0, int(tile.y * TM));
    auto wt = w.slice(0, int(tile.x * TN));
    auto acc = op.template get_destination_cooperative_tensor<
        convrot_no_as<decltype(at)>, convrot_no_as<decltype(wt)>, float>();
    FOR_UNROLL (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    op.run(at, wt, acc);

    const int n0 = int(tile.x * TN);
    const int m0 = int(tile.y * TM);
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
