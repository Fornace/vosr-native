// vae_ops.metal - Qwen-Image 2D VAE (RMSNorm2D, 3x3/1x1 convs, mid attention, 2x upsample) plus
// the image pre/post-processing kernels (bicubic resize, Gaussian tile blending, wavelet fix).
//
// Activations of the conv path are F16 planes padded with zeros on all sides so a stride-1 or
// stride-2 3x3 convolution becomes KH*KW shifted views on the Metal 4 tensor units; accumulation
// and the inter-layer tensors stay F32.
//
// KArgsVaeConv2d / KArgsVaeNormPad mirror src/vosr_model.h byte for byte.  The remaining small
// structs are new and documented in changes.md.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)

struct KArgsVaeConv2d {
    int IC;
    int OC;
    int IH;
    int IW;
    int OH;
    int OW;
    int KH;
    int KW;
    int stride;
    int pad_top;
    int pad_left;
    int pad_bottom;
    int pad_right;
    int has_bias;
    int has_residual;
    int clamp_m1_p1;
};

struct KArgsVaeNormPad {
    int C;
    int H;
    int W;
    int pad_top;
    int pad_left;
    int pad_bottom;
    int pad_right;
    int apply_silu;
};

struct KArgsVaeUpsample {
    int C;
    int H;
    int W;
    int pad0;
};

struct KArgsVaeAttn {
    int C;       // 384
    int N;       // H*W tokens
    float scale; // rsqrt(C)
    int pad0;
};

// ---------------------------------------------------------------------------------------------
// RMSNorm2D (+ SiLU) with zero padding:  F.normalize(x, dim=1, eps=1e-12) * sqrt(C) * gamma
// ---------------------------------------------------------------------------------------------

static inline float vae_rms_scale(float ss, int C) {
    const float ms = ss / float(C);
    return 1.0f / max(sqrt(ms), 1e-12f / sqrt(float(C)));
}

// Coalesced variant of kernel_vae_rmsnorm_silu_pad_f16. Same maths, different thread mapping: one
// thread per output pixel with 4 rows x 64 columns per threadgroup, so every warp reads and writes
// 32 consecutive columns of one channel plane (contiguous 128 B transactions) instead of a warp per
// pixel scattering across channel planes at a PH*PW stride. Measured interleaved against the
// simdgroup version on the shapes the pipeline uses, min of 10 dispatches over 5 rounds:
//
//   C=96  512x512   5.176 ms (29 GB/s) -> 1.176 ms (129 GB/s)   4.40x
//   C=192 256x256   1.369 ms (55 GB/s) -> 0.564 ms (134 GB/s)   2.43x
//   C=384  64x64    0.177 ms (54 GB/s) -> 0.654 ms (15 GB/s)   0.27x
//
// so it is a win only while the plane is big enough for the channel loop to amortise: the
// simdgroup version keeps one warp per pixel and wins at 64x64 with C = 384. The dispatch picks on
// H*W; the two kernels are numerically equivalent to 1e-5 relative (F16 output rounding).
// Grid: (ceil(PW / 64), ceil(PH / 4), 1), threads (256, 1, 1).
kernel void kernel_vae_rmsnorm_silu_pad_f16_coal(
        constant KArgsVaeNormPad & p [[buffer(0)]],
        device const float * src [[buffer(1)]],
        device const float * gamma [[buffer(2)]],
        device half * dst_pad [[buffer(3)]],
        uint2 gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TW = 64;   // columns per threadgroup
    constexpr int TH = 4;    // rows per threadgroup
    const int PH = p.H + p.pad_top + p.pad_bottom;
    const int PW = p.W + p.pad_left + p.pad_right;
    const int x = int(gid.x) * TW + (int(tid) & (TW - 1));
    const int py = int(gid.y) * TH + (int(tid) >> 6);
    if (x >= PW || py >= PH) return;
    const ulong dplane = ulong(PH) * PW;
    device half * dcol = dst_pad + ulong(py) * PW + x;
    const int y = py - p.pad_top;
    const int sx = x - p.pad_left;
    if (y < 0 || y >= p.H || sx < 0 || sx >= p.W) {
        for (int c = 0; c < p.C; ++c) dcol[ulong(c) * dplane] = (half) 0.0f;
        return;
    }
    const ulong splane = ulong(p.H) * p.W;
    device const float * scol = src + ulong(y) * p.W + sx;
    float ss = 0.0f;
    for (int c = 0; c < p.C; ++c) {
        const float v = scol[ulong(c) * splane];
        ss += v * v;
    }
    const float scale = vae_rms_scale(ss, p.C);
    for (int c = 0; c < p.C; ++c) {
        float v = scol[ulong(c) * splane] * scale * gamma[c];
        if (p.apply_silu) v = v / (1.0f + exp(-v));
        dcol[ulong(c) * dplane] = (half) v;
    }
}

// 8 simdgroups per threadgroup (tx=256), 1 simdgroup (32 lanes) per pixel (y, x).
// Grid: (ceil(PW / 8), PH, 1), threads (256, 1, 1).
kernel void kernel_vae_rmsnorm_silu_pad_f16(
        constant KArgsVaeNormPad & p [[buffer(0)]],
        device const float * src [[buffer(1)]],
        device const float * gamma [[buffer(2)]],
        device half * dst_pad [[buffer(3)]],
        uint2 gid [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const int PH = p.H + p.pad_top + p.pad_bottom;
    const int PW = p.W + p.pad_left + p.pad_right;
    const int x = int(gid.x) * 8 + int(sg);
    if (x >= PW) return;
    const int py = int(gid.y);
    const int y = py - p.pad_top;
    const int sx = x - p.pad_left;
    const ulong dplane = ulong(PH) * PW;
    device half * dcol = dst_pad + ulong(py) * PW + x;
    if (y < 0 || y >= p.H || sx < 0 || sx >= p.W) {
        for (int c = int(lane); c < p.C; c += 32) {
            dcol[ulong(c) * dplane] = (half) 0.0f;
        }
        return;
    }
    const ulong splane = ulong(p.H) * p.W;
    const ulong off = ulong(y) * p.W + sx;
    float vals[12];
    float ss = 0.0f;
    const int n_iters = p.C >> 5;
    for (int i = 0; i < n_iters; ++i) {
        const int c = (i << 5) + int(lane);
        const float v = src[ulong(c) * splane + off];
        vals[i] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    const float scale = vae_rms_scale(ss, p.C);
    for (int i = 0; i < n_iters; ++i) {
        const int c = (i << 5) + int(lane);
        float v = vals[i] * scale * gamma[c];
        if (p.apply_silu) v = v / (1.0f + exp(-v));
        dcol[ulong(c) * dplane] = (half) v;
    }
}

// Grid: (ceil(W / 8), H, 1), threads (256, 1, 1).
kernel void kernel_vae_rmsnorm_silu_f32(
        constant KArgsVaeNormPad & p [[buffer(0)]],
        device const float * src [[buffer(1)]],
        device const float * gamma [[buffer(2)]],
        device float * dst [[buffer(3)]],
        uint2 gid [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const int x = int(gid.x) * 8 + int(sg);
    if (x >= p.W) return;
    const int y = int(gid.y);
    const ulong plane = ulong(p.H) * p.W;
    const ulong off = ulong(y) * p.W + x;
    float vals[12];
    float ss = 0.0f;
    const int n_iters = p.C >> 5;
    for (int i = 0; i < n_iters; ++i) {
        const int c = (i << 5) + int(lane);
        const float v = src[ulong(c) * plane + off];
        vals[i] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    const float scale = vae_rms_scale(ss, p.C);
    for (int i = 0; i < n_iters; ++i) {
        const int c = (i << 5) + int(lane);
        float v = vals[i] * scale * gamma[c];
        if (p.apply_silu) v = v / (1.0f + exp(-v));
        dst[ulong(c) * plane + off] = v;
    }
}

// Coalesced 2D-grid zero padding F32 -> F16: grid (PH, C, 1), threads (256, 1, 1).
kernel void kernel_vae_pad_f16(
        constant KArgsVaeNormPad & p [[buffer(0)]],
        device const float * src [[buffer(1)]],
        device half * dst_pad [[buffer(2)]],
        uint2 gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const int PH = p.H + p.pad_top + p.pad_bottom;
    const int PW = p.W + p.pad_left + p.pad_right;
    const int py = int(gid.x);
    const int c = int(gid.y);
    const int y = py - p.pad_top;
    const bool row_active = y >= 0 && y < p.H;
    const ulong splane = ulong(p.H) * p.W;
    const ulong dplane = ulong(PH) * PW;
    device half * drow = dst_pad + ulong(c) * dplane + ulong(py) * PW;
    device const float * srow = src + ulong(c) * splane + ulong(max(y, 0)) * p.W;
    for (int x = int(tid); x < PW; x += 256) {
        const int sx = x - p.pad_left;
        const bool ok = row_active && sx >= 0 && sx < p.W;
        drow[x] = ok ? (half) srow[sx] : (half) 0.0f;
    }
}

// Polyphase 2x2 de-interleaved zero padding F32 -> F16 for stride-2 3x3 downsample convs:
// writes [4][C][OH+1][OW+1] where poly = (y & 1) * 2 + (x & 1), ry = y >> 1, rx = x >> 1.
// Grid: (OH + 1, C, 1), threads (256, 1, 1).
kernel void kernel_vae_pad_poly2_f16(
        constant KArgsVaeNormPad & p [[buffer(0)]],
        device const float * src [[buffer(1)]],
        device half * dst_poly [[buffer(2)]],
        uint2 gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const int OH = p.H >> 1;
    const int OW = p.W >> 1;
    const int SH = OH + 1;
    const int SW = OW + 1;
    const int ry = int(gid.x);
    const int c = int(gid.y);
    const ulong splane = ulong(p.H) * p.W;
    const ulong dplane = ulong(SH) * SW;
    const ulong poly_stride = ulong(p.C) * dplane;
    device const float * sc = src + ulong(c) * splane;
    for (int rx = int(tid); rx < SW; rx += 256) {
        FOR_UNROLL (int py = 0; py < 2; ++py) {
            const int y = 2 * ry + py;
            const bool y_ok = y < p.H;
            FOR_UNROLL (int px = 0; px < 2; ++px) {
                const int x = 2 * rx + px;
                const bool ok = y_ok && (x < p.W);
                const int poly = py * 2 + px;
                dst_poly[ulong(poly) * poly_stride + ulong(c) * dplane + ulong(ry) * SW + rx] =
                    ok ? (half) sc[ulong(y) * p.W + x] : (half) 0.0f;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 3x3 (any KH/KW, stride 1 or 2) convolution on the tensor units.
//   wt:  tap-major F16 [KH*KW][OC][IC]   (see kernel_vae_conv2d_weights_3x3)
//   xp:  zero padded F16 [IC][PH][PW]
//   dst: F32 [OC][OH][OW]
// ---------------------------------------------------------------------------------------------

kernel void kernel_vae_conv2d_weights_3x3(
        constant KArgsVaeConv2d & p [[buffer(0)]],
        device const float * w [[buffer(1)]],       // [OC][IC][KH][KW] F32
        device half * wt [[buffer(2)]],             // [KH*KW][OC][IC] F16
        uint gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const int taps = p.KH * p.KW;
    const int total = p.OC * p.IC;
    const int idx = int(gid) * 256 + int(tid);
    if (idx < total) {
        const int oc = idx / p.IC;
        const int ic = idx - oc * p.IC;
        for (int tap = 0; tap < taps; ++tap) {
            wt[(ulong(tap) * p.OC + oc) * p.IC + ic] = (half) w[(ulong(oc) * p.IC + ic) * taps + tap];
        }
    }
}

using namespace mpp::tensor_ops;

template <typename T>
using vae_no_as = __tensor_ops_detail::__remove_addrspace_t<T>;

template <short TM, short TN, short NK, short NSG>
kernel void kernel_vae_conv2d_tensor_3x3(
        constant KArgsVaeConv2d & p [[buffer(0)]],
        device const half * wt [[buffer(1)]],
        device const half * xp [[buffer(2)]],
        device float * dst [[buffer(3)]],
        device const float * bias [[buffer(4)]],
        device const float * residual [[buffer(5)]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    const int PW = p.IW + p.pad_left + p.pad_right;
    const int PH = p.IH + p.pad_top + p.pad_bottom;
    const int tpr = (p.OW + TN - 1) / TN;
    const int oh = int(tgpig.x) / tpr;
    const int ow0 = (int(tgpig.x) - oh * tpr) * TN;
    const int oc0 = int(tgpig.y) * TM;
    const int tm = min(int(TM), p.OC - oc0);
    const int tn = min(int(TN), p.OW - ow0);
    const ulong oplane = ulong(p.OH) * p.OW;

    constexpr auto desc = matmul2d_descriptor(TM, TN, NK, false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    using thalf = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    using tfloat = tensor<device float, dextents<int32_t, 2>, tensor_inline>;
    auto acc = op.template get_destination_cooperative_tensor<thalf, thalf, float>();
    FOR_UNROLL (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const int SH = p.OH + 1;
    const int SW = p.OW + 1;
    const ulong poly_stride = ulong(p.IC) * SH * SW;

    for (int ky = 0; ky < p.KH; ++ky) {
        for (int kx = 0; kx < p.KW; ++kx) {
            const int tap = ky * p.KW + kx;
            auto ta = thalf((device half *) wt + (ulong(tap) * p.OC + oc0) * p.IC,
                            dextents<int32_t, 2>(p.IC, tm), array<int32_t, 2>({1, p.IC}));
            const int poly = (ky & 1) * 2 + (kx & 1);
            const int sy = ky >> 1;
            const int sx = kx >> 1;
            auto tb = (p.stride == 2)
                ? thalf((device half *) xp + ulong(poly) * poly_stride + ulong(oh + sy) * SW + ow0 + sx,
                        dextents<int32_t, 2>(tn, p.IC),
                        array<int32_t, 2>({1, SW * SH}))
                : thalf((device half *) xp + ulong(oh * p.stride + ky) * PW + ow0 * p.stride + kx,
                        dextents<int32_t, 2>(tn, p.IC),
                        array<int32_t, 2>({1, PW * PH}));
            for (int k0 = 0; k0 < p.IC; k0 += NK) {
                auto tak = ta.slice(k0, 0);
                auto tbk = tb.slice(0, k0);
                op.run(tak, tbk, acc);
            }
        }
    }

    FOR_UNROLL (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto coord = acc.get_multidimensional_index(i);
        const int oc = min(oc0 + int(coord[1]), p.OC - 1);
        const int ow = min(ow0 + int(coord[0]), p.OW - 1);
        float value = acc[i];
        if (p.has_bias) value += bias[oc];
        if (p.has_residual) value += residual[ulong(oc) * oplane + ulong(oh) * p.OW + ow];
        if (p.clamp_m1_p1) value = clamp(value, -1.0f, 1.0f);
        acc[i] = value;
    }
    auto dt = tfloat(dst + ulong(oc0) * oplane + ulong(oh) * p.OW + ow0,
                     dextents<int32_t, 2>(tn, tm), array<int32_t, 2>({1, int32_t(oplane)}));
    acc.store(dt);
}

// Coalesced 3D-grid conv for IC = 3 (encoder.conv_in) or OC = 3 (decoder.conv_out):
// reads tap-major F16 weights wt [9][OC][IC] directly. Grid (ceil(OW/256), OH, OC), threads (256, 1, 1).
//
// IC = 3: the launch gives this kernel one threadgroup per output channel, so each of the OC
// groups re-reads the whole 3x3x3 input neighbourhood and stages one 27 value weight row: 27 * OC
// scalar input loads per output pixel, which measured 0.34 TMAC/s. At IC = 3 the 27 taps fit in
// registers, so one thread can hold them and accumulate every output channel: 27 input loads per
// pixel instead of 27 * OC. The chunk's weight rows are staged with the output channel contiguous
// so a tap costs one float4 load and OCC FMAs. OCC is a register budget, not a tile: measured
// interleaved on the real 512x512 3 -> 96 shape, OCC = 4 is 3.9x the old kernel (0.589 vs 2.279 ms
// under the GPU lock, 0.496 vs 1.898 ms quiet), OCC = 8 is 1.4x, and 12/16/32 spill and end up
// slower than the original. Only the z = 0 threadgroups run; the rest return before any barrier is
// taken, so the barriers below are uniform within every live threadgroup.
template <short OCC>
static inline void vae_conv2d_ic3_all_oc(
        constant KArgsVaeConv2d & p, device const half * wt, device const half * xp,
        device float * dst, device const float * bias, device const float * residual,
        int ow, int oh, ushort tid, threadgroup float * sw, threadgroup float4 * sw4) {
    constexpr int OCC4 = OCC / 4;
    const int PW = p.IW + p.pad_left + p.pad_right;
    const int PH = p.IH + p.pad_top + p.pad_bottom;
    const ulong splane = ulong(PH) * PW;
    const ulong oplane = ulong(p.OH) * p.OW;
    device const half * rb = xp + ulong(oh * p.stride) * PW + ow * p.stride;
    const ulong pix = ulong(oh) * p.OW + ow;
    for (int oc0 = 0; oc0 < p.OC; oc0 += OCC) {
        for (int i = int(tid); i < 27 * OCC; i += 256) {
            const int t = i / OCC;              // t = tap * 3 + ic
            const int j = i - t * OCC;
            const int oc = oc0 + j;
            if (oc < p.OC) {
                const int tap = t / 3;
                sw[i] = float(wt[(ulong(tap) * p.OC + oc) * 3 + (t - tap * 3)]);
            } else {
                sw[i] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float acc[OCC];
        FOR_UNROLL (int j = 0; j < OCC; ++j) {
            const int oc = oc0 + j;
            acc[j] = (p.has_bias != 0 && oc < p.OC) ? bias[oc] : 0.0f;
        }
        FOR_UNROLL (int ky = 0; ky < 3; ++ky)
            FOR_UNROLL (int kx = 0; kx < 3; ++kx) {
                device const half * s = rb + ulong(ky) * PW + kx;
                FOR_UNROLL (int ic = 0; ic < 3; ++ic) {
                    const float v = float(s[ulong(ic) * splane]);
                    const int t = (ky * 3 + kx) * 3 + ic;
                    FOR_UNROLL (int k = 0; k < OCC4; ++k) {
                        const float4 w4 = sw4[t * OCC4 + k];
                        acc[k * 4 + 0] += v * w4.x;
                        acc[k * 4 + 1] += v * w4.y;
                        acc[k * 4 + 2] += v * w4.z;
                        acc[k * 4 + 3] += v * w4.w;
                    }
                }
            }
        FOR_UNROLL (int j = 0; j < OCC; ++j) {
            const int oc = oc0 + j;
            if (oc >= p.OC) continue;
            const ulong idx = ulong(oc) * oplane + pix;
            float v = acc[j];
            if (p.has_residual) v += residual[idx];
            if (p.clamp_m1_p1) v = clamp(v, -1.0f, 1.0f);
            dst[idx] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);   // before the next chunk re-stages sw
    }
}

kernel void kernel_vae_conv2d_small_oc(
        constant KArgsVaeConv2d & p [[buffer(0)]],
        device const half * wt [[buffer(1)]],
        device const half * xp [[buffer(2)]],
        device float * dst [[buffer(3)]],
        device const float * bias [[buffer(4)]],
        device const float * residual [[buffer(5)]],
        uint3 gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    // The 9 * IC taps of row oc are re-read by all 256 threads: stage them once per threadgroup.
    // Declared as float4 so the IC = 3 path below can read it 16 B at a time; 27 * 32 floats.
    constexpr int MAX_SW = 9 * 96;
    threadgroup float4 sw4[MAX_SW / 4];
    threadgroup float * sw = (threadgroup float *) sw4;

    if (p.IC == 3 && p.OC <= 128) {
        if (int(gid.z) != 0) return;
        const int ow3 = int(gid.x) * 256 + int(tid);
        const int oh3 = int(gid.y);
        if (ow3 >= p.OW || oh3 >= p.OH) return;
        vae_conv2d_ic3_all_oc<4>(p, wt, xp, dst, bias, residual, ow3, oh3, tid, sw, sw4);
        return;
    }

    const int PW = p.IW + p.pad_left + p.pad_right;
    const int PH = p.IH + p.pad_top + p.pad_bottom;
    const int ow = int(gid.x) * 256 + int(tid);
    const int oh = int(gid.y);
    const int oc = int(gid.z);
    if (oc >= p.OC) return;                      // uniform: no barrier taken before the return
    const int nw = 9 * p.IC;
    const bool staged = nw <= MAX_SW;
    if (staged) {
        for (int i = int(tid); i < nw; i += 256) {
            const int tap = i / p.IC;
            const int ic = i - tap * p.IC;
            sw[i] = float(wt[(ulong(tap) * p.OC + oc) * p.IC + ic]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (ow >= p.OW || oh >= p.OH) return;        // per-thread; no barrier follows
    const ulong oplane = ulong(p.OH) * p.OW;
    float acc = p.has_bias ? bias[oc] : 0.0f;
    if (staged) {
        FOR_UNROLL (int ky = 0; ky < 3; ++ky) {
            FOR_UNROLL (int kx = 0; kx < 3; ++kx) {
                const int tap = ky * 3 + kx;
                threadgroup const float * w_tap = sw + tap * p.IC;
                device const half * xp_tap = xp + ulong(oh * p.stride + ky) * PW + (ow * p.stride + kx);
                for (int ic = 0; ic < p.IC; ++ic) {
                    acc += float(xp_tap[ulong(ic) * PH * PW]) * w_tap[ic];
                }
            }
        }
    } else {
        FOR_UNROLL (int ky = 0; ky < 3; ++ky) {
            FOR_UNROLL (int kx = 0; kx < 3; ++kx) {
                const int tap = ky * 3 + kx;
                device const half * w_tap = wt + (ulong(tap) * p.OC + oc) * p.IC;
                device const half * xp_tap = xp + ulong(oh * p.stride + ky) * PW + (ow * p.stride + kx);
                for (int ic = 0; ic < p.IC; ++ic) {
                    acc += float(xp_tap[ulong(ic) * PH * PW]) * float(w_tap[ic]);
                }
            }
        }
    }
    const ulong out_idx = ulong(oc) * oplane + ulong(oh) * p.OW + ow;
    if (p.has_residual) acc += residual[out_idx];
    if (p.clamp_m1_p1) acc = clamp(acc, -1.0f, 1.0f);
    dst[out_idx] = acc;
}

// ---------------------------------------------------------------------------------------------
// 1x1 convolutions (conv_shortcut, post_quant_conv, to_qkv, proj): [OC][IC] F16 x [IC][N] F32 -> [OC][N] F32.
// ---------------------------------------------------------------------------------------------

template <short TM, short TN, short NSG>
kernel void kernel_vae_conv2d_1x1(
        constant KArgsVaeConv2d & p [[buffer(0)]],
        device const half * w [[buffer(1)]],         // [OC][IC] F16
        device const float * x [[buffer(2)]],        // [IC][N] F32
        device float * dst [[buffer(3)]],            // [OC][N] F32
        device const float * bias [[buffer(4)]],
        device const float * residual [[buffer(5)]],
        uint2 tg [[threadgroup_position_in_grid]]) {
    const int N = p.IH * p.IW;
    const int oc0 = int(tg.y) * TM;
    const int px0 = int(tg.x) * TN;
    const int tm = min(int(TM), p.OC - oc0);
    const int tn = min(int(TN), N - px0);

    auto ta = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *) w, dextents<int32_t, 2>(p.IC, p.OC));
    auto tb = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        (device float *) x, dextents<int32_t, 2>(N, p.IC), array<int32_t, 2>({1, N}));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, false, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto at = ta.slice(0, oc0);
    auto bt = tb.slice(px0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        vae_no_as<decltype(at)>, vae_no_as<decltype(bt)>, float>();
    FOR_UNROLL (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    op.run(at, bt, acc);

    auto res = op.template get_destination_cooperative_tensor<
        vae_no_as<decltype(at)>, vae_no_as<decltype(bt)>, float>();
    if (p.has_residual) {
        auto rt = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
            (device float *) residual + ulong(oc0) * N + px0, dextents<int32_t, 2>(tn, tm),
            array<int32_t, 2>({1, N}));
        res.load(rt);
    }
    FOR_UNROLL (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto coord = acc.get_multidimensional_index(i);
        const int oc = min(oc0 + int(coord[1]), p.OC - 1);
        float value = acc[i];
        if (p.has_bias) value += bias[oc];
        if (p.has_residual) value += res[i];
        if (p.clamp_m1_p1) value = clamp(value, -1.0f, 1.0f);
        acc[i] = value;
    }
    auto dt = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        dst + ulong(oc0) * N + px0, dextents<int32_t, 2>(tn, tm), array<int32_t, 2>({1, N}));
    acc.store(dt);
}

// Small 1x1 (e.g. post_quant_conv 16 -> 16): reads F16 [OC][IC] weights directly.
kernel void kernel_vae_conv2d_1x1_small(
        constant KArgsVaeConv2d & p [[buffer(0)]],
        device const half * w [[buffer(1)]],
        device const float * x [[buffer(2)]],
        device float * dst [[buffer(3)]],
        device const float * bias [[buffer(4)]],
        device const float * residual [[buffer(5)]],
        uint gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const int N = p.IH * p.IW;
    const int px = int(gid) * 256 + int(tid);
    if (px >= N) return;
    for (int oc = 0; oc < p.OC; ++oc) {
        float acc = p.has_bias ? bias[oc] : 0.0f;
        for (int ic = 0; ic < p.IC; ++ic) {
            acc += x[ulong(ic) * N + px] * float(w[ulong(oc) * p.IC + ic]);
        }
        if (p.has_residual) acc += residual[ulong(oc) * N + px];
        if (p.clamp_m1_p1) acc = clamp(acc, -1.0f, 1.0f);
        dst[ulong(oc) * N + px] = acc;
    }
}

// ---------------------------------------------------------------------------------------------
// 2x nearest-neighbour upsample with a one pixel zero border: [C][H][W] F32 -> [C][2H+2][2W+2] F16.
// ---------------------------------------------------------------------------------------------

// Coalesced 2D-grid 2x nearest upsample + 1px pad: grid (2H+2, C, 1), threads (256, 1, 1).
kernel void kernel_vae_upsample2x_pad_f16(
        constant KArgsVaeUpsample & p [[buffer(0)]],
        device const float * src [[buffer(1)]],
        device half * dst_pad [[buffer(2)]],
        uint2 gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const int UH = 2 * p.H;
    const int UW = 2 * p.W;
    const int PH = UH + 2;
    const int PW = UW + 2;
    const int py = int(gid.x);
    const int c = int(gid.y);
    const int oy = py - 1;
    const bool row_active = oy >= 0 && oy < UH;
    const ulong splane = ulong(p.H) * p.W;
    const ulong dplane = ulong(PH) * PW;
    device half * drow = dst_pad + ulong(c) * dplane + ulong(py) * PW;
    device const float * srow = src + ulong(c) * splane + ulong(max(oy, 0) >> 1) * p.W;
    for (int x = int(tid); x < PW; x += 256) {
        const int ox = x - 1;
        const bool active = row_active && ox >= 0 && ox < UW;
        drow[x] = active ? (half) srow[ox >> 1] : (half) 0.0f;
    }
}

// ---------------------------------------------------------------------------------------------
// Single head attention over the mid block: qkv [3][C][N] F32 -> [C][N] F32, C = 384.
//
// 32 queries x 64 keys per threadgroup on 4 simdgroups, online softmax.
//
// The tensor-unit destination fragment of a 32 x 64 tile gives one thread two query rows
// (q and q + 16) x 8 keys, and the 8 lanes that share a query span two simdgroups, so the row
// statistics cannot be reduced in registers; they are reduced by a second, independent thread
// assignment (this thread owns query tid / 4 and keys (tid % 4) + 4k, xor 1 / xor 2 inside the
// four lanes of a query). Compared with the previous version a key block now costs one score
// store, two reads and one P store instead of one store, two read-modify-writes and one store:
// the scaled score tile is never written back, and the score accumulators are not zeroed because
// the S matmul overwrites them. `tmp` reuses the P tile, so threadgroup memory drops from 16.3 KB
// to 8.3 KB per threadgroup, which doubles how many threadgroups an SM can keep resident.
// ---------------------------------------------------------------------------------------------

kernel void kernel_vae_mid_attn(
        constant KArgsVaeAttn & p [[buffer(0)]],
        device const float * qkv [[buffer(1)]],
        device float * dst [[buffer(2)]],
        uint gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TM = 32;    // queries per threadgroup
    constexpr int BK = 64;    // keys per block
    constexpr int DN = 64;    // head-dim chunk of one P*V matmul
    constexpr int NC = 6;     // C / DN for C = 384
    constexpr int ROWS_PER_THREAD = 4;   // 128 threads / TM rows

    const int C = p.C;
    const int N = p.N;
    const int m0 = int(gid) * TM;
    const int tm = min(TM, N - m0);

    threadgroup float sp[TM * BK];   // score tile, then P, then transposed O staging
    threadgroup float ml[2 * TM];
    threadgroup float fac[TM];

    if (int(tid) < 2 * TM) ml[tid] = (int(tid) < TM) ? -FLT_MAX / 2 : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong cplane = ulong(C) * N;
    using tf = tensor<device float, dextents<int32_t, 2>, tensor_inline>;
    using tg = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;
    auto tq = tf((device float *) qkv, dextents<int32_t, 2>(N, C), array<int32_t, 2>({1, N}));
    auto tk = tf((device float *) qkv + cplane, dextents<int32_t, 2>(N, C), array<int32_t, 2>({1, N}));
    auto tv = tf((device float *) qkv + 2 * cplane, dextents<int32_t, 2>(N, C), array<int32_t, 2>({1, N}));

    constexpr auto desc_s = matmul2d_descriptor(TM, BK, dynamic_length_v<int>, true, false, false,
                                                matmul2d_descriptor::mode::multiply);
    matmul2d<desc_s, execution_simdgroups<4>> op_s;
    constexpr auto desc_o = matmul2d_descriptor(TM, DN, BK, false, true, false,
                                                matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_o, execution_simdgroups<4>> op_o;

    auto tp = tg(sp, dextents<int32_t, 2>(BK, TM), array<int32_t, 2>({1, BK}));
    auto qs = tq.slice(m0, 0);
    auto sacc = op_s.template get_destination_cooperative_tensor<
        vae_no_as<decltype(qs)>, vae_no_as<decltype(tk)>, float>();
    auto oprobe = op_o.template get_destination_cooperative_tensor<
        vae_no_as<decltype(tp)>, vae_no_as<decltype(tv)>, float>();

    static_assert(TM * DN / 128 == 16, "per-thread PV accumulator size");
    float ov[NC][16];
    FOR_UNROLL (int dc = 0; dc < NC; ++dc) {
        FOR_UNROLL (int i = 0; i < 16; ++i) ov[dc][i] = 0.0f;
    }
    uchar rowmap[16];
    uchar colmap[16];
    FOR_UNROLL (uint16_t i = 0; i < oprobe.get_capacity(); ++i) {
        const auto coord = oprobe.get_multidimensional_index(i);
        rowmap[i] = uchar(coord[1]);
        colmap[i] = uchar(coord[0]);
    }
    const int row = int(tid) >> 2;
    const int slot = int(tid) & 3;
    const float scale_log2e = p.scale * M_LOG2E_F;

    for (int ic = 0; ic < N; ic += BK) {
        const int nk = min(BK, N - ic);
        auto ks = tk.slice(ic, 0);
        op_s.run(qs, ks, sacc);
        const int sn = min(BK, N - ic);
        auto stg = tg(sp, dextents<int32_t, 2>(sn, tm), array<int32_t, 2>({1, BK}));
        sacc.store(stg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // row max over this key block, straight from the stored score tile
        float mx = -FLT_MAX / 2;
        for (int j = slot; j < BK; j += ROWS_PER_THREAD) {
            if (j < nk) mx = max(mx, sp[row * BK + j] * scale_log2e);
        }
        mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
        mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
        const float m_old = ml[row];
        const float m_new = max(m_old, mx);
        const float factor = fast::exp2(m_old - m_new);
        float lsum = 0.0f;
        for (int j = slot; j < BK; j += ROWS_PER_THREAD) {
            const float pv = (j < nk) ? fast::exp2(sp[row * BK + j] * scale_log2e - m_new) : 0.0f;
            sp[row * BK + j] = pv;
            lsum += pv;
        }
        lsum += simd_shuffle_xor(lsum, ushort(1));
        lsum += simd_shuffle_xor(lsum, ushort(2));
        if (slot == 0) {
            ml[row] = m_new;
            ml[TM + row] = ml[TM + row] * factor + lsum;
            fac[row] = factor;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (int dc = 0; dc < NC; ++dc) {
            FOR_UNROLL (int i = 0; i < 16; ++i) ov[dc][i] *= fac[rowmap[i]];
        }
        for (int dc = 0; dc < NC; ++dc) {
            auto vt = tv.slice(ic, dc * DN);
            auto oc = op_o.template get_destination_cooperative_tensor<
                vae_no_as<decltype(tp)>, vae_no_as<decltype(vt)>, float>();
            FOR_UNROLL (uint16_t i = 0; i < oc.get_capacity(); ++i) {
                if (oc.is_valid_element(i)) oc[i] = ov[dc][i];
            }
            op_o.run(tp, vt, oc);
            FOR_UNROLL (uint16_t i = 0; i < oc.get_capacity(); ++i) {
                if (oc.is_valid_element(i)) ov[dc][i] = oc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // store O transposed back to [C][N] (coalesced over the token index); sp is free again
    for (int dc = 0; dc < NC; ++dc) {
        FOR_UNROLL (int i = 0; i < 16; ++i) {
            sp[int(rowmap[i]) * DN + int(colmap[i])] = ov[dc][i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int idx = int(tid); idx < tm * DN; idx += 128) {
            const int n = idx / DN;
            const int cd = idx - n * DN;
            const float l = ml[TM + n];
            const float inv = l > 0.0f ? 1.0f / l : 0.0f;
            dst[ulong(dc * DN + cd) * N + (m0 + n)] = sp[idx] * inv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------------------------
// Image pre/post-processing.
// ---------------------------------------------------------------------------------------------

static inline float bicubic_w(float x, float a) {
    x = fabs(x);
    if (x <= 1.0f) return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
    if (x < 2.0f) return (((x - 5.0f) * x + 8.0f) * x - 4.0f) * a;
    return 0.0f;
}

struct KArgsImageResize {
    int C;
    int HI;
    int WI;
    int HO;
    int WO;
    float a;            // -0.5 (PIL) or -0.75 (torch)
    int antialias;      // 1 = widen the support when minifying
    int pil_mode;       // 0 = torch (clamp taps, unit weight sum), 1 = PIL (clip range, renormalize)
};

struct KArgsGauss2d {
    int C;
    int th;
    int tw;
    int pad0;
    float var;
    float pad1;
};

struct KArgsTileAcc {
    int C;
    int H;
    int W;
    int th;
    int tw;
    int y0;
    int x0;
    int pad0;
};

struct KArgsTileNorm {
    int C;
    int H;
    int W;
    int pad0;
};

struct KArgsWavelet {
    int C;
    int H;
    int W;
    int pad0;
};

constant int kWaveletRadius = 15;
constant float kWaveletInv2Sigma2 = 1.0f / 50.0f;   // 1 / (2 * 5^2)

// [C][HI][WI] F32 -> [C][HO][WO] F32 bicubic resample (separable weights, up to 16 taps).
kernel void kernel_bicubic_resize_rgb(
        constant KArgsImageResize & p [[buffer(0)]],
        device const float * src [[buffer(1)]],
        device float * dst [[buffer(2)]],
        uint gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int MAXT = 16;
    const int oy = int(gid);

    // oy is uniform across the threadgroup: one lane per vertical tap fills the shared tap table,
    // so the 256 threads neither recompute bicubic_w 16 times each nor serialise on one lane.
    const float sy = float(p.HI) / float(p.HO);
    const float fsy = p.antialias ? max(sy, 1.0f) : 1.0f;
    const float cy = (float(oy) + 0.5f) * sy - 0.5f;
    const float sup_y = 2.0f * fsy;
    const int y0 = int(ceil(cy - sup_y));
    const int y1 = int(floor(cy + sup_y));
    const int nt = min(y1 - y0 + 1, MAXT);
    threadgroup int tg_yi[MAXT];
    threadgroup float tg_wy[MAXT];
    threadgroup float tg_inv_wsy = 1.0f;
    if (int(tid) < nt) {
        const int t = y0 + int(tid);
        if (p.pil_mode && (t < 0 || t >= p.HI)) {
            tg_wy[tid] = 0.0f;
            tg_yi[tid] = 0;
        } else {
            tg_yi[tid] = p.pil_mode ? t : clamp(t, 0, p.HI - 1);
            tg_wy[tid] = bicubic_w((float(t) - cy) / fsy, p.a);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) == 0) {
        float wsy = 0.0f;
        for (int i = 0; i < nt; ++i) wsy += tg_wy[i];
        tg_inv_wsy = (p.pil_mode && wsy != 0.0f) ? 1.0f / wsy : 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int yi[MAXT];
    float wy[MAXT];
    for (int i = 0; i < nt; ++i) {
        yi[i] = tg_yi[i];
        wy[i] = tg_wy[i];
    }
    const float inv_wsy = tg_inv_wsy;

    const float sx = float(p.WI) / float(p.WO);
    const float fsx = p.antialias ? max(sx, 1.0f) : 1.0f;
    const float sup_x = 2.0f * fsx;
    const ulong splane = ulong(p.HI) * p.WI;
    const ulong dplane = ulong(p.HO) * p.WO;

    for (int ox = int(tid); ox < p.WO; ox += 256) {
        const float cx = (float(ox) + 0.5f) * sx - 0.5f;
        const int x0 = int(ceil(cx - sup_x));
        const int x1 = int(floor(cx + sup_x));
        const int ntx = min(x1 - x0 + 1, MAXT);
        int xi[MAXT];
        float wx[MAXT];
        float wsx = 0.0f;
        for (int i = 0; i < ntx; ++i) {
            const int t = x0 + i;
            if (p.pil_mode) {
                if (t < 0 || t >= p.WI) {
                    wx[i] = 0.0f;
                    xi[i] = 0;
                    continue;
                }
                xi[i] = t;
            } else {
                xi[i] = clamp(t, 0, p.WI - 1);
            }
            wx[i] = bicubic_w((float(t) - cx) / fsx, p.a);
            wsx += wx[i];
        }
        const float inv_wsx = (p.pil_mode && wsx != 0.0f) ? 1.0f / wsx : 1.0f;
        for (int c = 0; c < p.C; ++c) {
            device const float * sp = src + ulong(c) * splane;
            float acc = 0.0f;
            for (int j = 0; j < nt; ++j) {
                if (wy[j] == 0.0f) continue;
                const float wj = wy[j] * inv_wsy;
                float rowacc = 0.0f;
                for (int i = 0; i < ntx; ++i) {
                    rowacc += wx[i] * sp[ulong(yi[j]) * p.WI + xi[i]];
                }
                acc += wj * rowacc;
            }
            dst[ulong(c) * dplane + ulong(oy) * p.WO + ox] = acc * inv_wsx;
        }
    }
}

// [C][th][tw] Gaussian blend mask (var = 0.01, as tiled_vae._gaussian_weights).
kernel void kernel_gaussian_weights_2d(
        constant KArgsGauss2d & p [[buffer(0)]],
        device float * dst [[buffer(1)]],
        uint gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const int y = int(gid);
    const float mid_y = (float(p.th) - 1.0f) * 0.5f;
    const float mid_x = (float(p.tw) - 1.0f) * 0.5f;
    const float dy = (float(y) - mid_y) / float(p.th);
    const float wy = exp(-(dy * dy) / (2.0f * p.var));
    for (int x = int(tid); x < p.tw; x += 256) {
        const float dx = (float(x) - mid_x) / float(p.tw);
        const float w = wy * exp(-(dx * dx) / (2.0f * p.var));
        for (int c = 0; c < p.C; ++c) {
            dst[ulong(c) * p.th * p.tw + ulong(y) * p.tw + x] = w;
        }
    }
}

// acc += tile * g_weight; wacc += g_weight
kernel void kernel_tile_accumulate(
        constant KArgsTileAcc & p [[buffer(0)]],
        device const float * tile [[buffer(1)]],
        device const float * gw [[buffer(2)]],
        device float * acc [[buffer(3)]],
        device float * wacc [[buffer(4)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const int c = int(tgpig.x);
    const int y = int(tgpig.y);
    const ulong tplane = ulong(p.th) * p.tw;
    const ulong plane = ulong(p.H) * p.W;
    device const float * trow = tile + ulong(c) * tplane + ulong(y) * p.tw;
    device float * arow = acc + ulong(c) * plane + ulong(p.y0 + y) * p.W + p.x0;
    device const float * grow = gw + ulong(c) * tplane + ulong(y) * p.tw;
    device float * wrow = wacc + ulong(p.y0 + y) * p.W + p.x0;
    for (int x = int(tid); x < p.tw; x += 128) {
        const float w = grow[x];
        arow[x] += trow[x] * w;
        if (c == 0) wrow[x] += w;
    }
}

kernel void kernel_tile_normalize(
        constant KArgsTileNorm & p [[buffer(0)]],
        device const float * acc [[buffer(1)]],
        device const float * wacc [[buffer(2)]],
        device float * dst [[buffer(3)]],
        uint gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const ulong plane = ulong(p.H) * p.W;
    device const float * arow = acc + ulong(int(gid)) * plane;
    device float * drow = dst + ulong(int(gid)) * plane;
    for (uint i = uint(tid); i < uint(plane); i += 256) {
        const float w = wacc[i];
        drow[i] = w > 0.0f ? arow[i] / w : 0.0f;
    }
}

static inline int reflect101(int i, int n) {
    if (n == 1) return 0;
    const int period = 2 * (n - 1);
    int j = i % period;
    if (j < 0) j += period;
    return j < n ? j : period - j;
}

// Horizontal separable Gaussian (sigma = 5, radius 15, reflect boundary) of both images.
kernel void kernel_wavelet_blur_h(
        constant KArgsWavelet & p [[buffer(0)]],
        device const float * target_rgb [[buffer(1)]],
        device const float * source_rgb [[buffer(2)]],
        device float * tmp_target [[buffer(3)]],
        device float * tmp_source [[buffer(4)]],
        uint gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int R = kWaveletRadius;
    threadgroup float wts[2 * R + 1];
    threadgroup float wsum_tg = 0.0f;
    if (int(tid) < 2 * R + 1) {
        const float d = float(int(tid) - R);
        wts[tid] = exp(-d * d * kWaveletInv2Sigma2);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) == 0) {
        float s = 0.0f;
        for (int i = 0; i < 2 * R + 1; ++i) s += wts[i];
        wsum_tg = 1.0f / s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float norm = wsum_tg;

    float wl[2 * R + 1];
    FOR_UNROLL (int i = 0; i < 2 * R + 1; ++i) wl[i] = wts[i];

    // One threadgroup per row.  Stage a 256-wide column chunk plus its 2*R reflect-101 halo of
    // both images per channel, so each of the 31 taps is a threadgroup read instead of a
    // reflect101 + global load.
    constexpr int CHUNK = 256;
    constexpr int STAGE = CHUNK + 2 * R;
    threadgroup float s_t[STAGE];
    threadgroup float s_s[STAGE];

    const int y = int(gid);
    const ulong plane = ulong(p.H) * p.W;
    const ulong off = ulong(y) * p.W;
    for (int x0 = 0; x0 < p.W; x0 += CHUNK) {
        const int x = x0 + int(tid);
        for (int c = 0; c < p.C; ++c) {
            const ulong cplane = ulong(c) * plane + off;
            for (int i = int(tid); i < STAGE; i += CHUNK) {
                const ulong idx = cplane + ulong(reflect101(x0 - R + i, p.W));
                s_t[i] = target_rgb[idx];
                s_s[i] = source_rgb[idx];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (x < p.W) {
                float at_ = 0.0f;
                float as_ = 0.0f;
                const int col = int(tid) + R;
                FOR_UNROLL (int k = -R; k <= R; ++k) {
                    const float w = wl[k + R];
                    at_ += w * s_t[col + k];
                    as_ += w * s_s[col + k];
                }
                const ulong o = cplane + ulong(x);
                tmp_target[o] = at_ * norm;
                tmp_source[o] = as_ * norm;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Vertical Gaussian of both blurred images, wavelet combine, F32 and interleaved RGBA8 outputs.
kernel void kernel_wavelet_blur_v_combine(
        constant KArgsWavelet & p [[buffer(0)]],
        device const float * tmp_target [[buffer(1)]],
        device const float * tmp_source [[buffer(2)]],
        device const float * target_rgb [[buffer(3)]],
        device float * out_rgb_f32 [[buffer(4)]],
        device uchar4 * out_rgba_u8 [[buffer(5)]],
        uint gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int R = kWaveletRadius;
    threadgroup float wts[2 * R + 1];
    threadgroup float wsum_tg = 0.0f;
    if (int(tid) < 2 * R + 1) {
        const float d = float(int(tid) - R);
        wts[tid] = exp(-d * d * kWaveletInv2Sigma2);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) == 0) {
        float s = 0.0f;
        for (int i = 0; i < 2 * R + 1; ++i) s += wts[i];
        wsum_tg = 1.0f / s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float norm = wsum_tg;

    float wl[2 * R + 1];
    FOR_UNROLL (int i = 0; i < 2 * R + 1; ++i) wl[i] = wts[i];

    // The vertical taps depend only on the row: resolve the reflect-101 source rows once, then
    // run the 31-tap filter fully unrolled over both images.
    const int y = int(gid);
    const ulong plane = ulong(p.H) * p.W;
    const ulong W = ulong(p.W);
    int yr[2 * R + 1];
    FOR_UNROLL (int k = -R; k <= R; ++k) yr[k + R] = reflect101(y + k, p.H);
    const int nc = min(p.C, 3);
    for (int x = int(tid); x < p.W; x += 256) {
        uchar4 px = uchar4(0, 0, 0, 255);
        for (int c = 0; c < nc; ++c) {
            const ulong cbase = ulong(c) * plane + ulong(x);
            float at_ = 0.0f;
            float as_ = 0.0f;
            FOR_UNROLL (int k = -R; k <= R; ++k) {
                const ulong idx = cbase + ulong(yr[k + R]) * W;
                const float w = wl[k + R];
                at_ += w * tmp_target[idx];
                as_ += w * tmp_source[idx];
            }
            const float target_low = at_ * norm;
            const float source_low = as_ * norm;
            const ulong o = ulong(c) * plane + ulong(y) * p.W + x;
            const float res = clamp(source_low + (target_rgb[o] - target_low), 0.0f, 1.0f);
            out_rgb_f32[o] = res;
            px[c] = uchar(rint(res * 255.0f));
        }
        out_rgba_u8[ulong(y) * p.W + x] = px;
    }
}

// ---------------------------------------------------------------------------------------------
// Explicit instantiations (templates only emit symbols through host_name declarations).
// ---------------------------------------------------------------------------------------------

#define VAE_CONV3X3_INST(NAME, TM, TN, NK, NSG)                                                   \
template [[host_name(NAME)]] kernel void kernel_vae_conv2d_tensor_3x3<TM, TN, NK, NSG>(            \
    constant KArgsVaeConv2d &, device const half *, device const half *, device float *,           \
    device const float *, device const float *, uint3);

VAE_CONV3X3_INST("kernel_vae_conv2d_tensor_3x3_128x64",    128, 64, 32, 4)
VAE_CONV3X3_INST("kernel_vae_conv2d_tensor_3x3_96x64",      96, 64, 32, 4)
VAE_CONV3X3_INST("kernel_vae_conv2d_tensor_3x3_16x64",      16, 64, 32, 4)
VAE_CONV3X3_INST("kernel_vae_conv2d_tensor_3x3_96x64_k16",  96, 64, 16, 4)

// Crop a 2D tile [C][th][tw] from [C][H][W] at (y0, x0) on GPU: grid (C, th, 1), threads (128, 1, 1).
kernel void kernel_crop_2d_f32(
        constant KArgsTileAcc & p [[buffer(0)]],
        device const float * src [[buffer(1)]],
        device float * dst_tile [[buffer(2)]],
        uint2 gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const int c = int(gid.x);
    const int y = int(gid.y);
    device const float * srow = src + (ulong(c) * p.H + (p.y0 + y)) * p.W + p.x0;
    device float * drow = dst_tile + (ulong(c) * p.th + y) * p.tw;
    for (int x = int(tid); x < p.tw; x += 128) {
        drow[x] = srow[x];
    }
}

template [[host_name("kernel_vae_conv2d_1x1_64x64")]] kernel void kernel_vae_conv2d_1x1<64, 64, 4>(
    constant KArgsVaeConv2d &, device const half *, device const float *, device float *,
    device const float *, device const float *, uint2);
