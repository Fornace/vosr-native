// vae_ops.metal - Qwen-Image 2D VAE (RMSNorm2D, 3x3/1x1 convs, mid attention, 2x upsample) plus
// the image pre/post-processing kernels (bicubic resize, Gaussian tile blending, wavelet fix).
//
// Activations of the conv path are F16 planes padded with zeros on all sides so a stride-1 or
// stride-2 3x3 convolution becomes KH*KW shifted views on the Metal 4 tensor units; accumulation
// and the inter-layer planes are channel last too.
//
// Two layouts, both channel last:
//
//   `xp`, the padded F16 conv input: [PH][PW][IC] for the stride-1 path, [4][SH][SW][IC] for the
//   polyphase stride-2 path.  Both of the 3x3 tensor conv's operands are then stride-1 along
//   their contraction axis (weight rows are [IC] contiguous and so is a pixel), which is the
//   layout the B operand of `matmul2d` wants with `transpose_right = true`; the planar
//   [IC][PH][PW] plane it replaced walked one page (PH*PW*2 bytes) per K step.
//
//   the inter-layer planes `cur`, `nxt`, `tmp`, `skip` (src/vae.cpp): [H][W][C].  Every writer of
//   `xp` is then a contiguous vector copy out of one pixel's C channels (no threadgroup transpose
//   and no barrier), the 1x1 convs (to_qkv, proj, conv_shortcut, post_quant_conv) contract along
//   stride 1 instead of one IC page per step, and the 3x3 tensor convs store and read their
//   residual along stride 1 of the output channel axis instead of stepping one plane per channel.
//   The element type of those planes is a template parameter (`ACT`, half or float).
//
// Only the tile boundary stays planar: `s.in`, written by kernel_crop_2d_f32, and `s.out`, read by
// kernel_tile_accumulate.  The encoder conv_in reads `s.in` through the zero-pad kernel below and
// both conv_out kernels write `s.out` planar, so nothing outside the tile loop moved.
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
    int w_row;       // weight row stride in elements, 0 = IC (see src/vosr_model.h)
    int apply_relu;  // relu between the residual add and the store
    float out_scale; // affine epilogue, 0 disables it
    float out_shift;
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

struct KArgsVaeAttn {
    int C;       // 384
    int N;       // H*W tokens
    float scale; // rsqrt(C)
    int pad0;
};

// Store epilogue shared by the conv kernels: residual add (done by the caller), ReLU, then the
// optional affine and clamp.  LightTAE's mem-blocks fuse their activation here, and its last conv
// maps [0,1] to [-1,1] through out_scale / out_shift.
static inline float vae_conv_epilogue(constant KArgsVaeConv2d & p, float v) {
    if (p.apply_relu) v = max(v, 0.0f);
    if (p.out_scale != 0.0f) v = v * p.out_scale + p.out_shift;
    if (p.clamp_m1_p1) v = clamp(v, -1.0f, 1.0f);
    return v;
}

// ---------------------------------------------------------------------------------------------
// RMSNorm2D (+ SiLU) with zero padding:  F.normalize(x, dim=1, eps=1e-12) * sqrt(C) * gamma
// ---------------------------------------------------------------------------------------------

static inline float vae_rms_scale(float ss, int C) {
    const float ms = ss / float(C);
    return 1.0f / max(sqrt(ms), 1e-12f / sqrt(float(C)));
}

// RMSNorm2D (+ SiLU) + zero padding, channel-last in and out: one simdgroup per output pixel
// (grid (ceil(PW / 8), PH, 1)), lane = channel.  The 32 lanes hold 32 channels of that pixel, so
// the source read is one contiguous 32 x ACT word per step (128 B at ACT = float, 64 B at half)
// and the whole C of the pixel stays in registers (`vals[12]` at C = 384) between the norm pass
// and the scale/SiLU pass, with no threadgroup memory and no barrier.  DT is the destination
// element type: `half` for the F16 conv plane, ACT for the un-padded mid-block attention input.
// PADDED selects the zero-padded F16 destination of the conv input plane; at PADDED = 0 the pad
// offsets are zero and the same body is the plain in-place RMSNorm, and the flag also keeps the
// two instantiations of a half-width plane distinct.
template <typename ACT, typename DT, int CT, int PADDED>
kernel void kernel_vae_rmsnorm_act(
        constant KArgsVaeNormPad & p [[buffer(0)]],
        device const ACT * src [[buffer(1)]],
        device const float * gamma [[buffer(2)]],
        device DT * dst [[buffer(3)]],
        uint2 gid [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const int PW = p.W + p.pad_left + p.pad_right;
    const int x = int(gid.x) * 8 + int(sg);
    if (x >= PW) return;                 // whole simdgroup: no divergent collective below
    const int py = int(gid.y);
    const int y = py - p.pad_top;
    const int sx = x - p.pad_left;
    device DT * drow = dst + (ulong(py) * PW + ulong(x)) * ulong(CT);
    if (PADDED != 0 && (y < 0 || y >= p.H || sx < 0 || sx >= p.W)) {
        for (int c = int(lane); c < CT; c += 32) drow[c] = (DT) 0.0f;
        return;
    }
    device const ACT * srow = src + (ulong(y) * p.W + ulong(sx)) * ulong(CT);
    float vals[CT / 32];
    float ss = 0.0f;
    FOR_UNROLL (int i = 0; i < CT / 32; ++i) {
        const float v = float(srow[(i << 5) + int(lane)]);
        vals[i] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    const float scale = vae_rms_scale(ss, CT);
    FOR_UNROLL (int i = 0; i < CT / 32; ++i) {
        const int c = (i << 5) + int(lane);
        float v = vals[i] * scale * gamma[c];
        if (p.apply_silu) v = v / (1.0f + exp(-v));
        drow[c] = (DT) v;
    }
}

// Four-channel word of one channel-last pixel, converted to the F16 store word.
static inline half4 vae_pix4(const device float * p) {
    return half4(*((const device float4 *) p));
}
static inline half4 vae_pix4(const device half * p) {
    return *((const device half4 *) p);
}

// Zero padding F32 -> F16 for the encoder's conv_in (C = 3 rgb, planar source `s.in`).  One thread
// per output pixel, which is one contiguous C-word store; at C = 3 the alternative does not pay
// for itself.
// Grid: (ceil(PW / 256), PH, 1), threads (256, 1, 1).
kernel void kernel_vae_pad_f16(
        constant KArgsVaeNormPad & p [[buffer(0)]],
        device const float * src [[buffer(1)]],
        device const float * gamma [[buffer(2)]],
        device half * dst_pad [[buffer(3)]],
        uint2 gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const int PW = p.W + p.pad_left + p.pad_right;
    const int py = int(gid.y);
    const int x = int(gid.x) * 256 + int(tid);
    if (x >= PW) return;
    const int y = py - p.pad_top;
    const int sx = x - p.pad_left;
    device half * drow = dst_pad + (ulong(py) * PW + ulong(x)) * p.C;
    if (y < 0 || y >= p.H || sx < 0 || sx >= p.W) {
        for (int c = 0; c < p.C; ++c) drow[c] = (half) 0.0f;
        return;
    }
    const ulong splane = ulong(p.H) * p.W;
    device const float * scol = src + ulong(y) * p.W + sx;
    for (int c = 0; c < p.C; ++c) drow[c] = (half) scol[ulong(c) * splane];
}

// Same zero pad from a channel-last source: the decoder's conv_in (C = 16 latents).
// Grid: (ceil(PW / 256), PH, 1), threads (256, 1, 1).
template <typename ACT, int CT>
kernel void kernel_vae_pad_f16_cl(
        constant KArgsVaeNormPad & p [[buffer(0)]],
        device const ACT * src [[buffer(1)]],
        device const float * gamma [[buffer(2)]],
        device half * dst_pad [[buffer(3)]],
        uint2 gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const int PW = p.W + p.pad_left + p.pad_right;
    const int py = int(gid.y);
    const int x = int(gid.x) * 256 + int(tid);
    if (x >= PW) return;
    const int y = py - p.pad_top;
    const int sx = x - p.pad_left;
    device half * drow = dst_pad + (ulong(py) * PW + ulong(x)) * ulong(CT);
    if (y < 0 || y >= p.H || sx < 0 || sx >= p.W) {
        for (int c = 0; c < CT; ++c) drow[c] = (half) 0.0f;
        return;
    }
    device const ACT * srow = src + (ulong(y) * p.W + ulong(sx)) * ulong(CT);
    for (int c = 0; c < CT; ++c) drow[c] = (half) float(srow[c]);
}

// ---------------------------------------------------------------------------------------------
// The other two `xp` writers, both from a channel-last source and both a pure pixel gather: one
// thread per output 4-channel word, so the source read is one float4/half4 per lane and the F16
// store one half4 per lane, fully coalesced on both sides and with no threadgroup memory.  Both
// kernels run at the DRAM bandwidth of the traffic they move (changes-vae-channel-last.md).
//
// Polyphase stride-2 zero pad -> [4][SH][SW][C], SH = (H >> 1) + 1, SW = (W >> 1) + 1.  The grid
// row index is ry * 4 + poly, so the four phases of one source row are dispatched next to each
// other and share their source cache lines.  Grid (ceil(SW * C/4 / 256), SH * 4, 1).
template <typename ACT, int CT>
kernel void kernel_vae_poly2_cl(
        constant KArgsVaeNormPad & p [[buffer(0)]],
        device const ACT * src [[buffer(1)]],
        device const float * gamma [[buffer(2)]],
        device half * dst [[buffer(3)]],
        uint2 gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int NV = CT / 4;                 // 4-channel words per pixel
    const int SH = (p.H >> 1) + 1;
    const int SW = (p.W >> 1) + 1;
    const int ry = int(gid.y) >> 2;
    const int poly = int(gid.y) & 3;
    const int v = int(gid.x) * 256 + int(tid);
    if (v >= SW * NV) return;
    const int x = v / NV;
    const int cv = v - x * NV;
    device half * drow = dst + (((ulong(poly) * SH + ulong(ry)) * SW + ulong(x)) * CT) + cv * 4;
    const int sy = 2 * ry + (poly >> 1);
    const int sx = 2 * x + (poly & 1);
    half4 hv = half4(0.0h);
    if (sy < p.H && sx < p.W) {
        hv = vae_pix4(src + ((ulong(sy) * p.W + ulong(sx)) * CT) + cv * 4);
    }
    *((device half4 *) drow) = hv;
}

// 2x nearest upsample with a one pixel zero border -> [2H+2][2W+2][C].  Grid
// (ceil((2W+2) * C/4 / 256), 2H+2, 1).
template <typename ACT, int CT>
kernel void kernel_vae_up2x_cl(
        constant KArgsVaeNormPad & p [[buffer(0)]],
        device const ACT * src [[buffer(1)]],
        device const float * gamma [[buffer(2)]],
        device half * dst [[buffer(3)]],
        uint2 gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int NV = CT / 4;
    const int PW = 2 * p.W + 2;
    const int row = int(gid.y);
    const int v = int(gid.x) * 256 + int(tid);
    if (v >= PW * NV) return;
    const int x = v / NV;
    const int cv = v - x * NV;
    device half * drow = dst + (((ulong(row) * PW + ulong(x)) * CT) + cv * 4);
    const int oy = row - 1;
    const int ox = x - 1;
    half4 hv = half4(0.0h);
    if (oy >= 0 && oy < 2 * p.H && ox >= 0 && ox < 2 * p.W) {
        hv = vae_pix4(src + (((ulong(oy >> 1) * p.W + ulong(ox >> 1)) * CT) + cv * 4));
    }
    *((device half4 *) drow) = hv;
}

// ---------------------------------------------------------------------------------------------
// 3x3 (any KH/KW, stride 1 or 2) convolution on the tensor units.
//   wt:  tap-major F16 [KH*KW][OC][IC]   (see kernel_vae_conv2d_weights_3x3)
//   xp:  zero padded F16 [PH][PW][IC]  (polyphase [4][SH][SW][IC] for stride 2)
//   dst: F32 [OC][OH][OW]
// Both operands are declared [IC][n] with stride (1, IC), i.e. stride-1 along the contraction
// axis, so A is an untransposed (M, K) operand and B a transposed (N, K) one.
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

// Grid: (tpr * OH, ceil(OC / TM), 1), threads (128, 1, 1).
//
// The threadgroup grid is *not* remapped onto cache-friendly (spatial tile, output-channel block)
// super tiles: Metal dispatches tgpig.x fastest, so every spatial tile of block 0 runs before block
// 1, which re-reads the whole xp plane ceil(OC / TM) times.  Measured, that costs nothing on this
// GPU (see shaders/changes.md): the kernel is tensor-unit bound, not input-reuse bound.
//
// DCL selects the destination and residual layout: 1 = channel-last [OH][OW][OC] (every inter-layer
// conv), 0 = planar [OC][OH][OW] (the two conv_out kernels, whose output the tile accumulator
// consumes in planes).  The store is per element either way, rather than through `acc.store`, so
// that the same body serves both layouts and both element widths; the element count is the same
// and the store is a small fraction of a kernel that runs at the tensor-unit ceiling.
template <short TM, short TN, short NK, short NSG, typename AT, int DCL>
kernel void kernel_vae_conv2d_tensor_3x3(
        constant KArgsVaeConv2d & p [[buffer(0)]],
        device const half * wt [[buffer(1)]],
        device const half * xp [[buffer(2)]],
        device AT * dst [[buffer(3)]],
        device const float * bias [[buffer(4)]],
        device const AT * residual [[buffer(5)]],
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    const int PW = p.IW + p.pad_left + p.pad_right;
    const int tpr = (p.OW + TN - 1) / TN;
    const int oh = int(tgpig.x) / tpr;
    const int ow0 = (int(tgpig.x) - oh * tpr) * TN;
    const int oc0 = int(tgpig.y) * TM;
    const int tm = min(int(TM), p.OC - oc0);
    const int tn = min(int(TN), p.OW - ow0);
    const ulong oplane = ulong(p.OH) * p.OW;
    const int wrow = p.w_row != 0 ? p.w_row : p.IC;

    constexpr auto desc = matmul2d_descriptor(TM, TN, NK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    using thalf = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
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
            auto ta = thalf((device half *) wt + (ulong(tap) * p.OC + oc0) * ulong(wrow),
                            dextents<int32_t, 2>(p.IC, tm), array<int32_t, 2>({1, wrow}));
            const int poly = (ky & 1) * 2 + (kx & 1);
            const int sy = ky >> 1;
            const int sx = kx >> 1;
            const ulong base = (p.stride == 2)
                ? ulong(poly) * poly_stride + (ulong(oh + sy) * SW + ulong(ow0 + sx)) * p.IC
                : (ulong(oh * p.stride + ky) * PW + ulong(ow0 * p.stride + kx)) * p.IC;
            auto tb = thalf((device half *) xp + base, dextents<int32_t, 2>(p.IC, tn),
                            array<int32_t, 2>({1, p.IC}));
            for (int k0 = 0; k0 < p.IC; k0 += NK) {
                auto tak = ta.slice(k0, 0);
                auto tbk = tb.slice(k0, 0);
                op.run(tak, tbk, acc);
            }
        }
    }

    FOR_UNROLL (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto coord = acc.get_multidimensional_index(i);
        const int oc = oc0 + int(coord[1]);
        const int ow = ow0 + int(coord[0]);
        if (oc >= p.OC || ow >= p.OW) continue;
        const ulong idx = DCL ? (ulong(oh) * p.OW + ulong(ow)) * ulong(p.OC) + ulong(oc)
                              : ulong(oc) * oplane + ulong(oh) * p.OW + ulong(ow);
        float value = acc[i];
        if (p.has_bias) value += bias[oc];
        if (p.has_residual) value += float(residual[idx]);
        dst[idx] = (AT) vae_conv_epilogue(p, value);
    }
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
template <short OCC, typename AT, int DCL>
static inline void vae_conv2d_ic3_all_oc(
        constant KArgsVaeConv2d & p, device const half * wt, device const half * xp,
        device AT * dst, device const float * bias, device const AT * residual,
        int ow, int oh, bool active, ushort tid, threadgroup float * sw,
        threadgroup float4 * sw4) {
    constexpr int OCC4 = OCC / 4;
    const int PW = p.IW + p.pad_left + p.pad_right;
    const ulong oplane = ulong(p.OH) * p.OW;
    // channel-last: the three input channels of a pixel are one 6 B word
    device const half * rb = xp + ((ulong(oh * p.stride) * PW + ulong(ow * p.stride)) * 3);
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
                device const half * s = rb + (ulong(ky) * PW + kx) * 3;
                const float h[3] = {float(s[0]), float(s[1]), float(s[2])};
                const int t0 = (ky * 3 + kx) * 3;
                FOR_UNROLL (int ic = 0; ic < 3; ++ic) {
                    FOR_UNROLL (int k = 0; k < OCC4; ++k) {
                        const float4 w4 = sw4[(t0 + ic) * OCC4 + k];
                        acc[k * 4 + 0] += h[ic] * w4.x;
                        acc[k * 4 + 1] += h[ic] * w4.y;
                        acc[k * 4 + 2] += h[ic] * w4.z;
                        acc[k * 4 + 3] += h[ic] * w4.w;
                    }
                }
            }
        FOR_UNROLL (int j = 0; j < OCC; ++j) {
            const int oc = oc0 + j;
            if (!active || oc >= p.OC) continue;
            const ulong idx = DCL ? (pix * ulong(p.OC) + ulong(oc))
                                  : (ulong(oc) * oplane + pix);
            float v = acc[j];
            if (p.has_residual) v += float(residual[idx]);
            dst[idx] = (AT) vae_conv_epilogue(p, v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);   // before the next chunk re-stages sw
    }
}

// OC = 3 and IC a multiple of 32 (decoder.conv_out, 96 -> 3): the launch gives one threadgroup per
// output channel, so the three groups each re-read the whole IC x PH x PW input plane (150 MB for
// 96 x 514 x 514 at 512x512, three times the input) to produce one plane each.  All 9 * 3 * IC
// taps fit in threadgroup memory, so one thread holds all three output channels and reads every
// input sample once.  The chunk is 32 input channels: 9 taps * 3 channels * 32 = 864 floats, the
// whole existing sw buffer.
template <int CH, typename AT>
static inline void vae_conv2d_oc3_all_ic(
        constant KArgsVaeConv2d & p, device const half * wt, device const half * xp,
        device AT * dst, device const float * bias, device const AT * residual,
        int ow, int oh, bool active, ushort tid, threadgroup float * sw) {
    constexpr int NCH = 9 * 3 * CH;             // [tap][oc][ic chunk]
    const int PW = p.IW + p.pad_left + p.pad_right;
    const ulong oplane = ulong(p.OH) * p.OW;
    device const half * base =
        xp + ((ulong(oh * p.stride) * PW + ulong(ow * p.stride)) * p.IC);
    float acc[3];
    FOR_UNROLL (int j = 0; j < 3; ++j) acc[j] = p.has_bias ? bias[j] : 0.0f;
    for (int ic0 = 0; ic0 < p.IC; ic0 += CH) {
        for (int i = int(tid); i < NCH; i += 256) {
            const int t = i / (3 * CH);
            const int r = i - t * (3 * CH);
            const int oc = r / CH;
            const int ic = ic0 + (r - oc * CH);
            sw[i] = (ic < p.IC) ? float(wt[(ulong(t) * p.OC + oc) * p.IC + ic]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (int ky = 0; ky < 3; ++ky)
            FOR_UNROLL (int kx = 0; kx < 3; ++kx) {
                const int t = ky * 3 + kx;
                device const half * s = base + (ulong(ky) * PW + kx) * p.IC + ic0;
                FOR_UNROLL (int cc = 0; cc < CH; ++cc) {
                    const float v = float(s[cc]);
                    const int wb = t * 3 * CH + cc;
                    FOR_UNROLL (int j = 0; j < 3; ++j) acc[j] += v * sw[wb + j * CH];
                }
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);   // before the next chunk re-stages sw
    }
    if (!active) return;
    const ulong pix = ulong(oh) * p.OW + ow;
    FOR_UNROLL (int j = 0; j < 3; ++j) {
        const ulong idx = ulong(j) * oplane + pix;
        float v = acc[j];
        if (p.has_residual) v += float(residual[idx]);
        dst[idx] = (AT) vae_conv_epilogue(p, v);
    }
}

template <typename AT, int DCL>
kernel void kernel_vae_conv2d_small_oc(
        constant KArgsVaeConv2d & p [[buffer(0)]],
        device const half * wt [[buffer(1)]],
        device const half * xp [[buffer(2)]],
        device AT * dst [[buffer(3)]],
        device const float * bias [[buffer(4)]],
        device const AT * residual [[buffer(5)]],
        uint3 gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    // The 9 * IC taps of row oc are re-read by all 256 threads: stage them once per threadgroup.
    // Declared as float4 so the IC = 3 path below can read it 16 B at a time; 27 * 32 floats.
    constexpr int MAX_SW = 9 * 96;
    threadgroup float4 sw4[MAX_SW / 4];
    threadgroup float * sw = (threadgroup float *) sw4;

    // Both fast paths take threadgroup barriers, so a thread past the last column cannot return
    // early: it runs with a clamped address and only skips its stores.
    if (DCL == 1 && p.IC == 3 && p.OC <= 128) {
        if (int(gid.z) != 0) return;
        const int ow3 = int(gid.x) * 256 + int(tid);
        const int oh3 = int(gid.y);
        const bool act = ow3 < p.OW && oh3 < p.OH;
        vae_conv2d_ic3_all_oc<4, AT, DCL>(p, wt, xp, dst, bias, residual, min(ow3, p.OW - 1),
                                          min(oh3, p.OH - 1), act, tid, sw, sw4);
        return;
    }
    if (DCL == 0 && p.OC == 3 && (p.IC & 31) == 0) {
        if (int(gid.z) != 0) return;
        const int ow3 = int(gid.x) * 256 + int(tid);
        const int oh3 = int(gid.y);
        const bool act = ow3 < p.OW && oh3 < p.OH;
        vae_conv2d_oc3_all_ic<32, AT>(p, wt, xp, dst, bias, residual, min(ow3, p.OW - 1),
                                      min(oh3, p.OH - 1), act, tid, sw);
        return;
    }

    const int PW = p.IW + p.pad_left + p.pad_right;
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
                device const half * xp_tap =
                    xp + ((ulong(oh * p.stride + ky) * PW + ulong(ow * p.stride + kx)) * p.IC);
                for (int ic = 0; ic < p.IC; ++ic) acc += float(xp_tap[ic]) * w_tap[ic];
            }
        }
    } else {
        FOR_UNROLL (int ky = 0; ky < 3; ++ky) {
            FOR_UNROLL (int kx = 0; kx < 3; ++kx) {
                const int tap = ky * 3 + kx;
                device const half * w_tap = wt + (ulong(tap) * p.OC + oc) * p.IC;
                device const half * xp_tap =
                    xp + ((ulong(oh * p.stride + ky) * PW + ulong(ow * p.stride + kx)) * p.IC);
                for (int ic = 0; ic < p.IC; ++ic) acc += float(xp_tap[ic]) * float(w_tap[ic]);
            }
        }
    }
    const ulong out_idx = DCL ? (ulong(oh) * p.OW + ulong(ow)) * ulong(p.OC) + ulong(oc)
                              : ulong(oc) * oplane + ulong(oh) * p.OW + ow;
    if (p.has_residual) acc += float(residual[out_idx]);
    dst[out_idx] = vae_conv_epilogue(p, acc);
}

// ---------------------------------------------------------------------------------------------
// 1x1 convolutions (conv_shortcut, post_quant_conv, to_qkv, proj):
//   [OC][IC] F16 weights x [N][IC] channel-last XT activations -> [N][OC] channel-last DT result.
//
// The contraction axis is IC, which is stride 1 in the channel-last activation, so the B operand is
// declared [IC][N] with strides (1, IC) and `transpose_right = true` - the same shape the 3x3 conv
// reads.  It used to be [N][IC] with strides (1, N), i.e. one 256 KB page per K step at 512x512,
// and ran at 4 TMAC/s.  XT/DT are template parameters: the F16 x F16 form is the full-rate tensor
// unit mode, the F16 x F32 form the mixed one, and DCL = 2 writes the attention's [3][N][C] F16
// planes straight from `to_qkv` (no separate transpose kernel).
// DCL: 0 planar [OC][N] DT, 1 channel-last [N][OC] DT, 2 channel-last [N][OC] F16.
// ---------------------------------------------------------------------------------------------
template <typename XT, typename DT, int DCL, short TM, short TN, short NSG>
kernel void kernel_vae_conv2d_1x1(
        constant KArgsVaeConv2d & p [[buffer(0)]],
        device const half * w [[buffer(1)]],         // [OC][IC] F16
        device const XT * x [[buffer(2)]],           // DCL ? [N][IC] : [IC][N]
        device DT * dst [[buffer(3)]],               // DCL ? [N][OC] : [OC][N]
        device const float * bias [[buffer(4)]],
        device const DT * residual [[buffer(5)]],
        uint2 tg [[threadgroup_position_in_grid]]) {
    const int N = p.IH * p.IW;
    const int oc0 = int(tg.y) * TM;
    const int px0 = int(tg.x) * TN;

    auto ta = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *) w, dextents<int32_t, 2>(p.IC, p.OC));
    auto tb = DCL != 0 ? tensor<device XT, dextents<int32_t, 2>, tensor_inline>(
                        (device XT *) x, dextents<int32_t, 2>(p.IC, N),
                        array<int32_t, 2>({1, p.IC}))
                  : tensor<device XT, dextents<int32_t, 2>, tensor_inline>(
                        (device XT *) x, dextents<int32_t, 2>(N, p.IC),
                        array<int32_t, 2>({1, N}));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, DCL != 0, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto at = ta.slice(0, oc0);
    // the B operand's token axis is dim1 in the channel-last form (dim0 is the contraction axis)
    auto bt = DCL != 0 ? tb.slice(0, px0) : tb.slice(px0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        vae_no_as<decltype(at)>, vae_no_as<decltype(bt)>, float>();
    FOR_UNROLL (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    op.run(at, bt, acc);

    FOR_UNROLL (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto coord = acc.get_multidimensional_index(i);
        const int oc = oc0 + int(coord[1]);
        const int px = px0 + int(coord[0]);
        if (oc >= p.OC || px >= N) continue;
        const ulong idx = DCL != 0 ? (ulong(px) * p.OC + ulong(oc)) : (ulong(oc) * N + ulong(px));
        float value = acc[i];
        if (p.has_bias) value += bias[oc];
        if (p.has_residual) value += float(residual[idx]);
        if (p.clamp_m1_p1) value = clamp(value, -1.0f, 1.0f);
        dst[idx] = (DT) value;   // DT is half exactly when DCL == 2
    }
}

// Small 1x1 (post_quant_conv 16 -> 16): F16 [OC][IC] weights, planar F32 source `s.in`, channel-last
// destination.  One thread per pixel; the source is read once per output channel from L1.
template <typename DT>
kernel void kernel_vae_conv2d_1x1_small_cl(
        constant KArgsVaeConv2d & p [[buffer(0)]],
        device const half * w [[buffer(1)]],
        device const float * x [[buffer(2)]],
        device DT * dst [[buffer(3)]],
        device const float * bias [[buffer(4)]],
        device const DT * residual [[buffer(5)]],
        uint gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const int N = p.IH * p.IW;
    const int px = int(gid) * 256 + int(tid);
    if (px >= N) return;
    device const float * col = x + px;
    device DT * dcol = dst + ulong(px) * p.OC;
    for (int oc = 0; oc < p.OC; ++oc) {
        float acc = p.has_bias ? bias[oc] : 0.0f;
        for (int ic = 0; ic < p.IC; ++ic) {
            acc += col[ulong(ic) * N] * float(w[ulong(oc) * p.IC + ic]);
        }
        if (p.has_residual) acc += float(residual[ulong(px) * p.OC + oc]);
        if (p.clamp_m1_p1) acc = clamp(acc, -1.0f, 1.0f);
        dcol[oc] = (DT) acc;
    }
}

// ---------------------------------------------------------------------------------------------
// LightTAE (taew2_1_v2, Apache-2.0) stages that are not plain 3x3 / 1x1 convolutions.
//
// The tiny autoencoder is a TAEHV: its mem-blocks carry a temporal memory and its decoder grows
// time as well as space.  VOSR runs it at T = 1, where the whole temporal structure collapses into
// the plan verified bit-exactly against PyTorch in FP32 (max abs diff 0.0):
//
//   * a mem-block at T = 1 has a zero past plane, so conv.0 reads the first half of its packed
//     input-channel rows (`p.w_row` = 2 n_in, `p.IC` = n_in);
//   * the encoder's first TPool pools two identical frames, so its two time taps are folded into
//     one 64 -> 64 matrix at pack time;
//   * the decoder's TGrow blocks duplicate a frame into two, each through its own half of the 1x1
//     matrix, and the last one only needs the frame that survives `frames_to_trim = 3`.
//
// The two frames the decoder does carry at 1/2 resolution are two separate planes; a mem-block's
// frame 1 reads cat([current, past]) as one 2 C channel plane (`kernel_lt_catpad`).
//
// Every kernel here works on a 4-channel word per thread, so its source read and its store are
// contiguous: the inter-layer planes are channel last, exactly like the Qwen path's.
// ---------------------------------------------------------------------------------------------

static inline float4 lt_ld4(device const half * p) { return float4(*((device const half4 *) p)); }
static inline float4 lt_ld4(device const float * p) { return *((device const float4 *) p); }
static inline void lt_st4(device half * p, float4 v) { *((device half4 *) p) = half4(v); }
static inline void lt_st4(device float * p, float4 v) { *((device float4 *) p) = v; }

// Zero pad [H][W][CT] ACT -> [PH][PW][CT] F16.  Grid (ceil(PW * CT/4 / 256), PH, 1).
template <typename ACT, int CT>
kernel void kernel_lt_pad(
        constant KArgsVaeNormPad & p [[buffer(0)]],
        device const ACT * src [[buffer(1)]],
        device const float * aux [[buffer(2)]],
        device half * dst [[buffer(3)]],
        uint2 gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int NV = CT / 4;
    const int PW = p.W + p.pad_left + p.pad_right;
    const int py = int(gid.y);
    const int v = int(gid.x) * 256 + int(tid);
    if (v >= PW * NV) return;
    const int x = v / NV;
    const int cv = v - x * NV;
    const int y = py - p.pad_top;
    const int sx = x - p.pad_left;
    device half * drow = dst + ((ulong(py) * PW + ulong(x)) * CT) + cv * 4;
    if (y < 0 || y >= p.H || sx < 0 || sx >= p.W) {
        *((device half4 *) drow) = half4(0.0h);
        return;
    }
    const float4 s4 = lt_ld4(src + ((ulong(y) * p.W + ulong(sx)) * CT) + cv * 4);
    *((device half4 *) drow) = half4(s4);
}

// 2x nearest upsample of a plane, no border: [H][W][CT] -> [2H][2W][CT].
// Grid (ceil(2W * CT/4 / 256), 2H, 1).  The decoder upsamples first and runs its TGrow 1x1
// convolution on the bigger plane, so this one must not pad.
template <typename ACT, int CT>
kernel void kernel_lt_up2x(
        constant KArgsVaeNormPad & p [[buffer(0)]],
        device const ACT * src [[buffer(1)]],
        device const float * aux [[buffer(2)]],
        device ACT * dst [[buffer(3)]],
        uint2 gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int NV = CT / 4;
    const int PW = 2 * p.W;
    const int v = int(gid.x) * 256 + int(tid);
    if (v >= PW * NV) return;
    const int x = v / NV;
    const int cv = v - x * NV;
    const int row = int(gid.y);
    const float4 s4 = lt_ld4(src + ((ulong(row >> 1) * p.W + ulong(x >> 1)) * CT) + cv * 4);
    lt_st4(dst + ((ulong(row) * PW + ulong(x)) * CT) + cv * 4, s4);
}

// Two planes side by side along the channel axis: [H][W][CT] x 2 -> [H][W][2CT] ACT.  This is what
// a TPool over two live frames multiplies (encoder.7): one 1x1 convolution of 2 C -> C instead of
// two dispatches and an accumulator.  Grid (ceil(W * CT/4 / 256), H, 1).
template <typename ACT, int CT>
kernel void kernel_lt_cat(
        constant KArgsVaeNormPad & p [[buffer(0)]],
        device const ACT * a [[buffer(1)]],
        device const ACT * b [[buffer(2)]],
        device ACT * dst [[buffer(3)]],
        uint2 gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int NV = CT / 4;
    const int v = int(gid.x) * 256 + int(tid);
    if (v >= p.W * NV) return;
    const int x = v / NV;
    const int cv = v - x * NV;
    const ulong px = ulong(int(gid.y)) * p.W + ulong(x);
    const ulong toff = px * ulong(2 * CT) + cv * 4;
    lt_st4(dst + toff, lt_ld4(a + px * ulong(CT) + cv * 4));
    lt_st4(dst + toff + CT, lt_ld4(b + px * ulong(CT) + cv * 4));
}

// cat + zero pad, into the F16 conv-input plane: [H][W][CT] x 2 -> [PH][PW][2CT] F16, pixel =
// [current | past].  A mem-block frame 1 at T = 2 is the only reader (both the encoder's blocks 4..6
// and the decoder's 15..17); frame 0 has a zero past plane and uses kernel_lt_pad with p.w_row.
// Grid (ceil(PW * CT/4 / 256), PH, 1).
template <typename ACT, int CT>
kernel void kernel_lt_catpad(
        constant KArgsVaeNormPad & p [[buffer(0)]],
        device const ACT * cur [[buffer(1)]],
        device const ACT * past [[buffer(2)]],
        device half * dst [[buffer(3)]],
        uint2 gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int NV = CT / 4;
    const int PW = p.W + p.pad_left + p.pad_right;
    const int py = int(gid.y);
    const int v = int(gid.x) * 256 + int(tid);
    if (v >= PW * NV) return;
    const int x = v / NV;
    const int cv = v - x * NV;
    const int y = py - p.pad_top;
    const int sx = x - p.pad_left;
    device half * drow = dst + ((ulong(py) * PW + ulong(x)) * (2 * CT)) + cv * 4;
    if (y < 0 || y >= p.H || sx < 0 || sx >= p.W) {
        *((device half4 *) drow) = half4(0.0h);
        *((device half4 *) (drow + CT)) = half4(0.0h);
        return;
    }
    const ulong soff = (ulong(y) * p.W + ulong(sx)) * CT + cv * 4;
    *((device half4 *) drow) = half4(lt_ld4(cur + soff));
    *((device half4 *) (drow + CT)) = half4(lt_ld4(past + soff));
}

// Stride-2 zero-pad gather with the convolution's symmetric padding: the phase plane poly holds
// source (2 ry - 1 + (poly >> 1), 2 x - 1 + (poly & 1)), so reading phase (ky & 1) * 2 + (kx & 1)
// at (oh + (ky >> 1), ow + (kx >> 1)) is the tap (2 oh + ky - 1, 2 ow + kx - 1) that a torch
// `Conv2d(padding = 1, stride = 2)` reads.  The Qwen path's kernel_vae_poly2_cl has no -1 there
// because its downsampler pads on the bottom right only.  Layout [4][SH][SW][CT] F16 with
// SH = (H >> 1) + 1.  Grid (ceil(SW * CT/4 / 256), SH * 4, 1).
template <typename ACT, int CT>
kernel void kernel_lt_poly2(
        constant KArgsVaeNormPad & p [[buffer(0)]],
        device const ACT * src [[buffer(1)]],
        device const float * aux [[buffer(2)]],
        device half * dst [[buffer(3)]],
        uint2 gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int NV = CT / 4;
    const int SH = (p.H >> 1) + 1;
    const int SW = (p.W >> 1) + 1;
    const int ry = int(gid.y) >> 2;
    const int poly = int(gid.y) & 3;
    const int v = int(gid.x) * 256 + int(tid);
    if (v >= SW * NV) return;
    const int x = v / NV;
    const int cv = v - x * NV;
    device half * drow = dst + (((ulong(poly) * SH + ulong(ry)) * SW + ulong(x)) * CT) + cv * 4;
    const int sy = 2 * ry - 1 + (poly >> 1);
    const int sx = 2 * x - 1 + (poly & 1);
    if (sy < 0 || sy >= p.H || sx < 0 || sx >= p.W) {
        *((device half4 *) drow) = half4(0.0h);
        return;
    }
    const float4 s4 = lt_ld4(src + ((ulong(sy) * p.W + ulong(sx)) * CT) + cv * 4);
    *((device half4 *) drow) = half4(s4);
}

// Decoder input: planar F32 latents [CT][H][W] -> z * std + mean -> tanh(z / 3) * 3 ->
// padded F16 [PH][PW][CT], with the Wan 2.1 latent statistics read straight from the checkpoint.
// Grid (ceil(PW * CT/4 / 256), PH, 1).
template <int CT>
kernel void kernel_lt_dec_in(
        constant KArgsVaeNormPad & p [[buffer(0)]],
        device const float * src [[buffer(1)]],
        device const float * mean [[buffer(2)]],
        device const float * std [[buffer(3)]],
        device half * dst [[buffer(4)]],
        uint2 gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int NV = CT / 4;
    const int PW = p.W + p.pad_left + p.pad_right;
    const int py = int(gid.y);
    const int v = int(gid.x) * 256 + int(tid);
    if (v >= PW * NV) return;
    const int x = v / NV;
    const int cv = v - x * NV;
    const int y = py - p.pad_top;
    const int sx = x - p.pad_left;
    device half * drow = dst + ((ulong(py) * PW + ulong(x)) * CT) + cv * 4;
    if (y < 0 || y >= p.H || sx < 0 || sx >= p.W) {
        *((device half4 *) drow) = half4(0.0h);
        return;
    }
    const float4 m4 = *((device const float4 *) (mean + cv * 4));
    const float4 s4 = *((device const float4 *) (std + cv * 4));
    const ulong splane = ulong(p.H) * p.W;
    const float4 raw = float4(src[(ulong(cv * 4 + 0) * splane) + ulong(y) * p.W + ulong(sx)],
                              src[(ulong(cv * 4 + 1) * splane) + ulong(y) * p.W + ulong(sx)],
                              src[(ulong(cv * 4 + 2) * splane) + ulong(y) * p.W + ulong(sx)],
                              src[(ulong(cv * 4 + 3) * splane) + ulong(y) * p.W + ulong(sx)]);
    const float4 z = raw * s4 + m4;
    *((device half4 *) drow) = half4(tanh(z / 3.0f) * 3.0f);
}

// Encoder input: planar F32 rgb [CT][H][W] in [-1,1] -> clamp((x + 1) / 2, 0, 1) ->
// padded F16 [PH][PW][CT].  Grid (ceil(PW / 256), PH, 1), one thread per pixel.
template <int CT>
kernel void kernel_lt_enc_in(
        constant KArgsVaeNormPad & p [[buffer(0)]],
        device const float * src [[buffer(1)]],
        device const float * aux [[buffer(2)]],
        device half * dst [[buffer(3)]],
        uint2 gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const int PW = p.W + p.pad_left + p.pad_right;
    const int py = int(gid.y);
    const int x = int(gid.x) * 256 + int(tid);
    if (x >= PW) return;
    const int y = py - p.pad_top;
    const int sx = x - p.pad_left;
    device half * drow = dst + (ulong(py) * PW + ulong(x)) * CT;
    if (y < 0 || y >= p.H || sx < 0 || sx >= p.W) {
        for (int c = 0; c < CT; ++c) drow[c] = 0.0h;
        return;
    }
    const ulong splane = ulong(p.H) * p.W;
    const ulong o = ulong(y) * p.W + ulong(sx);
    for (int c = 0; c < CT; ++c) {
        const float v = clamp((src[ulong(c) * splane + o] + 1.0f) * 0.5f, 0.0f, 1.0f);
        drow[c] = (half) v;
    }
}

// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// Single head attention over the mid block: F16 qkv [3][N][C] -> channel-last [N][C] DT, C = 384.
//
// 32 queries x BK keys per threadgroup on 8 simdgroups (256 threads), online softmax.  The thread
// count is 256, not 128, because the per-thread PV accumulator is the register budget that limits
// this kernel: 6 channel chunks x TM*DN/threads floats is 96 registers at 128 threads and 48 at
// 256, and the 256 thread launch is 1.09x (N = 4096) to 1.5x (N = 1024) faster and bit identical.
// Halving the threadgroup footprint instead (an F16 score tile, 12.4 -> 4.4 KB) is 4% *slower*,
// and so is a 2x larger query tile that halves the K/V re-read traffic (measurements: changes-*.md).
//
// BK is 128: the per key block cost (one F32 score staging, three threadgroup barriers, the
// 384-wide PV rescale and six accumulator passes through the cooperative tensor) is what this
// kernel pays for its register budget, so a wider key block amortizes it.  128 is the widest that
// keeps `sp` F32 and `sph` F16 inside the 32 KB threadgroup limit (16 + 8 KB); measured 1.47x over
// BK = 64 on 32 x 4096 and bit identical to it up to the exponent offset of the online softmax.
//
// The grid is (ceil(N/32), ATTN_SPLIT, 1): the threadgroups of one query tile divide its key blocks
// evenly, each sweeping its own range with its own running max and sum and writing the *unscaled*
// F32 partial, and kernel_vae_mid_attn_merge folds them with the FP32 log-sum-exp weights.
//
// The qkv planes are [N][C] F16, written straight by the three to_qkv dispatches (`proj`, `to_qkv`
// in src/vae.cpp), so the channel axis is the contraction axis of both matmuls and is contiguous:
// Q * K^T reads A and B stride-1 along K and P * V reads V stride-1 along its K.  The previous
// [C][N] F32 layout walked a 16 KB page stride per channel on the K and V operand of every tensor
// load and ran the tensor units at 13.9 TF/s; half operands with a contiguous K are the shape
// kernel_flash_attn_nax_d64 measures 46 TF/s in.
//
// The destination fragment of the 32 x 64 score tile gives one thread two rows eight apart and 8 of
// the 64 keys (dumped for thread 0: rows {0, 8} x keys {0..3, 32..35}), so a register row reduction
// would take xor 1/2/16 shuffles.  It is not taken here: the statistics use a second, independent
// thread assignment (this thread owns query tid / 4 and keys (tid % 4) + 4k, xor 1 / xor 2 inside
// the four lanes of a query), which costs one F32 score store plus two reads per key block but
// keeps the reduction independent of the fragment layout.  Per key block P is written once as F16
// (`sph`) for the tensor op, and the row sum accumulates the same rounded F16 values that P * V
// multiplies, so numerator and denominator agree; the score accumulators are not zeroed because
// the S matmul uses mode::multiply.  `sp` is reused for the transposed O staging at the end.
// Shapes of the mid-block attention.  32 queries per threadgroup, 8 simdgroups, split-KV across
// ATTN_SPLIT threadgroups per query tile.  ATTN_BK = 128 is the widest key block that keeps the F32
// score staging (16 KB) and the F16 P tile (8 KB) inside the 32 KB threadgroup limit; the split
// raises the threadgroup count from 128 to 1024 on a 64x64 latent tile, which is what this kernel
// needs because it is latency bound (barriers and dependent tensor ops), not throughput bound: 128
// threadgroups of 256 threads already saturate the machine at one threadgroup per core slot, and
// more of them overlap the stalls instead of queueing.  See docs/OPTIMIZATIONS.md section 6.
enum : int {
    ATTN_TM = 32,     // queries per threadgroup
    ATTN_BK = 128,    // keys per online-softmax block
    ATTN_SPLIT = 8,   // threadgroups per query tile
};

template <typename DT>
kernel void kernel_vae_mid_attn_impl(
        constant KArgsVaeAttn & p [[buffer(0)]],
        device const half * qkv [[buffer(1)]],
        device float * part [[buffer(2)]],   // [ATTN_SPLIT][N][C] unscaled F32 partial O
        device float * logs [[buffer(3)]],   // [2][ATTN_SPLIT][N] running max, then sum
        uint3 gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TM = 32;    // queries per threadgroup
    constexpr int DN = 64;    // head-dim chunk of one P*V matmul
    constexpr int NC = 6;     // C / DN for C = 384
    constexpr int NSLOT = 8;  // 8 threads (256 / TM) share a query, 8 keys each
    constexpr int NACC = TM * DN / 256;

    constexpr int BK = ATTN_BK;
    const int C = p.C;
    const int N = p.N;
    const int m0 = int(gid.x) * TM;
    const int split = int(gid.y);
    const int nblk = (N + BK - 1) / BK;
    const int nbk = (nblk + ATTN_SPLIT - 1) / ATTN_SPLIT;
    const int ib0 = split * nbk;
    const int ib1 = min(nblk, ib0 + nbk);
    const int tm = min(TM, N - m0);

    threadgroup float sp[TM * BK];     // F32 score tile, then the transposed O staging
    threadgroup half sph[TM * BK];     // F16 P tile for the P * V tensor op
    threadgroup float ml[2 * TM];
    threadgroup float fac[TM];

    if (int(tid) < 2 * TM) ml[tid] = (int(tid) < TM) ? -FLT_MAX / 2 : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong cplane = ulong(C) * ulong(N);
    using th = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    using tgf = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;
    using tgh = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    // A matrix operand is row major, so its stride-1 axis is K when it is not transposed and M
    // when it is; a B operand is stride-1 along N untransposed and along K transposed.  A [N][C]
    // plane keeps the channel axis (K of both matmuls) contiguous, so Q and K are "token rows of
    // channels": Q is a plain (M, K) A and K is a transposed (N, K) B, while V (the N axis of
    // P * V is the channel axis) is a plain (K, N) B.  The tensor dim0 is the descriptor's second
    // index, so all three are dims (C, N) strides (1, C) and only the descriptor flag differs.
    auto tq = th((device half *) qkv, dextents<int32_t, 2>(C, N), array<int32_t, 2>({1, C}));
    auto tk = th((device half *) qkv + cplane, dextents<int32_t, 2>(C, N),
                 array<int32_t, 2>({1, C}));
    auto tv = th((device half *) qkv + 2 * cplane, dextents<int32_t, 2>(C, N),
                 array<int32_t, 2>({1, C}));

    constexpr auto desc_s = matmul2d_descriptor(TM, BK, dynamic_length_v<int>, false, true, false,
                                                matmul2d_descriptor::mode::multiply);
    matmul2d<desc_s, execution_simdgroups<8>> op_s;
    constexpr auto desc_o = matmul2d_descriptor(TM, DN, BK, false, false, false,
                                                matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_o, execution_simdgroups<8>> op_o;

    auto tp = tgh(sph, dextents<int32_t, 2>(BK, TM), array<int32_t, 2>({1, BK}));
    auto qs = tq.slice(0, m0);
    auto sacc = op_s.template get_destination_cooperative_tensor<th, th, float>();
    auto oprobe = op_o.template get_destination_cooperative_tensor<tgh, th, float>();

    static_assert(NACC == 8, "per-thread PV accumulator size");
    float ov[NC][NACC];
    FOR_UNROLL (int dc = 0; dc < NC; ++dc) {
        FOR_UNROLL (int i = 0; i < NACC; ++i) ov[dc][i] = 0.0f;
    }
    uchar rowmap[NACC];
    uchar colmap[NACC];
    FOR_UNROLL (uint16_t i = 0; i < oprobe.get_capacity(); ++i) {
        const auto coord = oprobe.get_multidimensional_index(i);
        rowmap[i] = uchar(coord[1]);
        colmap[i] = uchar(coord[0]);
    }
    const int row = int(tid) >> 3;
    const int slot = int(tid) & 7;
    const float scale_log2e = p.scale * M_LOG2E_F;

    for (int ib = ib0; ib < ib1; ++ib) {
        const int ic = ib * BK;
        const int nk = min(BK, N - ic);
        auto ks = tk.slice(0, ic);
        op_s.run(qs, ks, sacc);
        auto stg = tgf(sp, dextents<int32_t, 2>(nk, tm), array<int32_t, 2>({1, BK}));
        sacc.store(stg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // row max over this key block, straight from the stored score tile
        float mx = -FLT_MAX / 2;
        for (int j = slot; j < BK; j += NSLOT) {
            if (j < nk) mx = max(mx, sp[row * BK + j] * scale_log2e);
        }
        mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
        mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
        mx = max(mx, simd_shuffle_xor(mx, ushort(4)));
        const float m_old = ml[row];
        const float m_new = max(m_old, mx);
        const float factor = fast::exp2(m_old - m_new);
        float lsum = 0.0f;
        for (int j = slot; j < BK; j += NSLOT) {
            const float pv = (j < nk) ? fast::exp2(sp[row * BK + j] * scale_log2e - m_new) : 0.0f;
            const half ph = (half) pv;
            sph[row * BK + j] = ph;
            lsum += float(ph);
        }
        lsum += simd_shuffle_xor(lsum, ushort(1));
        lsum += simd_shuffle_xor(lsum, ushort(2));
        lsum += simd_shuffle_xor(lsum, ushort(4));
        if (slot == 0) {
            ml[row] = m_new;
            ml[TM + row] = ml[TM + row] * factor + lsum;
            fac[row] = factor;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (int dc = 0; dc < NC; ++dc) {
            FOR_UNROLL (int i = 0; i < NACC; ++i) ov[dc][i] *= fac[rowmap[i]];
        }
        for (int dc = 0; dc < NC; ++dc) {
            auto vt = tv.slice(dc * DN, ic);
            auto oc = op_o.template get_destination_cooperative_tensor<tgh, th, float>();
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

    // store the unscaled partial O channel last, [N][C] within this split's plane, so consecutive
    // threads write consecutive channels of one token (the planar [C][N] store here stepped a whole
    // token plane per element); sp is free again
    device float * part_base = part + ulong(split) * ulong(N) * ulong(C);
    for (int dc = 0; dc < NC; ++dc) {
        FOR_UNROLL (int i = 0; i < NACC; ++i) {
            sp[int(rowmap[i]) * DN + int(colmap[i])] = ov[dc][i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int idx = int(tid); idx < tm * DN; idx += 256) {
            const int n = idx / DN;
            const int cd = idx - n * DN;
            part_base[ulong(m0 + n) * ulong(C) + ulong(dc * DN + cd)] = sp[idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (int(tid) < 2 * TM) {
        const int r = int(tid) - (int(tid) < TM ? 0 : TM);
        if (m0 + r < N) {
            logs[ulong(tid < TM ? 0 : 1) * ulong(ATTN_SPLIT) * ulong(N) +
                 ulong(split) * ulong(N) + ulong(m0 + r)] = ml[tid];
        }
    }
}

// Merge `ns` split-KV partials: O = sum_s part[s] * exp2(m_s - M) / sum_s l_s * exp2(m_s - M),
// which is exact in F32 (the partials are unscaled sums and the weights are the log-sum-exp form of
// the online softmax).  Grid (ceil(N/32), 1, 1), 256 threads: one threadgroup per 32 query rows
// computes the S weights and the denominator of its rows once, then folds 32 x C elements.
template <typename DT, int NS>
kernel void kernel_vae_mid_attn_merge(
        constant KArgsVaeAttn & p [[buffer(0)]],
        device const float * part [[buffer(1)]],
        device const float * logs [[buffer(2)]],
        device DT * dst [[buffer(3)]],
        uint gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TM = 32;
    const int C = p.C;
    const int N = p.N;
    const int m0 = int(gid) * TM;
    const int tm = min(TM, N - m0);

    threadgroup float wgt[TM * NS];   // exp2(m_s - M) per (row, split)
    threadgroup float invl[TM];

    if (int(tid) < TM) {
        float m = -FLT_MAX / 2;
        FOR_UNROLL (int s = 0; s < NS; ++s) {
            m = max(m, logs[ulong(s) * ulong(N) + ulong(m0 + int(tid))]);
        }
        invl[tid] = m;   // running max of the row, replaced by 1/L after the weights
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < TM * NS) {
        const int r = int(tid) / NS;
        const int s = int(tid) - r * NS;
        wgt[int(tid)] = fast::exp2(logs[ulong(s) * ulong(N) + ulong(m0 + r)] - invl[r]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < TM) {
        float l = 0.0f;
        FOR_UNROLL (int s = 0; s < NS; ++s) {
            l += wgt[int(tid) * NS + s] *
                 logs[ulong(NS + s) * ulong(N) + ulong(m0 + int(tid))];
        }
        invl[tid] = l > 0.0f ? 1.0f / l : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong plane = ulong(N) * ulong(C);
    for (int idx = int(tid); idx < tm * C; idx += 256) {
        const int n = idx / C;
        const int c = idx - n * C;
        float acc = 0.0f;
        FOR_UNROLL (int s = 0; s < NS; ++s) {
            acc += part[ulong(s) * plane + ulong(m0 + n) * ulong(C) + ulong(c)] * wgt[n * NS + s];
        }
        dst[ulong(m0 + n) * ulong(C) + ulong(c)] = (DT) (acc * invl[n]);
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

// Band (strip) wavelet: `H` and `plane` are the *whole canvas*, so reflect101 in y and the
// per-channel plane stride are those of the full image while only [y0, y0+ny) rows are produced
// and only [y0-R, y0+ny+R) blurred rows are staged. `tmp` is [C][tmp_rows][W].
struct KArgsWaveletBand {
    int C;
    int H;         // canvas height (reflect101 in y)
    int W;         // canvas width
    int plane;     // canvas plane stride = H * W
    int tmp_rows;  // rows in the staged blurred buffer
    int tmp_y0;    // canvas row of tmp row 0
    int y0;        // first canvas row this dispatch produces
    int ny;        // rows produced by this dispatch
    int dst_w;     // destination raster width (the cropped output)
    int dst_h;     // destination raster height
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
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint3 tgpg [[threadgroups_per_grid]],
        uint3 tptg [[threads_per_threadgroup]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const ulong plane = ulong(p.H) * ulong(p.W);
    // Chunked grid (threadgroups_per_grid.y == C > 1): one threadgroup covers tptg.x consecutive
    // pixels of channel tgpig.y, so the whole canvas is in flight instead of C threadgroups of
    // 256 threads walking 17 M pixels one at a time (measured 0.371 -> 0.009 ms at 512x512 and
    // 32.892 -> 0.887 ms on the 4K 5056x3392 canvas).  The single-channel grid that dit.cpp
    // launches ((C, 1, 1)) keeps the original plane walk.
    if (tgpg.y > 1) {
        const ulong i = ulong(tgpig.x) * ulong(tptg.x) + ulong(tid);
        if (i >= plane) return;
        const ulong off = ulong(tgpig.y) * plane + i;
        const float w = wacc[i];
        dst[off] = w > 0.0f ? acc[off] / w : 0.0f;
        return;
    }
    device const float * arow = acc + ulong(tgpig.x) * plane;
    device float * drow = dst + ulong(tgpig.x) * plane;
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

// [C][H][W] F32 -> [C][Hp][Wp] F32 reflect-101 pad (right and bottom only, the padding the
// tiled VAE encoder needs to reach a multiple of 8).  The restoration keeps its working image on
// the GPU, so the pad that used to be a host copy is one dispatch.
struct KArgsReflectPad {
    int C;
    int H;
    int W;
    int Hp;
    int Wp;
};

kernel void kernel_reflect_pad_f32(
        constant KArgsReflectPad & p [[buffer(0)]],
        device const float * src [[buffer(1)]],
        device float * dst [[buffer(2)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const int x = int(tgpig.x) * 256 + int(tid);
    const int y = int(tgpig.y);
    const int c = int(tgpig.z);
    if (x >= p.Wp || y >= p.Hp) return;
    const ulong splane = ulong(p.H) * ulong(p.W);
    const ulong srow = ulong(y < p.H ? y : reflect101(y, p.H)) * ulong(p.W);
    const int sx = x < p.W ? x : reflect101(x, p.W);
    dst[ulong(c) * ulong(p.Hp) * ulong(p.Wp) + ulong(y) * ulong(p.Wp) + ulong(x)] =
        src[ulong(c) * splane + srow + ulong(sx)];
}

// out[i] = src[i] * scale + bias, the [0,1] working image -> the [-1,1] range the encoder and
// DINOv2 consume.  Both stay on the GPU: the encoder crops tiles straight out of the buffer and
// the previous host copy plus vDSP pass cost 6.4 GB at 16K.
struct KArgsScaleBias {
    long n;
    float scale;
    float bias;
    int pad0;
};

kernel void kernel_scale_bias_f32(
        constant KArgsScaleBias & p [[buffer(0)]],
        device const float * src [[buffer(1)]],
        device float * dst [[buffer(2)]],
        uint gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const long i = long(gid) * 256 + long(tid);
    if (i < p.n) dst[i] = src[i] * p.scale + p.bias;
}

// Which grid row of the staged band one threadgroup covers, and the canvas row it reads.
static inline bool wavelet_band_row(constant KArgsWaveletBand & p, uint gid, int * tmp_row,
                                   int * canvas_row) {
    const int r = int(gid);
    if (r >= p.ny) return false;
    const int y = p.y0 + r;
    // Only rows inside the canvas and inside the staged window are produced.
    if (y < 0 || y >= p.H) return false;
    *canvas_row = y;
    *tmp_row = r;
    return true;
}

// Horizontal separable Gaussian (sigma = 5, radius 15, reflect boundary) of both images.
kernel void kernel_wavelet_blur_h_band(
        constant KArgsWaveletBand & p [[buffer(0)]],
        device const uchar * target_u8 [[buffer(1)]],
        device const float * source_rgb [[buffer(2)]],
        device float * tmp_target [[buffer(3)]],
        device float * tmp_source [[buffer(4)]],
        device const float * grid_lut [[buffer(5)]],
        uint gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    int trow = 0, y = 0;
    if (!wavelet_band_row(p, gid, &trow, &y)) return;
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

    const ulong plane = ulong(p.plane);
    const ulong off = ulong(y) * p.W;
    const ulong tplane = ulong(p.tmp_rows) * p.W;
    for (int x0 = 0; x0 < p.W; x0 += CHUNK) {
        const int x = x0 + int(tid);
        for (int c = 0; c < p.C; ++c) {
            const ulong cplane = ulong(c) * plane + off;
            for (int i = int(tid); i < STAGE; i += CHUNK) {
                const ulong col = ulong(reflect101(x0 - R + i, p.W));
                // the decoded target is the quantised 8 bit grid; grid_lut[k] is the host's exact
                // float32 k/255, so this is the same float the previous f32 grid held.
                s_t[i] = grid_lut[target_u8[cplane + col]];
                s_s[i] = source_rgb[cplane + col];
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
                const ulong o = ulong(c) * tplane + ulong(trow) * p.W + ulong(x);
                tmp_target[o] = at_ * norm;
                tmp_source[o] = as_ * norm;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Vertical Gaussian of both blurred images, wavelet combine of the quantised u8 grid against the
// source low pass, written straight out as interleaved RGB8.
kernel void kernel_wavelet_blur_v_combine_band(
        constant KArgsWaveletBand & p [[buffer(0)]],
        device const float * tmp_target [[buffer(1)]],
        device const float * tmp_source [[buffer(2)]],
        device const uchar * target_u8 [[buffer(3)]],
        device const float * grid_lut [[buffer(4)]],
        device uchar * out_rgb_u8 [[buffer(5)]],
        uint gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    int trow = 0, y = 0;
    if (!wavelet_band_row(p, gid, &trow, &y)) return;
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
    // run the 31-tap filter fully unrolled over both images. `yr` is a canvas row; the staged
    // band starts at y0, so the tmp row is yr - y0.
    const ulong plane = ulong(p.plane);
    const ulong W = ulong(p.W);
    const ulong tplane = ulong(p.tmp_rows) * p.W;
    int tr[2 * R + 1];
    FOR_UNROLL (int k = -R; k <= R; ++k) tr[k + R] = reflect101(y + k, p.H) - p.tmp_y0;
    // The cropped destination raster is written directly: rows or columns outside it are skipped.
    if (y >= p.dst_h) return;
    const int nx = min(p.W, p.dst_w);
    for (int x = int(tid); x < nx; x += 256) {
        device uchar * o = out_rgb_u8 + (ulong(y) * ulong(p.dst_w) + ulong(x)) * 3ul;
        for (int c = 0; c < 3; ++c) {
            const ulong tbase = ulong(c) * tplane + ulong(x);
            float at_ = 0.0f;
            float as_ = 0.0f;
            FOR_UNROLL (int k = -R; k <= R; ++k) {
                const ulong idx = tbase + ulong(tr[k + R]) * W;
                const float w = wl[k + R];
                at_ += w * tmp_target[idx];
                as_ += w * tmp_source[idx];
            }
            const float target_low = at_ * norm;
            const float source_low = as_ * norm;
            // target_u8 holds round(clip((v+1)/2, 0, 1) * 255); grid_lut[k] is the host's exact
            // float32 k/255, so this reproduces the previous f32 grid bit for bit.
            const uchar k8 = target_u8[ulong(c) * plane + ulong(y) * p.W + x];
            const float res = clamp(source_low + (grid_lut[k8] - target_low), 0.0f, 1.0f);
            o[c] = uchar(rint(res * 255.0f));
        }
    }
}

// One normalised decoder band [3][ny][W] F32 in [-1,1] -> the quantised canvas grid
// round(clip((v+1)/2, 0, 1) * 255), [3][H][W] U8 at rows [y0, y0+ny). The wavelet colour fix
// blends against this 8 bit grid, so it is the only form of the decoded image that has to stay
// resident: 3 bytes per pixel instead of 12.
struct KArgsBandQuant {
    int C;
    int H;
    int W;
    int ny;
    int y0;
    int band_h;
    int pad0;
    int pad1;
};

kernel void kernel_vae_band_quantise(
        constant KArgsBandQuant & p [[buffer(0)]],
        device const float * band [[buffer(1)]],
        device uchar * dst [[buffer(2)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const int c = int(tgpig.z);
    const int r = int(tgpig.y);
    if (c >= p.C || r >= p.ny) return;
    const int y = p.y0 + r;
    if (y >= p.H) return;
    device const float * srow = band + (ulong(c) * p.band_h + ulong(r)) * p.W;
    device uchar * drow = dst + ulong(c) * ulong(p.H) * p.W + ulong(y) * p.W;
    const int x = int(tgpig.x) * 256 + int(tid);
    if (x < p.W) {
        const float v = clamp((srow[x] + 1.0f) * 0.5f, 0.0f, 1.0f);
        drow[x] = uchar(round(v * 255.0f));
    }
}
// ---------------------------------------------------------------------------------------------
// Explicit instantiations (templates only emit symbols through host_name declarations).
// ---------------------------------------------------------------------------------------------

// Every kernel below is instantiated for both element widths of the inter-layer planes, so
// `src/vae.cpp` can pick the one it allocates for; the host name carries the width.
#define VAE_ACT_INST(SUF, ACT)                                                                    \
/* norm+SiLU+pad into the F16 conv plane, and the un-padded mid-block attention norm */            \
template [[host_name("kernel_vae_norm_pad_cl_" SUF "_96")]]                                     \
    kernel void kernel_vae_rmsnorm_act<ACT, half, 96, 1>(constant KArgsVaeNormPad &,                  \
        device const ACT *, device const float *, device half *, uint2, ushort, ushort);           \
template [[host_name("kernel_vae_norm_pad_cl_" SUF "_192")]]                                    \
    kernel void kernel_vae_rmsnorm_act<ACT, half, 192, 1>(constant KArgsVaeNormPad &,                 \
        device const ACT *, device const float *, device half *, uint2, ushort, ushort);           \
template [[host_name("kernel_vae_norm_pad_cl_" SUF "_384")]]                                    \
    kernel void kernel_vae_rmsnorm_act<ACT, half, 384, 1>(constant KArgsVaeNormPad &,                 \
        device const ACT *, device const float *, device half *, uint2, ushort, ushort);           \
template [[host_name("kernel_vae_rmsnorm_cl_" SUF "_384")]]                                     \
    kernel void kernel_vae_rmsnorm_act<ACT, ACT, 384, 0>(constant KArgsVaeNormPad &,                  \
        device const ACT *, device const float *, device ACT *, uint2, ushort, ushort);            \
/* zero pad: decoder conv_in (16 latents), polyphase stride-2 pad, 2x nearest upsample */          \
template [[host_name("kernel_vae_pad_f16_cl_" SUF "_16")]]                                      \
    kernel void kernel_vae_pad_f16_cl<ACT, 16>(constant KArgsVaeNormPad &, device const ACT *,     \
        device const float *, device half *, uint2, ushort);                                       \
template [[host_name("kernel_vae_poly2_cl_" SUF "_96")]]                                        \
    kernel void kernel_vae_poly2_cl<ACT, 96>(constant KArgsVaeNormPad &, device const ACT *,       \
        device const float *, device half *, uint2, ushort);                                       \
template [[host_name("kernel_vae_poly2_cl_" SUF "_192")]]                                       \
    kernel void kernel_vae_poly2_cl<ACT, 192>(constant KArgsVaeNormPad &, device const ACT *,      \
        device const float *, device half *, uint2, ushort);                                       \
template [[host_name("kernel_vae_poly2_cl_" SUF "_384")]]                                       \
    kernel void kernel_vae_poly2_cl<ACT, 384>(constant KArgsVaeNormPad &, device const ACT *,      \
        device const float *, device half *, uint2, ushort);                                       \
template [[host_name("kernel_vae_up2x_cl_" SUF "_192")]]                                        \
    kernel void kernel_vae_up2x_cl<ACT, 192>(constant KArgsVaeNormPad &, device const ACT *,       \
        device const float *, device half *, uint2, ushort);                                       \
template [[host_name("kernel_vae_up2x_cl_" SUF "_384")]]                                        \
    kernel void kernel_vae_up2x_cl<ACT, 384>(constant KArgsVaeNormPad &, device const ACT *,       \
        device const float *, device half *, uint2, ushort);                                       \
/* 3x3 tensor conv, channel-last destination */                                                    \
template [[host_name("kernel_vae_conv2d_tensor_3x3_96x64_" SUF)]]                                \
    kernel void kernel_vae_conv2d_tensor_3x3<96, 64, 32, 4, ACT, 1>(constant KArgsVaeConv2d &,    \
        device const half *, device const half *, device ACT *, device const float *,              \
        device const ACT *, uint3);                                                                \
template [[host_name("kernel_vae_conv2d_tensor_3x3_96x64_k16_" SUF)]]                            \
    kernel void kernel_vae_conv2d_tensor_3x3<96, 64, 16, 4, ACT, 1>(constant KArgsVaeConv2d &,    \
        device const half *, device const half *, device ACT *, device const float *,              \
        device const ACT *, uint3);                                                                \
template [[host_name("kernel_vae_conv2d_tensor_3x3_128x64_" SUF)]]                               \
    kernel void kernel_vae_conv2d_tensor_3x3<128, 64, 32, 4, ACT, 1>(constant KArgsVaeConv2d &,   \
        device const half *, device const half *, device ACT *, device const float *,              \
        device const ACT *, uint3);                                                                \
template [[host_name("kernel_vae_conv2d_tensor_3x3_64x64_" SUF)]]                                \
    kernel void kernel_vae_conv2d_tensor_3x3<64, 64, 32, 4, ACT, 1>(constant KArgsVaeConv2d &,    \
        device const half *, device const half *, device ACT *, device const float *,              \
        device const ACT *, uint3);                                                                \
template [[host_name("kernel_vae_conv2d_tensor_3x3_64x64_k16_" SUF)]]                            \
    kernel void kernel_vae_conv2d_tensor_3x3<64, 64, 16, 4, ACT, 1>(constant KArgsVaeConv2d &,    \
        device const half *, device const half *, device ACT *, device const float *,              \
        device const ACT *, uint3);                                                                \
template [[host_name("kernel_vae_conv2d_tensor_3x3_128x64_k16_" SUF)]]                           \
    kernel void kernel_vae_conv2d_tensor_3x3<128, 64, 16, 4, ACT, 1>(constant KArgsVaeConv2d &,   \
        device const half *, device const half *, device ACT *, device const float *,              \
        device const ACT *, uint3);                                                                \
/* conv_in (IC = 3) with a channel-last destination */                                             \
template [[host_name("kernel_vae_conv2d_small_oc_cl_" SUF)]]                                     \
    kernel void kernel_vae_conv2d_small_oc<ACT, 1>(constant KArgsVaeConv2d &,                     \
        device const half *, device const half *, device ACT *, device const float *,              \
        device const ACT *, uint3, ushort);                                                        \
/* 1x1 tensor conv, channel-last in and out, and the qkv planes (F16 out) */                       \
template [[host_name("kernel_vae_conv2d_1x1_64x64_" SUF)]]                                       \
    kernel void kernel_vae_conv2d_1x1<ACT, ACT, 1, 64, 64, 4>(constant KArgsVaeConv2d &,          \
        device const half *, device const ACT *, device ACT *, device const float *,               \
        device const ACT *, uint2);                                                                \
template [[host_name("kernel_vae_conv2d_1x1_qkv_" SUF)]]                                         \
    kernel void kernel_vae_conv2d_1x1<ACT, half, 2, 64, 64, 4>(constant KArgsVaeConv2d &,         \
        device const half *, device const ACT *, device half *, device const float *,              \
        device const half *, uint2);                                                               \
template [[host_name("kernel_vae_conv2d_1x1_small_cl_" SUF)]]                                    \
    kernel void kernel_vae_conv2d_1x1_small_cl<ACT>(constant KArgsVaeConv2d &,                    \
        device const half *, device const float *, device ACT *, device const float *,             \
        device const ACT *, uint, ushort);                                                         \
/* mid-block attention: split-KV partials plus their FP32 log-sum-exp merge */                    \
template [[host_name("kernel_vae_mid_attn_split_" SUF)]]                                         \
    kernel void kernel_vae_mid_attn_impl<ACT>(constant KArgsVaeAttn &, device const half *,       \
        device float *, device float *, uint3, ushort);                                           \
template [[host_name("kernel_vae_mid_attn_merge_" SUF)]]                                         \
    kernel void kernel_vae_mid_attn_merge<ACT, ATTN_SPLIT>(constant KArgsVaeAttn &,               \
        device const float *, device const float *, device ACT *, uint, ushort);                   \
/* LightTAE: pad, 2x nearest upsample, two-plane concat (plain and padded), stride-2 gather */      \
template [[host_name("kernel_lt_pad_" SUF "_64")]]                                              \
    kernel void kernel_lt_pad<ACT, 64>(constant KArgsVaeNormPad &, device const ACT *,            \
        device const float *, device half *, uint2, ushort);                                       \
template [[host_name("kernel_lt_pad_" SUF "_128")]]                                             \
    kernel void kernel_lt_pad<ACT, 128>(constant KArgsVaeNormPad &, device const ACT *,           \
        device const float *, device half *, uint2, ushort);                                       \
template [[host_name("kernel_lt_pad_" SUF "_256")]]                                             \
    kernel void kernel_lt_pad<ACT, 256>(constant KArgsVaeNormPad &, device const ACT *,           \
        device const float *, device half *, uint2, ushort);                                       \
template [[host_name("kernel_lt_up2x_" SUF "_64")]]                                             \
    kernel void kernel_lt_up2x<ACT, 64>(constant KArgsVaeNormPad &, device const ACT *,           \
        device const float *, device ACT *, uint2, ushort);                                        \
template [[host_name("kernel_lt_up2x_" SUF "_128")]]                                            \
    kernel void kernel_lt_up2x<ACT, 128>(constant KArgsVaeNormPad &, device const ACT *,          \
        device const float *, device ACT *, uint2, ushort);                                        \
template [[host_name("kernel_lt_up2x_" SUF "_256")]]                                            \
    kernel void kernel_lt_up2x<ACT, 256>(constant KArgsVaeNormPad &, device const ACT *,          \
        device const float *, device ACT *, uint2, ushort);                                        \
template [[host_name("kernel_lt_cat_" SUF)]]                                                    \
    kernel void kernel_lt_cat<ACT, 64>(constant KArgsVaeNormPad &, device const ACT *,            \
        device const ACT *, device ACT *, uint2, ushort);                                          \
template [[host_name("kernel_lt_catpad_" SUF)]]                                                 \
    kernel void kernel_lt_catpad<ACT, 64>(constant KArgsVaeNormPad &, device const ACT *,         \
        device const ACT *, device half *, uint2, ushort);                                         \
template [[host_name("kernel_lt_poly2_" SUF)]]                                                  \
    kernel void kernel_lt_poly2<ACT, 64>(constant KArgsVaeNormPad &, device const ACT *,          \
        device const float *, device half *, uint2, ushort);

VAE_ACT_INST("f32", float)
VAE_ACT_INST("f16", half)

// LightTAE input stages (the destination is always F16, the source planar F32).
template [[host_name("kernel_lt_enc_in_3")]]
    kernel void kernel_lt_enc_in<3>(constant KArgsVaeNormPad &, device const float *,
        device const float *, device half *, uint2, ushort);
template [[host_name("kernel_lt_dec_in_16")]]
    kernel void kernel_lt_dec_in<16>(constant KArgsVaeNormPad &, device const float *,
        device const float *, device const float *, device half *, uint2, ushort);

// Planar-destination instantiations: the two conv_out kernels, whose result the tile accumulator
// reads in planes.
template [[host_name("kernel_vae_conv2d_tensor_3x3_16x64")]]
    kernel void kernel_vae_conv2d_tensor_3x3<16, 64, 32, 4, float, 0>(constant KArgsVaeConv2d &,
        device const half *, device const half *, device float *, device const float *,
        device const float *, uint3);
template [[host_name("kernel_vae_conv2d_small_oc")]]
    kernel void kernel_vae_conv2d_small_oc<float, 0>(constant KArgsVaeConv2d &,
        device const half *, device const half *, device float *, device const float *,
        device const float *, uint3, ushort);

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
