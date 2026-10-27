// vae_ops.metal - Qwen-Image 2D VAE (RMSNorm2D, 3x3/1x1 convs, mid attention, 2x upsample) plus
// the image pre/post-processing kernels (bicubic resize, Gaussian tile blending, wavelet fix).
//
// Activations of the conv path are F16 planes padded with zeros on all sides so a stride-1 or
// stride-2 3x3 convolution becomes KH*KW shifted views on the Metal 4 tensor units; accumulation
// and the inter-layer tensors stay F32.
//
// The conv input plane (`xp`) is **channel last**: [PH][PW][IC] for the stride-1 path and
// [4][SH][SW][IC] for the polyphase stride-2 path.  Both of the 3x3 tensor conv's operands are
// then stride-1 along their contraction axis (weight rows are [IC] contiguous and so is a pixel),
// which is the layout the B operand of `matmul2d` wants with `transpose_right = true`; the
// planar [IC][PH][PW] plane it replaced walked one page (PH*PW*2 bytes) per K step.  Every writer
// of `xp` therefore stores whole channel words instead of scattering half words across IC planes,
// and the writers that have to transpose a planar F32 source (norm+pad, zero pad, polyphase pad,
// 2x upsample) run the transpose through threadgroup memory so both the global read and the
// global write stay coalesced: `kernel_vae_cl_tp<>` below.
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

// RMSNorm2D + SiLU + zero padding, channel-last output [PH][PW][C].

// One simdgroup per output pixel (grid (ceil(PW / 8), PH, 1)): the 32 lanes hold 32 channels of
// that pixel, so the store is one contiguous 64 B word per step and the whole C of the pixel stays
// in registers (`vals[12]` at C = 384) between the norm pass and the scale/SiLU pass.  The source
// read is one scalar per channel plane, i.e. scattered; the threadgroup-tile variant below trades
// that for a staging pass and wins everywhere except the smallest C = 384 plane (measured:
// changes-channel-last-xp.md).
kernel void kernel_vae_rmsnorm_silu_pad_f16(
        constant KArgsVaeNormPad & p [[buffer(0)]],
        device const float * src [[buffer(1)]],
        device const float * gamma [[buffer(2)]],
        device half * dst_pad [[buffer(3)]],
        uint2 gid [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const int PW = p.W + p.pad_left + p.pad_right;
    const int x = int(gid.x) * 8 + int(sg);
    if (x >= PW) return;
    const int py = int(gid.y);
    const int y = py - p.pad_top;
    const int sx = x - p.pad_left;
    device half * drow = dst_pad + (ulong(py) * PW + ulong(x)) * p.C;
    if (y < 0 || y >= p.H || sx < 0 || sx >= p.W) {
        for (int c = int(lane); c < p.C; c += 32) drow[c] = (half) 0.0f;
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
        drow[c] = (half) v;
    }
}

// ---------------------------------------------------------------------------------------------
// Planar F32 -> channel-last F16 transpose for the four `xp` writers, in one pass through
// threadgroup memory so that both the global read and the global write are coalesced:
//
//   read  phase: warp = 32 consecutive columns of one channel plane (contiguous 128 B), staged
//                as the *unscaled* F32 source value, so the result rounds exactly once, at the
//                store, like the planar kernels this replaces.
//   write phase: warp = one output pixel, lane = channel (contiguous 64 B), reading
//                st[c * PAD + x] with PAD odd so the lane stride spans all 32 banks.
//
// TGPIX output pixels of one row per threadgroup; the whole C is staged, so threadgroup memory is
// C * PAD * 4 bytes (13.4 KB at C = 96 / TGPIX 32, 14.6 KB at C = 192 / TGPIX 16, 25.2 KB at
// C = 384 / TGPIX 16).  TGPIX is 32 while the tile fits in ~13 KB and 16 above it: at 26 KB the
// threadgroup occupancy halves and the tile loses to the smaller one (measured, changes-*.md).
//
// MODE selects the output geometry and the source address of pixel x of row py:
//   TP_NORM   PH = H + pt + pb, PW = W + pl + pr, source (y - pt, x - pl), zero outside
//   TP_POLY2  polyphase: SH = (H >> 1) + 1, SW = (W >> 1) + 1, grid y = ry * 4 + poly,
//             source (2 ry + poly / 2, 2 x + poly % 2), zero past the plane
//   TP_UP     2x nearest: PH = 2H + 2, PW = 2W + 2, source ((y - 1) >> 1, (x - 1) >> 1)
// TP_NORM additionally applies the row RMS scale and gamma (+ SiLU), so the stage holds the raw
// source and the per-pixel scale is reduced over the staged tile before the write phase.  The
// zero pad for C = 3 / 16 (`conv_in`) uses the direct kernel below instead.
// ---------------------------------------------------------------------------------------------

enum { TP_NORM = 0, TP_POLY2 = 1, TP_UP = 2 };

template <int CT, int TGPIX, int PAD, int MODE>
kernel void kernel_vae_cl_tp(
        constant KArgsVaeNormPad & p [[buffer(0)]],
        device const float * src [[buffer(1)]],
        device const float * gamma [[buffer(2)]],
        device half * dst [[buffer(3)]],
        uint3 gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int NC = 256 / TGPIX;                 // channel groups in one read pass
    constexpr int NW = 8;                           // warps per threadgroup
    threadgroup float st[CT * PAD];
    threadgroup float ssp[256];
    threadgroup float ssc[TGPIX];

    const int C = CT;
    const int xl = int(tid) & (TGPIX - 1);
    const int cg = int(tid) / TGPIX;

    int PH, PW, py, poly = 0;
    if (MODE == TP_POLY2) {
        PH = (p.H >> 1) + 1;
        PW = (p.W >> 1) + 1;
        py = int(gid.y) >> 2;
        poly = int(gid.y) & 3;
    } else if (MODE == TP_UP) {
        PH = 2 * p.H + 2;
        PW = 2 * p.W + 2;
        py = int(gid.y);
    } else {
        PH = p.H + p.pad_top + p.pad_bottom;
        PW = p.W + p.pad_left + p.pad_right;
        py = int(gid.y);
    }
    const int x0 = int(gid.x) * TGPIX;
    const int x = x0 + xl;

    // source element offset inside one channel plane, and validity
    int off = 0;
    bool ok = x < PW;
    if (MODE == TP_NORM) {
        const int y = py - p.pad_top;
        const int sx = x - p.pad_left;
        ok = ok && y >= 0 && y < p.H && sx >= 0 && sx < p.W;
        if (ok) off = y * p.W + sx;
    } else if (MODE == TP_POLY2) {
        const int y = 2 * py + (poly >> 1);
        const int sx = 2 * x + (poly & 1);
        ok = ok && y < p.H && sx < p.W;
        if (ok) off = y * p.W + sx;
    } else {
        const int oy = py - 1;
        const int ox = x - 1;
        ok = ok && oy >= 0 && oy < 2 * p.H && ox >= 0 && ox < 2 * p.W;
        if (ok) off = (oy >> 1) * p.W + (ox >> 1);
    }
    const ulong splane = ulong(p.H) * p.W;

    float ss = 0.0f;
    for (int c = cg; c < C; c += NC) {
        const float v = ok ? src[ulong(c) * splane + ulong(off)] : 0.0f;
        st[c * PAD + xl] = v;
        ss += v * v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (MODE == TP_NORM) {
        ssp[int(tid)] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tid) < TGPIX) {
            float s = 0.0f;
            for (int j = 0; j < NC; ++j) s += ssp[int(tid) + j * TGPIX];
            ssc[tid] = vae_rms_scale(s, C);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int lane = int(tid) & 31;
    const int warp = int(tid) >> 5;
    FOR_UNROLL (int r = 0; r < TGPIX / NW; ++r) {
        const int xw = r * NW + warp;
        const int xg = x0 + xw;
        if (xg >= PW) continue;
        const ulong pix = (MODE == TP_POLY2) ? ((ulong(poly) * PH + ulong(py)) * PW + ulong(xg))
                                             : (ulong(py) * PW + ulong(xg));
        device half * drow = dst + pix * ulong(C);
        const float s = (MODE == TP_NORM) ? ssc[xw] : 1.0f;
        for (int c = lane; c < C; c += 32) {
            float v = st[c * PAD + xw];
            if (MODE == TP_NORM) {
                v = v * s * gamma[c];
                if (p.apply_silu) v = v / (1.0f + exp(-v));
            }
            drow[c] = (half) v;
        }
    }
}

#define VAE_CL_TP(NAME, CT, TGPIX, PAD, MODE)                                                      \
template [[host_name(NAME)]] kernel void kernel_vae_cl_tp<CT, TGPIX, PAD, MODE>(                    \
    constant KArgsVaeNormPad &, device const float *, device const float *, device half *, uint3,   \
    ushort);

// norm+SiLU+pad: TGPIX 32 fits C = 96 in 13.4 KB and wins there; C = 192 / 384 use 16
VAE_CL_TP("kernel_vae_rmsnorm_silu_pad_f16_t32_96", 96, 32, 35, TP_NORM)
VAE_CL_TP("kernel_vae_rmsnorm_silu_pad_f16_t16_192", 192, 16, 19, TP_NORM)
VAE_CL_TP("kernel_vae_rmsnorm_silu_pad_f16_t16_384", 384, 16, 19, TP_NORM)
// polyphase stride-2 pad (4 phases) and 2x nearest upsample: TGPIX 16
VAE_CL_TP("kernel_vae_pad_poly2_f16_t16_96", 96, 16, 19, TP_POLY2)
VAE_CL_TP("kernel_vae_pad_poly2_f16_t16_192", 192, 16, 19, TP_POLY2)
VAE_CL_TP("kernel_vae_pad_poly2_f16_t16_384", 384, 16, 19, TP_POLY2)
VAE_CL_TP("kernel_vae_upsample2x_pad_f16_t16_192", 192, 16, 19, TP_UP)
VAE_CL_TP("kernel_vae_upsample2x_pad_f16_t16_384", 384, 16, 19, TP_UP)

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

// Zero padding F32 -> F16 for the plane types the norm kernel does not produce (`conv_in` of the
// encoder: C = 3 rgb, and of the decoder: C = 16 latents).  One thread per output pixel, which is
// one contiguous C-word store; at C = 3/16 the alternative (a threadgroup transpose like
// `kernel_vae_cl_tp`) does not pay for itself.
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
    const int tpr = (p.OW + TN - 1) / TN;
    const int oh = int(tgpig.x) / tpr;
    const int ow0 = (int(tgpig.x) - oh * tpr) * TN;
    const int oc0 = int(tgpig.y) * TM;
    const int tm = min(int(TM), p.OC - oc0);
    const int tn = min(int(TN), p.OW - ow0);
    const ulong oplane = ulong(p.OH) * p.OW;

    constexpr auto desc = matmul2d_descriptor(TM, TN, NK, false, true, false,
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
            const ulong idx = ulong(oc) * oplane + pix;
            float v = acc[j];
            if (p.has_residual) v += residual[idx];
            if (p.clamp_m1_p1) v = clamp(v, -1.0f, 1.0f);
            dst[idx] = v;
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
template <int CH>
static inline void vae_conv2d_oc3_all_ic(
        constant KArgsVaeConv2d & p, device const half * wt, device const half * xp,
        device float * dst, device const float * bias, device const float * residual,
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
        if (p.has_residual) v += residual[idx];
        if (p.clamp_m1_p1) v = clamp(v, -1.0f, 1.0f);
        dst[idx] = v;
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

    // Both fast paths take threadgroup barriers, so a thread past the last column cannot return
    // early: it runs with a clamped address and only skips its stores.
    if (p.IC == 3 && p.OC <= 128) {
        if (int(gid.z) != 0) return;
        const int ow3 = int(gid.x) * 256 + int(tid);
        const int oh3 = int(gid.y);
        const bool act = ow3 < p.OW && oh3 < p.OH;
        vae_conv2d_ic3_all_oc<4>(p, wt, xp, dst, bias, residual, min(ow3, p.OW - 1),
                                 min(oh3, p.OH - 1), act, tid, sw, sw4);
        return;
    }
    if (p.OC == 3 && (p.IC & 31) == 0) {
        if (int(gid.z) != 0) return;
        const int ow3 = int(gid.x) * 256 + int(tid);
        const int oh3 = int(gid.y);
        const bool act = ow3 < p.OW && oh3 < p.OH;
        vae_conv2d_oc3_all_ic<32>(p, wt, xp, dst, bias, residual, min(ow3, p.OW - 1),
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
// 2x nearest-neighbour upsample with a one pixel zero border: [C][H][W] F32 -> [2H+2][2W+2][C] F16.
// Served by `kernel_vae_upsample2x_pad_f16_t16_<C>` (TP_UP above).
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// Single head attention over the mid block: F16 qkv [3][N][C] -> F32 [C][N], C = 384.
//
// 32 queries x 64 keys per threadgroup on 8 simdgroups (256 threads), online softmax.  The thread
// count is 256, not 128, because the per-thread PV accumulator is the register budget that limits
// this kernel: 6 channel chunks x TM*DN/threads floats is 96 registers at 128 threads and 48 at
// 256, and the 256 thread launch is 1.09x (N = 4096) to 1.5x (N = 1024) faster and bit identical.
// Halving the threadgroup footprint instead (an F16 score tile, 12.4 -> 4.4 KB) is 4% *slower*,
// and so is a 2x larger query tile that halves the K/V re-read traffic (measurements: changes-*.md).
//
// The qkv staging kernel writes the three planes transposed, [N][C] F16, so the channel axis is
// the contraction axis of both matmuls and contiguous: Q * K^T reads A and B stride-1 along K and
// P * V reads V stride-1 along its K.  The previous [C][N] F32 layout walked a 16 KB page stride
// per channel on the K and V operand of every tensor load and ran the tensor units at 13.9 TF/s;
// half operands with a contiguous K are the shape kernel_flash_attn_nax_d64 measures 46 TF/s in.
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
// ---------------------------------------------------------------------------------------------

// [3][C][N] F32 -> [3][N][C] F16: one 32 x 32 tile per threadgroup, staged through a 33 wide
// threadgroup tile so both the F32 read and the F16 write are 32 consecutive elements per warp.
// Grid: (ceil(N/32), ceil(C/32), 3), threads (256, 1, 1).
kernel void kernel_vae_qkv_to_f16_nc(
        constant KArgsVaeAttn & p [[buffer(0)]],
        device const float * qkv [[buffer(1)]],
        device half * out [[buffer(2)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TC = 32;    // channels per tile (source rows)
    constexpr int TK = 32;    // tokens per tile (source columns)
    threadgroup half tile[TC][TK + 1];
    const int c0 = int(tgpig.y) * TC;
    const int n0 = int(tgpig.x) * TK;
    const ulong plane = ulong(p.C) * ulong(p.N);
    device const float * src = qkv + ulong(tgpig.z) * plane;
    device half * dst = out + ulong(tgpig.z) * plane;
    const int tx = int(tid) & (TK - 1);
    const int ty = int(tid) >> 5;              // 8 rows per pass
    for (int j = 0; j < TC; j += 8) {
        const int c = c0 + ty + j;
        const int n = n0 + tx;
        tile[ty + j][tx] = (c < p.C && n < p.N) ? (half) src[ulong(c) * ulong(p.N) + ulong(n)]
                                                : (half) 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = 0; j < TC; j += 8) {
        const int n = n0 + ty + j;
        const int c = c0 + tx;
        if (n < p.N && c < p.C) dst[ulong(n) * ulong(p.C) + ulong(c)] = tile[tx][ty + j];
    }
}

kernel void kernel_vae_mid_attn(
        constant KArgsVaeAttn & p [[buffer(0)]],
        device const half * qkv [[buffer(1)]],
        device float * dst [[buffer(2)]],
        uint gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TM = 32;    // queries per threadgroup
    constexpr int BK = 64;    // keys per block
    constexpr int DN = 64;    // head-dim chunk of one P*V matmul
    constexpr int NC = 6;     // C / DN for C = 384
    constexpr int NSLOT = 8;  // 8 threads (256 / TM) share a query, 8 keys each
    constexpr int NACC = TM * DN / 256;

    const int C = p.C;
    const int N = p.N;
    const int m0 = int(gid) * TM;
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

    for (int ic = 0; ic < N; ic += BK) {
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

    // store O transposed back to [C][N] (coalesced over the token index); sp is free again
    for (int dc = 0; dc < NC; ++dc) {
        FOR_UNROLL (int i = 0; i < NACC; ++i) {
            sp[int(rowmap[i]) * DN + int(colmap[i])] = ov[dc][i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int idx = int(tid); idx < tm * DN; idx += 256) {
            const int n = idx / DN;
            const int cd = idx - n * DN;
            const float l = ml[TM + n];
            const float inv = l > 0.0f ? 1.0f / l : 0.0f;
            dst[ulong(dc * DN + cd) * ulong(N) + ulong(m0 + n)] = sp[idx] * inv;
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
