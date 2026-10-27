// dit_attn.metal - DiT / DINOv2 / cross-attention kernels for the VOSR pipeline.
//
// Layouts (all row-major, token-major unless stated otherwise):
//   qkv            [batch * tokens, 3 * num_heads * 64]      F32 or F16, q | k | v blocks per token
//                                                            (F16 in the W8A8 path, where the GEMM
//                                                            epilogue stores half activations)
//   out_q/k/v      [batch * num_heads, tokens, 64]           F16 (head-major, attention layout)
//   attn dst       [batch * Sq, num_heads * 64]              F32 or F16 (token-major, next GEMM)
//   x_embed dst    [batch * 1024, hidden]                    F32
//   dino dst       [batch * 1025, 1024]                     F32 (CLS at token 0)
//
// KArgsQkvPrep / KArgsFlashAttn mirror src/vosr_model.h byte for byte.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)

struct KArgsQkvPrep {
    int tokens;
    int num_heads;
    int head_dim;
    int batch;
    int use_qk_norm;
    int use_rope;
    float eps;
    float pad0;
};

struct KArgsFlashAttn {
    int Sq;
    int Sk;
    int num_heads;
    int batch;
    float scale;
    int pad0;
    int pad1;
    int pad2;
};

// ---------------------------------------------------------------------------------------------
// QKV preparation: one simdgroup per (token, head); lane owns channels (2*lane, 2*lane + 1).
//
// The packed qkv (or q / kv) input is f32 in the FP16 weight path and half in the W8A8 path,
// where the GEMM epilogue stores every non-residual activation in half. Q/K/V themselves are
// always f16 (head-major attention layout).
// ---------------------------------------------------------------------------------------------

template <typename T>
static inline float2 vosr_load2(device const T * p);

template <>
inline float2 vosr_load2<float>(device const float * p) {
    return *(device const float2 *) p;
}

template <>
inline float2 vosr_load2<half>(device const half * p) {
    return float2(*(device const half2 *) p);
}

template <typename InT>
kernel void kernel_vosr_qkv_prep_f16(
        constant KArgsQkvPrep & p [[buffer(0)]],
        device const InT * qkv [[buffer(1)]],
        device const float * q_norm_w [[buffer(2)]],
        device const float * k_norm_w [[buffer(3)]],
        device const float * rope_cos [[buffer(4)]],
        device const float * rope_sin [[buffer(5)]],
        device half * out_q [[buffer(6)]],
        device half * out_k [[buffer(7)]],
        device half * out_v [[buffer(8)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int head = int(tgpig.y) * 4 + int(sgitg);
    if (head >= p.num_heads) return;
    const int token_idx = int(tgpig.x);
    const int batch_idx = int(tgpig.z);
    const int hd = p.head_dim;
    const int c0 = 2 * int(lane);
    const int nhd = p.num_heads * hd;
    const ulong row = ulong(batch_idx) * p.tokens + token_idx;

    device const InT * qp = qkv + row * (3 * ulong(nhd)) + (ulong(head)) * hd + c0;
    float2 qv = vosr_load2(qp);
    float2 kv = vosr_load2(qp + ulong(nhd));
    float2 vv = vosr_load2(qp + 2 * ulong(nhd));

    if (p.use_qk_norm) {
        const float q_ss = simd_sum(dot(qv, qv));
        const float q_scale = rsqrt(q_ss / float(hd) + p.eps);
        qv = (qv * q_scale) * float2(q_norm_w[c0], q_norm_w[c0 + 1]);
        const float k_ss = simd_sum(dot(kv, kv));
        const float k_scale = rsqrt(k_ss / float(hd) + p.eps);
        kv = (kv * k_scale) * float2(k_norm_w[c0], k_norm_w[c0 + 1]);
    }
    if (p.use_rope) {
        const int ro = token_idx * hd + c0;
        const float2 cs = float2(rope_cos[ro], rope_cos[ro + 1]);
        const float2 sn = float2(rope_sin[ro], rope_sin[ro + 1]);
        qv = float2(qv.x * cs.x - qv.y * sn.x, qv.y * cs.y + qv.x * sn.y);
        kv = float2(kv.x * cs.x - kv.y * sn.x, kv.y * cs.y + kv.x * sn.y);
    }

    const ulong off = (ulong(batch_idx * p.num_heads + head) * p.tokens + token_idx) * hd + c0;
    *(device half2 *) (out_q + off) = half2(qv);
    *(device half2 *) (out_k + off) = half2(kv);
    *(device half2 *) (out_v + off) = half2(vv);
}

// Cross-attention preparation: q from the latent stream, k/v from the condition stream (no RoPE).
template <typename InT>
kernel void kernel_vosr_ca_qkv_prep_f16(
        constant KArgsQkvPrep & p [[buffer(0)]],
        device const InT * q_in [[buffer(1)]],
        device const InT * kv_in [[buffer(2)]],
        device const float * q_norm_w [[buffer(3)]],
        device const float * k_norm_w [[buffer(4)]],
        device half * out_q [[buffer(5)]],
        device half * out_k [[buffer(6)]],
        device half * out_v [[buffer(7)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int head = int(tgpig.y) * 4 + int(sgitg);
    if (head >= p.num_heads) return;
    const int token_idx = int(tgpig.x);
    const int batch_idx = int(tgpig.z);
    const int hd = p.head_dim;
    const int c0 = 2 * int(lane);
    const int nhd = p.num_heads * hd;
    const ulong row = ulong(batch_idx) * p.tokens + token_idx;

    device const InT * qp = q_in + row * ulong(nhd) + (ulong(head)) * hd + c0;
    float2 qv = vosr_load2(qp);
    device const InT * kvp = kv_in + row * (2 * ulong(nhd)) + (ulong(head)) * hd + c0;
    float2 kv = vosr_load2(kvp);
    float2 vv = vosr_load2(kvp + ulong(nhd));

    const float q_ss = simd_sum(dot(qv, qv));
    qv = (qv * rsqrt(q_ss / float(hd) + p.eps)) * float2(q_norm_w[c0], q_norm_w[c0 + 1]);
    const float k_ss = simd_sum(dot(kv, kv));
    kv = (kv * rsqrt(k_ss / float(hd) + p.eps)) * float2(k_norm_w[c0], k_norm_w[c0 + 1]);

    const ulong off = (ulong(batch_idx * p.num_heads + head) * p.tokens + token_idx) * hd + c0;
    *(device half2 *) (out_q + off) = half2(qv);
    *(device half2 *) (out_k + off) = half2(kv);
    *(device half2 *) (out_v + off) = half2(vv);
}

// FP16 weight path (f32 qkv / q / kv buffers) and W8A8 path (half buffers).
template [[host_name("kernel_vosr_qkv_prep_f16")]] kernel void
kernel_vosr_qkv_prep_f16<float>(constant KArgsQkvPrep &, device const float *,
                                device const float *, device const float *, device const float *,
                                device const float *, device half *, device half *, device half *,
                                uint3, ushort, ushort);

template [[host_name("kernel_vosr_qkv_prep_f16in")]] kernel void
kernel_vosr_qkv_prep_f16<half>(constant KArgsQkvPrep &, device const half *,
                               device const float *, device const float *, device const float *,
                               device const float *, device half *, device half *, device half *,
                               uint3, ushort, ushort);

template [[host_name("kernel_vosr_ca_qkv_prep_f16")]] kernel void
kernel_vosr_ca_qkv_prep_f16<float>(constant KArgsQkvPrep &, device const float *,
                                   device const float *, device const float *, device const float *,
                                   device half *, device half *, device half *, uint3, ushort,
                                   ushort);

template [[host_name("kernel_vosr_ca_qkv_prep_f16in")]] kernel void
kernel_vosr_ca_qkv_prep_f16<half>(constant KArgsQkvPrep &, device const half *,
                                  device const half *, device const float *, device const float *,
                                  device half *, device half *, device half *, uint3, ushort,
                                  ushort);

// ---------------------------------------------------------------------------------------------
// Register-resident flash attention for the Metal 4 tensor units, D = 64, 4 simdgroups of 16
// queries each, 32 keys per block.  Fragment layout follows MLX steel attention (attn/nax.h).
// ---------------------------------------------------------------------------------------------

#define FA_NAX_FRAG 16

typedef vec<float, 8> fa_nax_acc;

// lane -> (column, row) of the first of its 2 rows x 4 contiguous columns in a 16x16 fragment;
// the second row is 8 below.
static inline short2 fa_nax_coord(ushort lane) {
    const short qid = lane >> 2;
    const short row = (qid & 4) | ((lane >> 1) & 3);
    const short col = ((qid & 2) | (lane & 1)) * 4;
    return short2(col, row);
}

// C[16 x 32] += A[16 x 16] * B[16 x 32]; B is two 16x16 fragments (or their transposes).
template <typename TA, typename TB, bool TRANSPOSE_B>
static inline void fa_nax_mma(
        thread fa_nax_acc & c0, thread fa_nax_acc & c1,
        thread const vec<TA, 8> & a, thread const vec<TB, 8> & b0, thread const vec<TB, 8> & b1) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, TRANSPOSE_B, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<TA, TB, float>();
    auto cb = op.template get_right_input_cooperative_tensor<TA, TB, float>();
    auto cc = op.template get_destination_cooperative_tensor<
        mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<decltype(ca)>,
        mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<decltype(cb)>, float>();
    FOR_UNROLL (short i = 0; i < 8; ++i) {
        ca[i]     = a[i];
        cb[i]     = b0[i];
        cb[8 + i] = b1[i];
        cc[i]     = c0[i];
        cc[8 + i] = c1[i];
    }
    op.run(ca, cb, cc);
    FOR_UNROLL (short i = 0; i < 8; ++i) {
        c0[i] = cc[i];
        c1[i] = cc[8 + i];
    }
}

// rows (r, r + 8) x columns (c .. c + 3) of a row-major tile; rows at or past lim read as zero
template <typename T>
static inline vec<T, 8> fa_nax_load(device const char * base, uint64_t row_stride, short2 rc, int lim) {
    vec<T, 8> f;
    FOR_UNROLL (short i = 0; i < 2; ++i) {
        const int r = rc.y + 8*i;
        vec<T, 4> x = vec<T, 4>(0);
        if (r < lim) {
            x = *((device const vec<T, 4> *) (base + r*row_stride) + rc.x/4);
        }
        f[4*i + 0] = x[0]; f[4*i + 1] = x[1]; f[4*i + 2] = x[2]; f[4*i + 3] = x[3];
    }
    return f;
}

// Same fragment without the row guard: valid for the full BK blocks of the key sweep.
template <typename T>
static inline vec<T, 8> fa_nax_load_full(device const char * base, uint64_t row_stride, short2 rc) {
    vec<T, 8> f;
    FOR_UNROLL (short i = 0; i < 2; ++i) {
        const vec<T, 4> x = *((device const vec<T, 4> *) (base + (rc.y + 8*i)*row_stride) + rc.x/4);
        f[4*i + 0] = x[0]; f[4*i + 1] = x[1]; f[4*i + 2] = x[2]; f[4*i + 3] = x[3];
    }
    return f;
}

// `dst` is f32 in the FP16 weight path and half in the W8A8 path, where the attention output is
// read only by the ConvRot quantizer of the following projection GEMM.
//
// Q is pre-scaled by p.scale * M_LOG2E_F once into registers (it is loop invariant; staging it
// through threadgroup memory re-read it on every key block and needed a barrier), and the key sweep
// splits into full blocks, which read K and V unguarded, and at most one tail block. Both are
// bit identical to the guarded single loop.
template <typename DstT>
kernel void kernel_flash_attn_nax_d64(
        constant KArgsFlashAttn & p [[buffer(0)]],
        device const half * q [[buffer(1)]],
        device const half * k [[buffer(2)]],
        device const half * v [[buffer(3)]],
        device DstT * dst [[buffer(4)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short D = 64;
    constexpr short NSG = 4;
    constexpr short BK = 32;
    constexpr short TD = D/FA_NAX_FRAG;   // 4 head-dim fragments
    constexpr short TK = BK/FA_NAX_FRAG;  // 2 key fragments per block
    constexpr uint64_t KROW = D*sizeof(half);

    const int iq3 = int(tgpig[2]);   // batch
    const int iq2 = int(tgpig[1]);   // head
    const int iq1 = int(tgpig[0])*(NSG*FA_NAX_FRAG) + int(sgitg)*FA_NAX_FRAG;  // first query row

    const short2 rc = fa_nax_coord(tiisg);
    const float s = p.scale*M_LOG2E_F;

    device const char * qb =
        (device const char *) (q + (ulong(iq3*p.num_heads + iq2) * p.Sq + iq1) * D);
    vec<half, 8> qf[TD];
    FOR_UNROLL (short d = 0; d < TD; ++d) {
        vec<half, 8> f =
            fa_nax_load<half>(qb + d*FA_NAX_FRAG*sizeof(half), KROW, rc, p.Sq - iq1);
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            f[i] = (half) (float(f[i]) * s);
        }
        qf[d] = f;
    }

    device const char * kb = (device const char *) (k + (ulong(iq3*p.num_heads + iq2) * p.Sk) * D);
    device const char * vb = (device const char *) (v + (ulong(iq3*p.num_heads + iq2) * p.Sk) * D);

    fa_nax_acc o[TD];
    FOR_UNROLL (short d = 0; d < TD; ++d) {
        o[d] = 0.0f;
    }

    float2 m = -FLT_MAX/2;
    float2 l = 0.0f;

    // S = Q*K^T, online softmax, O += P*V for one BK-wide key block; LOADER picks the guarded or the
    // unguarded fragment read and NK is the number of live keys in the block.
    auto block_body = [&](device const char * kbb, device const char * vbb, int nk) {
        const bool full = nk >= (int) BK;
        fa_nax_acc sf[TK];
        FOR_UNROLL (short f = 0; f < TK; ++f) {
            sf[f] = 0.0f;
        }
        FOR_UNROLL (short d = 0; d < TD; ++d) {
            FOR_UNROLL (short f = 0; f < TK; f += 2) {
                const vec<half, 8> k0 = full
                    ? fa_nax_load_full<half>(kbb + 16*f*KROW + d*FA_NAX_FRAG*sizeof(half), KROW, rc)
                    : fa_nax_load<half>(kbb + 16*f*KROW + d*FA_NAX_FRAG*sizeof(half), KROW, rc,
                                        nk - 16*f);
                const vec<half, 8> k1 = full
                    ? fa_nax_load_full<half>(kbb + 16*(f + 1)*KROW + d*FA_NAX_FRAG*sizeof(half), KROW, rc)
                    : fa_nax_load<half>(kbb + 16*(f + 1)*KROW + d*FA_NAX_FRAG*sizeof(half), KROW, rc,
                                        nk - 16*(f + 1));
                fa_nax_mma<half, half, true>(sf[f], sf[f + 1], qf[d], k0, k1);
            }
        }

        if (nk < (int) BK) {
            FOR_UNROLL (short f = 0; f < TK; ++f) {
                FOR_UNROLL (short j = 0; j < 4; ++j) {
                    if (16*f + rc.x + j >= nk) {
                        sf[f][j] = -FLT_MAX/2; sf[f][4 + j] = -FLT_MAX/2;
                    }
                }
            }
        }

        // row max over the BK keys: this lane's values, then the lanes sharing the row
        float2 mx;
        FOR_UNROLL (short i = 0; i < 2; ++i) {
            float x = -FLT_MAX/2;
            FOR_UNROLL (short f = 0; f < TK; ++f) {
                x = max(x, max(max(sf[f][4*i], sf[f][4*i + 1]), max(sf[f][4*i + 2], sf[f][4*i + 3])));
            }
            x = max(x, simd_shuffle_xor(x, ushort(1)));
            x = max(x, simd_shuffle_xor(x, ushort(8)));
            mx[i] = max(m[i], x);
        }
        const float2 factor = fast::exp2(m - mx);
        m = mx;

        vec<half, 8> pf[TK];
        float2 sum = 0.0f;
        FOR_UNROLL (short i = 0; i < 2; ++i) {
            FOR_UNROLL (short f = 0; f < TK; ++f) {
                FOR_UNROLL (short j = 0; j < 4; ++j) {
                    // the sum uses the same rounded values as P*V
                    pf[f][4*i + j] = (half) fast::exp2(sf[f][4*i + j] - m[i]);
                    sum[i] += (float) pf[f][4*i + j];
                }
            }
            sum[i] += simd_shuffle_xor(sum[i], ushort(1));
            sum[i] += simd_shuffle_xor(sum[i], ushort(8));
        }
        l = l*factor + sum;

        FOR_UNROLL (short d = 0; d < TD; ++d) {
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                o[d][j]     *= factor[0];
                o[d][4 + j] *= factor[1];
            }
        }

        // O += P*V
        FOR_UNROLL (short f = 0; f < TK; ++f) {
            device const char * vf = vbb + 16*f*KROW;
            FOR_UNROLL (short d = 0; d < TD; d += 2) {
                const vec<half, 8> v0 = full
                    ? fa_nax_load_full<half>(vf + d*FA_NAX_FRAG*sizeof(half), KROW, rc)
                    : fa_nax_load<half>(vf + d*FA_NAX_FRAG*sizeof(half), KROW, rc, nk - 16*f);
                const vec<half, 8> v1 = full
                    ? fa_nax_load_full<half>(vf + (d + 1)*FA_NAX_FRAG*sizeof(half), KROW, rc)
                    : fa_nax_load<half>(vf + (d + 1)*FA_NAX_FRAG*sizeof(half), KROW, rc, nk - 16*f);
                fa_nax_mma<half, half, false>(o[d], o[d + 1], pf[f], v0, v1);
            }
        }
    };

    const int nfull = p.Sk / BK;
    for (int ib = 0; ib < nfull; ++ib) {
        const ulong ic = (ulong) ib * BK;
        block_body(kb + ic*KROW, vb + ic*KROW, (int) BK);
    }
    if (nfull * BK < p.Sk) {
        const ulong ic = (ulong) nfull * BK;
        block_body(kb + ic*KROW, vb + ic*KROW, p.Sk - nfull * BK);
    }

    const float2 inv = select(1.0f/l, float2(0.0f), l == 0.0f);

    // dst is [batch * Sq, num_heads * 64]: transposed back to token-major
    FOR_UNROLL (short i = 0; i < 2; ++i) {
        const int r = rc.y + 8*i;
        if (iq1 + r >= p.Sq) {
            continue;
        }
        device DstT * prow = dst + ulong(iq3*p.Sq + iq1 + r) * (p.num_heads*D) + iq2*D;
        FOR_UNROLL (short d = 0; d < TD; ++d) {
            const float4 x = float4(o[d][4*i], o[d][4*i + 1], o[d][4*i + 2], o[d][4*i + 3])*inv[i];
            if constexpr (sizeof(DstT) == 4) {
                *(device float4 *) (prow + d*FA_NAX_FRAG + rc.x) = x;
            } else {
                *(device half4 *) (prow + d*FA_NAX_FRAG + rc.x) = half4(x);
            }
        }
    }
}

template [[host_name("kernel_flash_attn_nax_d64")]] kernel void
kernel_flash_attn_nax_d64<float>(constant KArgsFlashAttn &, device const half *,
                                 device const half *, device const half *, device float *, uint3,
                                 ushort, ushort);

template [[host_name("kernel_flash_attn_nax_d64_f16out")]] kernel void
kernel_flash_attn_nax_d64<half>(constant KArgsFlashAttn &, device const half *,
                                device const half *, device const half *, device half *, uint3,
                                ushort, ushort);

// ---------------------------------------------------------------------------------------------
// DiT input patchify: gather [batch, 64, 64] tiles of lq_latent | z_latent, Conv2d(32, hidden,
// kernel=2, stride=2) as a 128-wide GEMM, + x_embed_b -> [batch * 1024, hidden] F32.
// ---------------------------------------------------------------------------------------------

struct KArgsDitXEmbed {
    int rows;              // batch * tokens_per_tile
    int tokens_per_tile;   // 1024
    int side;              // 32 patches per side
    int latent_c;          // 16 channels per source latent
    int lh;
    int lw;
    int out_features;      // 1536
    int patch;             // 2
};

kernel void kernel_dit_x_embed(
        constant KArgsDitXEmbed & p [[buffer(0)]],
        device const float * lq_latent [[buffer(1)]],
        device const float * z_latent [[buffer(2)]],
        device const int2 * coords [[buffer(3)]],
        device const float * x_embed_w [[buffer(4)]],
        device const float * x_embed_b [[buffer(5)]],
        device float * dst [[buffer(6)]],
        uint2 tg [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr int TM = 32;
    constexpr int TN = 128;
    constexpr int KF = 128;   // latent_c * patch * patch

    threadgroup float sa[TM * KF];

    const int m0 = int(tg.x) * TM;
    const int b = m0 / p.tokens_per_tile;
    const int t0 = m0 - b * p.tokens_per_tile;
    const int2 hiwi = coords[b];
    const int kf = int(tid);                 // feature index 0 .. KF-1
    const int c = kf >> 2;
    const int ky = (kf >> 1) & 1;
    const int kx = kf & 1;
    const bool from_lq = c < p.latent_c;
    device const float * src = from_lq ? lq_latent : z_latent;
    const int cc = from_lq ? c : c - p.latent_c;
    const ulong plane = ulong(p.lh) * p.lw;
    device const float * sp = src + ulong(cc) * plane;

    FOR_UNROLL (int j = 0; j < TM; ++j) {
        const int t = t0 + j;
        const int py = t / p.side;
        const int px = t - py * p.side;
        const int h = hiwi.x + py * p.patch + ky;
        const int w = hiwi.y + px * p.patch + kx;
        float v = 0.0f;
        if (h < p.lh && w < p.lw) v = sp[ulong(h) * p.lw + w];
        sa[j * KF + kf] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    using tgt = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;
    using tdev = tensor<device float, dextents<int32_t, 2>, tensor_inline>;
    using tnoas = __tensor_ops_detail::__remove_addrspace_t<tdev>;
    auto ta = tgt(sa, dextents<int32_t, 2>(KF, TM));
    auto tw = tdev((device float *) x_embed_w, dextents<int32_t, 2>(KF, p.out_features));
    constexpr auto desc = matmul2d_descriptor(TM, TN, KF, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    device float * d0 = dst + ulong(m0) * p.out_features;
    for (int n0 = 0; n0 < p.out_features; n0 += TN) {
        const int tn = min(TN, p.out_features - n0);
        auto twt = tw.slice(0, n0);
        auto acc = op.template get_destination_cooperative_tensor<
            __tensor_ops_detail::__remove_addrspace_t<decltype(ta)>, tnoas, float>();
        FOR_UNROLL (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }
        op.run(ta, twt, acc);
        FOR_UNROLL (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            const auto coord = acc.get_multidimensional_index(i);
            acc[i] += x_embed_b[min(n0 + int(coord[0]), p.out_features - 1)];
        }
        auto dt = tdev(d0 + n0, dextents<int32_t, 2>(tn, TM),
                       array<int32_t, 2>({1, p.out_features}));
        acc.store(dt);
    }
}

// ---------------------------------------------------------------------------------------------
// DiT output: final_layer.linear (64 x 1536) + unpatchify into [batch, 16, 64, 64] F32.
// x is already modulated by norm_final(x) * (1 + scale) + shift.
// ---------------------------------------------------------------------------------------------

struct KArgsDitFinal {
    int rows;              // batch * tokens_per_tile
    int k;                 // 1536
    int channels;          // 16
    int side;              // 32 patches per side
    int patch;             // 2
    int tokens_per_tile;   // 1024
    int pad0;
    int pad1;
};

kernel void kernel_dit_final_unpatchify(
        constant KArgsDitFinal & p [[buffer(0)]],
        device const float * x [[buffer(1)]],
        device const float * final_w [[buffer(2)]],
        device const float * final_b [[buffer(3)]],
        device float * u_tiles [[buffer(4)]],
        uint2 tg [[threadgroup_position_in_grid]]) {
    using namespace mpp::tensor_ops;
    constexpr int TM = 64;
    constexpr int TN = 64;
    const int k = p.k;
    const int m0 = int(tg.x) * TM;
    auto ta = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        (device float *) x, dextents<int32_t, 2>(k, p.rows));
    auto tw = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        (device float *) final_w, dextents<int32_t, 2>(k, TN));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto at = ta.slice(0, m0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(at)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(tw)>, float>();
    FOR_UNROLL (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    op.run(at, tw, acc);

    const int out_side = p.side * p.patch;
    const ulong plane = ulong(out_side) * out_side;
    FOR_UNROLL (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto coord = acc.get_multidimensional_index(i);
        const int col = int(coord[0]);
        const int row = m0 + int(coord[1]);
        if (row >= p.rows) continue;
        const int b = row / p.tokens_per_tile;
        const int t = row - b * p.tokens_per_tile;
        const int ky = col / (p.patch * p.channels);
        const int rem = col - ky * (p.patch * p.channels);
        const int kx = rem / p.channels;
        const int c = rem - kx * p.channels;
        const int py = t / p.side;
        const int px = t - py * p.side;
        const int oh = py * p.patch + ky;
        const int ow = px * p.patch + kx;
        u_tiles[ulong(b) * p.channels * plane + ulong(c) * plane + ulong(oh) * out_side + ow] =
            acc[i] + final_b[col];
    }
}

// ---------------------------------------------------------------------------------------------
// DINOv2 patch embedding: 14x14x3 patches -> [batch * 1024, 588] staging (see kernel_dino_patch_embed),
// then a 588-wide GEMM + bias + pos_embed -> [batch * 1025, 1024] (CLS at token 0).
// ---------------------------------------------------------------------------------------------

struct KArgsDinoPatch {
    int tiles;             // batch
    int patch_side;        // 14
    int in_side;           // 448
    int tokens_side;       // 32
    int dim;               // 1024
    int patch;             // 14
    int pad0;
    int pad1;
};

// patches[gid][k] = crop[b][c][py*14 + ky][px*14 + kx] for k = (c*14 + ky)*14 + kx
kernel void kernel_dino_patch_gather(
        constant KArgsDinoPatch & p [[buffer(0)]],
        device const float * dino_crops [[buffer(1)]],
        device float * patches [[buffer(2)]],
        uint gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const int b = int(gid) / (p.tokens_side * p.tokens_side);
    const int t = int(gid) - b * (p.tokens_side * p.tokens_side);
    const int py = t / p.tokens_side;
    const int px = t - py * p.tokens_side;
    const int kfeat = 3 * p.patch * p.patch;
    const ulong in_plane = ulong(p.in_side) * p.in_side;
    device float * out = patches + ulong(b * p.tokens_side * p.tokens_side + t) * kfeat;
    for (int k = int(tid); k < kfeat; k += 128) {
        const int c = k / (p.patch * p.patch);
        const int rem = k - c * (p.patch * p.patch);
        const int ky = rem / p.patch;
        const int kx = rem - ky * p.patch;
        out[k] = dino_crops[ulong(b) * 3 * in_plane + ulong(c) * in_plane
                            + ulong(py * p.patch + ky) * p.in_side + (px * p.patch + kx)];
    }
}

// dst[(b * 1025 + 1 + t) * dim + d] = patches[b*1024+t] . patch_embed_w[d] + patch_embed_b[d]
//                                    + pos_embed_448[1 + t][d]
kernel void kernel_dino_patch_embed(
        constant KArgsDinoPatch & p [[buffer(0)]],
        device const float * patches [[buffer(1)]],
        device const float * patch_embed_w [[buffer(2)]],
        device const float * patch_embed_b [[buffer(3)]],
        device const float * pos_embed [[buffer(4)]],
        device float * dst [[buffer(5)]],
        uint2 tg [[threadgroup_position_in_grid]]) {
    using namespace mpp::tensor_ops;
    constexpr int TM = 64;
    constexpr int TN = 128;
    const int tpr = p.tokens_side * p.tokens_side;
    const int kfeat = 3 * p.patch * p.patch;
    const int m0 = int(tg.x) * TM;
    auto ta = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        (device float *) patches, dextents<int32_t, 2>(kfeat, p.tiles * tpr));
    auto tw = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        (device float *) patch_embed_w, dextents<int32_t, 2>(kfeat, p.dim));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    const int n0 = int(tg.y) * TN;
    auto at = ta.slice(0, m0);
    auto wt = tw.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(at)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(wt)>, float>();
    FOR_UNROLL (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    op.run(at, wt, acc);

    const int b = m0 / tpr;
    const int t0 = m0 - b * tpr;
    const int tn = min(TN, p.dim - n0);
    FOR_UNROLL (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto coord = acc.get_multidimensional_index(i);
        const int n = min(n0 + int(coord[0]), p.dim - 1);
        const int t = t0 + int(coord[1]);
        acc[i] += patch_embed_b[n] + pos_embed[ulong(t + 1) * p.dim + n];
    }
    auto dt = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        dst + ulong(b * (tpr + 1) + 1 + t0) * p.dim + n0, dextents<int32_t, 2>(tn, TM),
        array<int32_t, 2>({1, p.dim}));
    acc.store(dt);
}

// CLS token row: dst[(b * 1025) * dim + d] = pos_embed[0][d] (cls_token folded in by the caller).
kernel void kernel_dino_cls_embed(
        constant KArgsDinoPatch & p [[buffer(0)]],
        device const float * pos_embed [[buffer(1)]],
        device float * dst [[buffer(2)]],
        uint gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const int b = int(gid);
    const int tpr = p.tokens_side * p.tokens_side;
    device float * row = dst + ulong(b * (tpr + 1)) * p.dim;
    for (int d = int(tid); d < p.dim; d += 256) row[d] = pos_embed[d];
}

// [tiles * 1025, dim] -> [tiles * 1024, dim], dropping the CLS row of every tile.
kernel void kernel_strip_cls_token(
        constant KArgsDinoPatch & p [[buffer(0)]],
        device const float * src [[buffer(1)]],
        device float * dst [[buffer(2)]],
        uint gid [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const int tpr = p.tokens_side * p.tokens_side;
    const int b = int(gid) / tpr;
    const int t = int(gid) - b * tpr;
    device const float * s = src + ulong(b * (tpr + 1) + 1 + t) * p.dim;
    device float * d = dst + ulong(gid) * p.dim;
    for (int j = int(tid); j < p.dim; j += 128) d[j] = s[j];
}

// ---------------------------------------------------------------------------------------------
// DINOv2 input: crop (ph_s, pw_s) .. (ph_e, pw_e) in pixels from the [-1, 1] LQ image, bicubic to
// 448x448 (align_corners=False, a = -0.75, edge-clamped taps like F.interpolate), clip to [0, 1],
// ImageNet normalize.
// ---------------------------------------------------------------------------------------------

struct KArgsDinoCrop {
    int tiles;        // batch
    int channels;     // 3
    int in_h;
    int in_w;
    int out_side;     // 448
    int boundary_mode;// 0 = clamp taps to the crop edge (torch, unit weight sum), 1 = zero taps
    int pad0;
    int pad1;
};

constant float kImagenetMean[3] = {0.485f, 0.456f, 0.406f};
constant float kImagenetInvStd[3] = {1.0f / 0.229f, 1.0f / 0.224f, 1.0f / 0.225f};

static inline float bicubic_w(float x, float a) {
    x = fabs(x);
    if (x <= 1.0f) return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
    if (x < 2.0f) return (((x - 5.0f) * x + 8.0f) * x - 4.0f) * a;
    return 0.0f;
}

kernel void kernel_dino_crop_bicubic_norm(
        constant KArgsDinoCrop & p [[buffer(0)]],
        device const float * lq_rgb [[buffer(1)]],
        device const int4 * bounds [[buffer(2)]],   // (ph_s, pw_s, ph_e, pw_e) per tile
        device float * dino_crops [[buffer(3)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const int b = int(tgpig.x);
    const int oy = int(tgpig.y);
    const int os = p.out_side;
    const int4 bd = bounds[b];
    const int ch = bd.z - bd.x;   // crop height
    const int cw = bd.w - bd.y;   // crop width
    const float sy = float(ch) / float(os);
    const float sx = float(cw) / float(os);
    const float cy = (float(oy) + 0.5f) * sy - 0.5f;
    const int iy0 = int(floor(cy));
    float wy[4];
    FOR_UNROLL (int i = 0; i < 4; ++i) {
        wy[i] = bicubic_w(float(i + iy0 - 1) - cy, -0.75f);
    }
    const ulong in_plane = ulong(p.in_h) * p.in_w;
    const ulong out_plane = ulong(os) * os;
    device float * out_row = dino_crops + ulong(b) * p.channels * out_plane + ulong(oy) * os;

    for (int ox = int(tid); ox < os; ox += 448) {
        const float cx = (float(ox) + 0.5f) * sx - 0.5f;
        const int ix0 = int(floor(cx));
        float wx[4];
        FOR_UNROLL (int i = 0; i < 4; ++i) {
            wx[i] = bicubic_w(float(i + ix0 - 1) - cx, -0.75f);
        }
        float acc[3] = {0.0f, 0.0f, 0.0f};
        FOR_UNROLL (int j = 0; j < 4; ++j) {
            int yy = iy0 + j - 1;
            if (yy < 0 || yy >= ch) {
                if (p.boundary_mode) continue;
                yy = clamp(yy, 0, ch - 1);
            }
            FOR_UNROLL (int i = 0; i < 4; ++i) {
                int xx = ix0 + i - 1;
                if (xx < 0 || xx >= cw) {
                    if (p.boundary_mode) continue;
                    xx = clamp(xx, 0, cw - 1);
                }
                const float w = wy[j] * wx[i];
                const ulong off = ulong(bd.x + yy) * p.in_w + (bd.y + xx);
                FOR_UNROLL (int c = 0; c < 3; ++c) {
                    acc[c] += w * (0.5f * lq_rgb[ulong(c) * in_plane + off] + 0.5f);
                }
            }
        }
        FOR_UNROLL (int c = 0; c < 3; ++c) {
            const float v = (clamp(acc[c], 0.0f, 1.0f) - kImagenetMean[c]) * kImagenetInvStd[c];
            out_row[ulong(c) * out_plane + ox] = v;
        }
    }
}
