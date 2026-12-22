/* pf_loop_metal.m — Native Apple Silicon Metal FP16 Tensor-Core + Fused Flash-DiffAttnV2
 * Engine for pf-Loop.
 *
 * Zero third-party dependencies (Apple Metal + MetalPerformanceShaders only).
 * Designed to run standalone OR concurrently with Direct _ANEClient via heterogeneous
 * work-stealing across Apple Silicon's ANE + 40-core GPU!
 *
 * Key architectural optimizations:
 *   1. Zero-copy GPU-side gather of folded emb.f16 + 8-head Q8 Byte-Polynomial Engram + s_det[8]
 *   2. Token-major [N, C] FP16 activations fed directly into MPSMatrixMultiplication (Apple9 FP16
 *      Tensor Cores, transposeRight=YES, zero weight transposes)
 *   3. Fused Flash-DiffAttnV2 kernel:
 *        - Tq=8 queries per threadgroup (256 threads = 8 SIMD groups) with 8x K/V SRAM reuse
 *        - Exact per-head unweighted Q/K/V RMSNorm, ALiBi slopes, token-wise lambda(x)
 *        - Segment-bounded key loop [seg_start, seg_end): 0 wasted FLOPs on cross-doc tokens,
 *          zero [W, W] DRAM materialization!
 *   4. Precomputed static Engram keys k_gate = wk(nm(e_mem)) reused across all loops k=1..4
 *   5. Zero-copy split GEMM for Varloop rank-64 anchor down([h, h0]) via MPS beta=0 + beta=1
 *   6. Single MTLCommandBuffer per batch with exact FP32 accumulation in norms, softmax & Jeva head
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include "pf_loop_metal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <unistd.h>

#define ML_W            256
#define ML_DMEM_ENG     64
#define ML_SDET         8
#define ML_DMEM         72
#define ML_RANK         64
#define ML_NOUT         35
#define ML_MAX_LOOPS    4
#define ML_N_TENSORS    75
#define ML_ALIGN        256u

static double ml_now_ms(void) {
    struct timeval tv; gettimeofday(&tv, NULL);
    return tv.tv_sec * 1e3 + tv.tv_usec * 1e-3;
}

static size_t ml_align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

/* Embedded Metal Shading Language kernels — exact math match to train/pf_loop_model.py */
static NSString *const kPfLoopMSL = @R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint  ML_W        = 256u;
constant uint  ML_DMEM_ENG = 64u;
constant uint  ML_DMEM     = 72u;
constant uint  ENG_BOS     = 0u;
constant uint  ENG_EOS     = 1u;
constant uint  ENG_PAD     = 2u;
constant uint  ENG_BOS_B   = 0x11111111u;
constant uint  ENG_EOS_B   = 0x22222222u;
constant ulong ENG_M1      = 0x9E3779B97F4A7C15ul;
constant ulong ENG_M2      = 0xBF58476D1CE4E5B9ul;
constant ulong ENG_M3      = 0x94D049BB133111EBul;
constant ulong ENG_SEED_BP = 0xC6A4A7935BD1E995ul;
constant ulong ENG_SEED_BR = 0x517CC1B727220A95ul;
constant ulong ENG_SEED_SH = 0x9E3779B185EBCA87ul;
constant float INV_SQRT8   = 0.3535533905932738f;
constant float INV_SQRT72  = 0.11785113019775793f;
constant float EPS_NORM    = 1e-6f;

constant ulong ENG_SEEDS[6] = {
    0x243F6A8885A308D3ul,
    0x13198A2E03707344ul,
    0xA4093822299F31D0ul,
    0x082EFA98EC4E6C89ul,
    0x452821E638D01377ul,
    0xBE5466CF34E90C6Cul,
};

inline uint mix2(ulong seed, uint a, uint b, ulong mask) {
    ulong h = seed ^ (ulong(a) * ENG_M1) ^ (ulong(b) * ENG_M2);
    h = (h ^ (h >> 30)) * ENG_M3;
    return uint((h ^ (h >> 31)) & mask);
}

inline uint mix3(ulong seed, uint a, uint b, uint c, ulong mask) {
    ulong h = seed ^ (ulong(a) * ENG_M1) ^ (ulong(b) * ENG_M2) ^ (ulong(c) * ENG_M3);
    h = (h ^ (h >> 30)) * ENG_M2;
    return uint((h ^ (h >> 31)) & mask);
}

inline float fast_sigmoid(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + exp(-x))) : (exp(x) / (1.0f + exp(x)));
}

inline float fast_silu(float x) {
    return x * fast_sigmoid(x);
}

inline float softcap_f(float x, float cap) {
    return cap * tanh(x / cap);
}

/* 1a. Compute contiguous segment bounds [seg_lo, seg_hi) for each window (1 threadgroup per window) */
kernel void k_seg_bounds(
    device const int     *seg      [[buffer(0)]],
    device       ushort2 *bounds   [[buffer(1)]],
    uint                  b        [[threadgroup_position_in_grid]],
    uint                  t        [[thread_position_in_threadgroup]])
{
    threadgroup int s_seg[256];
    uint base = b * ML_W;
    int my_seg = seg[base + t];
    s_seg[t] = my_seg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (my_seg == 0) {
        bounds[base + t] = ushort2(0, 0);
        return;
    }
    int lo = int(t);
    while (lo > 0 && s_seg[lo - 1] == my_seg) lo--;
    int hi = int(t) + 1;
    while (hi < 256 && s_seg[hi] == my_seg) hi++;
    bounds[base + t] = ushort2(ushort(lo), ushort(hi));
}

/* 1b. Zero-copy gather of emb.f16 -> l2_unit_norm(x)*vm into h [N, C]
 *     1 SIMD group (32 threads) per token n. */
kernel void k_gather_x(
    device const int     *ids      [[buffer(0)]],
    device const uchar   *vm       [[buffer(1)]],
    device const half    *emb      [[buffer(2)]],
    device       half    *h_out    [[buffer(3)]],
    constant     uint    &C        [[buffer(4)]],
    constant     uint    &vocab    [[buffer(5)]],
    uint                  n        [[threadgroup_position_in_grid]],
    uint                  lane     [[thread_index_in_simdgroup]])
{
    uint off_out = n * C;
    uchar v = vm[n];
    int id = ids[n];
    if (v == 0 || id < 0 || uint(id) >= vocab) {
        for (uint c = lane; c < C; c += 32u) h_out[off_out + c] = half(0.0h);
        return;
    }
    ulong emb_off = ulong(id) * ulong(C);
    float ss = 0.0f;
    for (uint c = lane; c < C; c += 32u) {
        float x = float(emb[emb_off + c]);
        ss += x * x;
    }
    ss = simd_sum(ss);
    float inv = rsqrt(ss / float(C) + EPS_NORM);
    for (uint c = lane; c < C; c += 32u) {
        h_out[off_out + c] = half(float(emb[emb_off + c]) * inv);
    }
}

/* 1c. Zero-copy 8-head Q8 Byte-Polynomial Engram + s_det[8] -> e_mem [N, 72]
 *     1 threadgroup (64 threads) per token n. */
kernel void k_gather_emem(
    device const int     *ids      [[buffer(0)]],
    device const int     *seg      [[buffer(1)]],
    device const uchar   *vm       [[buffer(2)]],
    device const float   *sdet     [[buffer(3)]],
    device const uchar   *eng_raw  [[buffer(4)]],
    device const uint    *canon    [[buffer(5)]],
    device const uint    *pref3    [[buffer(6)]],
    device const uint    *suff3    [[buffer(7)]],
    device const uint    *shape    [[buffer(8)]],
    device       half    *e_mem    [[buffer(9)]],
    constant     uint    &vocab    [[buffer(10)]],
    constant     ulong   &eng_mask [[buffer(11)]],
    uint                  n        [[threadgroup_position_in_grid]],
    uint                  tid      [[thread_position_in_threadgroup]])
{
    threadgroup uint h_idx[8];
    uint out_off = n * ML_DMEM;
    uchar v = vm[n];
    if (v == 0) {
        e_mem[out_off + tid] = half(0.0h);
        if (tid < 8u) e_mem[out_off + ML_DMEM_ENG + tid] = half(0.0h);
        return;
    }
    if (tid == 0u) {
        uint b = n / ML_W;
        int  t = int(n % ML_W);
        uint base = b * ML_W;
        int  sg = seg[n];

        auto get_id = [&](int pos) -> int {
            if (pos < 0 || pos >= int(ML_W)) return -1;
            uint idx = base + uint(pos);
            if (vm[idx] == 0 || seg[idx] != sg) return -1;
            int id = ids[idx];
            return (id >= 0 && uint(id) < vocab) ? id : -1;
        };

        int id0  = get_id(t);
        int idm1 = get_id(t - 1);
        int idm2 = get_id(t - 2);
        int idp1 = get_id(t + 1);
        int idp2 = get_id(t + 2);

        uint c0     = (id0  >= 0) ? canon[id0]  : ENG_PAD;
        uint cm1    = (idm1 >= 0) ? canon[idm1] : ENG_BOS;
        uint cm2    = (idm2 >= 0) ? canon[idm2] : ENG_BOS;
        uint cp1    = (idp1 >= 0) ? canon[idp1] : ENG_EOS;
        uint cp2    = (idp2 >= 0) ? canon[idp2] : ENG_EOS;
        uint p0     = (id0  >= 0) ? pref3[id0]  : 0u;
        uint suf0   = (id0  >= 0) ? suff3[id0]  : 0u;
        uint s0     = (id0  >= 0) ? shape[id0]  : ENG_PAD;
        uint sm1    = (idm1 >= 0) ? shape[idm1] : ENG_BOS;
        uint sp1    = (idp1 >= 0) ? shape[idp1] : ENG_EOS;
        uint suf_m1 = (idm1 >= 0) ? suff3[idm1] : ENG_BOS_B;
        uint prf_p1 = (idp1 >= 0) ? pref3[idp1] : ENG_EOS_B;

        h_idx[0] = mix2(ENG_SEEDS[0], cm1, c0, eng_mask);
        h_idx[1] = mix2(ENG_SEEDS[1], c0, cp1, eng_mask);
        h_idx[2] = mix3(ENG_SEEDS[2], cm2, cm1, c0, eng_mask);
        h_idx[3] = mix3(ENG_SEEDS[3], cm1, c0, cp1, eng_mask);
        h_idx[4] = mix3(ENG_SEEDS[4], c0, cp1, cp2, eng_mask);
        h_idx[5] = mix2(ENG_SEEDS[5], cm1, cp1, eng_mask);
        ulong hb_l = ENG_SEED_BP ^ (ulong(suf_m1) * ENG_M1) ^ (ulong(p0) * ENG_M2) ^ (ulong(suf0) * ENG_M3);
        ulong hb_r = ENG_SEED_BR ^ (ulong(suf0) * ENG_M1) ^ (ulong(prf_p1) * ENG_M2);
        ulong hb   = ((hb_l ^ hb_r) ^ ((hb_l ^ hb_r) >> 30)) * ENG_M2;
        h_idx[6] = uint((hb ^ (hb >> 31)) & eng_mask);
        h_idx[7] = mix3(ENG_SEED_SH, sm1, s0, sp1, eng_mask);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc = 0.0f;
    for (uint k = 0u; k < 8u; k++) {
        ulong row_off = ulong(h_idx[k]) * 66ul;
        ushort sc_u = ushort(eng_raw[row_off]) | (ushort(eng_raw[row_off + 1ul]) << 8);
        float sc = float(as_type<half>(sc_u)) * INV_SQRT8;
        char qv = as_type<char>(eng_raw[row_off + 2ul + ulong(tid)]);
        acc += sc * float(qv);
    }
    e_mem[out_off + tid] = half(acc);
    if (tid < 8u) {
        e_mem[out_off + ML_DMEM_ENG + tid] = half(sdet[n * 8u + tid]);
    }
}

/* 2. Affine RMSNorm * vm: y = (x * rsqrt(mean(x^2) + 1e-6) * w) * vm (1 SIMD group per token) */
kernel void k_rmsnorm(
    device const half  *x     [[buffer(0)]],
    device const half  *w     [[buffer(1)]],
    device const uchar *vm    [[buffer(2)]],
    device       half  *y     [[buffer(3)]],
    constant     uint  &C     [[buffer(4)]],
    uint                n     [[threadgroup_position_in_grid]],
    uint                lane  [[thread_index_in_simdgroup]])
{
    uint off = n * C;
    if (vm[n] == 0) {
        for (uint c = lane; c < C; c += 32u) y[off + c] = half(0.0h);
        return;
    }
    float ss = 0.0f;
    for (uint c = lane; c < C; c += 32u) {
        float v = float(x[off + c]);
        ss += v * v;
    }
    ss = simd_sum(ss);
    float inv = rsqrt(ss / float(C) + EPS_NORM);
    for (uint c = lane; c < C; c += 32u) {
        y[off + c] = half(float(x[off + c]) * inv * float(w[c]));
    }
}

/* 3. Prelude dual-dilation depthwise conv: out = SiLU(dw1 k=5 d=1) + SiLU(dw2 k=5 d=2) */
kernel void k_prelude_dw(
    device const half *u      [[buffer(0)]],
    device const half *w1     [[buffer(1)]],
    device const half *b1     [[buffer(2)]],
    device const half *w2     [[buffer(3)]],
    device const half *b2     [[buffer(4)]],
    device       half *out    [[buffer(5)]],
    constant     uint &C      [[buffer(6)]],
    uint2              gid    [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint n = gid.y;
    if (c >= C) return;
    uint b = n / ML_W;
    int  t = int(n % ML_W);
    uint base = b * ML_W;

    float s1 = float(b1[c]);
    float s2 = float(b2[c]);
    uint wo = c * 5u;
    for (int k = 0; k < 5; k++) {
        int p1 = t + (k - 2);
        if (p1 >= 0 && p1 < int(ML_W)) {
            s1 += float(u[(base + uint(p1)) * C + c]) * float(w1[wo + uint(k)]);
        }
        int p2 = t + (k - 2) * 2;
        if (p2 >= 0 && p2 < int(ML_W)) {
            s2 += float(u[(base + uint(p2)) * C + c]) * float(w2[wo + uint(k)]);
        }
    }
    out[n * C + c] = half(fast_silu(s1) + fast_silu(s2));
}

/* 4. Dory nGPT hypersphere residual interpolation (in-place on h):
 *    y_n = l2_unit_norm(y * vm); h = l2_unit_norm(h + alpha * (y_n - h)) * vm
 *    (alpha is pre-clamped to [0.01, 0.50] in core.f16!)
 *    Optionally writes u_norm = rmsnorm(h, next_w) * vm in the SAME pass! */
kernel void k_ngpt_lerp(
    device       half  *h      [[buffer(0)]],
    device const half  *y      [[buffer(1)]],
    device const half  *alpha  [[buffer(2)]],
    device const uchar *vm     [[buffer(3)]],
    device const half  *next_w [[buffer(4)]],
    device       half  *u_out  [[buffer(5)]],
    constant     uint  &C      [[buffer(6)]],
    constant     uint  &do_nxt [[buffer(7)]],
    uint                n      [[threadgroup_position_in_grid]],
    uint                lane   [[thread_index_in_simdgroup]])
{
    uint off = n * C;
    if (vm[n] == 0) {
        for (uint c = lane; c < C; c += 32u) {
            h[off + c] = half(0.0h);
            if (do_nxt) u_out[off + c] = half(0.0h);
        }
        return;
    }
    float yss = 0.0f;
    for (uint c = lane; c < C; c += 32u) {
        float yv = float(y[off + c]);
        yss += yv * yv;
    }
    float inv_y = rsqrt(simd_sum(yss) / float(C) + EPS_NORM);

    float hss = 0.0f;
    for (uint c = lane; c < C; c += 32u) {
        float hv = float(h[off + c]);
        float yv = float(y[off + c]) * inv_y;
        float a  = float(alpha[c]);
        float nv = hv + a * (yv - hv);
        hss += nv * nv;
    }
    float inv_h = rsqrt(simd_sum(hss) / float(C) + EPS_NORM);

    for (uint c = lane; c < C; c += 32u) {
        float hv = float(h[off + c]);
        float yv = float(y[off + c]) * inv_y;
        float a  = float(alpha[c]);
        float nv = (hv + a * (yv - hv)) * inv_h;
        h[off + c] = half(nv);
        if (do_nxt) {
            /* Since nv already has unit RMSNorm (up to eps), rmsnorm(nv) == nv * next_w!
             * Wait: compute exact scale to be bit-identical even with FP16 rounding of nv. */
            u_out[off + c] = half(nv * float(next_w[c]));
        }
    }
}

/* 5. SwiGLU activation: u [N, 2*FF] -> out [N, FF] = silu(u[:FF]) * u[FF:] */
kernel void k_swiglu(
    device const half *u    [[buffer(0)]],
    device       half *out  [[buffer(1)]],
    constant     uint &FF   [[buffer(2)]],
    uint2              gid  [[thread_position_in_grid]])
{
    uint f = gid.x;
    uint n = gid.y;
    if (f >= FF) return;
    uint u_off = n * (2u * FF);
    float a = float(u[u_off + f]);
    float b = float(u[u_off + FF + f]);
    out[n * FF + f] = half(fast_silu(a) * b);
}

/* 6a. Qwen4 signed-sqrt Engram gate pre-conv: gv = sigmoid(sign(raw)*sqrt(|raw|+1e-5)) * vm * e_mem */
kernel void k_engram_gv(
    device const half  *q      [[buffer(0)]],
    device const half  *k      [[buffer(1)]],
    device const half  *e_mem  [[buffer(2)]],
    device const uchar *vm     [[buffer(3)]],
    device       half  *gv     [[buffer(4)]],
    uint2               gid    [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint n = gid.y;
    if (d >= ML_DMEM) return;
    uint idx = n * ML_DMEM + d;
    if (vm[n] == 0) {
        gv[idx] = half(0.0h);
        return;
    }
    float raw = float(q[idx]) * float(k[idx]) * INV_SQRT72;
    float sgn = (raw > 0.0f) ? 1.0f : ((raw < 0.0f) ? -1.0f : 0.0f);
    float ss  = sgn * sqrt(fabs(raw) + 1e-5f);
    float g   = fast_sigmoid(ss);
    gv[idx] = half(g * float(e_mem[idx]));
}

/* 6b. Engram gate dilated depthwise conv (k=3, dil=2): out = gv + silu(dw(gv)) * vm */
kernel void k_engram_dw(
    device const half  *gv   [[buffer(0)]],
    device const half  *w    [[buffer(1)]],
    device const half  *b    [[buffer(2)]],
    device const uchar *vm   [[buffer(3)]],
    device       half  *out  [[buffer(4)]],
    uint2               gid  [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint n = gid.y;
    if (d >= ML_DMEM) return;
    uint idx = n * ML_DMEM + d;
    if (vm[n] == 0) {
        out[idx] = half(0.0h);
        return;
    }
    uint win = n / ML_W;
    int  t   = int(n % ML_W);
    uint base = win * ML_W;
    float s = float(b[d]);
    uint wo = d * 3u;
    int p0 = t - 2;
    int p2 = t + 2;
    if (p0 >= 0)          s += float(gv[(base + uint(p0)) * ML_DMEM + d]) * float(w[wo + 0u]);
    s += float(gv[idx]) * float(w[wo + 1u]);
    if (p2 < int(ML_W))   s += float(gv[(base + uint(p2)) * ML_DMEM + d]) * float(w[wo + 2u]);
    out[idx] = half(float(gv[idx]) + fast_silu(s));
}

/* 7a. SiLU activation in-place on [N, R] */
kernel void k_silu_inplace(
    device half *x [[buffer(0)]],
    uint         i [[thread_position_in_grid]])
{
    x[i] = half(fast_silu(float(x[i])));
}

/* 7b. Varloop step modulation:
 *     If use_gate: g = sigmoid(g_raw + up_b); h = l2_unit_norm(h + g*(h0 - h)) * vm
 *     Then: h = l2_unit_norm((h * step_scale[k] + step_shift[k]) * vm) * vm */
kernel void k_varloop_step(
    device       half  *h          [[buffer(0)]],
    device const half  *h0         [[buffer(1)]],
    device const half  *g_raw      [[buffer(2)]],
    device const half  *up_b       [[buffer(3)]],
    device const half  *step_scale [[buffer(4)]],
    device const half  *step_shift [[buffer(5)]],
    device const uchar *vm         [[buffer(6)]],
    constant     uint  &C          [[buffer(7)]],
    constant     uint  &use_gate   [[buffer(8)]],
    uint                n          [[threadgroup_position_in_grid]],
    uint                lane       [[thread_index_in_simdgroup]])
{
    uint off = n * C;
    if (vm[n] == 0) {
        for (uint c = lane; c < C; c += 32u) h[off + c] = half(0.0h);
        return;
    }
    if (use_gate) {
        float ss = 0.0f;
        for (uint c = lane; c < C; c += 32u) {
            float hv = float(h[off + c]);
            float h0v = float(h0[off + c]);
            float g = fast_sigmoid(float(g_raw[off + c]) + float(up_b[c]));
            float nv = hv + g * (h0v - hv);
            ss += nv * nv;
        }
        float inv = rsqrt(simd_sum(ss) / float(C) + EPS_NORM);
        for (uint c = lane; c < C; c += 32u) {
            float hv = float(h[off + c]);
            float h0v = float(h0[off + c]);
            float g = fast_sigmoid(float(g_raw[off + c]) + float(up_b[c]));
            h[off + c] = half((hv + g * (h0v - hv)) * inv);
        }
    }
    float ss2 = 0.0f;
    for (uint c = lane; c < C; c += 32u) {
        float v = float(h[off + c]) * float(step_scale[c]) + float(step_shift[c]);
        ss2 += v * v;
    }
    float inv2 = rsqrt(simd_sum(ss2) / float(C) + EPS_NORM);
    for (uint c = lane; c < C; c += 32u) {
        float v = float(h[off + c]) * float(step_scale[c]) + float(step_shift[c]);
        h[off + c] = half(v * inv2);
    }
}

/* 8a. Per-head unweighted Q, K, V RMSNorm in-place on qkv [N, 3*C]
 *     1 SIMD group (32 threads, 2 elems/lane) per (token n, head_slot h in 0..3*NH-1) */
kernel void k_qkv_head_rmsnorm(
    device       half *qkv   [[buffer(0)]],
    constant     uint &n_tot [[buffer(1)]],
    uint               gid   [[threadgroup_position_in_grid]],
    uint               lane  [[thread_index_in_simdgroup]])
{
    /* Each head has hd = 64 elements! */
    uint base = gid * 64u;
    float a = float(qkv[base + 2u * lane]);
    float b = float(qkv[base + 2u * lane + 1u]);
    float ss = simd_sum(a * a + b * b);
    float inv = rsqrt(ss * (1.0f / 64.0f) + EPS_NORM);
    qkv[base + 2u * lane]      = half(a * inv);
    qkv[base + 2u * lane + 1u] = half(b * inv);
}

/* 8b. DiffAttnV2 token-wise lambda: lam[n, p] = sigmoid(dot(hn[n], wlam[p]) + blam[p]) * 0.85
 *     1 SIMD group per (token n, pair p in 0..NP-1) */
kernel void k_diff_lambda(
    device const half *hn    [[buffer(0)]],
    device const half *wlam  [[buffer(1)]],
    device const half *blam  [[buffer(2)]],
    device       half *lam   [[buffer(3)]],
    constant     uint &C     [[buffer(4)]],
    constant     uint &NP    [[buffer(5)]],
    uint2              tgp   [[threadgroup_position_in_grid]],
    uint               lane  [[thread_index_in_simdgroup]])
{
    uint p = tgp.x;
    uint n = tgp.y;
    uint h_off = n * C;
    uint w_off = p * C;
    float acc = 0.0f;
    for (uint c = lane; c < C; c += 32u) {
        acc += float(hn[h_off + c]) * float(wlam[w_off + c]);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        lam[n * NP + p] = half(fast_sigmoid(acc + float(blam[p])) * 0.85f);
    }
}

/* 8c. FUSED FLASH-DIFFATTN V2!
 *     - Tq = 8 queries per threadgroup (256 threads = 8 SIMD groups of 32 threads)
 *     - Tj = 16 keys per threadgroup SRAM tile (8x K/V DRAM reuse!)
 *     - Skips ALL out-of-segment tiles and tokens cleanly via precomputed seg_bounds!
 *     - Exact online softmax in FP32 for paired heads (2p, 2p+1) + DiffV2 subtraction (O0 - lam * O1)
 *     - Zero [W, W] attention matrix allocated in DRAM!
 *     Grid: threadgroups = (32 [=256/8], NP [=3], B) */
kernel void k_flash_diffattn_v2(
    device const half    *qkv      [[buffer(0)]],
    device const half    *lam_buf  [[buffer(1)]],
    device const int     *seg      [[buffer(2)]],
    device const ushort2 *bounds   [[buffer(3)]],
    device       half    *y_out    [[buffer(4)]],
    constant     uint    &C        [[buffer(5)]],
    constant     uint    &NH       [[buffer(6)]],
    uint3                 tgp      [[threadgroup_position_in_grid]],
    uint                  tid      [[thread_index_in_threadgroup]],
    uint                  sg       [[simdgroup_index_in_threadgroup]],
    uint                  lane     [[thread_index_in_simdgroup]])
{
    constexpr uint TQ = 8u;
    constexpr uint TJ = 16u;
    uint t0 = tgp.x * TQ;
    uint p  = tgp.y;
    uint b  = tgp.z;
    uint NP = NH >> 1;
    uint t  = t0 + sg;
    uint win_base = b * ML_W;
    uint n_q = win_base + t;
    uint C3 = 3u * C;

    /* Shared tile for Tj=16 keys: K[16][64 half2], V[16][64 half2] (16 KB total) */
    threadgroup half2 s_k[TJ * 64u];
    threadgroup half2 s_v[TJ * 64u];
    threadgroup int   s_seg[TJ];
    threadgroup uint  s_lo[TQ];
    threadgroup uint  s_hi[TQ];

    int my_seg = seg[n_q];
    ushort2 my_b = bounds[n_q];
    if (lane == 0u) {
        s_lo[sg] = (my_seg != 0) ? uint(my_b.x) : ML_W;
        s_hi[sg] = (my_seg != 0) ? uint(my_b.y) : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint j_min = ML_W;
    uint j_max = 0u;
    for (uint q = 0u; q < TQ; q++) {
        j_min = min(j_min, s_lo[q]);
        j_max = max(j_max, s_hi[q]);
    }

    device half2 *y_out2 = (device half2 *)y_out;
    uint y2_off = (n_q * C + p * 128u) >> 1;
    if (j_min >= j_max) {
        if (my_seg == 0) {
            y_out2[y2_off + lane]       = half2(0.0h);
            y_out2[y2_off + 32u + lane] = half2(0.0h);
        }
        return;
    }

    /* Pre-multiply Q and slopes by LOG2E so softmax uses native hardware exp2()! */
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float Q_SC  = 0.125f * LOG2E;
    device const half2 *qkv2 = (device const half2 *)qkv;
    uint C3_2 = C3 >> 1;
    uint q2_off = n_q * C3_2 + p * 64u;
    float2 q0 = (my_seg != 0) ? float2(qkv2[q2_off + lane]) * Q_SC : float2(0.0f);
    float2 q1 = (my_seg != 0) ? float2(qkv2[q2_off + 32u + lane]) * Q_SC : float2(0.0f);

    float slope0 = exp2(-8.0f * float(2u * p + 1u) / float(NH)) * LOG2E;
    float slope1 = exp2(-8.0f * float(2u * p + 2u) / float(NH)) * LOG2E;

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float2 o0_0 = float2(0.0f), o0_1 = float2(0.0f);
    float2 o1_0 = float2(0.0f), o1_1 = float2(0.0f);

    uint k2_col = (C + p * 128u) >> 1;
    uint v2_col = (2u * C + p * 128u) >> 1;

    for (uint jb = j_min; jb < j_max; jb += TJ) {
        uint tlen = min(TJ, j_max - jb);

        /* Cooperative half2 load: 256 threads load 16*64 half2 = 4 half2s/thread! */
        if (tid < tlen) {
            s_seg[tid] = seg[win_base + jb + tid];
        }
        for (uint idx = tid; idx < tlen * 64u; idx += 256u) {
            uint jj = idx >> 6;
            uint cc = idx & 63u;
            uint n_k = win_base + jb + jj;
            s_k[idx] = qkv2[n_k * C3_2 + k2_col + cc];
            s_v[idx] = qkv2[n_k * C3_2 + v2_col + cc];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (my_seg != 0) {
            for (uint jj = 0u; jj < tlen; jj++) {
                if (s_seg[jj] != my_seg) continue;
                uint row = jj * 64u;
                float2 k0 = float2(s_k[row + lane]);
                float2 k1 = float2(s_k[row + 32u + lane]);

                float dist = float(abs(int(t) - int(jb + jj)));
                float sc0 = simd_sum(dot(q0, k0)) - slope0 * dist;
                float sc1 = simd_sum(dot(q1, k1)) - slope1 * dist;

                float2 v0 = float2(s_v[row + lane]);
                float2 v1 = float2(s_v[row + 32u + lane]);

                float nm0 = max(m0, sc0);
                float a0  = exp2(m0 - nm0);
                float p0  = exp2(sc0 - nm0);
                l0   = l0 * a0 + p0;
                o0_0 = o0_0 * a0 + p0 * v0;
                o0_1 = o0_1 * a0 + p0 * v1;
                m0   = nm0;

                float nm1 = max(m1, sc1);
                float a1  = exp2(m1 - nm1);
                float p1  = exp2(sc1 - nm1);
                l1   = l1 * a1 + p1;
                o1_0 = o1_0 * a1 + p1 * v0;
                o1_1 = o1_1 * a1 + p1 * v1;
                m1   = nm1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (my_seg == 0 || l0 <= 0.0f) {
        y_out2[y2_off + lane]       = half2(0.0h);
        y_out2[y2_off + 32u + lane] = half2(0.0h);
        return;
    }

    float inv0 = 1.0f / l0;
    float inv1 = 1.0f / l1;
    float lam  = float(lam_buf[n_q * NP + p]);

    y_out2[y2_off + lane]       = half2(o0_0 * inv0 - lam * o1_0 * inv1);
    y_out2[y2_off + 32u + lane] = half2(o0_1 * inv0 - lam * o1_1 * inv1);
}

/* 9. Varloop AttnRes depth mixer over states[0..K-1] (K = n_loops + 1 <= 5)
 *    1 SIMD group per token n. */
kernel void k_attn_res(
    device const half  *states  [[buffer(0)]],
    device const half  *q_proj  [[buffer(1)]],
    device const uchar *vm      [[buffer(2)]],
    device       half  *h_mix   [[buffer(3)]],
    constant     uint  &C       [[buffer(4)]],
    constant     uint  &N       [[buffer(5)]],
    constant     uint  &K       [[buffer(6)]],
    uint                n       [[threadgroup_position_in_grid]],
    uint                lane    [[thread_index_in_simdgroup]])
{
    uint out_off = n * C;
    if (vm[n] == 0) {
        for (uint c = lane; c < C; c += 32u) h_mix[out_off + c] = half(0.0h);
        return;
    }
    ulong stride = ulong(N) * ulong(C);
    float sc[5];
    float mx = -1e30f;
    for (uint k = 0u; k < K; k++) {
        ulong so = ulong(k) * stride + ulong(out_off);
        float acc = 0.0f;
        for (uint c = lane; c < C; c += 32u) {
            acc += float(states[so + c]) * float(q_proj[c]);
        }
        sc[k] = simd_sum(acc);
        mx = max(mx, sc[k]);
    }
    float sm = 0.0f;
    for (uint k = 0u; k < K; k++) {
        sc[k] = exp(sc[k] - mx);
        sm += sc[k];
    }
    float inv_sm = 1.0f / sm;
    for (uint k = 0u; k < K; k++) sc[k] *= inv_sm;

    float ss = 0.0f;
    for (uint c = lane; c < C; c += 32u) {
        float v = 0.0f;
        for (uint k = 0u; k < K; k++) {
            v += sc[k] * float(states[ulong(k) * stride + ulong(out_off) + c]);
        }
        ss += v * v;
    }
    float inv = rsqrt(simd_sum(ss) / float(C) + EPS_NORM);
    for (uint c = lane; c < C; c += 32u) {
        float v = 0.0f;
        for (uint k = 0u; k < K; k++) {
            v += sc[k] * float(states[ulong(k) * stride + ulong(out_off) + c]);
        }
        h_mix[out_off + c] = half(v * inv);
    }
}

/* 10a. Head depthwise conv (k=5): out = silu(dw(h)) * vm */
kernel void k_head_dw(
    device const half  *h    [[buffer(0)]],
    device const half  *w    [[buffer(1)]],
    device const half  *b    [[buffer(2)]],
    device const uchar *vm   [[buffer(3)]],
    device       half  *out  [[buffer(4)]],
    constant     uint  &C    [[buffer(5)]],
    uint2               gid  [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint n = gid.y;
    if (c >= C) return;
    if (vm[n] == 0) { out[n * C + c] = half(0.0h); return; }
    uint win = n / ML_W;
    int  t   = int(n % ML_W);
    uint base = win * ML_W;
    float s = float(b[c]);
    uint wo = c * 5u;
    for (int k = 0; k < 5; k++) {
        int p = t + (k - 2);
        if (p >= 0 && p < int(ML_W)) {
            s += float(h[(base + uint(p)) * C + c]) * float(w[wo + uint(k)]);
        }
    }
    out[n * C + c] = half(fast_silu(s));
}

/* 10b. Head residual + RMSNorm -> u [N, C] (FP16) AND optional h_read [N, C] (FP32) */
kernel void k_head_norm(
    device const half  *h_mix  [[buffer(0)]],
    device const half  *pw_out [[buffer(1)]],
    device const half  *nw     [[buffer(2)]],
    device const uchar *vm     [[buffer(3)]],
    device       half  *u_out  [[buffer(4)]],
    device       float *hr_out [[buffer(5)]],
    constant     uint  &C      [[buffer(6)]],
    constant     uint  &do_hr  [[buffer(7)]],
    uint                n      [[threadgroup_position_in_grid]],
    uint                lane   [[thread_index_in_simdgroup]])
{
    uint off = n * C;
    if (vm[n] == 0) {
        for (uint c = lane; c < C; c += 32u) {
            u_out[off + c] = half(0.0h);
            if (do_hr) hr_out[off + c] = 0.0f;
        }
        return;
    }
    float ss = 0.0f;
    for (uint c = lane; c < C; c += 32u) {
        float v = float(h_mix[off + c]) + float(pw_out[off + c]);
        ss += v * v;
    }
    float inv = rsqrt(simd_sum(ss) / float(C) + EPS_NORM);
    for (uint c = lane; c < C; c += 32u) {
        float v = (float(h_mix[off + c]) + float(pw_out[off + c])) * inv * float(nw[c]);
        u_out[off + c] = half(v);
        if (do_hr) hr_out[off + c] = v;
    }
}

/* 10c. Jeva Factored Head:
 *      Computes z_null = softcap(dot(u, null_w) + null_b, 30) * vm,
 *      z_cond = softcap(cond_raw + cond_b, 30) * vm,
 *      writes out35[n, 0..32] = lp33, out35[n, 33] = z_null,
 *      and packs ez [N, ez_stride] = [u(C), z_null*0.1, p_pii, max_pc, ent_c, 0..pad] for exit_p1!
 *      1 SIMD group (32 threads) per token n. */
kernel void k_jeva_out(
    device const half  *u         [[buffer(0)]],
    device const half  *null_w    [[buffer(1)]],
    device const half  *null_b    [[buffer(2)]],
    device const half  *cond_raw  [[buffer(3)]],
    device const half  *cond_b    [[buffer(4)]],
    device const uchar *vm        [[buffer(5)]],
    device       float *out35     [[buffer(6)]],
    device       half  *ez        [[buffer(7)]],
    constant     uint  &C         [[buffer(8)]],
    constant     uint  &ez_stride [[buffer(9)]],
    uint                n         [[threadgroup_position_in_grid]],
    uint                lane      [[thread_index_in_simdgroup]])
{
    uint o_off = n * 35u;
    uint e_off = n * ez_stride;
    if (vm[n] == 0) {
        out35[o_off + lane] = 0.0f;
        if (lane < 3u) out35[o_off + 32u + lane] = 0.0f;
        for (uint c = lane; c < ez_stride; c += 32u) ez[e_off + c] = half(0.0h);
        return;
    }

    /* z_null = softcap(dot(u, null_w) + null_b, 30) */
    uint u_off = n * C;
    float zn_acc = 0.0f;
    for (uint c = lane; c < C; c += 32u) {
        float uv = float(u[u_off + c]);
        ez[e_off + c] = half(uv);
        zn_acc += uv * float(null_w[c]);
    }
    float z_null = softcap_f(simd_sum(zn_acc) + float(null_b[0]), 30.0f);

    /* Exact FP32 log_sigmoid */
    float abs_zn = fabs(z_null);
    float l1p    = log(1.0f + exp(-abs_zn));
    float lp_o   = min(-z_null, 0.0f) - l1p;
    float lp_pii = min( z_null, 0.0f) - l1p;

    /* 32-class conditional logits (1 class per SIMD lane!) */
    float zc = softcap_f(float(cond_raw[n * 32u + lane]) + float(cond_b[lane]), 30.0f);
    float zmax = simd_max(zc);
    float ez_c = exp(zc - zmax);
    float sum_e = max(simd_sum(ez_c), 1e-4f);
    float lp_c = (zc - zmax) - log(sum_e);

    /* Write lp33 [0..32] and z_null [33] */
    if (lane == 0u) {
        out35[o_off + 0u]  = lp_o;
        out35[o_off + 33u] = z_null;
    }
    out35[o_off + 1u + lane] = lp_pii + lp_c;

    /* Ouro exit features: [z_null*0.1, p_pii, max_pc, ent_c] */
    float pc = ez_c / sum_e;
    float max_pc = simd_max(pc);
    float ent_c  = simd_sum(-(pc * log(max(pc, 1e-4f))));
    if (lane == 0u) {
        ez[e_off + C + 0u] = half(z_null * 0.1f);
        ez[e_off + C + 1u] = half(fast_sigmoid(z_null));
        ez[e_off + C + 2u] = half(max_pc);
        ez[e_off + C + 3u] = half(ent_c);
        for (uint p = C + 4u; p < ez_stride; p++) ez[e_off + p] = half(0.0h);
    }
}

/* 10d. Ouro exit gate bias + SiLU -> eu [N, 64] */
kernel void k_exit_p1_act(
    device       half  *eu    [[buffer(0)]],
    device const half  *bias  [[buffer(1)]],
    device const uchar *vm    [[buffer(2)]],
    uint2               gid   [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint n = gid.y;
    if (d >= 64u) return;
    uint idx = n * 64u + d;
    if (vm[n] == 0) { eu[idx] = half(0.0h); return; }
    eu[idx] = half(fast_silu(float(eu[idx]) + float(bias[d])));
}

/* 10e. Fused exit_dw (k=5) + residual + exit_out dot -> out35[n, 34] = z_exit!
 *      1 SIMD group (32 threads, 2 channels/lane) per token n. */
kernel void k_exit_final(
    device const half  *eu     [[buffer(0)]],
    device const half  *dw_w   [[buffer(1)]],
    device const half  *dw_b   [[buffer(2)]],
    device const half  *out_w  [[buffer(3)]],
    device const half  *out_b  [[buffer(4)]],
    device const uchar *vm     [[buffer(5)]],
    device       float *out35  [[buffer(6)]],
    uint                n      [[threadgroup_position_in_grid]],
    uint                lane   [[thread_index_in_simdgroup]])
{
    if (vm[n] == 0) {
        if (lane == 0u) out35[n * 35u + 34u] = 0.0f;
        return;
    }
    uint win = n / ML_W;
    int  t   = int(n % ML_W);
    uint base = win * ML_W;

    float acc = 0.0f;
    for (uint s = 0u; s < 2u; s++) {
        uint d = 2u * lane + s;
        float cv = float(dw_b[d]);
        uint wo = d * 5u;
        for (int k = 0; k < 5; k++) {
            int p = t + (k - 2);
            if (p >= 0 && p < int(ML_W)) {
                cv += float(eu[(base + uint(p)) * 64u + d]) * float(dw_w[wo + uint(k)]);
            }
        }
        float v = float(eu[n * 64u + d]) + fast_silu(cv);
        acc += v * float(out_w[d]);
    }
    float ze = softcap_f(simd_sum(acc) + float(out_b[0]), 15.0f);
    if (lane == 0u) out35[n * 35u + 34u] = ze;
}

/* ==== PER-TOKEN DYNAMIC HALTING / SPARSE METAL DISPATCH KERNELS ==== */

/* 11a. Extract per-head RMSNormed K,V from qkv [N, 3*C] -> kv [N, 2*C] during Loop 0 */
kernel void k_extract_kv(
    device const half *qkv [[buffer(0)]],
    device       half *kv  [[buffer(1)]],
    constant     uint &C   [[buffer(2)]],
    uint2              gid [[thread_position_in_grid]])
{
    uint c = gid.x; /* 0 .. 2*C - 1 */
    uint n = gid.y;
    uint C2 = 2u * C;
    if (c >= C2) return;
    kv[n * C2 + c] = qkv[n * (3u * C) + C + c];
}

/* 11b. Gather M active tokens from compacted escalated windows -> compact active buffers */
kernel void k_gather_active(
    device const uint *act_idx [[buffer(0)]],
    device const half *h0_in   [[buffer(1)]],
    device const half *h1_in   [[buffer(2)]],
    device const half *em_in   [[buffer(3)]],
    device const half *kg0_in  [[buffer(4)]],
    device const half *kg1_in  [[buffer(5)]],
    device       half *h_act   [[buffer(6)]],
    device       half *st_act  [[buffer(7)]],  /* [5, M_pad, C]: fills slot 0 (h0) and slot 1 (h1) */
    device       half *em_act  [[buffer(8)]],
    device       half *kg0_act [[buffer(9)]],
    device       half *kg1_act [[buffer(10)]],
    constant     uint &C       [[buffer(11)]],
    constant     uint &M       [[buffer(12)]],
    constant     uint &M_pad   [[buffer(13)]],
    uint               m       [[threadgroup_position_in_grid]],
    uint               lane    [[thread_index_in_simdgroup]])
{
    ulong st1_off = ulong(M_pad) * ulong(C);
    ulong dst_c   = ulong(m) * ulong(C);
    ulong dst_m   = ulong(m) * ulong(ML_DMEM);
    if (m >= M) {
        for (uint c = lane; c < C; c += 32u) {
            h_act[dst_c + c]            = half(0.0h);
            st_act[dst_c + c]           = half(0.0h);
            st_act[st1_off + dst_c + c] = half(0.0h);
        }
        for (uint d = lane; d < ML_DMEM; d += 32u) {
            em_act[dst_m + d]  = half(0.0h);
            kg0_act[dst_m + d] = half(0.0h);
            kg1_act[dst_m + d] = half(0.0h);
        }
        return;
    }
    uint src = act_idx[m];
    ulong src_c = ulong(src) * ulong(C);
    ulong src_m = ulong(src) * ulong(ML_DMEM);
    for (uint c = lane; c < C; c += 32u) {
        half v0 = h0_in[src_c + c];
        half v1 = h1_in[src_c + c];
        h_act[dst_c + c]            = v1;
        st_act[dst_c + c]           = v0;
        st_act[st1_off + dst_c + c] = v1;
    }
    for (uint d = lane; d < ML_DMEM; d += 32u) {
        em_act[dst_m + d]  = em_in[src_m + d];
        kg0_act[dst_m + d] = kg0_in[src_m + d];
        kg1_act[dst_m + d] = kg1_in[src_m + d];
    }
}

/* 11c. Scatter active tokens' freshly normed K,V from qkv_act [M_pad, 3*C] -> kv_full [N2, 2*C] */
kernel void k_scatter_kv_active(
    device const uint *act_idx [[buffer(0)]],
    device const half *qkv_act [[buffer(1)]],
    device       half *kv_full [[buffer(2)]],
    constant     uint &C       [[buffer(3)]],
    constant     uint &M       [[buffer(4)]],
    uint2              gid     [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint m = gid.y;
    uint C2 = 2u * C;
    if (c >= C2 || m >= M) return;
    uint dst = act_idx[m];
    kv_full[ulong(dst) * ulong(C2) + c] = qkv_act[ulong(m) * ulong(3u * C) + C + c];
}

/* 11d. SPARSE-QUERY FLASH-DIFFATTN V2!
 *      Only M active query tokens execute; each attends to 100% of its segment's full
 *      (frozen-halted + updated-active) K,V cache in kv_full [N2, 2*C]!
 *      Grid: threadgroups = (M, NP, 1), threadsPerThreadgroup = (32, 1, 1). */
kernel void k_sparse_flash_diffattn_v2(
    device const uint    *act_idx [[buffer(0)]],
    device const half    *qkv_act [[buffer(1)]],
    device const half    *kv_full [[buffer(2)]],
    device const half    *lam_act [[buffer(3)]],
    device const int     *seg     [[buffer(4)]],
    device const ushort2 *bounds  [[buffer(5)]],
    device       half    *y_act   [[buffer(6)]],
    constant     uint    &C       [[buffer(7)]],
    constant     uint    &NH      [[buffer(8)]],
    constant     uint    &M       [[buffer(9)]],
    uint2                 tgp     [[threadgroup_position_in_grid]],
    uint                  lane    [[thread_index_in_simdgroup]])
{
    uint m = tgp.x;
    uint p = tgp.y;
    uint NP = NH >> 1;
    device half2 *y2 = (device half2 *)y_act;
    uint y2_off = (m * C + p * 128u) >> 1;
    if (m >= M) {
        y2[y2_off + lane]       = half2(0.0h);
        y2[y2_off + 32u + lane] = half2(0.0h);
        return;
    }
    uint n_q = act_idx[m];
    int my_seg = seg[n_q];
    ushort2 bnd = bounds[n_q];
    if (my_seg == 0 || bnd.x >= bnd.y) {
        y2[y2_off + lane]       = half2(0.0h);
        y2[y2_off + 32u + lane] = half2(0.0h);
        return;
    }
    uint win_base = (n_q / ML_W) * ML_W;
    int  t_q      = int(n_q % ML_W);

    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float Q_SC  = 0.125f * LOG2E;
    device const half2 *qkv2 = (device const half2 *)qkv_act;
    device const half2 *kv2  = (device const half2 *)kv_full;
    uint C3_2 = (3u * C) >> 1;
    uint C2_2 = (2u * C) >> 1;
    uint q2_off = m * C3_2 + p * 64u;
    float2 q0 = float2(qkv2[q2_off + lane]) * Q_SC;
    float2 q1 = float2(qkv2[q2_off + 32u + lane]) * Q_SC;

    float slope0 = exp2(-8.0f * float(2u * p + 1u) / float(NH)) * LOG2E;
    float slope1 = exp2(-8.0f * float(2u * p + 2u) / float(NH)) * LOG2E;

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float2 o0_0 = float2(0.0f), o0_1 = float2(0.0f);
    float2 o1_0 = float2(0.0f), o1_1 = float2(0.0f);

    uint k2_col = (p * 128u) >> 1;
    uint v2_col = (C + p * 128u) >> 1;

    for (uint j = uint(bnd.x); j < uint(bnd.y); j++) {
        uint n_k = win_base + j;
        if (seg[n_k] != my_seg) continue;
        uint kv_row = n_k * C2_2;
        float2 k0 = float2(kv2[kv_row + k2_col + lane]);
        float2 k1 = float2(kv2[kv_row + k2_col + 32u + lane]);

        float dist = float(abs(t_q - int(j)));
        float sc0 = simd_sum(dot(q0, k0)) - slope0 * dist;
        float sc1 = simd_sum(dot(q1, k1)) - slope1 * dist;

        float2 v0 = float2(kv2[kv_row + v2_col + lane]);
        float2 v1 = float2(kv2[kv_row + v2_col + 32u + lane]);

        float nm0 = max(m0, sc0);
        float a0  = exp2(m0 - nm0);
        float p0  = exp2(sc0 - nm0);
        l0   = l0 * a0 + p0;
        o0_0 = o0_0 * a0 + p0 * v0;
        o0_1 = o0_1 * a0 + p0 * v1;
        m0   = nm0;

        float nm1 = max(m1, sc1);
        float a1  = exp2(m1 - nm1);
        float p1  = exp2(sc1 - nm1);
        l1   = l1 * a1 + p1;
        o1_0 = o1_0 * a1 + p1 * v0;
        o1_1 = o1_1 * a1 + p1 * v1;
        m1   = nm1;
    }

    if (l0 <= 0.0f) {
        y2[y2_off + lane]       = half2(0.0h);
        y2[y2_off + 32u + lane] = half2(0.0h);
        return;
    }
    float inv0 = 1.0f / l0;
    float inv1 = 1.0f / l1;
    float lam  = float(lam_act[m * NP + p]);
    y2[y2_off + lane]       = half2(o0_0 * inv0 - lam * o1_0 * inv1);
    y2[y2_off + 32u + lane] = half2(o0_1 * inv0 - lam * o1_1 * inv1);
}

/* 11e. Sparse Engram dilated depthwise conv (k=3, dil=2) using tok_to_act[N2] */
kernel void k_engram_dw_sparse(
    device const uint  *act_idx  [[buffer(0)]],
    device const int   *tok2act  [[buffer(1)]],
    device const half  *gv_act   [[buffer(2)]],
    device const half  *w        [[buffer(3)]],
    device const half  *b        [[buffer(4)]],
    device       half  *out_act  [[buffer(5)]],
    constant     uint  &M        [[buffer(6)]],
    uint2               gid      [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint m = gid.y;
    if (d >= ML_DMEM) return;
    uint idx = m * ML_DMEM + d;
    if (m >= M) { out_act[idx] = half(0.0h); return; }
    uint n   = act_idx[m];
    uint win = n / ML_W;
    int  t   = int(n % ML_W);
    uint base = win * ML_W;
    float s = float(b[d]);
    uint wo = d * 3u;
    int p0 = t - 2;
    int p2 = t + 2;
    if (p0 >= 0) {
        int m0 = tok2act[base + uint(p0)];
        if (m0 >= 0) s += float(gv_act[uint(m0) * ML_DMEM + d]) * float(w[wo + 0u]);
    }
    s += float(gv_act[idx]) * float(w[wo + 1u]);
    if (p2 < int(ML_W)) {
        int m2 = tok2act[base + uint(p2)];
        if (m2 >= 0) s += float(gv_act[uint(m2) * ML_DMEM + d]) * float(w[wo + 2u]);
    }
    out_act[idx] = half(float(gv_act[idx]) + fast_silu(s));
}

/* 11f. Scatter active h_mix_k [M_pad, C] into full b_h [N2, C] (preserving halted h_mix1!) */
kernel void k_scatter_h_active(
    device const uint *act_idx [[buffer(0)]],
    device const half *h_act   [[buffer(1)]],
    device       half *h_full  [[buffer(2)]],
    constant     uint &C       [[buffer(3)]],
    constant     uint &M       [[buffer(4)]],
    uint               m       [[threadgroup_position_in_grid]],
    uint               lane    [[thread_index_in_simdgroup]])
{
    if (m >= M) return;
    ulong src = ulong(m) * ulong(C);
    ulong dst = ulong(act_idx[m]) * ulong(C);
    for (uint c = lane; c < C; c += 32u) h_full[dst + c] = h_act[src + c];
}

/* 11g. Sparse Head depthwise conv (k=5) reading full b_h [N2, C] for M active tokens */
kernel void k_head_dw_sparse(
    device const uint *act_idx [[buffer(0)]],
    device const half *h_full  [[buffer(1)]],
    device const half *w       [[buffer(2)]],
    device const half *b       [[buffer(3)]],
    device       half *out_act [[buffer(4)]],
    constant     uint &C       [[buffer(5)]],
    constant     uint &M       [[buffer(6)]],
    uint2              gid     [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint m = gid.y;
    if (c >= C) return;
    if (m >= M) { out_act[m * C + c] = half(0.0h); return; }
    uint n    = act_idx[m];
    uint win  = n / ML_W;
    int  t    = int(n % ML_W);
    uint base = win * ML_W;
    float s = float(b[c]);
    uint wo = c * 5u;
    for (int k = 0; k < 5; k++) {
        int p = t + (k - 2);
        if (p >= 0 && p < int(ML_W)) {
            s += float(h_full[(base + uint(p)) * C + c]) * float(w[wo + uint(k)]);
        }
    }
    out_act[m * C + c] = half(fast_silu(s));
}
)MSL";

/* Tensor byte-offset table matching train/export_pf_loop.py export_core_f16_bin() */
typedef struct {
    size_t a1, a2, n1_w, dw1_w, dw1_b, dw2_w, dw2_b, pw_w, n2_w, w12_w, wo_w;
} PreludeOffs;

typedef struct {
    size_t alpha, nh_w, nm_w, wq_w, wk_w, dw_w, dw_b, wv_w;
} GateOffs;

typedef struct {
    size_t a1, a2, n1_w, wqkv_w, wlam_w, wlam_b, wo_w, n2_w, w12_w, wo_ff_w;
} BlockOffs;

typedef struct {
    PreludeOffs pre;
    GateOffs    pre_gate;
    size_t      lg_scale, lg_shift, lg_down, lg_up_w, lg_up_b;
    BlockOffs   blk[2];
    GateOffs    gate[2];
    size_t      ar_q;
    size_t      hd_dw_w, hd_dw_b, hd_pw_w, hd_norm_w;
    size_t      hd_null_w, hd_null_b, hd_cond_w, hd_cond_b;
    size_t      hd_ep1_w, hd_ep1_b, hd_edw_w, hd_edw_b, hd_eout_w, hd_eout_b;
} CoreOffs;

/* Cached MPSMatrixMultiplication kernels (avoids ObjC MPS planner overhead per call!) */
#define ML_MM_CACHE_MAX 64
typedef struct {
    uint32_t M, N_out, K;
    int      beta_one;
    MPSMatrixMultiplication *mm;
} MmCacheEntry;

static struct {
    int ready;
    uint32_t C, FF, NH, NP, vocab, ez_stride;
    uint64_t eng_mask;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLBuffer> w_buf;
    CoreOffs W;
    MmCacheEntry mm_cache[ML_MM_CACHE_MAX];
    int mm_cache_n;
    /* Zero-copy (or shared) static lookup tables */
    id<MTLBuffer> b_emb, b_eng, b_canon, b_pref3, b_suff3, b_shape;
    /* Compute pipelines */
    id<MTLComputePipelineState> p_seg_bounds, p_gather_x, p_gather_emem;
    id<MTLComputePipelineState> p_rmsnorm, p_prelude_dw, p_ngpt_lerp, p_swiglu;
    id<MTLComputePipelineState> p_engram_gv, p_engram_dw, p_silu_in, p_varloop;
    id<MTLComputePipelineState> p_qkv_norm, p_diff_lam, p_flash_diff;
    id<MTLComputePipelineState> p_attn_res, p_head_dw, p_head_norm, p_jeva_out;
    id<MTLComputePipelineState> p_exit_p1, p_exit_final;
    /* Sparse per-token dynamic halting pipelines */
    id<MTLComputePipelineState> p_extract_kv, p_gather_act, p_scatter_kv;
    id<MTLComputePipelineState> p_sparse_diff, p_engram_dw_sp, p_scatter_h, p_head_dw_sp;
    /* Dynamically sized scratch workspace for up to cap_B windows */
    int cap_B;
    id<MTLBuffer> b_ids, b_seg, b_vm, b_sdet, b_bounds;
    id<MTLBuffer> b_h, b_u, b_tmp, b_emem, b_q72, b_k72, b_gv, b_vin;
    id<MTLBuffer> b_kg0, b_kg1;
    id<MTLBuffer> b_kv0, b_kv1;          /* [N, 2*C] frozen Loop-0 + updated active K,V caches */
    id<MTLBuffer> b_act_idx, b_tok2act;  /* [N] sparse active-token routing tables */
    id<MTLBuffer> b_vm_act, b_h_act, b_st_act, b_em_act, b_kg0_act, b_kg1_act;
    id<MTLBuffer> b_ff_u, b_ff_m;
    id<MTLBuffer> b_qkv, b_lam;
    id<MTLBuffer> b_rank;
    id<MTLBuffer> b_states; /* [5, N, C] */
    id<MTLBuffer> b_cond, b_ez, b_eu;
    id<MTLBuffer> b_out35, b_hread;
    /* Stats */
    size_t calls, total_wins, sparse_calls, sparse_act_toks, sparse_tot_toks;
    double gpu_ms, total_ms;
} MG;

static id<MTLBuffer> ml_wrap_nocopy(id<MTLDevice> dev, const void *ptr, size_t bytes) {
    if (!ptr || bytes == 0) return nil;
    size_t ps = (size_t)getpagesize();
    if (((uintptr_t)ptr % ps) == 0) {
        size_t aligned = ml_align_up(bytes, ps);
        id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:(void *)ptr
                                                 length:aligned
                                                options:MTLResourceStorageModeShared
                                            deallocator:nil];
        if (b) return b;
    }
    return [dev newBufferWithBytes:ptr length:bytes options:MTLResourceStorageModeShared];
}

static id<MTLComputePipelineState> ml_make_pipe(id<MTLLibrary> lib, NSString *name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "pf_loop_metal: missing MSL kernel %s\n", [name UTF8String]);
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> ps = [MG.device newComputePipelineStateWithFunction:fn error:&err];
    if (!ps) {
        fprintf(stderr, "pf_loop_metal: pipeline error (%s): %s\n",
                [name UTF8String], [[err localizedDescription] UTF8String]);
    }
    return ps;
}

static int ml_load_core_weights(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    char magic[4];
    uint32_t hdr[4] = {0, 0, 0, 0};
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "PFLC", 4) != 0 ||
        fread(hdr, 4, 4, f) != 4 || hdr[3] != ML_N_TENSORS) {
        fclose(f);
        return 0;
    }
    MG.C  = hdr[0];
    MG.FF = hdr[1];
    MG.NH = hdr[2];
    MG.NP = MG.NH / 2u;
    MG.ez_stride = (uint32_t)ml_align_up(MG.C + 4u, 8u); /* 388 -> 392 (16-byte aligned rows!) */

    /* Pass 1: read all 75 tensors into host memory and compute 256-byte-aligned layout */
    uint32_t numels[ML_N_TENSORS];
    uint16_t *raw[ML_N_TENSORS];
    memset(raw, 0, sizeof raw);
    size_t offs[ML_N_TENSORS];
    size_t cur_off = 0;

    for (uint32_t i = 0; i < ML_N_TENSORS; i++) {
        if (fread(&numels[i], 4, 1, f) != 1) { fclose(f); goto fail; }
        raw[i] = (uint16_t *)malloc((size_t)numels[i] * 2);
        if (!raw[i] || fread(raw[i], 2, numels[i], f) != numels[i]) { fclose(f); goto fail; }
        offs[i] = cur_off;
        size_t sz = (size_t)numels[i] * 2;
        /* Tensor 69 is head.exit_p1.weight [64, C+4] -> pad each row to ez_stride! */
        if (i == 69) sz = 64u * (size_t)MG.ez_stride * 2u;
        cur_off = ml_align_up(cur_off + sz, ML_ALIGN);
    }
    fclose(f);

    MG.w_buf = [MG.device newBufferWithLength:cur_off options:MTLResourceStorageModeShared];
    if (!MG.w_buf) goto fail;
    uint8_t *dst = (uint8_t *)[MG.w_buf contents];
    memset(dst, 0, cur_off);

    for (uint32_t i = 0; i < ML_N_TENSORS; i++) {
        if (i == 69) {
            /* Pad each row of head.exit_p1.weight from (C+4) to ez_stride with 0s */
            uint32_t src_cols = MG.C + 4u;
            uint16_t *d = (uint16_t *)(dst + offs[i]);
            for (uint32_t r = 0; r < 64u; r++) {
                memcpy(d + (size_t)r * MG.ez_stride, raw[i] + (size_t)r * src_cols, (size_t)src_cols * 2u);
            }
        } else {
            memcpy(dst + offs[i], raw[i], (size_t)numels[i] * 2u);
        }
        free(raw[i]);
        raw[i] = NULL;
    }

    /* Map exact indices matching train/export_pf_loop.py */
    uint32_t k = 0;
    MG.W.pre.a1    = offs[k++]; MG.W.pre.a2    = offs[k++]; MG.W.pre.n1_w  = offs[k++];
    MG.W.pre.dw1_w = offs[k++]; MG.W.pre.dw1_b = offs[k++]; MG.W.pre.dw2_w = offs[k++]; MG.W.pre.dw2_b = offs[k++];
    MG.W.pre.pw_w  = offs[k++]; MG.W.pre.n2_w  = offs[k++]; MG.W.pre.w12_w = offs[k++]; MG.W.pre.wo_w  = offs[k++];

    MG.W.pre_gate.alpha = offs[k++]; MG.W.pre_gate.nh_w = offs[k++]; MG.W.pre_gate.nm_w = offs[k++];
    MG.W.pre_gate.wq_w  = offs[k++]; MG.W.pre_gate.wk_w = offs[k++]; MG.W.pre_gate.dw_w = offs[k++];
    MG.W.pre_gate.dw_b  = offs[k++]; MG.W.pre_gate.wv_w = offs[k++];

    MG.W.lg_scale = offs[k++]; MG.W.lg_shift = offs[k++];
    MG.W.lg_down  = offs[k++]; MG.W.lg_up_w  = offs[k++]; MG.W.lg_up_b = offs[k++];

    for (int bi = 0; bi < 2; bi++) {
        MG.W.blk[bi].a1      = offs[k++]; MG.W.blk[bi].a2      = offs[k++]; MG.W.blk[bi].n1_w   = offs[k++];
        MG.W.blk[bi].wqkv_w  = offs[k++]; MG.W.blk[bi].wlam_w  = offs[k++]; MG.W.blk[bi].wlam_b = offs[k++];
        MG.W.blk[bi].wo_w    = offs[k++]; MG.W.blk[bi].n2_w    = offs[k++];
        MG.W.blk[bi].w12_w   = offs[k++]; MG.W.blk[bi].wo_ff_w = offs[k++];
    }
    for (int gi = 0; gi < 2; gi++) {
        MG.W.gate[gi].alpha = offs[k++]; MG.W.gate[gi].nh_w = offs[k++]; MG.W.gate[gi].nm_w = offs[k++];
        MG.W.gate[gi].wq_w  = offs[k++]; MG.W.gate[gi].wk_w = offs[k++]; MG.W.gate[gi].dw_w = offs[k++];
        MG.W.gate[gi].dw_b  = offs[k++]; MG.W.gate[gi].wv_w = offs[k++];
    }
    MG.W.ar_q      = offs[k++];
    MG.W.hd_dw_w   = offs[k++]; MG.W.hd_dw_b   = offs[k++]; MG.W.hd_pw_w   = offs[k++]; MG.W.hd_norm_w = offs[k++];
    MG.W.hd_null_w = offs[k++]; MG.W.hd_null_b = offs[k++]; MG.W.hd_cond_w = offs[k++]; MG.W.hd_cond_b = offs[k++];
    MG.W.hd_ep1_w  = offs[k++]; MG.W.hd_ep1_b  = offs[k++]; MG.W.hd_edw_w  = offs[k++]; MG.W.hd_edw_b  = offs[k++];
    MG.W.hd_eout_w = offs[k++]; MG.W.hd_eout_b = offs[k++];
    return (k == ML_N_TENSORS);

fail:
    for (uint32_t i = 0; i < ML_N_TENSORS; i++) free(raw[i]);
    return 0;
}

static int ml_ensure_scratch(int B) {
    if (B <= MG.cap_B) return 1;
    int cap = B < 16 ? 16 : B;
    size_t N  = (size_t)cap * ML_W;
    size_t C  = MG.C;
    size_t FF = MG.FF;
    MTLResourceOptions opt_priv = MTLResourceStorageModePrivate;
    MTLResourceOptions opt_sh   = MTLResourceStorageModeShared;

    MG.b_ids    = [MG.device newBufferWithLength:N * sizeof(int32_t) options:opt_sh];
    MG.b_seg    = [MG.device newBufferWithLength:N * sizeof(int32_t) options:opt_sh];
    MG.b_vm     = [MG.device newBufferWithLength:N * sizeof(uint8_t) options:opt_sh];
    MG.b_sdet   = [MG.device newBufferWithLength:N * ML_SDET * sizeof(float) options:opt_sh];
    MG.b_bounds = [MG.device newBufferWithLength:N * sizeof(uint16_t) * 2 options:opt_priv];

    MG.b_h      = [MG.device newBufferWithLength:N * C * 2 options:opt_priv];
    MG.b_u      = [MG.device newBufferWithLength:N * C * 2 options:opt_priv];
    MG.b_tmp    = [MG.device newBufferWithLength:N * C * 2 options:opt_priv];
    MG.b_emem   = [MG.device newBufferWithLength:N * ML_DMEM * 2 options:opt_priv];
    MG.b_q72    = [MG.device newBufferWithLength:N * ML_DMEM * 2 options:opt_priv];
    MG.b_k72    = [MG.device newBufferWithLength:N * ML_DMEM * 2 options:opt_priv];
    MG.b_gv     = [MG.device newBufferWithLength:N * ML_DMEM * 2 options:opt_priv];
    MG.b_vin    = [MG.device newBufferWithLength:N * ML_DMEM * 2 options:opt_priv];
    MG.b_kg0    = [MG.device newBufferWithLength:N * ML_DMEM * 2 options:opt_priv];
    MG.b_kg1    = [MG.device newBufferWithLength:N * ML_DMEM * 2 options:opt_priv];
    MG.b_kv0    = [MG.device newBufferWithLength:N * 2 * C * 2 options:opt_priv];
    MG.b_kv1    = [MG.device newBufferWithLength:N * 2 * C * 2 options:opt_priv];
    MG.b_act_idx = [MG.device newBufferWithLength:N * sizeof(uint32_t) options:opt_sh];
    MG.b_tok2act = [MG.device newBufferWithLength:N * sizeof(int32_t) options:opt_sh];
    MG.b_vm_act  = [MG.device newBufferWithLength:N * sizeof(uint8_t) options:opt_sh];
    MG.b_h_act   = [MG.device newBufferWithLength:N * C * 2 options:opt_priv];
    MG.b_st_act  = [MG.device newBufferWithLength:(ML_MAX_LOOPS + 1) * N * C * 2 options:opt_priv];
    MG.b_em_act  = [MG.device newBufferWithLength:N * ML_DMEM * 2 options:opt_priv];
    MG.b_kg0_act = [MG.device newBufferWithLength:N * ML_DMEM * 2 options:opt_priv];
    MG.b_kg1_act = [MG.device newBufferWithLength:N * ML_DMEM * 2 options:opt_priv];
    MG.b_ff_u   = [MG.device newBufferWithLength:N * 2 * FF * 2 options:opt_priv];
    MG.b_ff_m   = [MG.device newBufferWithLength:N * FF * 2 options:opt_priv];
    MG.b_qkv    = [MG.device newBufferWithLength:N * 3 * C * 2 options:opt_priv];
    MG.b_lam    = [MG.device newBufferWithLength:N * MG.NP * 2 options:opt_priv];
    MG.b_rank   = [MG.device newBufferWithLength:N * ML_RANK * 2 options:opt_priv];
    MG.b_states = [MG.device newBufferWithLength:(ML_MAX_LOOPS + 1) * N * C * 2 options:opt_priv];
    MG.b_cond   = [MG.device newBufferWithLength:N * 32 * 2 options:opt_priv];
    MG.b_ez     = [MG.device newBufferWithLength:N * MG.ez_stride * 2 options:opt_priv];
    MG.b_eu     = [MG.device newBufferWithLength:N * 64 * 2 options:opt_priv];
    MG.b_out35  = [MG.device newBufferWithLength:N * ML_NOUT * sizeof(float) options:opt_sh];
    MG.b_hread  = [MG.device newBufferWithLength:N * C * sizeof(float) options:opt_sh];

    if (!MG.b_h || !MG.b_states || !MG.b_out35 || !MG.b_hread) return 0;
    MG.cap_B = cap;
    return 1;
}

int pf_loop_metal_init(const char *model_dir, int c_dim, int vocab,
                       const uint16_t *emb, size_t emb_bytes,
                       const void *engram, size_t engram_bytes,
                       const uint32_t *canon, const uint32_t *pref3,
                       const uint32_t *suff3, const uint32_t *shape,
                       uint64_t eng_mask) {
    if (MG.ready) return 1;
    @autoreleasepool {
        MG.device = MTLCreateSystemDefaultDevice();
        if (!MG.device) return 0;
        MG.queue = [MG.device newCommandQueue];
        if (!MG.queue) return 0;

        char path[1200];
        snprintf(path, sizeof path, "%s/core.f16", model_dir);
        if (!ml_load_core_weights(path)) return 0;
        if ((int)MG.C != c_dim) return 0;

        MG.vocab    = (uint32_t)vocab;
        MG.eng_mask = eng_mask;
        MG.b_emb    = ml_wrap_nocopy(MG.device, emb, emb_bytes);
        MG.b_eng    = ml_wrap_nocopy(MG.device, engram, engram_bytes);
        MG.b_canon  = ml_wrap_nocopy(MG.device, canon, (size_t)vocab * 4u);
        MG.b_pref3  = ml_wrap_nocopy(MG.device, pref3, (size_t)vocab * 4u);
        MG.b_suff3  = ml_wrap_nocopy(MG.device, suff3, (size_t)vocab * 4u);
        MG.b_shape  = ml_wrap_nocopy(MG.device, shape, (size_t)vocab * 4u);
        if (!MG.b_emb || !MG.b_eng || !MG.b_canon || !MG.b_pref3 || !MG.b_suff3 || !MG.b_shape) return 0;

        NSError *err = nil;
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.mathMode = MTLMathModeFast;
        id<MTLLibrary> lib = [MG.device newLibraryWithSource:kPfLoopMSL options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "pf_loop_metal: MSL compile error: %s\n", [[err localizedDescription] UTF8String]);
            return 0;
        }

        MG.p_seg_bounds  = ml_make_pipe(lib, @"k_seg_bounds");
        MG.p_gather_x    = ml_make_pipe(lib, @"k_gather_x");
        MG.p_gather_emem = ml_make_pipe(lib, @"k_gather_emem");
        MG.p_rmsnorm     = ml_make_pipe(lib, @"k_rmsnorm");
        MG.p_prelude_dw  = ml_make_pipe(lib, @"k_prelude_dw");
        MG.p_ngpt_lerp   = ml_make_pipe(lib, @"k_ngpt_lerp");
        MG.p_swiglu      = ml_make_pipe(lib, @"k_swiglu");
        MG.p_engram_gv   = ml_make_pipe(lib, @"k_engram_gv");
        MG.p_engram_dw   = ml_make_pipe(lib, @"k_engram_dw");
        MG.p_silu_in     = ml_make_pipe(lib, @"k_silu_inplace");
        MG.p_varloop     = ml_make_pipe(lib, @"k_varloop_step");
        MG.p_qkv_norm    = ml_make_pipe(lib, @"k_qkv_head_rmsnorm");
        MG.p_diff_lam    = ml_make_pipe(lib, @"k_diff_lambda");
        MG.p_flash_diff  = ml_make_pipe(lib, @"k_flash_diffattn_v2");
        MG.p_attn_res    = ml_make_pipe(lib, @"k_attn_res");
        MG.p_head_dw     = ml_make_pipe(lib, @"k_head_dw");
        MG.p_head_norm   = ml_make_pipe(lib, @"k_head_norm");
        MG.p_jeva_out    = ml_make_pipe(lib, @"k_jeva_out");
        MG.p_exit_p1     = ml_make_pipe(lib, @"k_exit_p1_act");
        MG.p_exit_final  = ml_make_pipe(lib, @"k_exit_final");
        MG.p_extract_kv  = ml_make_pipe(lib, @"k_extract_kv");
        MG.p_gather_act  = ml_make_pipe(lib, @"k_gather_active");
        MG.p_scatter_kv  = ml_make_pipe(lib, @"k_scatter_kv_active");
        MG.p_sparse_diff = ml_make_pipe(lib, @"k_sparse_flash_diffattn_v2");
        MG.p_engram_dw_sp = ml_make_pipe(lib, @"k_engram_dw_sparse");
        MG.p_scatter_h   = ml_make_pipe(lib, @"k_scatter_h_active");
        MG.p_head_dw_sp  = ml_make_pipe(lib, @"k_head_dw_sparse");

        if (!MG.p_seg_bounds || !MG.p_gather_x || !MG.p_gather_emem || !MG.p_rmsnorm ||
            !MG.p_prelude_dw || !MG.p_ngpt_lerp || !MG.p_swiglu || !MG.p_engram_gv ||
            !MG.p_engram_dw || !MG.p_silu_in || !MG.p_varloop || !MG.p_qkv_norm ||
            !MG.p_diff_lam || !MG.p_flash_diff || !MG.p_attn_res || !MG.p_head_dw ||
            !MG.p_head_norm || !MG.p_jeva_out || !MG.p_exit_p1 || !MG.p_exit_final ||
            !MG.p_extract_kv || !MG.p_gather_act || !MG.p_scatter_kv || !MG.p_sparse_diff ||
            !MG.p_engram_dw_sp || !MG.p_scatter_h || !MG.p_head_dw_sp) {
            return 0;
        }

        if (!ml_ensure_scratch(64)) return 0;
        MG.ready = 1;
        return 1;
    }
}

int pf_loop_metal_is_ready(void) { return MG.ready; }

/* Encode FP16 GEMM: C_out[M, N_out] = A[M, K] @ B[N_out, K]^T + beta * C_out[M, N_out] */
static MPSMatrixMultiplication *ml_get_mm(uint32_t M, uint32_t N_out, uint32_t K, double beta) {
    int bo = (beta != 0.0) ? 1 : 0;
    for (int i = 0; i < MG.mm_cache_n; i++) {
        if (MG.mm_cache[i].M == M && MG.mm_cache[i].N_out == N_out &&
            MG.mm_cache[i].K == K && MG.mm_cache[i].beta_one == bo) {
            return MG.mm_cache[i].mm;
        }
    }
    MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc]
        initWithDevice:MG.device transposeLeft:NO transposeRight:YES
            resultRows:M resultColumns:N_out interiorColumns:K alpha:1.0 beta:beta];
    if (MG.mm_cache_n < ML_MM_CACHE_MAX) {
        MG.mm_cache[MG.mm_cache_n++] = (MmCacheEntry){M, N_out, K, bo, mm};
    }
    return mm;
}

static void ml_gemm(id<MTLCommandBuffer> cb,
                    id<MTLBuffer> bufA, size_t offA,
                    id<MTLBuffer> bufB, size_t offB, size_t rowBytesB,
                    id<MTLBuffer> bufC, size_t offC,
                    uint32_t M, uint32_t N_out, uint32_t K, double beta) {
    MPSMatrixDescriptor *dA = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:K
                                                                   rowBytes:(NSUInteger)K * 2
                                                                   dataType:MPSDataTypeFloat16];
    MPSMatrixDescriptor *dB = [MPSMatrixDescriptor matrixDescriptorWithRows:N_out columns:K
                                                                   rowBytes:(rowBytesB ? rowBytesB : (NSUInteger)K * 2)
                                                                   dataType:MPSDataTypeFloat16];
    MPSMatrixDescriptor *dC = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N_out
                                                                   rowBytes:(NSUInteger)N_out * 2
                                                                   dataType:MPSDataTypeFloat16];
    MPSMatrix *mA = [[MPSMatrix alloc] initWithBuffer:bufA offset:offA descriptor:dA];
    MPSMatrix *mB = [[MPSMatrix alloc] initWithBuffer:bufB offset:offB descriptor:dB];
    MPSMatrix *mC = [[MPSMatrix alloc] initWithBuffer:bufC offset:offC descriptor:dC];
    [ml_get_mm(M, N_out, K, beta) encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
}

static void ml_encode_rmsnorm_vm(id<MTLCommandBuffer> cb, id<MTLBuffer> x, size_t w_off,
                                 id<MTLBuffer> vm_buf, id<MTLBuffer> y, uint32_t N, uint32_t C) {
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:MG.p_rmsnorm];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:MG.w_buf offset:w_off atIndex:1];
    [enc setBuffer:vm_buf offset:0 atIndex:2];
    [enc setBuffer:y offset:0 atIndex:3];
    [enc setBytes:&C length:4 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
}

static void ml_encode_rmsnorm(id<MTLCommandBuffer> cb, id<MTLBuffer> x, size_t w_off,
                              id<MTLBuffer> y, uint32_t N, uint32_t C) {
    ml_encode_rmsnorm_vm(cb, x, w_off, MG.b_vm, y, N, C);
}

static void ml_encode_ngpt_vm(id<MTLCommandBuffer> cb, id<MTLBuffer> h, id<MTLBuffer> y,
                              size_t alpha_off, id<MTLBuffer> vm_buf, size_t next_w_off,
                              id<MTLBuffer> u_out, uint32_t N, uint32_t C, uint32_t do_nxt) {
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:MG.p_ngpt_lerp];
    [enc setBuffer:h offset:0 atIndex:0];
    [enc setBuffer:y offset:0 atIndex:1];
    [enc setBuffer:MG.w_buf offset:alpha_off atIndex:2];
    [enc setBuffer:vm_buf offset:0 atIndex:3];
    [enc setBuffer:MG.w_buf offset:next_w_off atIndex:4];
    [enc setBuffer:(u_out ? u_out : MG.b_u) offset:0 atIndex:5];
    [enc setBytes:&C length:4 atIndex:6];
    [enc setBytes:&do_nxt length:4 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
}

static void ml_encode_ngpt(id<MTLCommandBuffer> cb, id<MTLBuffer> h, id<MTLBuffer> y,
                           size_t alpha_off, size_t next_w_off, id<MTLBuffer> u_out,
                           uint32_t N, uint32_t C, uint32_t do_nxt) {
    ml_encode_ngpt_vm(cb, h, y, alpha_off, MG.b_vm, next_w_off, u_out, N, C, do_nxt);
}

static void ml_encode_swiglu_ffn_vm(id<MTLCommandBuffer> cb, id<MTLBuffer> h_buf, id<MTLBuffer> vm_buf,
                                    size_t w12_off, size_t wo_off, size_t a2_off,
                                    size_t next_w_off, uint32_t do_nxt,
                                    uint32_t N, uint32_t C, uint32_t FF) {
    /* Expects normalized input already in MG.b_u! */
    ml_gemm(cb, MG.b_u, 0, MG.w_buf, w12_off, 0, MG.b_ff_u, 0, N, 2 * FF, C, 0.0);
    {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:MG.p_swiglu];
        [enc setBuffer:MG.b_ff_u offset:0 atIndex:0];
        [enc setBuffer:MG.b_ff_m offset:0 atIndex:1];
        [enc setBytes:&FF length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(FF, N, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        [enc endEncoding];
    }
    ml_gemm(cb, MG.b_ff_m, 0, MG.w_buf, wo_off, 0, MG.b_tmp, 0, N, C, FF, 0.0);
    ml_encode_ngpt_vm(cb, h_buf, MG.b_tmp, a2_off, vm_buf, next_w_off, MG.b_u, N, C, do_nxt);
}

static void ml_encode_swiglu_ffn(id<MTLCommandBuffer> cb, size_t w12_off, size_t wo_off,
                                 size_t a2_off, size_t next_w_off, uint32_t do_nxt,
                                 uint32_t N, uint32_t C, uint32_t FF) {
    ml_encode_swiglu_ffn_vm(cb, MG.b_h, MG.b_vm, w12_off, wo_off, a2_off, next_w_off, do_nxt, N, C, FF);
}

/* Encode Qwen4SignedSqrtEngramGate.
 * If nh_fused != 0, MG.b_u already holds rmsnorm(h, G->nh_w)!
 * If precomp_k != nil, reuses precomputed k = wk(nm(e_mem))!
 * If do_nxt != 0, fuses the next block's RMSNorm(h, next_w_off) -> MG.b_u into ngpt_lerp! */
static void ml_encode_engram_gate(id<MTLCommandBuffer> cb, const GateOffs *G,
                                  id<MTLBuffer> precomp_k, int nh_fused,
                                  size_t next_w_off, uint32_t do_nxt,
                                  uint32_t N, uint32_t C) {
    if (!nh_fused) ml_encode_rmsnorm(cb, MG.b_h, G->nh_w, MG.b_u, N, C);
    ml_gemm(cb, MG.b_u, 0, MG.w_buf, G->wq_w, 0, MG.b_q72, 0, N, ML_DMEM, C, 0.0);
    id<MTLBuffer> kbuf = precomp_k;
    if (!kbuf) {
        ml_encode_rmsnorm(cb, MG.b_emem, G->nm_w, MG.b_gv, N, ML_DMEM);
        ml_gemm(cb, MG.b_gv, 0, MG.w_buf, G->wk_w, 0, MG.b_k72, 0, N, ML_DMEM, ML_DMEM, 0.0);
        kbuf = MG.b_k72;
    }
    {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:MG.p_engram_gv];
        [enc setBuffer:MG.b_q72 offset:0 atIndex:0];
        [enc setBuffer:kbuf offset:0 atIndex:1];
        [enc setBuffer:MG.b_emem offset:0 atIndex:2];
        [enc setBuffer:MG.b_vm offset:0 atIndex:3];
        [enc setBuffer:MG.b_gv offset:0 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(ML_DMEM, N, 1) threadsPerThreadgroup:MTLSizeMake(24, 8, 1)];

        [enc setComputePipelineState:MG.p_engram_dw];
        [enc setBuffer:MG.b_gv offset:0 atIndex:0];
        [enc setBuffer:MG.w_buf offset:G->dw_w atIndex:1];
        [enc setBuffer:MG.w_buf offset:G->dw_b atIndex:2];
        [enc setBuffer:MG.b_vm offset:0 atIndex:3];
        [enc setBuffer:MG.b_vin offset:0 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(ML_DMEM, N, 1) threadsPerThreadgroup:MTLSizeMake(24, 8, 1)];
        [enc endEncoding];
    }
    ml_gemm(cb, MG.b_vin, 0, MG.w_buf, G->wv_w, 0, MG.b_tmp, 0, N, C, ML_DMEM, 0.0);
    ml_encode_ngpt(cb, MG.b_h, MG.b_tmp, G->alpha, next_w_off, do_nxt ? MG.b_u : nil, N, C, do_nxt);
}

static void ml_encode_prelude_and_keys(id<MTLCommandBuffer> cb, int B, uint32_t N, uint32_t C, uint32_t FF,
                                       size_t state_bytes) {
    /* 1. Segment bounds + GPU zero-copy gather of emb.f16 & 8-head Q8 Engram + s_det[8] */
    {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:MG.p_seg_bounds];
        [enc setBuffer:MG.b_seg offset:0 atIndex:0];
        [enc setBuffer:MG.b_bounds offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:MG.p_gather_x];
        [enc setBuffer:MG.b_ids offset:0 atIndex:0];
        [enc setBuffer:MG.b_vm offset:0 atIndex:1];
        [enc setBuffer:MG.b_emb offset:0 atIndex:2];
        [enc setBuffer:MG.b_h offset:0 atIndex:3];
        [enc setBytes:&C length:4 atIndex:4];
        [enc setBytes:&MG.vocab length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:MG.p_gather_emem];
        [enc setBuffer:MG.b_ids offset:0 atIndex:0];
        [enc setBuffer:MG.b_seg offset:0 atIndex:1];
        [enc setBuffer:MG.b_vm offset:0 atIndex:2];
        [enc setBuffer:MG.b_sdet offset:0 atIndex:3];
        [enc setBuffer:MG.b_eng offset:0 atIndex:4];
        [enc setBuffer:MG.b_canon offset:0 atIndex:5];
        [enc setBuffer:MG.b_pref3 offset:0 atIndex:6];
        [enc setBuffer:MG.b_suff3 offset:0 atIndex:7];
        [enc setBuffer:MG.b_shape offset:0 atIndex:8];
        [enc setBuffer:MG.b_emem offset:0 atIndex:9];
        [enc setBytes:&MG.vocab length:4 atIndex:10];
        [enc setBytes:&MG.eng_mask length:8 atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
    }

    /* 2. PreludeConvBlock */
    ml_encode_rmsnorm(cb, MG.b_h, MG.W.pre.n1_w, MG.b_u, N, C);
    {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:MG.p_prelude_dw];
        [enc setBuffer:MG.b_u offset:0 atIndex:0];
        [enc setBuffer:MG.w_buf offset:MG.W.pre.dw1_w atIndex:1];
        [enc setBuffer:MG.w_buf offset:MG.W.pre.dw1_b atIndex:2];
        [enc setBuffer:MG.w_buf offset:MG.W.pre.dw2_w atIndex:3];
        [enc setBuffer:MG.w_buf offset:MG.W.pre.dw2_b atIndex:4];
        [enc setBuffer:MG.b_tmp offset:0 atIndex:5];
        [enc setBytes:&C length:4 atIndex:6];
        [enc dispatchThreads:MTLSizeMake(C, N, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        [enc endEncoding];
    }
    ml_gemm(cb, MG.b_tmp, 0, MG.w_buf, MG.W.pre.pw_w, 0, MG.b_u, 0, N, C, C, 0.0);
    ml_encode_ngpt(cb, MG.b_h, MG.b_u, MG.W.pre.a1, MG.W.pre.n2_w, MG.b_u, N, C, 1);
    ml_encode_swiglu_ffn(cb, MG.W.pre.w12_w, MG.W.pre.wo_w, MG.W.pre.a2, MG.W.pre_gate.nh_w, 1, N, C, FF);

    /* 3. Pre-gate Engram (nh fused!) + save h0 into states[0] */
    ml_encode_engram_gate(cb, &MG.W.pre_gate, nil, 1, 0, 0, N, C);
    {
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:MG.b_h sourceOffset:0 toBuffer:MG.b_states destinationOffset:0 size:state_bytes];
        [blit endEncoding];
    }

    /* Precompute static gate[0] and gate[1] keys k = wk(nm(e_mem)) once for all loops! */
    ml_encode_rmsnorm(cb, MG.b_emem, MG.W.gate[0].nm_w, MG.b_gv, N, ML_DMEM);
    ml_gemm(cb, MG.b_gv, 0, MG.w_buf, MG.W.gate[0].wk_w, 0, MG.b_kg0, 0, N, ML_DMEM, ML_DMEM, 0.0);
    ml_encode_rmsnorm(cb, MG.b_emem, MG.W.gate[1].nm_w, MG.b_gv, N, ML_DMEM);
    ml_gemm(cb, MG.b_gv, 0, MG.w_buf, MG.W.gate[1].wk_w, 0, MG.b_kg1, 0, N, ML_DMEM, ML_DMEM, 0.0);
}

static void ml_encode_loop_iter(id<MTLCommandBuffer> cb, int k, int B, uint32_t N,
                                uint32_t C, uint32_t FF, uint32_t NH, uint32_t NP,
                                size_t state_bytes, int save_kv) {
    id<MTLBuffer> kg_bufs[2] = { MG.b_kg0, MG.b_kg1 };
    id<MTLBuffer> kv_bufs[2] = { MG.b_kv0, MG.b_kv1 };
    uint32_t use_gate = (k > 0) ? 1u : 0u;
    if (use_gate) {
        size_t rb = (size_t)(2u * C) * 2u;
        ml_gemm(cb, MG.b_h, 0,      MG.w_buf, MG.W.lg_down,          rb, MG.b_rank, 0, N, ML_RANK, C, 0.0);
        ml_gemm(cb, MG.b_states, 0, MG.w_buf, MG.W.lg_down + C * 2u, rb, MG.b_rank, 0, N, ML_RANK, C, 1.0);
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:MG.p_silu_in];
            [enc setBuffer:MG.b_rank offset:0 atIndex:0];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)N * ML_RANK, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }
        ml_gemm(cb, MG.b_rank, 0, MG.w_buf, MG.W.lg_up_w, 0, MG.b_tmp, 0, N, C, ML_RANK, 0.0);
    }
    {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:MG.p_varloop];
        [enc setBuffer:MG.b_h offset:0 atIndex:0];
        [enc setBuffer:MG.b_states offset:0 atIndex:1];
        [enc setBuffer:MG.b_tmp offset:0 atIndex:2];
        [enc setBuffer:MG.w_buf offset:MG.W.lg_up_b atIndex:3];
        [enc setBuffer:MG.w_buf offset:MG.W.lg_scale + (size_t)k * C * 2u atIndex:4];
        [enc setBuffer:MG.w_buf offset:MG.W.lg_shift + (size_t)k * C * 2u atIndex:5];
        [enc setBuffer:MG.b_vm offset:0 atIndex:6];
        [enc setBytes:&C length:4 atIndex:7];
        [enc setBytes:&use_gate length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
    }

    for (int bi = 0; bi < 2; bi++) {
        const BlockOffs *BL = &MG.W.blk[bi];
        /* For bi == 1, gate[0]'s ngpt_lerp already fused BL->n1_w -> MG.b_u! */
        if (bi == 0) ml_encode_rmsnorm(cb, MG.b_h, BL->n1_w, MG.b_u, N, C);
        ml_gemm(cb, MG.b_u, 0, MG.w_buf, BL->wqkv_w, 0, MG.b_qkv, 0, N, 3u * C, C, 0.0);
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            uint32_t n_heads_tot = N * 3u * NH;
            [enc setComputePipelineState:MG.p_qkv_norm];
            [enc setBuffer:MG.b_qkv offset:0 atIndex:0];
            [enc setBytes:&n_heads_tot length:4 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(n_heads_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            if (save_kv) {
                [enc setComputePipelineState:MG.p_extract_kv];
                [enc setBuffer:MG.b_qkv offset:0 atIndex:0];
                [enc setBuffer:kv_bufs[bi] offset:0 atIndex:1];
                [enc setBytes:&C length:4 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(2u * C, N, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            }

            [enc setComputePipelineState:MG.p_diff_lam];
            [enc setBuffer:MG.b_u offset:0 atIndex:0];
            [enc setBuffer:MG.w_buf offset:BL->wlam_w atIndex:1];
            [enc setBuffer:MG.w_buf offset:BL->wlam_b atIndex:2];
            [enc setBuffer:MG.b_lam offset:0 atIndex:3];
            [enc setBytes:&C length:4 atIndex:4];
            [enc setBytes:&NP length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(NP, N, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:MG.p_flash_diff];
            [enc setBuffer:MG.b_qkv offset:0 atIndex:0];
            [enc setBuffer:MG.b_lam offset:0 atIndex:1];
            [enc setBuffer:MG.b_seg offset:0 atIndex:2];
            [enc setBuffer:MG.b_bounds offset:0 atIndex:3];
            [enc setBuffer:MG.b_u offset:0 atIndex:4];
            [enc setBytes:&C length:4 atIndex:5];
            [enc setBytes:&NH length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(ML_W / 8u, NP, (NSUInteger)B)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }
        ml_gemm(cb, MG.b_u, 0, MG.w_buf, BL->wo_w, 0, MG.b_tmp, 0, N, C, C, 0.0);
        ml_encode_ngpt(cb, MG.b_h, MG.b_tmp, BL->a1, BL->n2_w, MG.b_u, N, C, 1);
        ml_encode_swiglu_ffn(cb, BL->w12_w, BL->wo_ff_w, BL->a2, MG.W.gate[bi].nh_w, 1, N, C, FF);
        /* Fuse blk[1].n1 directly into gate[0]'s ngpt_lerp! */
        ml_encode_engram_gate(cb, &MG.W.gate[bi], kg_bufs[bi], 1,
                              (bi == 0) ? MG.W.blk[1].n1_w : 0, (bi == 0) ? 1u : 0u, N, C);
    }

    /* Save state[k+1] for AttnRes */
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:MG.b_h sourceOffset:0
                toBuffer:MG.b_states destinationOffset:(size_t)(k + 1) * state_bytes
                    size:state_bytes];
    [blit endEncoding];
}

/* Sparse per-token dynamic halting loop iteration (runs ONLY M active tokens against frozen+updated full KV!) */
static void ml_encode_loop_iter_sparse(id<MTLCommandBuffer> cb, int k, uint32_t M, uint32_t M_pad,
                                       uint32_t C, uint32_t FF, uint32_t NH, uint32_t NP) {
    id<MTLBuffer> kg_act[2] = { MG.b_kg0_act, MG.b_kg1_act };
    id<MTLBuffer> kv_buf[2] = { MG.b_kv0, MG.b_kv1 };
    size_t st_bytes_m = (size_t)M_pad * (size_t)C * 2u;
    uint32_t use_gate = 1u; /* k >= 1 always */
    {
        size_t rb = (size_t)(2u * C) * 2u;
        ml_gemm(cb, MG.b_h_act,  0, MG.w_buf, MG.W.lg_down,          rb, MG.b_rank, 0, M_pad, ML_RANK, C, 0.0);
        ml_gemm(cb, MG.b_st_act, 0, MG.w_buf, MG.W.lg_down + C * 2u, rb, MG.b_rank, 0, M_pad, ML_RANK, C, 1.0);
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:MG.p_silu_in];
            [enc setBuffer:MG.b_rank offset:0 atIndex:0];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)M_pad * ML_RANK, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }
        ml_gemm(cb, MG.b_rank, 0, MG.w_buf, MG.W.lg_up_w, 0, MG.b_tmp, 0, M_pad, C, ML_RANK, 0.0);
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:MG.p_varloop];
            [enc setBuffer:MG.b_h_act offset:0 atIndex:0];
            [enc setBuffer:MG.b_st_act offset:0 atIndex:1];
            [enc setBuffer:MG.b_tmp offset:0 atIndex:2];
            [enc setBuffer:MG.w_buf offset:MG.W.lg_up_b atIndex:3];
            [enc setBuffer:MG.w_buf offset:MG.W.lg_scale + (size_t)k * C * 2u atIndex:4];
            [enc setBuffer:MG.w_buf offset:MG.W.lg_shift + (size_t)k * C * 2u atIndex:5];
            [enc setBuffer:MG.b_vm_act offset:0 atIndex:6];
            [enc setBytes:&C length:4 atIndex:7];
            [enc setBytes:&use_gate length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(M_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
        }
    }

    for (int bi = 0; bi < 2; bi++) {
        const BlockOffs *BL = &MG.W.blk[bi];
        const GateOffs  *G  = &MG.W.gate[bi];
        if (bi == 0) ml_encode_rmsnorm_vm(cb, MG.b_h_act, BL->n1_w, MG.b_vm_act, MG.b_u, M_pad, C);
        ml_gemm(cb, MG.b_u, 0, MG.w_buf, BL->wqkv_w, 0, MG.b_qkv, 0, M_pad, 3u * C, C, 0.0);
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            uint32_t n_heads_tot = M_pad * 3u * NH;
            [enc setComputePipelineState:MG.p_qkv_norm];
            [enc setBuffer:MG.b_qkv offset:0 atIndex:0];
            [enc setBytes:&n_heads_tot length:4 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(n_heads_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            /* Update full-context KV cache ONLY at the M active positions! */
            [enc setComputePipelineState:MG.p_scatter_kv];
            [enc setBuffer:MG.b_act_idx offset:0 atIndex:0];
            [enc setBuffer:MG.b_qkv offset:0 atIndex:1];
            [enc setBuffer:kv_buf[bi] offset:0 atIndex:2];
            [enc setBytes:&C length:4 atIndex:3];
            [enc setBytes:&M length:4 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(2u * C, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            [enc setComputePipelineState:MG.p_diff_lam];
            [enc setBuffer:MG.b_u offset:0 atIndex:0];
            [enc setBuffer:MG.w_buf offset:BL->wlam_w atIndex:1];
            [enc setBuffer:MG.w_buf offset:BL->wlam_b atIndex:2];
            [enc setBuffer:MG.b_lam offset:0 atIndex:3];
            [enc setBytes:&C length:4 atIndex:4];
            [enc setBytes:&NP length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(NP, M_pad, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            /* Sparse-Query Flash-DiffAttnV2: ONLY M active tokens attend to full segment KV! */
            [enc setComputePipelineState:MG.p_sparse_diff];
            [enc setBuffer:MG.b_act_idx offset:0 atIndex:0];
            [enc setBuffer:MG.b_qkv offset:0 atIndex:1];
            [enc setBuffer:kv_buf[bi] offset:0 atIndex:2];
            [enc setBuffer:MG.b_lam offset:0 atIndex:3];
            [enc setBuffer:MG.b_seg offset:0 atIndex:4];
            [enc setBuffer:MG.b_bounds offset:0 atIndex:5];
            [enc setBuffer:MG.b_u offset:0 atIndex:6];
            [enc setBytes:&C length:4 atIndex:7];
            [enc setBytes:&NH length:4 atIndex:8];
            [enc setBytes:&M length:4 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(M_pad, NP, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
        }
        ml_gemm(cb, MG.b_u, 0, MG.w_buf, BL->wo_w, 0, MG.b_tmp, 0, M_pad, C, C, 0.0);
        ml_encode_ngpt_vm(cb, MG.b_h_act, MG.b_tmp, BL->a1, MG.b_vm_act, BL->n2_w, MG.b_u, M_pad, C, 1);
        ml_encode_swiglu_ffn_vm(cb, MG.b_h_act, MG.b_vm_act, BL->w12_w, BL->wo_ff_w, BL->a2,
                                G->nh_w, 1, M_pad, C, FF);
        /* Sparse EngramGate on M active rows */
        ml_gemm(cb, MG.b_u, 0, MG.w_buf, G->wq_w, 0, MG.b_q72, 0, M_pad, ML_DMEM, C, 0.0);
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:MG.p_engram_gv];
            [enc setBuffer:MG.b_q72 offset:0 atIndex:0];
            [enc setBuffer:kg_act[bi] offset:0 atIndex:1];
            [enc setBuffer:MG.b_em_act offset:0 atIndex:2];
            [enc setBuffer:MG.b_vm_act offset:0 atIndex:3];
            [enc setBuffer:MG.b_gv offset:0 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(ML_DMEM, M_pad, 1) threadsPerThreadgroup:MTLSizeMake(24, 8, 1)];

            [enc setComputePipelineState:MG.p_engram_dw_sp];
            [enc setBuffer:MG.b_act_idx offset:0 atIndex:0];
            [enc setBuffer:MG.b_tok2act offset:0 atIndex:1];
            [enc setBuffer:MG.b_gv offset:0 atIndex:2];
            [enc setBuffer:MG.w_buf offset:G->dw_w atIndex:3];
            [enc setBuffer:MG.w_buf offset:G->dw_b atIndex:4];
            [enc setBuffer:MG.b_vin offset:0 atIndex:5];
            [enc setBytes:&M length:4 atIndex:6];
            [enc dispatchThreads:MTLSizeMake(ML_DMEM, M_pad, 1) threadsPerThreadgroup:MTLSizeMake(24, 8, 1)];
            [enc endEncoding];
        }
        ml_gemm(cb, MG.b_vin, 0, MG.w_buf, G->wv_w, 0, MG.b_tmp, 0, M_pad, C, ML_DMEM, 0.0);
        ml_encode_ngpt_vm(cb, MG.b_h_act, MG.b_tmp, G->alpha, MG.b_vm_act,
                          (bi == 0) ? MG.W.blk[1].n1_w : 0, (bi == 0) ? MG.b_u : nil,
                          M_pad, C, (bi == 0) ? 1u : 0u);
    }

    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:MG.b_h_act sourceOffset:0
                toBuffer:MG.b_st_act destinationOffset:(size_t)(k + 1) * st_bytes_m
                    size:st_bytes_m];
    [blit endEncoding];
}

/* Sparse AttnRes + JevaFactoredHead on M active tokens (preserving halted h_mix1 for head.dw(k=5)!) */
static void ml_encode_readout_sparse(id<MTLCommandBuffer> cb, int n_loops, uint32_t do_hr,
                                     uint32_t M, uint32_t M_pad, uint32_t C) {
    uint32_t K_st = (uint32_t)(n_loops + 1);
    {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:MG.p_attn_res];
        [enc setBuffer:MG.b_st_act offset:0 atIndex:0];
        [enc setBuffer:MG.w_buf offset:MG.W.ar_q atIndex:1];
        [enc setBuffer:MG.b_vm_act offset:0 atIndex:2];
        [enc setBuffer:MG.b_h_act offset:0 atIndex:3];
        [enc setBytes:&C length:4 atIndex:4];
        [enc setBytes:&M_pad length:4 atIndex:5];
        [enc setBytes:&K_st length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(M_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        /* Scatter active h_mix_k into full MG.b_h (where halted tokens retain exact Phase-1 h_mix1!) */
        [enc setComputePipelineState:MG.p_scatter_h];
        [enc setBuffer:MG.b_act_idx offset:0 atIndex:0];
        [enc setBuffer:MG.b_h_act offset:0 atIndex:1];
        [enc setBuffer:MG.b_h offset:0 atIndex:2];
        [enc setBytes:&C length:4 atIndex:3];
        [enc setBytes:&M length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        /* Sparse head depthwise conv (k=5) reading full MG.b_h[t-2..t+2] for M active rows! */
        [enc setComputePipelineState:MG.p_head_dw_sp];
        [enc setBuffer:MG.b_act_idx offset:0 atIndex:0];
        [enc setBuffer:MG.b_h offset:0 atIndex:1];
        [enc setBuffer:MG.w_buf offset:MG.W.hd_dw_w atIndex:2];
        [enc setBuffer:MG.w_buf offset:MG.W.hd_dw_b atIndex:3];
        [enc setBuffer:MG.b_tmp offset:0 atIndex:4];
        [enc setBytes:&C length:4 atIndex:5];
        [enc setBytes:&M length:4 atIndex:6];
        [enc dispatchThreads:MTLSizeMake(C, M_pad, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        [enc endEncoding];
    }
    ml_gemm(cb, MG.b_tmp, 0, MG.w_buf, MG.W.hd_pw_w, 0, MG.b_u, 0, M_pad, C, C, 0.0);
    {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:MG.p_head_norm];
        [enc setBuffer:MG.b_h_act offset:0 atIndex:0];
        [enc setBuffer:MG.b_u offset:0 atIndex:1];
        [enc setBuffer:MG.w_buf offset:MG.W.hd_norm_w atIndex:2];
        [enc setBuffer:MG.b_vm_act offset:0 atIndex:3];
        [enc setBuffer:MG.b_tmp offset:0 atIndex:4];
        [enc setBuffer:MG.b_hread offset:0 atIndex:5];
        [enc setBytes:&C length:4 atIndex:6];
        [enc setBytes:&do_hr length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(M_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
    }
    ml_gemm(cb, MG.b_tmp, 0, MG.w_buf, MG.W.hd_cond_w, 0, MG.b_cond, 0, M_pad, 32u, C, 0.0);
    {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:MG.p_jeva_out];
        [enc setBuffer:MG.b_tmp offset:0 atIndex:0];
        [enc setBuffer:MG.w_buf offset:MG.W.hd_null_w atIndex:1];
        [enc setBuffer:MG.w_buf offset:MG.W.hd_null_b atIndex:2];
        [enc setBuffer:MG.b_cond offset:0 atIndex:3];
        [enc setBuffer:MG.w_buf offset:MG.W.hd_cond_b atIndex:4];
        [enc setBuffer:MG.b_vm_act offset:0 atIndex:5];
        [enc setBuffer:MG.b_out35 offset:0 atIndex:6];
        [enc setBuffer:MG.b_ez offset:0 atIndex:7];
        [enc setBytes:&C length:4 atIndex:8];
        [enc setBytes:&MG.ez_stride length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(M_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
    }
}

static void ml_encode_readout(id<MTLCommandBuffer> cb, int n_loops, uint32_t do_hr,
                              uint32_t N, uint32_t C) {
    /* 5. AttnRes Depth Mixer -> h_mix in MG.b_h */
    {
        uint32_t K_st = (uint32_t)(n_loops + 1);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:MG.p_attn_res];
        [enc setBuffer:MG.b_states offset:0 atIndex:0];
        [enc setBuffer:MG.w_buf offset:MG.W.ar_q atIndex:1];
        [enc setBuffer:MG.b_vm offset:0 atIndex:2];
        [enc setBuffer:MG.b_h offset:0 atIndex:3];
        [enc setBytes:&C length:4 atIndex:4];
        [enc setBytes:&N length:4 atIndex:5];
        [enc setBytes:&K_st length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
    }

    /* 6. JevaFactoredHead + Ouro Exit Gate */
    {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:MG.p_head_dw];
        [enc setBuffer:MG.b_h offset:0 atIndex:0];
        [enc setBuffer:MG.w_buf offset:MG.W.hd_dw_w atIndex:1];
        [enc setBuffer:MG.w_buf offset:MG.W.hd_dw_b atIndex:2];
        [enc setBuffer:MG.b_vm offset:0 atIndex:3];
        [enc setBuffer:MG.b_tmp offset:0 atIndex:4];
        [enc setBytes:&C length:4 atIndex:5];
        [enc dispatchThreads:MTLSizeMake(C, N, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        [enc endEncoding];
    }
    ml_gemm(cb, MG.b_tmp, 0, MG.w_buf, MG.W.hd_pw_w, 0, MG.b_u, 0, N, C, C, 0.0);
    {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:MG.p_head_norm];
        [enc setBuffer:MG.b_h offset:0 atIndex:0];
        [enc setBuffer:MG.b_u offset:0 atIndex:1];
        [enc setBuffer:MG.w_buf offset:MG.W.hd_norm_w atIndex:2];
        [enc setBuffer:MG.b_vm offset:0 atIndex:3];
        [enc setBuffer:MG.b_tmp offset:0 atIndex:4];
        [enc setBuffer:MG.b_hread offset:0 atIndex:5];
        [enc setBytes:&C length:4 atIndex:6];
        [enc setBytes:&do_hr length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
    }
    ml_gemm(cb, MG.b_tmp, 0, MG.w_buf, MG.W.hd_cond_w, 0, MG.b_cond, 0, N, 32u, C, 0.0);
    {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:MG.p_jeva_out];
        [enc setBuffer:MG.b_tmp offset:0 atIndex:0];
        [enc setBuffer:MG.w_buf offset:MG.W.hd_null_w atIndex:1];
        [enc setBuffer:MG.w_buf offset:MG.W.hd_null_b atIndex:2];
        [enc setBuffer:MG.b_cond offset:0 atIndex:3];
        [enc setBuffer:MG.w_buf offset:MG.W.hd_cond_b atIndex:4];
        [enc setBuffer:MG.b_vm offset:0 atIndex:5];
        [enc setBuffer:MG.b_out35 offset:0 atIndex:6];
        [enc setBuffer:MG.b_ez offset:0 atIndex:7];
        [enc setBytes:&C length:4 atIndex:8];
        [enc setBytes:&MG.ez_stride length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
    }
    ml_gemm(cb, MG.b_ez, 0, MG.w_buf, MG.W.hd_ep1_w, (size_t)MG.ez_stride * 2u,
            MG.b_eu, 0, N, 64u, MG.ez_stride, 0.0);
    {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:MG.p_exit_p1];
        [enc setBuffer:MG.b_eu offset:0 atIndex:0];
        [enc setBuffer:MG.w_buf offset:MG.W.hd_ep1_b atIndex:1];
        [enc setBuffer:MG.b_vm offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(64u, N, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

        [enc setComputePipelineState:MG.p_exit_final];
        [enc setBuffer:MG.b_eu offset:0 atIndex:0];
        [enc setBuffer:MG.w_buf offset:MG.W.hd_edw_w atIndex:1];
        [enc setBuffer:MG.w_buf offset:MG.W.hd_edw_b atIndex:2];
        [enc setBuffer:MG.w_buf offset:MG.W.hd_eout_w atIndex:3];
        [enc setBuffer:MG.w_buf offset:MG.W.hd_eout_b atIndex:4];
        [enc setBuffer:MG.b_vm offset:0 atIndex:5];
        [enc setBuffer:MG.b_out35 offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
    }
}

int pf_loop_metal_run(const int32_t *ids, const int32_t *seg, const uint8_t *vm,
                      const float *sdet, int B, int n_loops,
                      float *out35_out, float *h_read_out) {
    if (!MG.ready || B <= 0 || n_loops < 1 || n_loops > ML_MAX_LOOPS) return 0;
    double t0 = ml_now_ms();
    @autoreleasepool {
        if (!ml_ensure_scratch(B)) return 0;
        uint32_t N  = (uint32_t)B * ML_W;
        uint32_t C  = MG.C, FF = MG.FF, NH = MG.NH, NP = MG.NP;
        size_t state_bytes = (size_t)N * (size_t)C * 2u;

        memcpy([MG.b_ids contents],  ids,  (size_t)N * sizeof(int32_t));
        memcpy([MG.b_seg contents],  seg,  (size_t)N * sizeof(int32_t));
        memcpy([MG.b_vm contents],   vm,   (size_t)N * sizeof(uint8_t));
        memcpy([MG.b_sdet contents], sdet, (size_t)N * ML_SDET * sizeof(float));

        id<MTLCommandBuffer> cb = [MG.queue commandBuffer];
        ml_encode_prelude_and_keys(cb, B, N, C, FF, state_bytes);
        for (int k = 0; k < n_loops; k++) {
            ml_encode_loop_iter(cb, k, B, N, C, FF, NH, NP, state_bytes, 0);
        }
        ml_encode_readout(cb, n_loops, (h_read_out != NULL) ? 1u : 0u, N, C);

        double tg0 = ml_now_ms();
        [cb commit];
        [cb waitUntilCompleted];
        MG.gpu_ms += ml_now_ms() - tg0;
        if (cb.status != MTLCommandBufferStatusCompleted) return 0;

        memcpy(out35_out, [MG.b_out35 contents], (size_t)N * ML_NOUT * sizeof(float));
        if (h_read_out) {
            memcpy(h_read_out, [MG.b_hread contents], (size_t)N * (size_t)C * sizeof(float));
        }

        MG.calls++;
        MG.total_wins += (size_t)B;
        MG.total_ms += ml_now_ms() - t0;
        return 1;
    }
}

static inline float ml_sigmoid_host(float x) {
    if (x >= 0.0f) { float e = expf(-x); return 1.0f / (1.0f + e); }
    float e = expf(x); return e / (1.0f + e);
}

int pf_loop_metal_run_adaptive(const int32_t *ids, const int32_t *seg, const uint8_t *vm,
                               const float *sdet, int B, int t2_loops,
                               float clean_max_pii, float k1_exit_thr,
                               float *out35_out, float *h_read_out, uint8_t *status_out) {
    if (!MG.ready || B <= 0 || t2_loops < 0 || t2_loops > ML_MAX_LOOPS) return 0;
    double t0 = ml_now_ms();
    @autoreleasepool {
        if (!ml_ensure_scratch(B)) return 0;
        uint32_t N  = (uint32_t)B * ML_W;
        uint32_t C  = MG.C, FF = MG.FF, NH = MG.NH, NP = MG.NP;
        size_t state_bytes_B = (size_t)N * (size_t)C * 2u;

        memcpy([MG.b_ids contents],  ids,  (size_t)N * sizeof(int32_t));
        memcpy([MG.b_seg contents],  seg,  (size_t)N * sizeof(int32_t));
        memcpy([MG.b_vm contents],   vm,   (size_t)N * sizeof(uint8_t));
        memcpy([MG.b_sdet contents], sdet, (size_t)N * ML_SDET * sizeof(float));

        /* Phase 1: Run gather + Prelude + Pre-gate + kg0/kg1 + Loop 0 (saving frozen KV0/KV1!) + k=1 readout ONCE! */
        int want_sparse = (t2_loops >= 2 && getenv("PF_NO_SPARSE_HALT") == NULL);
        id<MTLCommandBuffer> cb1 = [MG.queue commandBuffer];
        ml_encode_prelude_and_keys(cb1, B, N, C, FF, state_bytes_B);
        ml_encode_loop_iter(cb1, 0, B, N, C, FF, NH, NP, state_bytes_B, want_sparse);
        ml_encode_readout(cb1, 1, (want_sparse && h_read_out != NULL) ? 1u : 0u, N, C);

        double tg0 = ml_now_ms();
        [cb1 commit];
        [cb1 waitUntilCompleted];
        MG.gpu_ms += ml_now_ms() - tg0;
        if (cb1.status != MTLCommandBufferStatusCompleted) return 0;

        /* Classify each window directly from unified shared b_out35 (zero DMA!) */
        const float *o35_p = (const float *)[MG.b_out35 contents];
        const float *hr1_p = (want_sparse && h_read_out != NULL) ? (const float *)[MG.b_hread contents] : NULL;
        int *t2_idx = (int *)malloc((size_t)B * sizeof(int));
        int n_t2 = 0;
        size_t win_o35_bytes = (size_t)ML_W * ML_NOUT * sizeof(float);
        size_t win_hr_bytes  = (size_t)ML_W * (size_t)C * sizeof(float);
        for (int b = 0; b < B; b++) {
            const uint8_t *wvm = vm + (size_t)b * ML_W;
            const float   *wo  = o35_p + (size_t)b * ML_W * ML_NOUT;
            float max_p = 0.0f, min_e = 1.0f;
            for (int t = 0; t < ML_W; t++) {
                if (!wvm[t]) continue;
                float pp = ml_sigmoid_host(wo[t * ML_NOUT + 33]);
                float pe = ml_sigmoid_host(wo[t * ML_NOUT + 34]);
                if (pp > max_p) max_p = pp;
                if (pe < min_e) min_e = pe;
            }
            if (max_p < clean_max_pii && (t2_loops == 0 || min_e >= 0.85f)) {
                status_out[b] = 0;
            } else if (t2_loops < 2 || min_e >= k1_exit_thr) {
                status_out[b] = 1;
                memcpy(out35_out + (size_t)b * ML_W * ML_NOUT, wo, win_o35_bytes);
                if (h_read_out && hr1_p) {
                    memcpy(h_read_out + (size_t)b * ML_W * (size_t)C, hr1_p + (size_t)b * ML_W * (size_t)C, win_hr_bytes);
                }
            } else {
                status_out[b] = 2;
                t2_idx[n_t2++] = b;
            }
        }

        /* Phase 2 (ONLY escalated windows): Per-Token Dynamic Halting + Sparse Metal Dispatch (or dense fallback)! */
        if (n_t2 > 0 && t2_loops >= 2) {
            uint32_t N2 = (uint32_t)n_t2 * ML_W;
            size_t state_bytes_t2 = (size_t)N2 * (size_t)C * 2u;
            size_t win_c_bytes    = (size_t)ML_W * (size_t)C * 2u;
            size_t win_kv_bytes   = (size_t)ML_W * 2u * (size_t)C * 2u;
            size_t win_m_bytes    = (size_t)ML_W * ML_DMEM * 2u;
            size_t win_seg_bytes  = (size_t)ML_W * sizeof(int32_t);
            size_t win_bnd_bytes  = (size_t)ML_W * 2u * sizeof(uint16_t);
            size_t win_vm_bytes   = (size_t)ML_W * sizeof(uint8_t);

            /* Build per-token active set (p_exit < k1_exit_thr || p_pii >= 0.05, +-2 segment halo) */
            uint32_t *act_idx_p = (uint32_t *)[MG.b_act_idx contents];
            int32_t  *tok2act_p = (int32_t  *)[MG.b_tok2act contents];
            uint32_t M_act = 0, N_valid_t2 = 0;
            if (want_sparse) {
                for (uint32_t i = 0; i < N2; i++) tok2act_p[i] = -1;
                for (int j = 0; j < n_t2; j++) {
                    int src = t2_idx[j];
                    const uint8_t *wvm  = vm  + (size_t)src * ML_W;
                    const int32_t *wseg = seg + (size_t)src * ML_W;
                    const float   *wo   = o35_p + (size_t)src * ML_W * ML_NOUT;
                    uint8_t core_a[ML_W], dil_a[ML_W];
                    memset(core_a, 0, sizeof core_a);
                    memset(dil_a,  0, sizeof dil_a);
                    for (int t = 0; t < ML_W; t++) {
                        if (!wvm[t]) continue;
                        N_valid_t2++;
                        float pp = ml_sigmoid_host(wo[t * ML_NOUT + 33]);
                        float pe = ml_sigmoid_host(wo[t * ML_NOUT + 34]);
                        if (pe < k1_exit_thr || pp >= 0.05f) core_a[t] = 1;
                    }
                    for (int t = 0; t < ML_W; t++) {
                        if (!core_a[t]) continue;
                        int sg = wseg[t];
                        dil_a[t] = 1;
                        if (sg > 0) {
                            for (int d = -2; d <= 2; d++) {
                                int u = t + d;
                                if (u >= 0 && u < ML_W && wvm[u] && wseg[u] == sg) dil_a[u] = 1;
                            }
                        }
                    }
                    for (int t = 0; t < ML_W; t++) {
                        if (dil_a[t]) {
                            uint32_t pos = (uint32_t)j * ML_W + (uint32_t)t;
                            tok2act_p[pos] = (int32_t)M_act;
                            act_idx_p[M_act++] = pos;
                        }
                    }
                }
            }
            int use_sparse = (want_sparse && M_act > 0 && M_act * 100u <= N2 * 65u);

            id<MTLCommandBuffer> cb2 = [MG.queue commandBuffer];
            if (use_sparse) {
                uint32_t M_pad = (M_act + 63u) & ~63u;
                if (M_pad > N2) M_pad = N2;
                uint8_t *vm_act_p = (uint8_t *)[MG.b_vm_act contents];
                memset(vm_act_p, 1, M_act);
                if (M_pad > M_act) memset(vm_act_p + M_act, 0, M_pad - M_act);

                /* Copy Phase-1 k=1 outputs for escalated windows first so halted tokens keep exact k=1! */
                for (int j = 0; j < n_t2; j++) {
                    int dst = t2_idx[j];
                    memcpy(out35_out + (size_t)dst * ML_W * ML_NOUT,
                           o35_p     + (size_t)dst * ML_W * ML_NOUT, win_o35_bytes);
                    if (h_read_out && hr1_p) {
                        memcpy(h_read_out + (size_t)dst * ML_W * (size_t)C,
                               hr1_p      + (size_t)dst * ML_W * (size_t)C, win_hr_bytes);
                    }
                }

                /* Compact escalated windows' h0, h_mix1 (in b_h!), kv0, kv1, emem, kg0, kg1, seg, bounds, h1 */
                {
                    id<MTLBlitCommandEncoder> blit = [cb2 blitCommandEncoder];
                    if (n_t2 < B) {
                        for (int j = 0; j < n_t2; j++) {
                            int src = t2_idx[j];
                            if (src != j) {
                                [blit copyFromBuffer:MG.b_states sourceOffset:(size_t)src * win_c_bytes
                                            toBuffer:MG.b_states destinationOffset:(size_t)j * win_c_bytes size:win_c_bytes];
                                [blit copyFromBuffer:MG.b_h      sourceOffset:(size_t)src * win_c_bytes
                                            toBuffer:MG.b_h      destinationOffset:(size_t)j * win_c_bytes size:win_c_bytes];
                                [blit copyFromBuffer:MG.b_kv0    sourceOffset:(size_t)src * win_kv_bytes
                                            toBuffer:MG.b_kv0    destinationOffset:(size_t)j * win_kv_bytes size:win_kv_bytes];
                                [blit copyFromBuffer:MG.b_kv1    sourceOffset:(size_t)src * win_kv_bytes
                                            toBuffer:MG.b_kv1    destinationOffset:(size_t)j * win_kv_bytes size:win_kv_bytes];
                                [blit copyFromBuffer:MG.b_emem   sourceOffset:(size_t)src * win_m_bytes
                                            toBuffer:MG.b_emem   destinationOffset:(size_t)j * win_m_bytes size:win_m_bytes];
                                [blit copyFromBuffer:MG.b_kg0    sourceOffset:(size_t)src * win_m_bytes
                                            toBuffer:MG.b_kg0    destinationOffset:(size_t)j * win_m_bytes size:win_m_bytes];
                                [blit copyFromBuffer:MG.b_kg1    sourceOffset:(size_t)src * win_m_bytes
                                            toBuffer:MG.b_kg1    destinationOffset:(size_t)j * win_m_bytes size:win_m_bytes];
                                [blit copyFromBuffer:MG.b_seg    sourceOffset:(size_t)src * win_seg_bytes
                                            toBuffer:MG.b_seg    destinationOffset:(size_t)j * win_seg_bytes size:win_seg_bytes];
                                [blit copyFromBuffer:MG.b_bounds sourceOffset:(size_t)src * win_bnd_bytes
                                            toBuffer:MG.b_bounds destinationOffset:(size_t)j * win_bnd_bytes size:win_bnd_bytes];
                            }
                        }
                        for (int j = 0; j < n_t2; j++) {
                            int src = t2_idx[j];
                            size_t h1_src = state_bytes_B + (size_t)src * win_c_bytes;
                            size_t h1_dst = state_bytes_t2 + (size_t)j * win_c_bytes;
                            if (h1_src != h1_dst) {
                                [blit copyFromBuffer:MG.b_states sourceOffset:h1_src
                                            toBuffer:MG.b_states destinationOffset:h1_dst size:win_c_bytes];
                            }
                        }
                    }
                    [blit endEncoding];
                }

                /* Gather M active tokens -> compact active buffers */
                {
                    id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
                    [enc setComputePipelineState:MG.p_gather_act];
                    [enc setBuffer:MG.b_act_idx offset:0 atIndex:0];
                    [enc setBuffer:MG.b_states offset:0 atIndex:1];
                    [enc setBuffer:MG.b_states offset:state_bytes_t2 atIndex:2];
                    [enc setBuffer:MG.b_emem offset:0 atIndex:3];
                    [enc setBuffer:MG.b_kg0 offset:0 atIndex:4];
                    [enc setBuffer:MG.b_kg1 offset:0 atIndex:5];
                    [enc setBuffer:MG.b_h_act offset:0 atIndex:6];
                    [enc setBuffer:MG.b_st_act offset:0 atIndex:7];
                    [enc setBuffer:MG.b_em_act offset:0 atIndex:8];
                    [enc setBuffer:MG.b_kg0_act offset:0 atIndex:9];
                    [enc setBuffer:MG.b_kg1_act offset:0 atIndex:10];
                    [enc setBytes:&C length:4 atIndex:11];
                    [enc setBytes:&M_act length:4 atIndex:12];
                    [enc setBytes:&M_pad length:4 atIndex:13];
                    [enc dispatchThreadgroups:MTLSizeMake(M_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc endEncoding];
                }

                for (int k = 1; k < t2_loops; k++) {
                    ml_encode_loop_iter_sparse(cb2, k, M_act, M_pad, C, FF, NH, NP);
                }
                ml_encode_readout_sparse(cb2, t2_loops, (h_read_out != NULL) ? 1u : 0u, M_act, M_pad, C);

                double tg1 = ml_now_ms();
                [cb2 commit];
                [cb2 waitUntilCompleted];
                MG.gpu_ms += ml_now_ms() - tg1;
                if (cb2.status != MTLCommandBufferStatusCompleted) { free(t2_idx); return 0; }

                /* Scatter ONLY M active tokens' updated out35 (and h_read) back into output arrays! */
                const float *o35_2 = (const float *)[MG.b_out35 contents];
                const float *hr_2  = h_read_out ? (const float *)[MG.b_hread contents] : NULL;
                for (uint32_t m = 0; m < M_act; m++) {
                    uint32_t pos = act_idx_p[m];
                    int j = (int)(pos / ML_W);
                    int t = (int)(pos % ML_W);
                    int dst = t2_idx[j];
                    size_t dst_tok = (size_t)dst * ML_W + (size_t)t;
                    memcpy(out35_out + dst_tok * ML_NOUT, o35_2 + (size_t)m * ML_NOUT, ML_NOUT * sizeof(float));
                    if (h_read_out && hr_2) {
                        memcpy(h_read_out + dst_tok * (size_t)C, hr_2 + (size_t)m * (size_t)C, (size_t)C * sizeof(float));
                    }
                }
                MG.sparse_calls++;
                MG.sparse_act_toks += (size_t)M_act;
                MG.sparse_tot_toks += (size_t)(N_valid_t2 ? N_valid_t2 : N2);
            } else {
                /* Dense continuation fallback when M_act > 65% of N2 (or PF_NO_SPARSE_HALT=1) */
                {
                    id<MTLBlitCommandEncoder> blit = [cb2 blitCommandEncoder];
                    if (n_t2 == B) {
                        [blit copyFromBuffer:MG.b_states sourceOffset:state_bytes_B
                                    toBuffer:MG.b_h destinationOffset:0 size:state_bytes_B];
                    } else {
                        for (int j = 0; j < n_t2; j++) {
                            int src = t2_idx[j];
                            if (src != j) {
                                [blit copyFromBuffer:MG.b_states sourceOffset:(size_t)src * win_c_bytes
                                            toBuffer:MG.b_states destinationOffset:(size_t)j * win_c_bytes size:win_c_bytes];
                                [blit copyFromBuffer:MG.b_emem sourceOffset:(size_t)src * win_m_bytes
                                            toBuffer:MG.b_emem destinationOffset:(size_t)j * win_m_bytes size:win_m_bytes];
                                [blit copyFromBuffer:MG.b_kg0 sourceOffset:(size_t)src * win_m_bytes
                                            toBuffer:MG.b_kg0 destinationOffset:(size_t)j * win_m_bytes size:win_m_bytes];
                                [blit copyFromBuffer:MG.b_kg1 sourceOffset:(size_t)src * win_m_bytes
                                            toBuffer:MG.b_kg1 destinationOffset:(size_t)j * win_m_bytes size:win_m_bytes];
                                [blit copyFromBuffer:MG.b_seg sourceOffset:(size_t)src * win_seg_bytes
                                            toBuffer:MG.b_seg destinationOffset:(size_t)j * win_seg_bytes size:win_seg_bytes];
                                [blit copyFromBuffer:MG.b_bounds sourceOffset:(size_t)src * win_bnd_bytes
                                            toBuffer:MG.b_bounds destinationOffset:(size_t)j * win_bnd_bytes size:win_bnd_bytes];
                                [blit copyFromBuffer:MG.b_vm sourceOffset:(size_t)src * win_vm_bytes
                                            toBuffer:MG.b_vm destinationOffset:(size_t)j * win_vm_bytes size:win_vm_bytes];
                            }
                        }
                        for (int j = 0; j < n_t2; j++) {
                            int src = t2_idx[j];
                            size_t h1_src = state_bytes_B + (size_t)src * win_c_bytes;
                            size_t h1_dst = state_bytes_t2 + (size_t)j * win_c_bytes;
                            [blit copyFromBuffer:MG.b_states sourceOffset:h1_src
                                        toBuffer:MG.b_h destinationOffset:(size_t)j * win_c_bytes size:win_c_bytes];
                            if (h1_src != h1_dst) {
                                [blit copyFromBuffer:MG.b_states sourceOffset:h1_src
                                            toBuffer:MG.b_states destinationOffset:h1_dst size:win_c_bytes];
                            }
                        }
                    }
                    [blit endEncoding];
                }

                for (int k = 1; k < t2_loops; k++) {
                    ml_encode_loop_iter(cb2, k, n_t2, N2, C, FF, NH, NP, state_bytes_t2, 0);
                }
                ml_encode_readout(cb2, t2_loops, (h_read_out != NULL) ? 1u : 0u, N2, C);

                double tg1 = ml_now_ms();
                [cb2 commit];
                [cb2 waitUntilCompleted];
                MG.gpu_ms += ml_now_ms() - tg1;
                if (cb2.status != MTLCommandBufferStatusCompleted) { free(t2_idx); return 0; }

                const float *o35_2 = (const float *)[MG.b_out35 contents];
                const float *hr_2  = h_read_out ? (const float *)[MG.b_hread contents] : NULL;
                for (int j = 0; j < n_t2; j++) {
                    int dst = t2_idx[j];
                    memcpy(out35_out + (size_t)dst * ML_W * ML_NOUT, o35_2 + (size_t)j * ML_W * ML_NOUT, win_o35_bytes);
                    if (h_read_out && hr_2) {
                        memcpy(h_read_out + (size_t)dst * ML_W * (size_t)C, hr_2 + (size_t)j * ML_W * (size_t)C, win_hr_bytes);
                    }
                }
            }
        }
        free(t2_idx);

        MG.calls++;
        MG.total_wins += (size_t)B;
        MG.total_ms += ml_now_ms() - t0;
        return 1;
    }
}

void pf_loop_metal_print_stats(void) {
    if (!MG.ready || MG.calls == 0) return;
    double tok = (double)MG.total_wins * (double)ML_W;
    if (MG.sparse_calls > 0 && MG.sparse_tot_toks > 0) {
        fprintf(stderr,
                "pf-Loop Metal GPU: %zu calls (%zu wins, %.0fk tok) | sparse-halt %zu calls (%.1f%% active tok) | total=%.1fms (gpu=%.1fms) | %.1fk tok/s\n",
                MG.calls, MG.total_wins, tok / 1e3, MG.sparse_calls,
                100.0 * (double)MG.sparse_act_toks / (double)MG.sparse_tot_toks,
                MG.total_ms, MG.gpu_ms, MG.total_ms > 0.0 ? tok / MG.total_ms : 0.0);
    } else {
        fprintf(stderr,
                "pf-Loop Metal GPU: %zu calls (%zu wins, %.0fk tok) | total=%.1fms (gpu=%.1fms) | %.1fk tok/s\n",
                MG.calls, MG.total_wins, tok / 1e3, MG.total_ms, MG.gpu_ms,
                MG.total_ms > 0.0 ? tok / MG.total_ms : 0.0);
    }
}
