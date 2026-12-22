/* pf_loop_nano_metal.m — Native Apple Silicon Metal FP16 Tensor-Core + Fused Flash-Gated-Attention
 * Engine for 2026 SRAM-Resident pf-Loop-Nano (C=192, FF=512, nh=3) & pf-Loop-Pico (C=128, FF=384, nh=2).
 *
 * Zero third-party dependencies (Apple Metal + MetalPerformanceShaders only).
 * Exact math parity with train/pf_loop_nano_model.py:
 *   - PreludeNanoNoDil (dw k=5 + dw k=7 stride-1 + SwiGLUCanon)
 *   - FactoredEngramGate (72 -> 64/C, precomputed static k/v projections reused across all loops)
 *   - GatedAttnCanonBlock (Canon-A/B/C/D + Qwen Gated Attention d_head=64 + Loop-0 Value Residuals + nGPT)
 *   - DeltaAttnResMixer over [h0, d1, ..., dk] + JevaFactoredHead + Ouro Exit Gate
 *   - Native File-Scope Context support (non-contiguous prefix + body segments sharing seg ID!)
 *   - Single-pass zero-recompute adaptive continuation (k=0 -> k=2 or k=1 -> k=2/4) in GPU VRAM!
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include "pf_loop_nano_metal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

#define NM_W          256
#define NM_DMEM_ENG   64
#define NM_SDET       8
#define NM_DMEM       72
#define NM_ENG_R      64
#define NM_DH         64
#define NM_NOUT        35
#define NM_MAX_LOOPS   8
#define NM_MAX_BLOCKS  2
#define NM_BLK_TENSORS 17
#define NM_TAIL_TENSORS 47
#define NM_MAX_TENSORS (NM_MAX_BLOCKS * NM_BLK_TENSORS + NM_TAIL_TENSORS)
#define NM_ALIGN       256u

static double nm_now_ms(void) {
    struct timeval tv; gettimeofday(&tv, NULL);
    return tv.tv_sec * 1e3 + tv.tv_usec * 1e-3;
}

static size_t nm_align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

static NSString *const kPfNanoMSL = @R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint  NM_W        = 256u;
constant uint  NM_DMEM_ENG = 64u;
constant uint  NM_DMEM     = 72u;
constant uint  NM_ENG_R    = 64u;
constant uint  NM_DH       = 64u;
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
constant float INV_SQRT64  = 0.125f;
constant float EPS_NORM    = 1e-6f;
constant float EPS_QKV     = 1e-5f;

constant ulong ENG_SEEDS[6] = {
    0x243F6A8885A308D3ul, 0x13198A2E03707344ul, 0xA4093822299F31D0ul,
    0x082EFA98EC4E6C89ul, 0x452821E638D01377ul, 0xBE5466CF34E90C6Cul,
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
inline float fast_silu(float x) { return x * fast_sigmoid(x); }
inline float softcap_f(float x, float cap) { return cap * tanh(x / cap); }

/* 1a. Segment bounding box [min_pos, max_pos+1) supporting File-Scope non-contiguous prefix+body! */
kernel void nk_seg_bounds(
    device const int     *seg    [[buffer(0)]],
    device       ushort2 *bounds [[buffer(1)]],
    uint                  b      [[threadgroup_position_in_grid]],
    uint                  t      [[thread_position_in_threadgroup]])
{
    threadgroup int s_seg[256];
    uint base = b * NM_W;
    int my_seg = seg[base + t];
    s_seg[t] = my_seg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (my_seg == 0) { bounds[base + t] = ushort2(0, 0); return; }
    int lo = int(t), hi = int(t);
    for (int i = 0; i < 256; i++) {
        if (s_seg[i] == my_seg) {
            if (i < lo) lo = i;
            if (i > hi) hi = i;
        }
    }
    bounds[base + t] = ushort2(ushort(lo), ushort(hi + 1));
}

/* 1b. Zero-copy emb.f16 gather -> l2_unit_norm(x) * vm */
kernel void nk_gather_x(
    device const int   *ids   [[buffer(0)]],
    device const uchar *vm    [[buffer(1)]],
    device const half  *emb   [[buffer(2)]],
    device       half  *h_out [[buffer(3)]],
    constant     uint  &C     [[buffer(4)]],
    constant     uint  &vocab [[buffer(5)]],
    uint                n     [[threadgroup_position_in_grid]],
    uint                lane  [[thread_index_in_simdgroup]])
{
    uint off = n * C;
    int id = ids[n];
    if (vm[n] == 0 || id < 0 || uint(id) >= vocab) {
        for (uint c = lane; c < C; c += 32u) h_out[off + c] = half(0.0h);
        return;
    }
    ulong eo = ulong(id) * ulong(C);
    float ss = 0.0f;
    for (uint c = lane; c < C; c += 32u) { float x = float(emb[eo + c]); ss += x * x; }
    float inv = rsqrt(simd_sum(ss) / float(C) + EPS_NORM);
    for (uint c = lane; c < C; c += 32u) h_out[off + c] = half(float(emb[eo + c]) * inv);
}

/* 1c. Window-cooperative 8-head Q8 Engram + s_det[8] -> e_mem [N, 72].
 *     Grid: (B, 1, 1) threadgroups of 256 threads (1x vocab gather + parallel hash + 4-way Q8 gather). */
kernel void nk_gather_emem(
    device const int   *ids      [[buffer(0)]],
    device const int   *seg      [[buffer(1)]],
    device const uchar *vm       [[buffer(2)]],
    device const float *sdet     [[buffer(3)]],
    device const uchar *eng_raw  [[buffer(4)]],
    device const uint  *canon    [[buffer(5)]],
    device const uint  *pref3    [[buffer(6)]],
    device const uint  *suff3    [[buffer(7)]],
    device const uint  *shape    [[buffer(8)]],
    device       half  *e_mem    [[buffer(9)]],
    constant     uint  &vocab    [[buffer(10)]],
    constant     ulong &eng_mask [[buffer(11)]],
    uint                b        [[threadgroup_position_in_grid]],
    uint                tid      [[thread_position_in_threadgroup]])
{
    threadgroup int   s_seg[256];
    threadgroup uchar s_vm[256];
    threadgroup uint  s_c[256];
    threadgroup uint  s_p[256];
    threadgroup uint  s_sf[256];
    threadgroup uint  s_sh[256];
    threadgroup uint  s_hidx[256 * 8];

    uint base = b * NM_W;
    uint n = base + tid;
    uchar v = vm[n];
    int sg = seg[n];
    int id = (v != 0) ? ids[n] : -1;
    bool ok = (v != 0 && id >= 0 && uint(id) < vocab);
    s_vm[tid]  = ok ? 1 : 0;
    s_seg[tid] = sg;
    s_c[tid]   = ok ? canon[id] : ENG_PAD;
    s_p[tid]   = ok ? pref3[id] : 0u;
    s_sf[tid]  = ok ? suff3[id] : 0u;
    s_sh[tid]  = ok ? shape[id] : ENG_PAD;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (v != 0) {
        int t = int(tid);
        bool ok0  = (s_vm[tid] != 0);
        bool okm1 = (t - 1 >= 0   && s_vm[t - 1] != 0 && s_seg[t - 1] == sg);
        bool okm2 = (t - 2 >= 0   && s_vm[t - 2] != 0 && s_seg[t - 2] == sg);
        bool okp1 = (t + 1 < 256  && s_vm[t + 1] != 0 && s_seg[t + 1] == sg);
        bool okp2 = (t + 2 < 256  && s_vm[t + 2] != 0 && s_seg[t + 2] == sg);
        uint c0     = ok0  ? s_c[t]      : ENG_PAD;
        uint cm1    = okm1 ? s_c[t - 1]  : ENG_BOS;
        uint cm2    = okm2 ? s_c[t - 2]  : ENG_BOS;
        uint cp1    = okp1 ? s_c[t + 1]  : ENG_EOS;
        uint cp2    = okp2 ? s_c[t + 2]  : ENG_EOS;
        uint p0     = ok0  ? s_p[t]      : 0u;
        uint suf0   = ok0  ? s_sf[t]     : 0u;
        uint s0     = ok0  ? s_sh[t]     : ENG_PAD;
        uint sm1    = okm1 ? s_sh[t - 1] : ENG_BOS;
        uint sp1    = okp1 ? s_sh[t + 1] : ENG_EOS;
        uint suf_m1 = okm1 ? s_sf[t - 1] : ENG_BOS_B;
        uint prf_p1 = okp1 ? s_p[t + 1]  : ENG_EOS_B;
        uint ho = tid * 8u;
        s_hidx[ho + 0u] = mix2(ENG_SEEDS[0], cm1, c0, eng_mask);
        s_hidx[ho + 1u] = mix2(ENG_SEEDS[1], c0, cp1, eng_mask);
        s_hidx[ho + 2u] = mix3(ENG_SEEDS[2], cm2, cm1, c0, eng_mask);
        s_hidx[ho + 3u] = mix3(ENG_SEEDS[3], cm1, c0, cp1, eng_mask);
        s_hidx[ho + 4u] = mix3(ENG_SEEDS[4], c0, cp1, cp2, eng_mask);
        s_hidx[ho + 5u] = mix2(ENG_SEEDS[5], cm1, cp1, eng_mask);
        ulong hb_l = ENG_SEED_BP ^ (ulong(suf_m1) * ENG_M1) ^ (ulong(p0) * ENG_M2) ^ (ulong(suf0) * ENG_M3);
        ulong hb_r = ENG_SEED_BR ^ (ulong(suf0) * ENG_M1) ^ (ulong(prf_p1) * ENG_M2);
        ulong hb   = ((hb_l ^ hb_r) ^ ((hb_l ^ hb_r) >> 30)) * ENG_M2;
        s_hidx[ho + 6u] = uint((hb ^ (hb >> 31)) & eng_mask);
        s_hidx[ho + 7u] = mix3(ENG_SEED_SH, sm1, s0, sp1, eng_mask);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sub = tid >> 6;
    uint d   = tid & 63u;
    for (uint t = sub; t < 256u; t += 4u) {
        uint gn = base + t;
        uint out_off = gn * NM_DMEM;
        if (vm[gn] == 0) {
            e_mem[out_off + d] = half(0.0h);
            if (d < 8u) e_mem[out_off + NM_DMEM_ENG + d] = half(0.0h);
            continue;
        }
        uint ho = t * 8u;
        float acc = 0.0f;
        for (uint k = 0u; k < 8u; k++) {
            ulong ro = ulong(s_hidx[ho + k]) * 66ul;
            ushort sc_u = ushort(eng_raw[ro]) | (ushort(eng_raw[ro + 1ul]) << 8);
            float sc = float(as_type<half>(sc_u)) * INV_SQRT8;
            char qv = as_type<char>(eng_raw[ro + 2ul + ulong(d)]);
            acc += sc * float(qv);
        }
        e_mem[out_off + d] = half(acc);
        if (d < 8u) e_mem[out_off + NM_DMEM_ENG + d] = half(sdet[gn * 8u + d]);
    }
}

/* 2. Affine RMSNorm * vm */
kernel void nk_rmsnorm(
    device const half  *x    [[buffer(0)]],
    device const half  *w    [[buffer(1)]],
    device const uchar *vm   [[buffer(2)]],
    device       half  *y    [[buffer(3)]],
    constant     uint  &C    [[buffer(4)]],
    uint                n    [[threadgroup_position_in_grid]],
    uint                lane [[thread_index_in_simdgroup]])
{
    uint off = n * C;
    if (vm[n] == 0) { for (uint c = lane; c < C; c += 32u) y[off + c] = half(0.0h); return; }
    float ss = 0.0f;
    for (uint c = lane; c < C; c += 32u) { float v = float(x[off + c]); ss += v * v; }
    float inv = rsqrt(simd_sum(ss) / float(C) + EPS_NORM);
    for (uint c = lane; c < C; c += 32u) y[off + c] = half(float(x[off + c]) * inv * float(w[c]));
}

/* 3. PreludeNanoNoDil depthwise (n1 pre-folded into w1/w2!): half4-vectorized */
kernel void nk_prelude_nodil(
    device const half4 *u4  [[buffer(0)]],
    device const half  *w1  [[buffer(1)]],
    device const half4 *b1  [[buffer(2)]],
    device const half  *w2  [[buffer(3)]],
    device const half4 *b2  [[buffer(4)]],
    device       half4 *out [[buffer(5)]],
    constant     uint  &C   [[buffer(6)]],
    uint2               gid [[thread_position_in_grid]])
{
    uint c4 = gid.x, n = gid.y;
    uint C4 = C >> 2;
    if (c4 >= C4) return;
    uint base = (n / NM_W) * NM_W;
    int t = int(n % NM_W);
    float4 s1 = float4(b1[c4]), s2 = float4(b2[c4]);
    uint c = c4 << 2;
    uint o1 = c * 5u, o2 = c * 7u;
    for (int k = 0; k < 5; k++) {
        int p = t + k - 2;
        if (p >= 0 && p < int(NM_W)) {
            float4 xv = float4(u4[(base + uint(p)) * C4 + c4]);
            float4 wv = float4(float(w1[o1 + k]), float(w1[o1 + 5u + k]), float(w1[o1 + 10u + k]), float(w1[o1 + 15u + k]));
            s1 += xv * wv;
        }
    }
    for (int k = 0; k < 7; k++) {
        int p = t + k - 3;
        if (p >= 0 && p < int(NM_W)) {
            float4 xv = float4(u4[(base + uint(p)) * C4 + c4]);
            float4 wv = float4(float(w2[o2 + k]), float(w2[o2 + 7u + k]), float(w2[o2 + 14u + k]), float(w2[o2 + 21u + k]));
            s2 += xv * wv;
        }
    }
    float4 y = float4(fast_silu(s1.x) + fast_silu(s2.x), fast_silu(s1.y) + fast_silu(s2.y),
                      fast_silu(s1.z) + fast_silu(s2.z), fast_silu(s1.w) + fast_silu(s2.w));
    out[n * C4 + c4] = half4(y);
}

/* 4. Folded Canon1D (center tap already includes +1.0 and upstream RMSNorm g[c]!): half4-vectorized */
kernel void nk_canon_add(
    device const half4 *x4      [[buffer(0)]],
    device const half  *w       [[buffer(1)]],
    device const half4 *b4      [[buffer(2)]],
    device const uchar *vm      [[buffer(3)]],
    device       half4 *out4    [[buffer(4)]],
    constant     uint  &C       [[buffer(5)]],
    constant     uint  &K       [[buffer(6)]],
    constant     uint  &strideX [[buffer(7)]],
    constant     uint  &mask_vm [[buffer(8)]],
    uint2               gid     [[thread_position_in_grid]])
{
    uint c4 = gid.x, n = gid.y;
    uint C4 = C >> 2, S4 = strideX >> 2;
    if (c4 >= C4) return;
    if (mask_vm && vm[n] == 0) { out4[n * C4 + c4] = half4(0.0h); return; }
    uint base = (n / NM_W) * NM_W;
    int t = int(n % NM_W);
    int halfK = int(K >> 1);
    float4 s = float4(b4[c4]);
    uint wo = (c4 << 2) * K;
    for (int k = 0; k < int(K); k++) {
        int p = t + k - halfK;
        if (p >= 0 && p < int(NM_W)) {
            float4 xv = float4(x4[(base + uint(p)) * S4 + c4]);
            float4 wv = float4(float(w[wo + k]), float(w[wo + K + k]), float(w[wo + 2u * K + k]), float(w[wo + 3u * K + k]));
            s += xv * wv;
        }
    }
    out4[n * C4 + c4] = half4(s);
}

/* 5. Fused SwiGLU + Folded Canon-D (k=3, center tap += 1.0): half4-vectorized */
kernel void nk_swiglu_canon_d(
    device const half4 *uv4  [[buffer(0)]],
    device const half  *dw_w [[buffer(1)]],
    device const half4 *dw_b [[buffer(2)]],
    device const uchar *vm   [[buffer(3)]],
    device       half4 *out4 [[buffer(4)]],
    constant     uint  &FF   [[buffer(5)]],
    uint2               gid  [[thread_position_in_grid]])
{
    uint f4 = gid.x, n = gid.y;
    uint FF4 = FF >> 2, S4 = FF4 << 1;
    if (f4 >= FF4) return;
    if (vm[n] == 0) { out4[n * FF4 + f4] = half4(0.0h); return; }
    float4 v = float4(uv4[n * S4 + FF4 + f4]);
    uint base = (n / NM_W) * NM_W;
    int t = int(n % NM_W);
    float4 u = float4(dw_b[f4]);
    uint wo = (f4 << 2) * 3u;
    for (int k = 0; k < 3; k++) {
        int p = t + k - 1;
        if (p >= 0 && p < int(NM_W)) {
            float4 xv = float4(uv4[(base + uint(p)) * S4 + f4]);
            float4 wv = float4(float(dw_w[wo + k]), float(dw_w[wo + 3u + k]), float(dw_w[wo + 6u + k]), float(dw_w[wo + 9u + k]));
            u += xv * wv;
        }
    }
    float4 y = float4(fast_silu(u.x) * v.x, fast_silu(u.y) * v.y, fast_silu(u.z) * v.z, fast_silu(u.w) * v.w);
    out4[n * FF4 + f4] = half4(y);
}

/* 6a. FactoredEngramGate scalar g[n] ONLY (64 KB instead of 12.6 MB b_vg_out!) */
kernel void nk_engram_scalar_g(
    device const half  *q     [[buffer(0)]],
    device const half  *k     [[buffer(1)]],
    device       float *g_out [[buffer(2)]],
    uint                n     [[threadgroup_position_in_grid]],
    uint                lane  [[thread_index_in_simdgroup]])
{
    uint ro = n * NM_ENG_R;
    float acc = 0.0f;
    for (uint r = lane; r < NM_ENG_R; r += 32u) acc += float(q[ro + r]) * float(k[ro + r]);
    float dot = simd_sum(acc) * INV_SQRT64;
    float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
    if (lane == 0u) g_out[n] = fast_sigmoid(sgn * sqrt(fabs(dot) + 1e-5f));
}

/* 6b. Fused FactoredEngramGate (v_base * g + folded dw5) + nGPT lerp in registers (saves 50.3 MB/loop!) */
kernel void nk_engram_dw5_lerp(
    device const half  *h_src  [[buffer(0)]],
    device const half  *v_base [[buffer(1)]],
    device const float *g_in   [[buffer(2)]],
    device const half  *dw_w   [[buffer(3)]],
    device const half  *dw_b   [[buffer(4)]],
    device const half  *alpha  [[buffer(5)]],
    device const uchar *vm     [[buffer(6)]],
    device       half  *h_dst  [[buffer(7)]],
    constant     uint  &C      [[buffer(8)]],
    uint                n      [[threadgroup_position_in_grid]],
    uint                lane   [[thread_index_in_simdgroup]])
{
    uint off = n * C;
    if (vm[n] == 0) { for (uint c = lane; c < C; c += 32u) h_dst[off + c] = half(0.0h); return; }
    uint base = (n / NM_W) * NM_W;
    int t = int(n % NM_W);
    float gt[5];
    for (int k = 0; k < 5; k++) {
        int p = t + k - 2;
        gt[k] = (p >= 0 && p < int(NM_W)) ? g_in[base + uint(p)] : 0.0f;
    }
    float yv[12];
    float yss = 0.0f;
    uint idx = 0u;
    for (uint c = lane; c < C; c += 32u, idx++) {
        float s = float(dw_b[c]);
        uint wo = c * 5u;
        for (int k = 0; k < 5; k++) {
            int p = t + k - 2;
            if (p >= 0 && p < int(NM_W)) {
                float vg = float(half(float(v_base[(base + uint(p)) * C + c]) * gt[k]));
                s += vg * float(dw_w[wo + uint(k)]);
            }
        }
        float yh = float(half(s));
        yv[idx] = yh;
        yss += yh * yh;
    }
    float inv_y = rsqrt(simd_sum(yss) / float(C) + EPS_NORM);
    float nv[12];
    float hss = 0.0f;
    idx = 0u;
    for (uint c = lane; c < C; c += 32u, idx++) {
        float hv = float(h_src[off + c]);
        float val = hv + float(alpha[c]) * (yv[idx] * inv_y - hv);
        nv[idx] = val;
        hss += val * val;
    }
    float inv_h = rsqrt(simd_sum(hss) / float(C) + EPS_NORM);
    idx = 0u;
    for (uint c = lane; c < C; c += 32u, idx++) h_dst[off + c] = half(nv[idx] * inv_h);
}

/* 7. Dory nGPT hypersphere residual lerp: h_dst = l2_unit_norm(h_src + alpha*(l2_unit_norm(y)-h_src))*vm */
kernel void nk_ngpt_lerp(
    device const half  *h_src  [[buffer(0)]],
    device const half  *y      [[buffer(1)]],
    device const half  *alpha  [[buffer(2)]],
    device const uchar *vm     [[buffer(3)]],
    device       half  *h_dst  [[buffer(4)]],
    constant     uint  &C      [[buffer(5)]],
    uint                n      [[threadgroup_position_in_grid]],
    uint                lane   [[thread_index_in_simdgroup]])
{
    uint off = n * C;
    if (vm[n] == 0) { for (uint c = lane; c < C; c += 32u) h_dst[off + c] = half(0.0h); return; }
    float yv[12];
    float yss = 0.0f;
    uint idx = 0u;
    for (uint c = lane; c < C; c += 32u, idx++) { float v = float(y[off + c]); yv[idx] = v; yss += v * v; }
    float inv_y = rsqrt(simd_sum(yss) / float(C) + EPS_NORM);
    float nv[12];
    float hss = 0.0f;
    idx = 0u;
    for (uint c = lane; c < C; c += 32u, idx++) {
        float hv = float(h_src[off + c]);
        float val = hv + float(alpha[c]) * (yv[idx] * inv_y - hv);
        nv[idx] = val;
        hss += val * val;
    }
    float inv_h = rsqrt(simd_sum(hss) / float(C) + EPS_NORM);
    idx = 0u;
    for (uint c = lane; c < C; c += 32u, idx++) h_dst[off + c] = half(nv[idx] * inv_h);
}

/* 8. Step shift + unit norm: h_in = l2_unit_norm(h + step_shift[k]) * vm */
kernel void nk_step_shift(
    device const half  *h     [[buffer(0)]],
    device const half  *shift [[buffer(1)]],
    device const uchar *vm    [[buffer(2)]],
    device       half  *h_in  [[buffer(3)]],
    constant     uint  &C     [[buffer(4)]],
    uint                n     [[threadgroup_position_in_grid]],
    uint                lane  [[thread_index_in_simdgroup]])
{
    uint off = n * C;
    if (vm[n] == 0) { for (uint c = lane; c < C; c += 32u) h_in[off + c] = half(0.0h); return; }
    float sv[12];
    float ss = 0.0f;
    uint idx = 0u;
    for (uint c = lane; c < C; c += 32u, idx++) {
        float v = float(h[off + c]) + float(shift[c]);
        sv[idx] = v;
        ss += v * v;
    }
    float inv = rsqrt(simd_sum(ss) / float(C) + EPS_NORM);
    idx = 0u;
    for (uint c = lane; c < C; c += 32u, idx++) h_in[off + c] = half(sv[idx] * inv);
}

/* 9. Store delta[k] = h - h_prev */
kernel void nk_store_delta(
    device const half *h      [[buffer(0)]],
    device const half *h_prev [[buffer(1)]],
    device       half *dst    [[buffer(2)]],
    constant     uint &C      [[buffer(3)]],
    uint2              gid    [[thread_position_in_grid]])
{
    uint c = gid.x, n = gid.y;
    if (c >= C) return;
    dst[n * C + c] = half(float(h[n * C + c]) - float(h_prev[n * C + c]));
}

/* 10. Fused Canon-B (k=3, center+=1.0) + Per-head Q/K/V RMSNorm (eps=1e-5, d_head=64) + Loop-0 Value Residual!
 *     Saves 151 MB/loop DRAM traffic! Grid: (N, 3*NH) threadgroups of 32 threads. */
kernel void nk_canon_b_qkv_nv(
    device const half  *qkvg     [[buffer(0)]],
    device const half  *cb_w     [[buffer(1)]],
    device const half  *cb_b     [[buffer(2)]],
    device       half  *qkv      [[buffer(3)]],
    device       half  *v0_buf   [[buffer(4)]],
    device const half  *v_beta   [[buffer(5)]],
    device const uchar *vm       [[buffer(6)]],
    constant     uint  &C        [[buffer(7)]],
    constant     uint  &NH       [[buffer(8)]],
    constant     uint  &is_first [[buffer(9)]],
    uint2               tgp      [[threadgroup_position_in_grid]],
    uint                lane     [[thread_index_in_simdgroup]])
{
    uint n = tgp.x;
    uint part_h = tgp.y;
    uint part = part_h / NH;   /* 0=Q, 1=K, 2=V */
    uint h    = part_h % NH;
    uint col0 = part * C + h * NM_DH + lane;
    uint col1 = col0 + 32u;
    uint off  = n * (3u * C) + part * C + h * NM_DH;
    if (vm[n] == 0) {
        qkv[off + lane] = half(0.0h);
        qkv[off + 32u + lane] = half(0.0h);
        if (part == 2u && is_first) {
            uint vo = n * C + h * NM_DH;
            v0_buf[vo + lane] = half(0.0h);
            v0_buf[vo + 32u + lane] = half(0.0h);
        }
        return;
    }
    uint base = (n / NM_W) * NM_W;
    int t = int(n % NM_W);
    uint S4 = 4u * C;
    float x0 = float(cb_b[col0]);
    float x1 = float(cb_b[col1]);
    uint w0 = col0 * 3u, w1 = col1 * 3u;
    for (int k = 0; k < 3; k++) {
        int p = t + k - 1;
        if (p >= 0 && p < int(NM_W)) {
            uint row = (base + uint(p)) * S4;
            x0 += float(qkvg[row + col0]) * float(cb_w[w0 + uint(k)]);
            x1 += float(qkvg[row + col1]) * float(cb_w[w1 + uint(k)]);
        }
    }
    x0 = float(half(x0));
    x1 = float(half(x1));
    float ss = simd_sum(x0 * x0 + x1 * x1);
    float inv = rsqrt(ss * (1.0f / 64.0f) + EPS_QKV);
    float y0 = x0 * inv, y1 = x1 * inv;
    if (part == 2u) {
        uint vo = n * C + h * NM_DH;
        if (is_first) {
            v0_buf[vo + lane]       = half(y0);
            v0_buf[vo + 32u + lane] = half(y1);
        } else {
            float b = float(v_beta[h]);
            y0 = (1.0f - b) * y0 + b * float(v0_buf[vo + lane]);
            y1 = (1.0f - b) * y1 + b * float(v0_buf[vo + 32u + lane]);
        }
    }
    qkv[off + lane]       = half(y0);
    qkv[off + 32u + lane] = half(y1);
}

/* 11. Tensor-Core simdgroup_matrix Flash-Gated-Attention (TQ=32 queries / 128-thread TG, TJ=16 KV SRAM tile):
 *     4x higher K/V SRAM reuse, bank-conflict padded stride=72, hardware MMA for Q@K^T and P@V, LOG2E exp2()!
 *     Grid: (8 = W/32, B * NH) threadgroups of 128 threads (4 SIMD groups, 8 queries/SIMD group). */
kernel void nk_flash_gated_attn(
    device const half2   *qkv2    [[buffer(0)]],
    device const half2   *qkvg2   [[buffer(1)]],
    device const int     *seg     [[buffer(2)]],
    device const ushort2 *bounds  [[buffer(3)]],
    device       half2   *y_out2  [[buffer(4)]],
    constant     uint    &C       [[buffer(5)]],
    constant     uint    &NH      [[buffer(6)]],
    uint2                 tgp     [[threadgroup_position_in_grid]],
    uint                  tid     [[thread_index_in_threadgroup]])
{
    constexpr uint TQ  = 32u;
    constexpr uint TJ  = 16u;
    constexpr uint STR = 72u;
    constexpr float LOG2E = 1.4426950408889634f;

    threadgroup half  s_q[TQ * STR];
    threadgroup half  s_k[TJ * STR];
    threadgroup half  s_v[TJ * STR];
    threadgroup float s_sc[4u * 8u * TJ];
    threadgroup half  s_p[4u * 8u * TJ];
    threadgroup int   s_qseg[TQ];
    threadgroup int   s_kseg[TJ];
    threadgroup uint  s_jmin[TQ];
    threadgroup uint  s_jmax[TQ];

    uint sg   = tid >> 5;
    uint lane = tid & 31u;
    uint q0_t = tgp.x * TQ;
    uint b    = tgp.y / NH;
    uint h    = tgp.y % NH;
    uint win_base = b * NM_W;

    if (tid < TQ) {
        uint nq = win_base + q0_t + tid;
        int ms = seg[nq];
        ushort2 bnd = bounds[nq];
        s_qseg[tid] = ms;
        s_jmin[tid] = (ms != 0) ? uint(bnd.x) : 256u;
        s_jmax[tid] = (ms != 0) ? uint(bnd.y) : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint j_min = 256u, j_max = 0u;
    for (uint i = 0u; i < TQ; i++) {
        j_min = min(j_min, s_jmin[i]);
        j_max = max(j_max, s_jmax[i]);
    }

    uint C_2  = C >> 1;
    uint C3_2 = (3u * C) >> 1;
    uint C4_2 = (4u * C) >> 1;
    uint h_off2 = (h * NM_DH) >> 1;

    if (j_min >= j_max) {
        for (uint qr = 0u; qr < 8u; qr++) {
            uint nq = win_base + q0_t + sg * 8u + qr;
            y_out2[nq * C_2 + h_off2 + lane] = half2(0.0h);
        }
        return;
    }

    for (uint idx = tid; idx < TQ * 32u; idx += 128u) {
        uint qr = idx >> 5;
        uint cc = idx & 31u;
        uint nq = win_base + q0_t + qr;
        half2 qv = (s_qseg[qr] != 0) ? half2(float2(qkv2[nq * C3_2 + h_off2 + cc]) * INV_SQRT64) : half2(0.0h);
        uint dst = qr * STR + (cc << 1);
        s_q[dst]      = qv.x;
        s_q[dst + 1u] = qv.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float slope = exp2(-8.0f * float(h + 1u) / float(NH));
    uint k2_col = (C + h * NM_DH) >> 1;
    uint v2_col = (2u * C + h * NM_DH) >> 1;

    float m_row[8], l_row[8];
    for (uint r = 0u; r < 8u; r++) { m_row[r] = -1e30f; l_row[r] = 0.0f; }
    simdgroup_float8x8 acc_o[8];
    for (uint c8 = 0u; c8 < 8u; c8++) acc_o[c8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    simdgroup_half8x8 mq[8];
    threadgroup const half *sq_sg = s_q + (sg * 8u) * STR;
    for (uint k8 = 0u; k8 < 8u; k8++) {
        simdgroup_load(mq[k8], sq_sg + k8 * 8u, STR);
    }

    threadgroup float *sc_sg = s_sc + sg * (8u * TJ);
    threadgroup half  *p_sg  = s_p  + sg * (8u * TJ);

    for (uint jb = j_min; jb < j_max; jb += TJ) {
        uint tlen = min(TJ, j_max - jb);
        if (tid < TJ) s_kseg[tid] = (tid < tlen) ? seg[win_base + jb + tid] : 0;
        for (uint idx = tid; idx < TJ * 32u; idx += 128u) {
            uint jj = idx >> 5;
            uint cc = idx & 31u;
            uint dst = jj * STR + (cc << 1);
            if (jj < tlen) {
                uint n_k = win_base + jb + jj;
                half2 kv = qkv2[n_k * C3_2 + k2_col + cc];
                half2 vv = qkv2[n_k * C3_2 + v2_col + cc];
                s_k[dst] = kv.x; s_k[dst + 1u] = kv.y;
                s_v[dst] = vv.x; s_v[dst + 1u] = vv.y;
            } else {
                s_k[dst] = half(0.0h); s_k[dst + 1u] = half(0.0h);
                s_v[dst] = half(0.0h); s_v[dst + 1u] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint jt = 0u; jt < 2u; jt++) {
            simdgroup_float8x8 ms = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k8 = 0u; k8 < 8u; k8++) {
                simdgroup_half8x8 mk;
                simdgroup_load(mk, s_k + (jt * 8u) * STR + k8 * 8u, STR, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(ms, mq[k8], mk, ms);
            }
            simdgroup_store(ms, sc_sg + jt * 8u, TJ);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        bool need_rescale = false;
        float alpha_row[8];
        for (uint r = 0u; r < 8u; r++) {
            uint qr = sg * 8u + r;
            int my_seg = s_qseg[qr];
            int q_pos = int(q0_t + qr);
            float sc = -1e30f;
            bool valid = (lane < tlen && my_seg != 0 && s_kseg[lane] == my_seg);
            if (valid) {
                float raw = sc_sg[r * TJ + lane];
                float dist = float(abs(q_pos - int(jb + lane)));
                sc = 30.0f * tanh(raw * (1.0f / 30.0f)) - slope * dist;
            }
            float row_max = simd_max(sc);
            if (row_max <= -1e20f) {
                alpha_row[r] = 1.0f;
                if (lane < TJ) p_sg[r * TJ + lane] = half(0.0h);
                continue;
            }
            float m_old = m_row[r];
            float m_new = max(m_old, row_max);
            float a = (m_old > -1e20f && m_new > m_old) ? exp2((m_old - m_new) * LOG2E) : 1.0f;
            if (a != 1.0f) need_rescale = true;
            float p = valid ? exp2((sc - m_new) * LOG2E) : 0.0f;
            float l_tile = simd_sum(p);
            m_row[r] = m_new;
            l_row[r] = (m_old > -1e20f ? l_row[r] * a : 0.0f) + l_tile;
            alpha_row[r] = a;
            if (lane < TJ) p_sg[r * TJ + lane] = half(p);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (need_rescale) {
            for (uint c8 = 0u; c8 < 8u; c8 += 2u) {
                simdgroup_store(acc_o[c8],      sc_sg,      TJ);
                simdgroup_store(acc_o[c8 + 1u], sc_sg + 8u, TJ);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint r = 0u; r < 8u; r++) {
                    float a = alpha_row[r];
                    if (a != 1.0f && lane < 16u) sc_sg[r * TJ + lane] *= a;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_load(acc_o[c8],      sc_sg,      TJ);
                simdgroup_load(acc_o[c8 + 1u], sc_sg + 8u, TJ);
            }
        }

        simdgroup_half8x8 mp0, mp1;
        simdgroup_load(mp0, p_sg,      TJ);
        simdgroup_load(mp1, p_sg + 8u, TJ);
        for (uint c8 = 0u; c8 < 8u; c8++) {
            simdgroup_half8x8 mv0, mv1;
            simdgroup_load(mv0, s_v + c8 * 8u,            STR);
            simdgroup_load(mv1, s_v + 8u * STR + c8 * 8u, STR);
            simdgroup_multiply_accumulate(acc_o[c8], mp0, mv0, acc_o[c8]);
            simdgroup_multiply_accumulate(acc_o[c8], mp1, mv1, acc_o[c8]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint c8 = 0u; c8 < 8u; c8 += 2u) {
        simdgroup_store(acc_o[c8],      sc_sg,      TJ);
        simdgroup_store(acc_o[c8 + 1u], sc_sg + 8u, TJ);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 8u) {
            uint col2 = (c8 * 4u) + lane;
            for (uint r = 0u; r < 8u; r++) {
                uint qr = sg * 8u + r;
                uint nq = win_base + q0_t + qr;
                uint y2_off = nq * C_2 + h_off2;
                if (s_qseg[qr] == 0 || l_row[r] <= 0.0f) {
                    y_out2[y2_off + col2] = half2(0.0h);
                } else {
                    float inv_l = 1.0f / l_row[r];
                    float2 ov = float2(sc_sg[r * TJ + lane * 2u], sc_sg[r * TJ + lane * 2u + 1u]) * inv_l;
                    float2 g_raw = float2(qkvg2[nq * C4_2 + C3_2 + h_off2 + col2]);
                    float2 gate  = float2(fast_sigmoid(g_raw.x), fast_sigmoid(g_raw.y));
                    y_out2[y2_off + col2] = half2(ov * gate);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* 12. DeltaAttnResMixer over deltas[0..K-1] (K = n_loops + 1 <= 9) */
kernel void nk_delta_attn_res(
    device const half  *deltas [[buffer(0)]],
    device const half  *q_proj [[buffer(1)]],
    device const uchar *vm     [[buffer(2)]],
    device       half  *h_mix  [[buffer(3)]],
    constant     uint  &C      [[buffer(4)]],
    constant     uint  &N      [[buffer(5)]],
    constant     uint  &K      [[buffer(6)]],
    uint                n      [[threadgroup_position_in_grid]],
    uint                lane   [[thread_index_in_simdgroup]])
{
    uint oo = n * C;
    if (vm[n] == 0) { for (uint c = lane; c < C; c += 32u) h_mix[oo + c] = half(0.0h); return; }
    ulong stride = ulong(N) * ulong(C);
    float sc[9]; float mx = -1e30f;
    for (uint k = 0u; k < K; k++) {
        ulong so = ulong(k) * stride + ulong(oo);
        float acc = 0.0f;
        for (uint c = lane; c < C; c += 32u) acc += float(deltas[so + c]) * float(q_proj[c]);
        sc[k] = simd_sum(acc);
        mx = max(mx, sc[k]);
    }
    float sm = 0.0f;
    for (uint k = 0u; k < K; k++) { sc[k] = exp(sc[k] - mx); sm += sc[k]; }
    float inv_sm = 1.0f / sm;
    for (uint k = 0u; k < K; k++) sc[k] *= inv_sm;
    float vv[12];
    float ss = 0.0f;
    uint idx = 0u;
    for (uint c = lane; c < C; c += 32u, idx++) {
        float v = 0.0f;
        for (uint k = 0u; k < K; k++) v += sc[k] * float(deltas[ulong(k) * stride + ulong(oo) + c]);
        vv[idx] = v;
        ss += v * v;
    }
    float inv = rsqrt(simd_sum(ss) / float(C) + EPS_NORM);
    idx = 0u;
    for (uint c = lane; c < C; c += 32u, idx++) h_mix[oo + c] = half(vv[idx] * inv);
}

/* 13a-e. JevaFactoredHead + Ouro Exit Gate (exact match to pf_loop_model.JevaFactoredHead) */
kernel void nk_head_dw(
    device const half  *h   [[buffer(0)]],
    device const half  *w   [[buffer(1)]],
    device const half  *b   [[buffer(2)]],
    device const uchar *vm  [[buffer(3)]],
    device       half  *out [[buffer(4)]],
    constant     uint  &C   [[buffer(5)]],
    uint2               gid [[thread_position_in_grid]])
{
    uint c = gid.x, n = gid.y;
    if (c >= C) return;
    if (vm[n] == 0) { out[n * C + c] = half(0.0h); return; }
    uint base = (n / NM_W) * NM_W;
    int t = int(n % NM_W);
    float s = float(b[c]);
    uint wo = c * 5u;
    for (int k = 0; k < 5; k++) {
        int p = t + k - 2;
        if (p >= 0 && p < int(NM_W)) s += float(h[(base + uint(p)) * C + c]) * float(w[wo + uint(k)]);
    }
    out[n * C + c] = half(fast_silu(s));
}

kernel void nk_head_norm(
    device const half  *h_mix  [[buffer(0)]],
    device const half  *pw_out [[buffer(1)]],
    device const half  *nw     [[buffer(2)]],
    device const uchar *vm     [[buffer(3)]],
    device       half  *u_out  [[buffer(4)]],
    constant     uint  &C      [[buffer(5)]],
    uint                n      [[threadgroup_position_in_grid]],
    uint                lane   [[thread_index_in_simdgroup]])
{
    uint off = n * C;
    if (vm[n] == 0) { for (uint c = lane; c < C; c += 32u) u_out[off + c] = half(0.0h); return; }
    float ss = 0.0f;
    for (uint c = lane; c < C; c += 32u) { float v = float(h_mix[off + c]) + float(pw_out[off + c]); ss += v * v; }
    float inv = rsqrt(simd_sum(ss) / float(C) + EPS_NORM);
    for (uint c = lane; c < C; c += 32u) {
        u_out[off + c] = half((float(h_mix[off + c]) + float(pw_out[off + c])) * inv * float(nw[c]));
    }
}

kernel void nk_jeva_out(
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
    constant     uint  &want_exit [[buffer(10)]],
    uint                n         [[threadgroup_position_in_grid]],
    uint                lane      [[thread_index_in_simdgroup]])
{
    uint oo = n * 35u, eo = n * ez_stride;
    if (vm[n] == 0) {
        out35[oo + lane] = 0.0f;
        if (lane < 3u) out35[oo + 32u + lane] = 0.0f;
        if (want_exit) { for (uint c = lane; c < ez_stride; c += 32u) ez[eo + c] = half(0.0h); }
        return;
    }
    uint uo = n * C;
    float zn_acc = 0.0f;
    if (want_exit) {
        for (uint c = lane; c < C; c += 32u) {
            float uv = float(u[uo + c]);
            ez[eo + c] = half(uv);
            zn_acc += uv * float(null_w[c]);
        }
    } else {
        for (uint c = lane; c < C; c += 32u) {
            zn_acc += float(u[uo + c]) * float(null_w[c]);
        }
    }
    float z_null = softcap_f(simd_sum(zn_acc) + float(null_b[0]), 30.0f);
    float abs_zn = fabs(z_null), l1p = log(1.0f + exp(-abs_zn));
    float lp_o = min(-z_null, 0.0f) - l1p;
    float lp_pii = min(z_null, 0.0f) - l1p;

    float zc = softcap_f(float(cond_raw[n * 32u + lane]) + float(cond_b[lane]), 30.0f);
    float zmax = simd_max(zc);
    float ez_c = exp(zc - zmax);
    float sum_e = max(simd_sum(ez_c), 1e-4f);
    float lp_c = (zc - zmax) - log(sum_e);

    if (lane == 0u) { out35[oo + 0u] = lp_o; out35[oo + 33u] = z_null; if (!want_exit) out35[oo + 34u] = 0.0f; }
    out35[oo + 1u + lane] = lp_pii + lp_c;

    if (!want_exit) return;
    float pc = ez_c / sum_e;
    float max_pc = simd_max(pc);
    float ent_c = simd_sum(-(pc * log(max(pc, 1e-4f))));
    if (lane == 0u) {
        ez[eo + C + 0u] = half(z_null * 0.1f);
        ez[eo + C + 1u] = half(fast_sigmoid(z_null));
        ez[eo + C + 2u] = half(max_pc);
        ez[eo + C + 3u] = half(ent_c);
        for (uint p = C + 4u; p < ez_stride; p++) ez[eo + p] = half(0.0h);
    }
}

kernel void nk_exit_p1_act(
    device       half  *eu   [[buffer(0)]],
    device const half  *bias [[buffer(1)]],
    device const uchar *vm   [[buffer(2)]],
    uint2               gid  [[thread_position_in_grid]])
{
    uint d = gid.x, n = gid.y;
    if (d >= 64u) return;
    uint idx = n * 64u + d;
    eu[idx] = (vm[n] == 0) ? half(0.0h) : half(fast_silu(float(eu[idx]) + float(bias[d])));
}

kernel void nk_exit_final(
    device const half  *eu    [[buffer(0)]],
    device const half  *dw_w  [[buffer(1)]],
    device const half  *dw_b  [[buffer(2)]],
    device const half  *out_w [[buffer(3)]],
    device const half  *out_b [[buffer(4)]],
    device const uchar *vm    [[buffer(5)]],
    device       float *out35 [[buffer(6)]],
    uint                n     [[threadgroup_position_in_grid]],
    uint                lane  [[thread_index_in_simdgroup]])
{
    if (vm[n] == 0) { if (lane == 0u) out35[n * 35u + 34u] = 0.0f; return; }
    uint base = (n / NM_W) * NM_W;
    int t = int(n % NM_W);
    float dot = 0.0f;
    for (uint j = 0u; j < 2u; j++) {
        uint d = lane + j * 32u;
        float s = float(dw_b[d]);
        uint wo = d * 5u;
        for (int k = 0; k < 5; k++) {
            int p = t + k - 2;
            if (p >= 0 && p < int(NM_W)) s += float(eu[(base + uint(p)) * 64u + d]) * float(dw_w[wo + uint(k)]);
        }
        float v = float(eu[n * 64u + d]) + fast_silu(s);
        dot += v * float(out_w[d]);
    }
    float z_ex = softcap_f(simd_sum(dot) + float(out_b[0]), 15.0f);
    if (lane == 0u) out35[n * 35u + 34u] = z_ex;
}

kernel void nk_half_to_float(
    device const half  *src [[buffer(0)]],
    device       float *dst [[buffer(1)]],
    constant     uint  &tot [[buffer(2)]],
    uint                gid [[thread_position_in_grid]])
{
    if (gid < tot) dst[gid] = float(src[gid]);
}

/* 15. Token-level VRAM state gather for exact escalated-segment compaction (src_tok[n] < 0 -> zero gap/pad) */
kernel void nk_gather_state(
    device const half4 *src     [[buffer(0)]],
    device       half4 *dst     [[buffer(1)]],
    device const int   *src_tok [[buffer(2)]],
    constant     uint  &C       [[buffer(3)]],
    uint2               gid     [[thread_position_in_grid]])
{
    uint c4 = gid.x, n = gid.y;
    uint C4 = C >> 2;
    if (c4 >= C4) return;
    int st = src_tok[n];
    dst[n * C4 + c4] = (st >= 0) ? src[uint(st) * C4 + c4] : half4(0.0h);
}
)MSL";

/* Exact sorted index mapping matching export_pf_loop_nano.py ('PFNC', nb=1) & export_pf_loop_v2.py ('PFN2', nb in {1,2}) */
enum {
    WT_BLK_A1 = 0, WT_BLK_A2, WT_BLK_CA_B, WT_BLK_CA_W, WT_BLK_CB_B, WT_BLK_CB_W,
    WT_BLK_CC_B, WT_BLK_CC_W, WT_BLK_CD_B, WT_BLK_CD_W, WT_BLK_W12, WT_BLK_FF_WO,
    WT_BLK_N1, WT_BLK_N2, WT_BLK_VRES, WT_BLK_WO, WT_BLK_WQKVG
};
enum {
    WT_OFF_DRES_Q = 0,
    WT_OFF_GATE_A, WT_OFF_GATE_DW_B, WT_OFF_GATE_DW_W, WT_OFF_GATE_NH, WT_OFF_GATE_NM, WT_OFF_GATE_WK, WT_OFF_GATE_WQ, WT_OFF_GATE_WV,
    WT_OFF_HD_CB, WT_OFF_HD_CW, WT_OFF_HD_DWB, WT_OFF_HD_DWW, WT_OFF_HD_EDWB, WT_OFF_HD_EDWW,
    WT_OFF_HD_EOB, WT_OFF_HD_EOW, WT_OFF_HD_EP1B, WT_OFF_HD_EP1W, WT_OFF_HD_NW, WT_OFF_HD_NB, WT_OFF_HD_NW_NULL, WT_OFF_HD_PW,
    WT_OFF_PG_A, WT_OFF_PG_DW_B, WT_OFF_PG_DW_W, WT_OFF_PG_NH, WT_OFF_PG_NM, WT_OFF_PG_WK, WT_OFF_PG_WQ, WT_OFF_PG_WV,
    WT_OFF_PRE_A1, WT_OFF_PRE_A2, WT_OFF_PRE_DW1B, WT_OFF_PRE_DW1W, WT_OFF_PRE_DW2B, WT_OFF_PRE_DW2W,
    WT_OFF_PRE_CC_B, WT_OFF_PRE_CC_W, WT_OFF_PRE_CD_B, WT_OFF_PRE_CD_W, WT_OFF_PRE_W12, WT_OFF_PRE_FF_WO,
    WT_OFF_PRE_N1, WT_OFF_PRE_N2, WT_OFF_PRE_PW, WT_OFF_STEP_SHIFT
};
#define WT_TAIL(off) ((int)(NM.n_blocks * NM_BLK_TENSORS + (off)))

typedef struct {
    int ready;
    uint32_t C, FF, NH, n_blocks, max_loops, vocab, ez_stride;
    uint64_t eng_mask;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLBuffer> wbuf;
    size_t woff[NM_MAX_TENSORS];
    id<MTLBuffer> ep1w_pad;

    /* Zero-copy shared table buffers */
    id<MTLBuffer> b_emb, b_eng, b_canon, b_pref3, b_suff3, b_shape;

    /* Compute pipelines */
    id<MTLComputePipelineState> p_seg, p_gx, p_gem, p_rms, p_pre_dw, p_canon, p_swiglu_cd;
    id<MTLComputePipelineState> p_eng_g, p_eng_dw_lerp, p_lerp, p_shift, p_delta, p_cb_qkv_nv, p_flash;
    id<MTLComputePipelineState> p_dres, p_hd_dw, p_hd_norm, p_jeva, p_ep1_act, p_ex_fin, p_h2f, p_gstate;

    /* Dynamic workspace grown monotonically with B */
    int cap_B;
    id<MTLBuffer> b_ids, b_seg, b_vm, b_sdet, b_bounds, b_src_tok;
    id<MTLBuffer> b_h, b_hprev, b_hin, b_tmp, b_tmp2, b_emem, b_mn;
    id<MTLBuffer> b_kg, b_vg, b_qg, b_g_scal, b_vg_out;
    id<MTLBuffer> b_uv, b_ffm, b_qkvg, b_qkv, b_v0, b_attn;
    id<MTLBuffer> b_deltas, b_hmix, b_u, b_cond, b_ez, b_eu, b_out35, b_hr_f32;

    /* Cached MPSMatrixMultiplication kernels (eliminates 47-83 ObjC/MPS allocs per batch!) */
    struct { uint32_t M, N, K; __strong MPSMatrixMultiplication *mm; } mm_cache[128];
    int mm_cnt;

    /* Stats */
    size_t total_wins;
    double total_ms;
} NanoMetalState;

static NanoMetalState NM;

static id<MTLComputePipelineState> nm_make_pso(id<MTLLibrary> lib, NSString *name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) { fprintf(stderr, "pf-Loop-Nano Metal: missing kernel %s\n", name.UTF8String); return nil; }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [NM.dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) fprintf(stderr, "pf-Loop-Nano Metal: PSO %s failed: %s\n", name.UTF8String, err.localizedDescription.UTF8String);
    return pso;
}

static void nm_ensure_ws(int B) {
    if (B <= NM.cap_B) return;
    int nb = (B < 64) ? 64 : B;
    size_t N = (size_t)nb * NM_W;
    size_t C = NM.C, FF = NM.FF;
    MTLResourceOptions opt = MTLResourceStorageModeShared;

    NM.b_ids    = [NM.dev newBufferWithLength:N * sizeof(int32_t) options:opt];
    NM.b_seg    = [NM.dev newBufferWithLength:N * sizeof(int32_t) options:opt];
    NM.b_vm     = [NM.dev newBufferWithLength:N * sizeof(uint8_t) options:opt];
    NM.b_sdet    = [NM.dev newBufferWithLength:N * NM_SDET * sizeof(float) options:opt];
    NM.b_bounds  = [NM.dev newBufferWithLength:N * 4 options:MTLResourceStorageModePrivate];
    NM.b_src_tok = [NM.dev newBufferWithLength:N * sizeof(int32_t) options:opt];

    NM.b_h      = [NM.dev newBufferWithLength:N * C * 2 options:MTLResourceStorageModePrivate];
    NM.b_hprev  = [NM.dev newBufferWithLength:N * C * 2 options:MTLResourceStorageModePrivate];
    NM.b_hin    = [NM.dev newBufferWithLength:N * C * 2 options:MTLResourceStorageModePrivate];
    NM.b_tmp    = [NM.dev newBufferWithLength:N * C * 2 options:MTLResourceStorageModePrivate];
    NM.b_tmp2   = [NM.dev newBufferWithLength:N * C * 2 options:MTLResourceStorageModePrivate];
    NM.b_emem   = [NM.dev newBufferWithLength:N * NM_DMEM * 2 options:MTLResourceStorageModePrivate];
    NM.b_mn     = [NM.dev newBufferWithLength:N * NM_DMEM * 2 options:MTLResourceStorageModePrivate];

    NM.b_kg     = [NM.dev newBufferWithLength:N * NM_ENG_R * 2 options:MTLResourceStorageModePrivate];
    NM.b_vg     = [NM.dev newBufferWithLength:N * C * 2 options:MTLResourceStorageModePrivate];
    NM.b_qg     = [NM.dev newBufferWithLength:N * NM_ENG_R * 2 options:MTLResourceStorageModePrivate];
    NM.b_g_scal = [NM.dev newBufferWithLength:N * sizeof(float) options:MTLResourceStorageModePrivate];
    NM.b_vg_out = [NM.dev newBufferWithLength:N * C * 2 options:MTLResourceStorageModePrivate];

    NM.b_uv     = [NM.dev newBufferWithLength:N * 2 * FF * 2 options:MTLResourceStorageModePrivate];
    NM.b_ffm    = [NM.dev newBufferWithLength:N * FF * 2 options:MTLResourceStorageModePrivate];
    NM.b_qkvg   = [NM.dev newBufferWithLength:N * 4 * C * 2 options:MTLResourceStorageModePrivate];
    NM.b_qkv    = [NM.dev newBufferWithLength:N * 3 * C * 2 options:MTLResourceStorageModePrivate];
    NM.b_v0     = [NM.dev newBufferWithLength:(size_t)NM.n_blocks * N * C * 2 options:MTLResourceStorageModePrivate];
    NM.b_attn   = [NM.dev newBufferWithLength:N * C * 2 options:MTLResourceStorageModePrivate];

    NM.b_deltas = [NM.dev newBufferWithLength:(size_t)(NM.max_loops + 1) * N * C * 2 options:MTLResourceStorageModePrivate];
    NM.b_hmix   = [NM.dev newBufferWithLength:N * C * 2 options:MTLResourceStorageModePrivate];
    NM.b_u      = [NM.dev newBufferWithLength:N * C * 2 options:MTLResourceStorageModePrivate];
    NM.b_cond   = [NM.dev newBufferWithLength:N * 32 * 2 options:MTLResourceStorageModePrivate];
    NM.b_ez     = [NM.dev newBufferWithLength:N * NM.ez_stride * 2 options:MTLResourceStorageModePrivate];
    NM.b_eu     = [NM.dev newBufferWithLength:N * 64 * 2 options:MTLResourceStorageModePrivate];
    NM.b_out35  = [NM.dev newBufferWithLength:N * NM_NOUT * sizeof(float) options:opt];
    NM.b_hr_f32 = [NM.dev newBufferWithLength:N * C * sizeof(float) options:opt];
    NM.cap_B = nb;
}

static MPSMatrixMultiplication *nm_get_mm(uint32_t M, uint32_t N_cols, uint32_t K) {
    for (int i = 0; i < NM.mm_cnt; i++) {
        if (NM.mm_cache[i].M == M && NM.mm_cache[i].N == N_cols && NM.mm_cache[i].K == K)
            return NM.mm_cache[i].mm;
    }
    MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc] initWithDevice:NM.dev
                                                                    transposeLeft:NO transposeRight:YES
                                                                       resultRows:M resultColumns:N_cols interiorColumns:K
                                                                            alpha:1.0 beta:0.0];
    if (NM.mm_cnt < 128) {
        NM.mm_cache[NM.mm_cnt].M = M;
        NM.mm_cache[NM.mm_cnt].N = N_cols;
        NM.mm_cache[NM.mm_cnt].K = K;
        NM.mm_cache[NM.mm_cnt].mm = mm;
        NM.mm_cnt++;
    }
    return mm;
}

static void nm_gemm(id<MTLCommandBuffer> cb,
                    id<MTLBuffer> A, size_t a_off, uint32_t M, uint32_t K,
                    id<MTLBuffer> B, size_t b_off, uint32_t N_cols,
                    id<MTLBuffer> C_out, size_t c_off) {
    MPSMatrixDescriptor *dA = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:K rowBytes:K * 2 dataType:MPSDataTypeFloat16];
    MPSMatrixDescriptor *dB = [MPSMatrixDescriptor matrixDescriptorWithRows:N_cols columns:K rowBytes:K * 2 dataType:MPSDataTypeFloat16];
    MPSMatrixDescriptor *dC = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N_cols rowBytes:N_cols * 2 dataType:MPSDataTypeFloat16];
    MPSMatrix *mA = [[MPSMatrix alloc] initWithBuffer:A offset:a_off descriptor:dA];
    MPSMatrix *mB = [[MPSMatrix alloc] initWithBuffer:B offset:b_off descriptor:dB];
    MPSMatrix *mC = [[MPSMatrix alloc] initWithBuffer:C_out offset:c_off descriptor:dC];
    [nm_get_mm(M, N_cols, K) encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
}

static void nm_fold_dw_norm(uint16_t *dw, const uint16_t *nw, uint32_t ch, uint32_t K, int add_id) {
    for (uint32_t c = 0; c < ch; c++) {
        float g = nw ? (float)(*(_Float16 *)&nw[c]) : 1.0f;
        for (uint32_t k = 0; k < K; k++) {
            float w = (float)(*(_Float16 *)&dw[c * K + k]);
            if (add_id && k == K / 2) w += 1.0f;
            _Float16 h = (_Float16)(w * g);
            memcpy(&dw[c * K + k], &h, 2);
        }
    }
}

static void nm_fold_wq_norm(uint16_t *wq, const uint16_t *nw, uint32_t rows, uint32_t cols) {
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t c = 0; c < cols; c++) {
            float g = (float)(*(_Float16 *)&nw[c]);
            float w = (float)(*(_Float16 *)&wq[r * cols + c]);
            _Float16 h = (_Float16)(w * g);
            memcpy(&wq[r * cols + c], &h, 2);
        }
    }
}

int pf_loop_nano_metal_init(const char *model_dir, int vocab,
                            const uint16_t *emb, size_t emb_bytes,
                            const void *engram, size_t engram_bytes,
                            const uint32_t *canon, const uint32_t *pref3,
                            const uint32_t *suff3, const uint32_t *shape,
                            uint64_t eng_mask) {
    if (NM.ready) return 1;
    char p[1200];
    snprintf(p, sizeof p, "%s/core.f16", model_dir);
    FILE *f = fopen(p, "rb");
    if (!f) return 0;
    char magic[4];
    uint32_t C = 0, FF = 0, NH = 0, n_blocks = 1, max_loops = 4, n_tens = 0;
    if (fread(magic, 1, 4, f) != 4) { fclose(f); return 0; }
    if (memcmp(magic, "PFNC", 4) == 0) {
        uint32_t hdr[4];
        if (fread(hdr, 4, 4, f) != 4) { fclose(f); return 0; }
        C = hdr[0]; FF = hdr[1]; NH = hdr[2]; n_tens = hdr[3];
        n_blocks = 1; max_loops = 4;
    } else if (memcmp(magic, "PFN2", 4) == 0) {
        uint32_t hdr[6];
        if (fread(hdr, 4, 6, f) != 6) { fclose(f); return 0; }
        C = hdr[0]; FF = hdr[1]; NH = hdr[2]; n_blocks = hdr[3]; max_loops = hdr[4]; n_tens = hdr[5];
    } else {
        fclose(f); return 0;
    }
    uint32_t exp_tens = n_blocks * NM_BLK_TENSORS + NM_TAIL_TENSORS;
    if (n_blocks == 0 || n_blocks > NM_MAX_BLOCKS || max_loops == 0 || max_loops > NM_MAX_LOOPS ||
        n_tens != exp_tens || C == 0 || C > 384 || C % NH != 0 || (C / NH) != NM_DH) { fclose(f); return 0; }

    NM.dev = MTLCreateSystemDefaultDevice();
    if (!NM.dev) { fclose(f); return 0; }
    NM.queue = [NM.dev newCommandQueue];
    NM.C = C; NM.FF = FF; NM.NH = NH;
    NM.n_blocks = n_blocks; NM.max_loops = max_loops;
    NM.vocab = (uint32_t)vocab;
    NM.eng_mask = eng_mask;
    NM.ez_stride = (C + 4u + 7u) & ~7u;

    /* Read all FP16 weight tensors into one 256B-aligned Metal buffer */
    uint32_t sizes[NM_MAX_TENSORS];
    uint16_t *raws[NM_MAX_TENSORS];
    size_t tot = 0;
    for (uint32_t i = 0; i < n_tens; i++) {
        if (fread(&sizes[i], 4, 1, f) != 1) {
            for (uint32_t j = 0; j < i; j++) free(raws[j]);
            fclose(f); return 0;
        }
        raws[i] = (uint16_t *)malloc((size_t)sizes[i] * 2);
        if (!raws[i] || fread(raws[i], 2, sizes[i], f) != sizes[i]) {
            for (uint32_t j = 0; j <= i; j++) free(raws[j]);
            fclose(f); return 0;
        }
        NM.woff[i] = tot;
        tot += nm_align_up((size_t)sizes[i] * 2, NM_ALIGN);
    }
    fclose(f);

    /* Exact load-time weight folding (eliminates 3+5k RMSNorm dispatches & Canon residual adds; zero retraining!):
     * Every h entering Prelude.n1/n2, PreGate.nh, Block.n1/n2, Gate.nh is already L2-unit-normalized (mean(h^2)==1). */
    nm_fold_dw_norm(raws[WT_TAIL(WT_OFF_PRE_DW1W)], raws[WT_TAIL(WT_OFF_PRE_N1)], C, 5, 0);
    nm_fold_dw_norm(raws[WT_TAIL(WT_OFF_PRE_DW2W)], raws[WT_TAIL(WT_OFF_PRE_N1)], C, 7, 0);
    nm_fold_dw_norm(raws[WT_TAIL(WT_OFF_PRE_CC_W)], raws[WT_TAIL(WT_OFF_PRE_N2)], C, 5, 1);
    nm_fold_dw_norm(raws[WT_TAIL(WT_OFF_PRE_CD_W)], NULL,                        FF, 3, 1);
    nm_fold_wq_norm(raws[WT_TAIL(WT_OFF_PG_WQ)],    raws[WT_TAIL(WT_OFF_PG_NH)],   NM_ENG_R, C);
    nm_fold_dw_norm(raws[WT_TAIL(WT_OFF_PG_DW_W)],  NULL,                         C, 5, 1);
    nm_fold_wq_norm(raws[WT_TAIL(WT_OFF_GATE_WQ)],  raws[WT_TAIL(WT_OFF_GATE_NH)], NM_ENG_R, C);
    nm_fold_dw_norm(raws[WT_TAIL(WT_OFF_GATE_DW_W)],NULL,                         C, 5, 1);
    for (uint32_t bi = 0; bi < n_blocks; bi++) {
        int bo = (int)(bi * NM_BLK_TENSORS);
        nm_fold_dw_norm(raws[bo + WT_BLK_CA_W], raws[bo + WT_BLK_N1], C,     5, 1);
        nm_fold_dw_norm(raws[bo + WT_BLK_CB_W], NULL,                 3 * C, 3, 1);
        nm_fold_dw_norm(raws[bo + WT_BLK_CC_W], raws[bo + WT_BLK_N2], C,     5, 1);
        nm_fold_dw_norm(raws[bo + WT_BLK_CD_W], NULL,                 FF,    3, 1);
    }

    NM.wbuf = [NM.dev newBufferWithLength:tot options:MTLResourceStorageModeShared];
    uint8_t *wp = (uint8_t *)NM.wbuf.contents;
    memset(wp, 0, tot);
    for (uint32_t i = 0; i < n_tens; i++) {
        memcpy(wp + NM.woff[i], raws[i], (size_t)sizes[i] * 2);
    }
    /* Padded exit_p1.weight [64, ez_stride] (source is [64, C+4]) */
    NM.ep1w_pad = [NM.dev newBufferWithLength:64 * NM.ez_stride * 2 options:MTLResourceStorageModeShared];
    uint16_t *ep = (uint16_t *)NM.ep1w_pad.contents;
    memset(ep, 0, 64 * NM.ez_stride * 2);
    uint32_t src_cols = C + 4u;
    for (uint32_t r = 0; r < 64; r++) {
        memcpy(ep + r * NM.ez_stride, raws[WT_TAIL(WT_OFF_HD_EP1W)] + r * src_cols, src_cols * 2);
    }
    for (uint32_t i = 0; i < n_tens; i++) free(raws[i]);

    /* Zero-copy buffers around mmapped tables */
    NM.b_emb   = [NM.dev newBufferWithBytesNoCopy:(void *)emb    length:emb_bytes             options:MTLResourceStorageModeShared deallocator:nil];
    NM.b_eng   = [NM.dev newBufferWithBytesNoCopy:(void *)engram length:engram_bytes          options:MTLResourceStorageModeShared deallocator:nil];
    NM.b_canon = [NM.dev newBufferWithBytesNoCopy:(void *)canon  length:(size_t)vocab * 4     options:MTLResourceStorageModeShared deallocator:nil];
    NM.b_pref3 = [NM.dev newBufferWithBytesNoCopy:(void *)pref3  length:(size_t)vocab * 4     options:MTLResourceStorageModeShared deallocator:nil];
    NM.b_suff3 = [NM.dev newBufferWithBytesNoCopy:(void *)suff3  length:(size_t)vocab * 4     options:MTLResourceStorageModeShared deallocator:nil];
    NM.b_shape = [NM.dev newBufferWithBytesNoCopy:(void *)shape  length:(size_t)vocab * 4     options:MTLResourceStorageModeShared deallocator:nil];
    if (!NM.b_emb || !NM.b_eng || !NM.b_canon || !NM.b_pref3 || !NM.b_suff3 || !NM.b_shape) {
        /* Fallback copy if any mmapped pointer/length fails page-aligned NoCopy */
        if (!NM.b_emb)   NM.b_emb   = [NM.dev newBufferWithBytes:emb    length:emb_bytes         options:MTLResourceStorageModeShared];
        if (!NM.b_eng)   NM.b_eng   = [NM.dev newBufferWithBytes:engram length:engram_bytes      options:MTLResourceStorageModeShared];
        if (!NM.b_canon) NM.b_canon = [NM.dev newBufferWithBytes:canon  length:(size_t)vocab * 4 options:MTLResourceStorageModeShared];
        if (!NM.b_pref3) NM.b_pref3 = [NM.dev newBufferWithBytes:pref3  length:(size_t)vocab * 4 options:MTLResourceStorageModeShared];
        if (!NM.b_suff3) NM.b_suff3 = [NM.dev newBufferWithBytes:suff3  length:(size_t)vocab * 4 options:MTLResourceStorageModeShared];
        if (!NM.b_shape) NM.b_shape = [NM.dev newBufferWithBytes:shape  length:(size_t)vocab * 4 options:MTLResourceStorageModeShared];
    }
    if (!NM.b_emb || !NM.b_eng || !NM.b_canon || !NM.b_pref3 || !NM.b_suff3 || !NM.b_shape) return 0;

    NSError *err = nil;
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    id<MTLLibrary> lib = [NM.dev newLibraryWithSource:kPfNanoMSL options:opts error:&err];
    if (!lib) {
        fprintf(stderr, "pf-Loop-Nano Metal compile error: %s\n", err.localizedDescription.UTF8String);
        return 0;
    }

    NM.p_seg        = nm_make_pso(lib, @"nk_seg_bounds");
    NM.p_gx         = nm_make_pso(lib, @"nk_gather_x");
    NM.p_gem        = nm_make_pso(lib, @"nk_gather_emem");
    NM.p_rms        = nm_make_pso(lib, @"nk_rmsnorm");
    NM.p_pre_dw     = nm_make_pso(lib, @"nk_prelude_nodil");
    NM.p_canon      = nm_make_pso(lib, @"nk_canon_add");
    NM.p_swiglu_cd  = nm_make_pso(lib, @"nk_swiglu_canon_d");
    NM.p_eng_g      = nm_make_pso(lib, @"nk_engram_scalar_g");
    NM.p_eng_dw_lerp= nm_make_pso(lib, @"nk_engram_dw5_lerp");
    NM.p_lerp       = nm_make_pso(lib, @"nk_ngpt_lerp");
    NM.p_shift      = nm_make_pso(lib, @"nk_step_shift");
    NM.p_delta      = nm_make_pso(lib, @"nk_store_delta");
    NM.p_cb_qkv_nv  = nm_make_pso(lib, @"nk_canon_b_qkv_nv");
    NM.p_flash      = nm_make_pso(lib, @"nk_flash_gated_attn");
    NM.p_dres       = nm_make_pso(lib, @"nk_delta_attn_res");
    NM.p_hd_dw      = nm_make_pso(lib, @"nk_head_dw");
    NM.p_hd_norm    = nm_make_pso(lib, @"nk_head_norm");
    NM.p_jeva       = nm_make_pso(lib, @"nk_jeva_out");
    NM.p_ep1_act    = nm_make_pso(lib, @"nk_exit_p1_act");
    NM.p_ex_fin     = nm_make_pso(lib, @"nk_exit_final");
    NM.p_h2f        = nm_make_pso(lib, @"nk_half_to_float");
    NM.p_gstate     = nm_make_pso(lib, @"nk_gather_state");
    if (!NM.p_seg || !NM.p_gx || !NM.p_gem || !NM.p_rms || !NM.p_pre_dw || !NM.p_canon ||
        !NM.p_swiglu_cd || !NM.p_eng_g || !NM.p_eng_dw_lerp || !NM.p_lerp || !NM.p_shift || !NM.p_delta ||
        !NM.p_cb_qkv_nv || !NM.p_flash || !NM.p_dres || !NM.p_hd_dw || !NM.p_hd_norm ||
        !NM.p_jeva || !NM.p_ep1_act || !NM.p_ex_fin || !NM.p_h2f || !NM.p_gstate) return 0;

    nm_ensure_ws(128);
    NM.ready = 1;
    return 1;
}

int pf_loop_nano_metal_is_ready(void) { return NM.ready; }

/* Helper: encode SwiGLUCanon directly on unit-norm x_in (n2 pre-folded into Canon-C!) -> NM.b_tmp2 */
static void nm_encode_swiglu_canon(id<MTLCommandBuffer> cb, uint32_t N, id<MTLBuffer> x_in,
                                   int wt_cc_w, int wt_cc_b, int wt_w12,
                                   int wt_cd_w, int wt_cd_b, int wt_wo) {
    uint32_t C = NM.C, FF = NM.FF, K5 = 5, mask1 = 1;
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:NM.p_canon];
    [e setBuffer:x_in offset:0 atIndex:0];
    [e setBuffer:NM.wbuf offset:NM.woff[wt_cc_w] atIndex:1];
    [e setBuffer:NM.wbuf offset:NM.woff[wt_cc_b] atIndex:2];
    [e setBuffer:NM.b_vm offset:0 atIndex:3];
    [e setBuffer:NM.b_tmp2 offset:0 atIndex:4];
    [e setBytes:&C length:4 atIndex:5];
    [e setBytes:&K5 length:4 atIndex:6];
    [e setBytes:&C length:4 atIndex:7];
    [e setBytes:&mask1 length:4 atIndex:8];
    [e dispatchThreads:MTLSizeMake(C / 4, N, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    [e endEncoding];

    nm_gemm(cb, NM.b_tmp2, 0, N, C, NM.wbuf, NM.woff[wt_w12], 2 * FF, NM.b_uv, 0);

    e = [cb computeCommandEncoder];
    [e setComputePipelineState:NM.p_swiglu_cd];
    [e setBuffer:NM.b_uv offset:0 atIndex:0];
    [e setBuffer:NM.wbuf offset:NM.woff[wt_cd_w] atIndex:1];
    [e setBuffer:NM.wbuf offset:NM.woff[wt_cd_b] atIndex:2];
    [e setBuffer:NM.b_vm offset:0 atIndex:3];
    [e setBuffer:NM.b_ffm offset:0 atIndex:4];
    [e setBytes:&FF length:4 atIndex:5];
    [e dispatchThreads:MTLSizeMake(FF / 4, N, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    [e endEncoding];

    nm_gemm(cb, NM.b_ffm, 0, N, FF, NM.wbuf, NM.woff[wt_wo], C, NM.b_tmp2, 0);
}

/* Helper: encode FactoredEngramGate directly on unit-norm h_buf (nh pre-folded into wq, scalar g[N] + fused dw5+lerp!) */
static void nm_encode_factored_gate_buf(id<MTLCommandBuffer> cb, uint32_t N, id<MTLBuffer> h_buf,
                                        int wt_wq, int wt_dww, int wt_dwb, int wt_alpha) {
    uint32_t C = NM.C;
    nm_gemm(cb, h_buf, 0, N, C, NM.wbuf, NM.woff[wt_wq], NM_ENG_R, NM.b_qg, 0);

    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:NM.p_eng_g];
    [e setBuffer:NM.b_qg offset:0 atIndex:0];
    [e setBuffer:NM.b_kg offset:0 atIndex:1];
    [e setBuffer:NM.b_g_scal offset:0 atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [e setComputePipelineState:NM.p_eng_dw_lerp];
    [e setBuffer:h_buf offset:0 atIndex:0];
    [e setBuffer:NM.b_vg offset:0 atIndex:1];
    [e setBuffer:NM.b_g_scal offset:0 atIndex:2];
    [e setBuffer:NM.wbuf offset:NM.woff[wt_dww] atIndex:3];
    [e setBuffer:NM.wbuf offset:NM.woff[wt_dwb] atIndex:4];
    [e setBuffer:NM.wbuf offset:NM.woff[wt_alpha] atIndex:5];
    [e setBuffer:NM.b_vm offset:0 atIndex:6];
    [e setBuffer:h_buf offset:0 atIndex:7];
    [e setBytes:&C length:4 atIndex:8];
    [e dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e endEncoding];
}

/* Helper: encode JevaFactoredHead(h_src) -> NM.b_out35 (and optional FP32 h_read in NM.b_hr_f32) */
static void nm_encode_head(id<MTLCommandBuffer> cb, uint32_t N, id<MTLBuffer> h_src, int want_hr, int want_exit) {
    uint32_t C = NM.C, ezs = NM.ez_stride, wex = want_exit ? 1u : 0u;
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:NM.p_hd_dw];
    [e setBuffer:h_src offset:0 atIndex:0];
    [e setBuffer:NM.wbuf offset:NM.woff[WT_TAIL(WT_OFF_HD_DWW)] atIndex:1];
    [e setBuffer:NM.wbuf offset:NM.woff[WT_TAIL(WT_OFF_HD_DWB)] atIndex:2];
    [e setBuffer:NM.b_vm offset:0 atIndex:3];
    [e setBuffer:NM.b_tmp offset:0 atIndex:4];
    [e setBytes:&C length:4 atIndex:5];
    [e dispatchThreads:MTLSizeMake(C, N, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    [e endEncoding];

    nm_gemm(cb, NM.b_tmp, 0, N, C, NM.wbuf, NM.woff[WT_TAIL(WT_OFF_HD_PW)], C, NM.b_tmp2, 0);

    e = [cb computeCommandEncoder];
    [e setComputePipelineState:NM.p_hd_norm];
    [e setBuffer:h_src offset:0 atIndex:0];
    [e setBuffer:NM.b_tmp2 offset:0 atIndex:1];
    [e setBuffer:NM.wbuf offset:NM.woff[WT_TAIL(WT_OFF_HD_NW)] atIndex:2];
    [e setBuffer:NM.b_vm offset:0 atIndex:3];
    [e setBuffer:NM.b_u offset:0 atIndex:4];
    [e setBytes:&C length:4 atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e endEncoding];

    nm_gemm(cb, NM.b_u, 0, N, C, NM.wbuf, NM.woff[WT_TAIL(WT_OFF_HD_CW)], 32, NM.b_cond, 0);

    e = [cb computeCommandEncoder];
    [e setComputePipelineState:NM.p_jeva];
    [e setBuffer:NM.b_u offset:0 atIndex:0];
    [e setBuffer:NM.wbuf offset:NM.woff[WT_TAIL(WT_OFF_HD_NW_NULL)] atIndex:1];
    [e setBuffer:NM.wbuf offset:NM.woff[WT_TAIL(WT_OFF_HD_NB)] atIndex:2];
    [e setBuffer:NM.b_cond offset:0 atIndex:3];
    [e setBuffer:NM.wbuf offset:NM.woff[WT_TAIL(WT_OFF_HD_CB)] atIndex:4];
    [e setBuffer:NM.b_vm offset:0 atIndex:5];
    [e setBuffer:NM.b_out35 offset:0 atIndex:6];
    [e setBuffer:NM.b_ez offset:0 atIndex:7];
    [e setBytes:&C length:4 atIndex:8];
    [e setBytes:&ezs length:4 atIndex:9];
    [e setBytes:&wex length:4 atIndex:10];
    [e dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    if (!want_exit) {
        if (want_hr) {
            uint32_t tot = N * C;
            [e setComputePipelineState:NM.p_h2f];
            [e setBuffer:NM.b_u offset:0 atIndex:0];
            [e setBuffer:NM.b_hr_f32 offset:0 atIndex:1];
            [e setBytes:&tot length:4 atIndex:2];
            [e dispatchThreads:MTLSizeMake(tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [e endEncoding];
        return;
    }
    [e endEncoding];

    nm_gemm(cb, NM.b_ez, 0, N, ezs, NM.ep1w_pad, 0, 64, NM.b_eu, 0);

    e = [cb computeCommandEncoder];
    [e setComputePipelineState:NM.p_ep1_act];
    [e setBuffer:NM.b_eu offset:0 atIndex:0];
    [e setBuffer:NM.wbuf offset:NM.woff[WT_TAIL(WT_OFF_HD_EP1B)] atIndex:1];
    [e setBuffer:NM.b_vm offset:0 atIndex:2];
    [e dispatchThreads:MTLSizeMake(64, N, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

    [e setComputePipelineState:NM.p_ex_fin];
    [e setBuffer:NM.b_eu offset:0 atIndex:0];
    [e setBuffer:NM.wbuf offset:NM.woff[WT_TAIL(WT_OFF_HD_EDWW)] atIndex:1];
    [e setBuffer:NM.wbuf offset:NM.woff[WT_TAIL(WT_OFF_HD_EDWB)] atIndex:2];
    [e setBuffer:NM.wbuf offset:NM.woff[WT_TAIL(WT_OFF_HD_EOW)] atIndex:3];
    [e setBuffer:NM.wbuf offset:NM.woff[WT_TAIL(WT_OFF_HD_EOB)] atIndex:4];
    [e setBuffer:NM.b_vm offset:0 atIndex:5];
    [e setBuffer:NM.b_out35 offset:0 atIndex:6];
    [e dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    if (want_hr) {
        uint32_t tot = N * C;
        [e setComputePipelineState:NM.p_h2f];
        [e setBuffer:NM.b_u offset:0 atIndex:0];
        [e setBuffer:NM.b_hr_f32 offset:0 atIndex:1];
        [e setBytes:&tot length:4 atIndex:2];
        [e dispatchThreads:MTLSizeMake(tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [e endEncoding];
}

/* Helper: encode gather + PreludeNanoNoDil + pre_gate (leaves h0 in NM.b_h, e_mem in NM.b_emem) */
static void nm_encode_k0_body(id<MTLCommandBuffer> cb, uint32_t N) {
    uint32_t C = NM.C, dmem = NM_DMEM;
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:NM.p_gx];
    [e setBuffer:NM.b_ids offset:0 atIndex:0];
    [e setBuffer:NM.b_vm offset:0 atIndex:1];
    [e setBuffer:NM.b_emb offset:0 atIndex:2];
    [e setBuffer:NM.b_h offset:0 atIndex:3];
    [e setBytes:&C length:4 atIndex:4];
    [e setBytes:&NM.vocab length:4 atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [e setComputePipelineState:NM.p_gem];
    [e setBuffer:NM.b_ids offset:0 atIndex:0];
    [e setBuffer:NM.b_seg offset:0 atIndex:1];
    [e setBuffer:NM.b_vm offset:0 atIndex:2];
    [e setBuffer:NM.b_sdet offset:0 atIndex:3];
    [e setBuffer:NM.b_eng offset:0 atIndex:4];
    [e setBuffer:NM.b_canon offset:0 atIndex:5];
    [e setBuffer:NM.b_pref3 offset:0 atIndex:6];
    [e setBuffer:NM.b_suff3 offset:0 atIndex:7];
    [e setBuffer:NM.b_shape offset:0 atIndex:8];
    [e setBuffer:NM.b_emem offset:0 atIndex:9];
    [e setBytes:&NM.vocab length:4 atIndex:10];
    [e setBytes:&NM.eng_mask length:8 atIndex:11];
    [e dispatchThreadgroups:MTLSizeMake(N / NM_W, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    /* Prelude dw1/dw2 directly on unit-norm NM.b_h (PRE_N1 pre-folded!) */
    [e setComputePipelineState:NM.p_pre_dw];
    [e setBuffer:NM.b_h offset:0 atIndex:0];
    [e setBuffer:NM.wbuf offset:NM.woff[WT_TAIL(WT_OFF_PRE_DW1W)] atIndex:1];
    [e setBuffer:NM.wbuf offset:NM.woff[WT_TAIL(WT_OFF_PRE_DW1B)] atIndex:2];
    [e setBuffer:NM.wbuf offset:NM.woff[WT_TAIL(WT_OFF_PRE_DW2W)] atIndex:3];
    [e setBuffer:NM.wbuf offset:NM.woff[WT_TAIL(WT_OFF_PRE_DW2B)] atIndex:4];
    [e setBuffer:NM.b_tmp2 offset:0 atIndex:5];
    [e setBytes:&C length:4 atIndex:6];
    [e dispatchThreads:MTLSizeMake(C / 4, N, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    [e endEncoding];

    nm_gemm(cb, NM.b_tmp2, 0, N, C, NM.wbuf, NM.woff[WT_TAIL(WT_OFF_PRE_PW)], C, NM.b_tmp, 0);

    e = [cb computeCommandEncoder];
    [e setComputePipelineState:NM.p_lerp];
    [e setBuffer:NM.b_h offset:0 atIndex:0];
    [e setBuffer:NM.b_tmp offset:0 atIndex:1];
    [e setBuffer:NM.wbuf offset:NM.woff[WT_TAIL(WT_OFF_PRE_A1)] atIndex:2];
    [e setBuffer:NM.b_vm offset:0 atIndex:3];
    [e setBuffer:NM.b_h offset:0 atIndex:4];
    [e setBytes:&C length:4 atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e endEncoding];

    nm_encode_swiglu_canon(cb, N, NM.b_h, WT_TAIL(WT_OFF_PRE_CC_W), WT_TAIL(WT_OFF_PRE_CC_B), WT_TAIL(WT_OFF_PRE_W12),
                           WT_TAIL(WT_OFF_PRE_CD_W), WT_TAIL(WT_OFF_PRE_CD_B), WT_TAIL(WT_OFF_PRE_FF_WO));

    e = [cb computeCommandEncoder];
    [e setComputePipelineState:NM.p_lerp];
    [e setBuffer:NM.b_h offset:0 atIndex:0];
    [e setBuffer:NM.b_tmp2 offset:0 atIndex:1];
    [e setBuffer:NM.wbuf offset:NM.woff[WT_TAIL(WT_OFF_PRE_A2)] atIndex:2];
    [e setBuffer:NM.b_vm offset:0 atIndex:3];
    [e setBuffer:NM.b_h offset:0 atIndex:4];
    [e setBytes:&C length:4 atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [e setComputePipelineState:NM.p_rms];
    [e setBuffer:NM.b_emem offset:0 atIndex:0];
    [e setBuffer:NM.wbuf offset:NM.woff[WT_TAIL(WT_OFF_PG_NM)] atIndex:1];
    [e setBuffer:NM.b_vm offset:0 atIndex:2];
    [e setBuffer:NM.b_mn offset:0 atIndex:3];
    [e setBytes:&dmem length:4 atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e endEncoding];

    nm_gemm(cb, NM.b_mn, 0, N, NM_DMEM, NM.wbuf, NM.woff[WT_TAIL(WT_OFF_PG_WK)], NM_ENG_R, NM.b_kg, 0);
    nm_gemm(cb, NM.b_mn, 0, N, NM_DMEM, NM.wbuf, NM.woff[WT_TAIL(WT_OFF_PG_WV)], C, NM.b_vg, 0);
    nm_encode_factored_gate_buf(cb, N, NM.b_h, WT_TAIL(WT_OFF_PG_WQ),
                                WT_TAIL(WT_OFF_PG_DW_W), WT_TAIL(WT_OFF_PG_DW_B), WT_TAIL(WT_OFF_PG_A));
}

/* Helper: encode recurrent loops k=k_start..k_end-1 + DeltaAttnRes + Head!
 * Uses pointer ping-pong (zero b_h->b_hprev blit copies!) and supports zero-recompute continuation (k_start > 0).
 * Always leaves final state h in NM.b_h (swapping NM.b_h <-> NM.b_hprev when needed). */
static void nm_encode_loops_range(id<MTLCommandBuffer> cb, int B, uint32_t N,
                                  int k_start, int k_end, int init_from_h0,
                                  int want_hr, int want_exit) {
    uint32_t C = NM.C, NH = NM.NH, dmem = NM_DMEM;
    id<MTLComputeCommandEncoder> e;
    if (init_from_h0) {
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:NM.b_h sourceOffset:0 toBuffer:NM.b_deltas destinationOffset:0 size:(size_t)N * C * 2];
        [blit endEncoding];
    }

    e = [cb computeCommandEncoder];
    [e setComputePipelineState:NM.p_seg];
    [e setBuffer:NM.b_seg offset:0 atIndex:0];
    [e setBuffer:NM.b_bounds offset:0 atIndex:1];
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (init_from_h0) {
        [e setComputePipelineState:NM.p_rms];
        [e setBuffer:NM.b_emem offset:0 atIndex:0];
        [e setBuffer:NM.wbuf offset:NM.woff[WT_TAIL(WT_OFF_GATE_NM)] atIndex:1];
        [e setBuffer:NM.b_vm offset:0 atIndex:2];
        [e setBuffer:NM.b_mn offset:0 atIndex:3];
        [e setBytes:&dmem length:4 atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    [e endEncoding];

    if (init_from_h0) {
        nm_gemm(cb, NM.b_mn, 0, N, NM_DMEM, NM.wbuf, NM.woff[WT_TAIL(WT_OFF_GATE_WK)], NM_ENG_R, NM.b_kg, 0);
        nm_gemm(cb, NM.b_mn, 0, N, NM_DMEM, NM.wbuf, NM.woff[WT_TAIL(WT_OFF_GATE_WV)], C, NM.b_vg, 0);
    }

    id<MTLBuffer> h_prev = NM.b_h;
    id<MTLBuffer> h_cur  = NM.b_hprev;
    for (int k = k_start; k < k_end; k++) {
        uint32_t K5 = 5, mask1 = 1, is_first = (k == 0) ? 1u : 0u;
        e = [cb computeCommandEncoder];
        [e setComputePipelineState:NM.p_shift];
        [e setBuffer:h_prev offset:0 atIndex:0];
        [e setBuffer:NM.wbuf offset:NM.woff[WT_TAIL(WT_OFF_STEP_SHIFT)] + (size_t)k * C * 2 atIndex:1];
        [e setBuffer:NM.b_vm offset:0 atIndex:2];
        [e setBuffer:NM.b_hin offset:0 atIndex:3];
        [e setBytes:&C length:4 atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [e endEncoding];

        for (uint32_t bi = 0; bi < NM.n_blocks; bi++) {
            int bo = (int)(bi * NM_BLK_TENSORS);
            id<MTLBuffer> cur_in = (bi == 0) ? NM.b_hin : h_cur;
            size_t v0_off = (size_t)bi * (size_t)N * C * 2;

            /* Canon-A directly on unit-norm cur_in (BLK_N1 pre-folded!) */
            e = [cb computeCommandEncoder];
            [e setComputePipelineState:NM.p_canon];
            [e setBuffer:cur_in offset:0 atIndex:0];
            [e setBuffer:NM.wbuf offset:NM.woff[bo + WT_BLK_CA_W] atIndex:1];
            [e setBuffer:NM.wbuf offset:NM.woff[bo + WT_BLK_CA_B] atIndex:2];
            [e setBuffer:NM.b_vm offset:0 atIndex:3];
            [e setBuffer:NM.b_tmp2 offset:0 atIndex:4];
            [e setBytes:&C length:4 atIndex:5];
            [e setBytes:&K5 length:4 atIndex:6];
            [e setBytes:&C length:4 atIndex:7];
            [e setBytes:&mask1 length:4 atIndex:8];
            [e dispatchThreads:MTLSizeMake(C / 4, N, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            [e endEncoding];

            nm_gemm(cb, NM.b_tmp2, 0, N, C, NM.wbuf, NM.woff[bo + WT_BLK_WQKVG], 4 * C, NM.b_qkvg, 0);

            /* Fused Canon-B + per-head QKV RMSNorm + v0 residual -> b_qkv (saves 151 MB/loop!) */
            e = [cb computeCommandEncoder];
            [e setComputePipelineState:NM.p_cb_qkv_nv];
            [e setBuffer:NM.b_qkvg offset:0 atIndex:0];
            [e setBuffer:NM.wbuf offset:NM.woff[bo + WT_BLK_CB_W] atIndex:1];
            [e setBuffer:NM.wbuf offset:NM.woff[bo + WT_BLK_CB_B] atIndex:2];
            [e setBuffer:NM.b_qkv offset:0 atIndex:3];
            [e setBuffer:NM.b_v0 offset:v0_off atIndex:4];
            [e setBuffer:NM.wbuf offset:NM.woff[bo + WT_BLK_VRES] atIndex:5];
            [e setBuffer:NM.b_vm offset:0 atIndex:6];
            [e setBytes:&C length:4 atIndex:7];
            [e setBytes:&NH length:4 atIndex:8];
            [e setBytes:&is_first length:4 atIndex:9];
            [e dispatchThreadgroups:MTLSizeMake(N, 3 * NH, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            /* Tensor-Core simdgroup_matrix Flash-Gated-Attention (TQ=32 queries / 128-thread TG!) */
            [e setComputePipelineState:NM.p_flash];
            [e setBuffer:NM.b_qkv offset:0 atIndex:0];
            [e setBuffer:NM.b_qkvg offset:0 atIndex:1];
            [e setBuffer:NM.b_seg offset:0 atIndex:2];
            [e setBuffer:NM.b_bounds offset:0 atIndex:3];
            [e setBuffer:NM.b_attn offset:0 atIndex:4];
            [e setBytes:&C length:4 atIndex:5];
            [e setBytes:&NH length:4 atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(NM_W / 32, (NSUInteger)B * NH, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e endEncoding];

            nm_gemm(cb, NM.b_attn, 0, N, C, NM.wbuf, NM.woff[bo + WT_BLK_WO], C, NM.b_tmp, 0);

            e = [cb computeCommandEncoder];
            [e setComputePipelineState:NM.p_lerp];
            [e setBuffer:cur_in offset:0 atIndex:0];
            [e setBuffer:NM.b_tmp offset:0 atIndex:1];
            [e setBuffer:NM.wbuf offset:NM.woff[bo + WT_BLK_A1] atIndex:2];
            [e setBuffer:NM.b_vm offset:0 atIndex:3];
            [e setBuffer:h_cur offset:0 atIndex:4];
            [e setBytes:&C length:4 atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [e endEncoding];

            nm_encode_swiglu_canon(cb, N, h_cur, bo + WT_BLK_CC_W, bo + WT_BLK_CC_B, bo + WT_BLK_W12,
                                   bo + WT_BLK_CD_W, bo + WT_BLK_CD_B, bo + WT_BLK_FF_WO);

            e = [cb computeCommandEncoder];
            [e setComputePipelineState:NM.p_lerp];
            [e setBuffer:h_cur offset:0 atIndex:0];
            [e setBuffer:NM.b_tmp2 offset:0 atIndex:1];
            [e setBuffer:NM.wbuf offset:NM.woff[bo + WT_BLK_A2] atIndex:2];
            [e setBuffer:NM.b_vm offset:0 atIndex:3];
            [e setBuffer:h_cur offset:0 atIndex:4];
            [e setBytes:&C length:4 atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [e endEncoding];
        }

        nm_encode_factored_gate_buf(cb, N, h_cur, WT_TAIL(WT_OFF_GATE_WQ),
                                    WT_TAIL(WT_OFF_GATE_DW_W), WT_TAIL(WT_OFF_GATE_DW_B), WT_TAIL(WT_OFF_GATE_A));

        e = [cb computeCommandEncoder];
        [e setComputePipelineState:NM.p_delta];
        [e setBuffer:h_cur offset:0 atIndex:0];
        [e setBuffer:h_prev offset:0 atIndex:1];
        [e setBuffer:NM.b_deltas offset:(size_t)(k + 1) * N * C * 2 atIndex:2];
        [e setBytes:&C length:4 atIndex:3];
        [e dispatchThreads:MTLSizeMake(C, N, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        [e endEncoding];

        /* Ping-pong h_prev <-> h_cur (zero 25MB blit per loop!) */
        id<MTLBuffer> sw = h_prev; h_prev = h_cur; h_cur = sw;
    }

    /* Keep canonical latest h in NM.b_h (zero GPU copy — just swap buffer handles!) */
    if (h_prev != NM.b_h) {
        NM.b_hprev = NM.b_h;
        NM.b_h = h_prev;
    }

    uint32_t K_tot = (uint32_t)(k_end + 1);
    e = [cb computeCommandEncoder];
    [e setComputePipelineState:NM.p_dres];
    [e setBuffer:NM.b_deltas offset:0 atIndex:0];
    [e setBuffer:NM.wbuf offset:NM.woff[WT_TAIL(WT_OFF_DRES_Q)] atIndex:1];
    [e setBuffer:NM.b_vm offset:0 atIndex:2];
    [e setBuffer:NM.b_hmix offset:0 atIndex:3];
    [e setBytes:&C length:4 atIndex:4];
    [e setBytes:&N length:4 atIndex:5];
    [e setBytes:&K_tot length:4 atIndex:6];
    [e dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e endEncoding];

    nm_encode_head(cb, N, NM.b_hmix, want_hr, want_exit);
}

int pf_loop_nano_metal_run(const int32_t *ids, const int32_t *seg, const uint8_t *vm,
                           const float *sdet, int B, int n_loops,
                           float *out35_out, float *hr_out) {
    if (!NM.ready || B <= 0) return 0;
    if (n_loops < 0) n_loops = 0;
    if ((uint32_t)n_loops > NM.max_loops) n_loops = (int)NM.max_loops;
    int want_hr = (hr_out != NULL) ? 1 : 0;

    double t0 = nm_now_ms();
    @autoreleasepool {
        nm_ensure_ws(B);
        uint32_t N = (uint32_t)B * NM_W;
        memcpy(NM.b_ids.contents,  ids,  (size_t)N * sizeof(int32_t));
        memcpy(NM.b_seg.contents,  seg,  (size_t)N * sizeof(int32_t));
        memcpy(NM.b_vm.contents,   vm,   (size_t)N * sizeof(uint8_t));
        memcpy(NM.b_sdet.contents, sdet, (size_t)N * NM_SDET * sizeof(float));

        id<MTLCommandBuffer> cb = [NM.queue commandBuffer];
        nm_encode_k0_body(cb, N);
        if (n_loops == 0) nm_encode_head(cb, N, NM.b_h, want_hr, 0);
        else              nm_encode_loops_range(cb, B, N, 0, n_loops, 1, want_hr, 0);

        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "pf-Loop-Nano Metal error: %s\n", cb.error.localizedDescription.UTF8String);
            return 0;
        }
        memcpy(out35_out, NM.b_out35.contents, (size_t)N * NM_NOUT * sizeof(float));
        if (want_hr) memcpy(hr_out, NM.b_hr_f32.contents, (size_t)N * NM.C * sizeof(float));
    }
    NM.total_wins += (size_t)B;
    NM.total_ms += nm_now_ms() - t0;
    return 1;
}

static inline float nm_prob_to_logit(float p) {
    if (p <= 1e-6f) return -1e9f;
    if (p >= 1.0f - 1e-6f) return 1e9f;
    return logf(p / (1.0f - p));
}

/* Helper: encode token-level VRAM gather (src -> dst via NM.b_src_tok) */
static void nm_encode_gather_state(id<MTLComputeCommandEncoder> e,
                                   id<MTLBuffer> src, size_t src_off,
                                   id<MTLBuffer> dst, size_t dst_off,
                                   uint32_t Ne, uint32_t C_ch) {
    [e setComputePipelineState:NM.p_gstate];
    [e setBuffer:src offset:src_off atIndex:0];
    [e setBuffer:dst offset:dst_off atIndex:1];
    [e setBuffer:NM.b_src_tok offset:0 atIndex:2];
    [e setBytes:&C_ch length:4 atIndex:3];
    [e dispatchThreads:MTLSizeMake(C_ch / 4, Ne, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
}

typedef struct {
    int src_win;
    int src_lo;
    int len;
    int orig_win;
    int orig_lo;
    int dst_win;
    int dst_pos;
} NmEscSeg;

static int nm_cmp_esc_seg_desc(const void *a, const void *b) {
    const NmEscSeg *x = (const NmEscSeg *)a, *y = (const NmEscSeg *)b;
    if (y->len != x->len) return y->len - x->len;
    if (x->src_win != y->src_win) return x->src_win - y->src_win;
    return x->src_lo - y->src_lo;
}

static void nm_compact_vram_state(id<MTLCommandBuffer> cb, int B_src, int n_dst, int k_done) {
    uint32_t C = NM.C, dmem = NM_DMEM, engr = NM_ENG_R;
    uint32_t Ne = (uint32_t)n_dst * NM_W;
    size_t w_h_bytes = (size_t)NM_W * C * 2;
    size_t src_stride = (size_t)B_src * w_h_bytes;
    size_t dst_stride = (size_t)n_dst * w_h_bytes;

    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    nm_encode_gather_state(e, NM.b_h, 0, NM.b_hprev, 0, Ne, C);
    if (k_done == 0) {
        nm_encode_gather_state(e, NM.b_emem, 0, NM.b_mn, 0, Ne, dmem);
    } else {
        nm_encode_gather_state(e, NM.b_kg, 0, NM.b_qg, 0, Ne, engr);
        nm_encode_gather_state(e, NM.b_vg, 0, NM.b_vg_out, 0, Ne, C);
    }
    [e endEncoding];

    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:NM.b_hprev sourceOffset:0 toBuffer:NM.b_h destinationOffset:0 size:dst_stride];
    if (k_done == 0) {
        [blit copyFromBuffer:NM.b_mn sourceOffset:0 toBuffer:NM.b_emem destinationOffset:0 size:(size_t)Ne * dmem * 2];
    } else {
        [blit copyFromBuffer:NM.b_qg sourceOffset:0 toBuffer:NM.b_kg destinationOffset:0 size:(size_t)Ne * engr * 2];
        [blit copyFromBuffer:NM.b_vg_out sourceOffset:0 toBuffer:NM.b_vg destinationOffset:0 size:dst_stride];
    }
    [blit endEncoding];

    if (k_done > 0) {
        for (int k = 0; k <= k_done; k++) {
            e = [cb computeCommandEncoder];
            nm_encode_gather_state(e, NM.b_deltas, (size_t)k * src_stride, NM.b_tmp, 0, Ne, C);
            [e endEncoding];
            blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:NM.b_tmp sourceOffset:0 toBuffer:NM.b_deltas destinationOffset:(size_t)k * dst_stride size:dst_stride];
            [blit endEncoding];
        }
        for (uint32_t bi = 0; bi < NM.n_blocks; bi++) {
            e = [cb computeCommandEncoder];
            nm_encode_gather_state(e, NM.b_v0, (size_t)bi * src_stride, NM.b_tmp, 0, Ne, C);
            [e endEncoding];
            blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:NM.b_tmp sourceOffset:0 toBuffer:NM.b_v0 destinationOffset:(size_t)bi * dst_stride size:dst_stride];
            [blit endEncoding];
        }
    }
}

static int nm_pack_escalated_segments(int cur_nwin, const int32_t *cur_seg, const uint8_t *cur_vm,
                                      const float *cur_out35, float clean_logit, float exit_logit,
                                      float clean_e_logit, int is_stage1,
                                      const NmEscSeg *prev_segs, int n_prev_segs,
                                      uint8_t *status_out, NmEscSeg *out_segs, int max_out_segs,
                                      int *out_n_segs) {
    const int GAP = 5;
    int n_esc_seg = 0;

    if (is_stage1) {
        for (int b = 0; b < cur_nwin; b++) {
            const int32_t *sb = cur_seg + (size_t)b * NM_W;
            const uint8_t *vb = cur_vm  + (size_t)b * NM_W;
            const float   *ob = cur_out35 + (size_t)b * NM_W * NM_NOUT;
            int seg_ids[64], seg_lo[64], seg_hi[64], n_seg = 0;
            float w_max_z = -1e9f, w_min_e = 1e9f;
            for (int t = 0; t < NM_W; t++) {
                if (vb[t]) {
                    float zn = ob[t * NM_NOUT + 33], ze = ob[t * NM_NOUT + 34];
                    if (zn > w_max_z) w_max_z = zn;
                    if (ze < w_min_e) w_min_e = ze;
                }
                int sg = sb[t];
                if (sg <= 0) continue;
                int found = -1;
                for (int si = 0; si < n_seg; si++) if (seg_ids[si] == sg) { found = si; break; }
                if (found < 0 && n_seg < 64) {
                    seg_ids[n_seg] = sg; seg_lo[n_seg] = t; seg_hi[n_seg] = t; n_seg++;
                } else if (found >= 0) {
                    seg_hi[found] = t;
                }
            }
            if (w_max_z < clean_logit && w_min_e >= clean_e_logit) {
                status_out[b] = 0;
                continue;
            }
            if (w_min_e >= exit_logit) {
                status_out[b] = 1;
                continue;
            }
            int any_esc = 0;
            for (int si = 0; si < n_seg; si++) {
                int lo = seg_lo[si], hi = seg_hi[si], sg = seg_ids[si];
                float sm_z = -1e9f, sm_e = 1e9f;
                for (int t = lo; t <= hi; t++) {
                    if (!vb[t] || sb[t] != sg) continue;
                    float zn = ob[t * NM_NOUT + 33], ze = ob[t * NM_NOUT + 34];
                    if (zn > sm_z) sm_z = zn;
                    if (ze < sm_e) sm_e = ze;
                }
                if (sm_e < exit_logit && !(sm_z < clean_logit && sm_e >= clean_e_logit)) {
                    if (n_esc_seg < max_out_segs) {
                        out_segs[n_esc_seg++] = (NmEscSeg){ b, lo, hi - lo + 1, b, lo, 0, 0 };
                    }
                    any_esc = 1;
                }
            }
            status_out[b] = any_esc ? 2 : 1;
        }
    } else {
        for (int si = 0; si < n_prev_segs; si++) {
            NmEscSeg ps = prev_segs[si];
            const uint8_t *vb = cur_vm    + (size_t)ps.dst_win * NM_W;
            const float   *ob = cur_out35 + (size_t)ps.dst_win * NM_W * NM_NOUT;
            float sm_e = 1e9f;
            for (int t = ps.dst_pos; t < ps.dst_pos + ps.len; t++) {
                if (!vb[t]) continue;
                float ze = ob[t * NM_NOUT + 34];
                if (ze < sm_e) sm_e = ze;
            }
            if (sm_e < exit_logit && n_esc_seg < max_out_segs) {
                out_segs[n_esc_seg++] = (NmEscSeg){ ps.dst_win, ps.dst_pos, ps.len, ps.orig_win, ps.orig_lo, 0, 0 };
            }
        }
    }

    *out_n_segs = n_esc_seg;
    if (n_esc_seg == 0) return 0;

    qsort(out_segs, (size_t)n_esc_seg, sizeof(NmEscSeg), nm_cmp_esc_seg_desc);
    int cap_bins = (int)NM.cap_B;
    int *bin_pos = (int *)malloc((size_t)cap_bins * sizeof(int));
    int *bin_sid = (int *)malloc((size_t)cap_bins * sizeof(int));
    if (!bin_pos || !bin_sid) { free(bin_pos); free(bin_sid); *out_n_segs = 0; return 0; }
    int n_dst = 0, n_kept = 0;
    for (int i = 0; i < n_esc_seg; i++) {
        int L = out_segs[i].len;
        int chosen = -1;
        for (int b = 0; b < n_dst; b++) {
            if (bin_pos[b] + GAP + L <= NM_W) { chosen = b; break; }
        }
        if (chosen < 0) {
            if (n_dst >= cap_bins) continue;
            chosen = n_dst++;
            bin_pos[chosen] = L;
            out_segs[n_kept] = out_segs[i];
            out_segs[n_kept].dst_win = chosen;
            out_segs[n_kept].dst_pos = 0;
            n_kept++;
        } else {
            int pos = bin_pos[chosen] + GAP;
            out_segs[n_kept] = out_segs[i];
            out_segs[n_kept].dst_win = chosen;
            out_segs[n_kept].dst_pos = pos;
            bin_pos[chosen] = pos + L;
            n_kept++;
        }
    }
    n_esc_seg = n_kept;
    *out_n_segs = n_esc_seg;
    if (n_dst == 0) { free(bin_pos); free(bin_sid); return 0; }

    size_t Ne = (size_t)n_dst * NM_W;
    int32_t *st_p  = (int32_t *)NM.b_src_tok.contents;
    int32_t *seg_p = (int32_t *)NM.b_seg.contents;
    uint8_t *vm_p  = (uint8_t *)NM.b_vm.contents;
    for (size_t i = 0; i < Ne; i++) { st_p[i] = -1; seg_p[i] = 0; vm_p[i] = 0; }
    for (int b = 0; b < n_dst; b++) bin_sid[b] = 1;
    for (int i = 0; i < n_esc_seg; i++) {
        NmEscSeg s = out_segs[i];
        int sid = bin_sid[s.dst_win]++;
        const int32_t *src_sg = cur_seg + (size_t)s.src_win * NM_W + s.src_lo;
        const uint8_t *src_vm = cur_vm  + (size_t)s.src_win * NM_W + s.src_lo;
        size_t dst_base = (size_t)s.dst_win * NM_W + (size_t)s.dst_pos;
        int    src_base = s.src_win * NM_W + s.src_lo;
        for (int t = 0; t < s.len; t++) {
            st_p[dst_base + (size_t)t]  = src_base + t;
            seg_p[dst_base + (size_t)t] = (src_sg[t] > 0) ? sid : 0;
            vm_p[dst_base + (size_t)t]  = src_vm[t];
        }
    }
    free(bin_pos);
    free(bin_sid);
    return n_dst;
}

/* Single-pass ZERO-RECOMPUTE adaptive Metal continuation with:
 *   - Level A: Exact (0.0 MAE) escalated-segment FFD VRAM compaction (LOOP_GAP=5)
 *   - Level B: Multi-tier k=1 -> k=4 -> k=8 conformal exit when t2_loops > 4 (deep mode)! */
int pf_loop_nano_metal_run_adaptive(const int32_t *ids, const int32_t *seg, const uint8_t *vm,
                                    const float *sdet, int B, int t1_loops, int t2_loops,
                                    float clean_max_pii, float t1_exit_thr,
                                    float *out35_out, float *hr_out, uint8_t *status_out) {
    if (!NM.ready || B <= 0) return 0;
    if (t1_loops < 0) t1_loops = 0;
    if (t2_loops < 0) t2_loops = 0;
    if ((uint32_t)t1_loops > NM.max_loops) t1_loops = (int)NM.max_loops;
    if ((uint32_t)t2_loops > NM.max_loops) t2_loops = (int)NM.max_loops;
    int want_hr = (hr_out != NULL) ? 1 : 0;
    int has_t2 = (t2_loops > t1_loops) ? 1 : 0;

    double t0 = nm_now_ms();
    @autoreleasepool {
        /* Pre-size workspace with headroom for FFD (11/9)*OPT+1 bin expansion before cb1 */
        nm_ensure_ws(has_t2 ? ((B * 5) / 4 + 8) : B);
        uint32_t N = (uint32_t)B * NM_W;
        uint32_t C = NM.C;
        memcpy(NM.b_ids.contents,  ids,  (size_t)N * sizeof(int32_t));
        memcpy(NM.b_seg.contents,  seg,  (size_t)N * sizeof(int32_t));
        memcpy(NM.b_vm.contents,   vm,   (size_t)N * sizeof(uint8_t));
        memcpy(NM.b_sdet.contents, sdet, (size_t)N * NM_SDET * sizeof(float));

        id<MTLCommandBuffer> cb1 = [NM.queue commandBuffer];
        nm_encode_k0_body(cb1, N);
        if (t1_loops == 0) nm_encode_head(cb1, N, NM.b_h, has_t2 ? 0 : want_hr, has_t2);
        else               nm_encode_loops_range(cb1, B, N, 0, t1_loops, 1, has_t2 ? 0 : want_hr, has_t2);
        [cb1 commit];
        [cb1 waitUntilCompleted];
        if (cb1.status != MTLCommandBufferStatusCompleted) return 0;
        memcpy(out35_out, NM.b_out35.contents, (size_t)N * NM_NOUT * sizeof(float));
        if (!has_t2 && want_hr) memcpy(hr_out, NM.b_hr_f32.contents, (size_t)N * C * sizeof(float));

        float clean_logit = nm_prob_to_logit(clean_max_pii);
        float exit_logit  = nm_prob_to_logit(t1_exit_thr);
        float clean_min_e = fminf(t1_loops == 0 ? 0.80f : 0.85f, t1_exit_thr);
        float clean_e_logit = nm_prob_to_logit(clean_min_e);

        if (!has_t2) {
            for (int b = 0; b < B; b++) {
                const uint8_t *vmb = vm + (size_t)b * NM_W;
                const float *ob = out35_out + (size_t)b * NM_W * NM_NOUT;
                float max_z = -1e9f;
                for (int t = 0; t < NM_W; t++) if (vmb[t] && ob[t * NM_NOUT + 33] > max_z) max_z = ob[t * NM_NOUT + 33];
                status_out[b] = (max_z < clean_logit) ? 0 : 1;
            }
            NM.total_wins += (size_t)B;
            NM.total_ms += nm_now_ms() - t0;
            return 1;
        }

        int max_segs = B * 64;
        NmEscSeg *segs1 = (NmEscSeg *)malloc((size_t)max_segs * sizeof(NmEscSeg));
        int n_segs1 = 0;
        int n_dst1 = nm_pack_escalated_segments(B, seg, vm, out35_out, clean_logit, exit_logit, clean_e_logit,
                                                1, NULL, 0, status_out, segs1, max_segs, &n_segs1);
        if (n_dst1 > 0) {
            int mid_k = (t2_loops > 4 && t1_loops < 4 && getenv("PF_NO_DEEP_MIDEXIT") == NULL) ? 4 : t2_loops;
            int has_stage3 = (mid_k < t2_loops) ? 1 : 0;
            uint32_t Ne1 = (uint32_t)n_dst1 * NM_W;

            int32_t *seg2_cpu = has_stage3 ? (int32_t *)malloc((size_t)Ne1 * sizeof(int32_t)) : NULL;
            uint8_t *vm2_cpu  = has_stage3 ? (uint8_t *)malloc((size_t)Ne1 * sizeof(uint8_t)) : NULL;
            if (has_stage3) {
                memcpy(seg2_cpu, NM.b_seg.contents, (size_t)Ne1 * sizeof(int32_t));
                memcpy(vm2_cpu,  NM.b_vm.contents,  (size_t)Ne1 * sizeof(uint8_t));
            }

            id<MTLCommandBuffer> cb2 = [NM.queue commandBuffer];
            nm_compact_vram_state(cb2, B, n_dst1, t1_loops);
            nm_encode_loops_range(cb2, n_dst1, Ne1, t1_loops, mid_k, (t1_loops == 0) ? 1 : 0,
                                  want_hr, has_stage3);
            [cb2 commit];
            [cb2 waitUntilCompleted];
            if (cb2.status != MTLCommandBufferStatusCompleted) {
                free(seg2_cpu); free(vm2_cpu); free(segs1); return 0;
            }

            const float *e_out = (const float *)NM.b_out35.contents;
            const float *e_hr  = want_hr ? (const float *)NM.b_hr_f32.contents : NULL;
            for (int si = 0; si < n_segs1; si++) {
                NmEscSeg s = segs1[si];
                memcpy(out35_out + ((size_t)s.orig_win * NM_W + (size_t)s.orig_lo) * NM_NOUT,
                       e_out     + ((size_t)s.dst_win  * NM_W + (size_t)s.dst_pos) * NM_NOUT,
                       (size_t)s.len * NM_NOUT * sizeof(float));
                if (want_hr) {
                    memcpy(hr_out + ((size_t)s.orig_win * NM_W + (size_t)s.orig_lo) * C,
                           e_hr   + ((size_t)s.dst_win  * NM_W + (size_t)s.dst_pos) * C,
                           (size_t)s.len * C * sizeof(float));
                }
            }

            if (has_stage3) {
                NmEscSeg *segs2 = (NmEscSeg *)malloc((size_t)n_segs1 * sizeof(NmEscSeg));
                int n_segs2 = 0;
                int n_dst2 = nm_pack_escalated_segments(n_dst1, seg2_cpu, vm2_cpu, e_out,
                                                        clean_logit, exit_logit, clean_e_logit,
                                                        0, segs1, n_segs1, NULL, segs2, n_segs1, &n_segs2);
                if (n_dst2 > 0) {
                    uint32_t Ne2 = (uint32_t)n_dst2 * NM_W;
                    id<MTLCommandBuffer> cb3 = [NM.queue commandBuffer];
                    nm_compact_vram_state(cb3, n_dst1, n_dst2, mid_k);
                    nm_encode_loops_range(cb3, n_dst2, Ne2, mid_k, t2_loops, 0, want_hr, 0);
                    [cb3 commit];
                    [cb3 waitUntilCompleted];
                    if (cb3.status != MTLCommandBufferStatusCompleted) {
                        free(segs2); free(seg2_cpu); free(vm2_cpu); free(segs1); return 0;
                    }
                    const float *e_out3 = (const float *)NM.b_out35.contents;
                    const float *e_hr3  = want_hr ? (const float *)NM.b_hr_f32.contents : NULL;
                    for (int si = 0; si < n_segs2; si++) {
                        NmEscSeg s = segs2[si];
                        memcpy(out35_out + ((size_t)s.orig_win * NM_W + (size_t)s.orig_lo) * NM_NOUT,
                               e_out3    + ((size_t)s.dst_win  * NM_W + (size_t)s.dst_pos) * NM_NOUT,
                               (size_t)s.len * NM_NOUT * sizeof(float));
                        if (want_hr) {
                            memcpy(hr_out + ((size_t)s.orig_win * NM_W + (size_t)s.orig_lo) * C,
                                   e_hr3  + ((size_t)s.dst_win  * NM_W + (size_t)s.dst_pos) * C,
                                   (size_t)s.len * C * sizeof(float));
                        }
                    }
                }
                free(segs2);
            }
            free(seg2_cpu); free(vm2_cpu);
        }
        free(segs1);
    }
    NM.total_wins += (size_t)B;
    NM.total_ms += nm_now_ms() - t0;
    return 1;
}

void pf_loop_nano_metal_print_stats(void) {
    if (!NM.ready || NM.total_wins == 0) return;
    double tok = (double)NM.total_wins * NM_W;
    fprintf(stderr, "  pf-Loop-2/Nano Metal (C=%u FF=%u NH=%u nb=%u): %zu wins in %.1fms (%.2fM tok/s)\n",
            NM.C, NM.FF, NM.NH, NM.n_blocks, NM.total_wins, NM.total_ms,
            NM.total_ms > 0.0 ? (tok / (NM.total_ms * 1e3)) : 0.0);
}
