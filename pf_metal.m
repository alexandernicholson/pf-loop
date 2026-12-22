/* pf_metal.m — Zero-dependency custom Metal GPU backend for pf (Apple Silicon).
 *
 * Mirrors pf's bf16 matmul / fp32 residual / fp16-tensor-core attention semantics
 * (proven to pass the 98.24% gate in cuda/REPORT.md). Wraps mmap'd model.safetensors
 * zero-copy via newBufferWithBytesNoCopy, runs all 8 layers + on-GPU MoE routing
 * inside a single MTLCommandBuffer with zero CPU-GPU syncs per layer.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "pf_metal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/time.h>

#define D      640
#define NL     8
#define NH     14
#define NKV    2
#define HD     64
#define QD     (NH * HD)
#define KVD    (NKV * HD)
#define QKVD   (QD + 2 * KVD)
#define NE     128
#define TOPK   4
#define NC     33
#define BAND   128
#define BM_MOE 32

static double mtl_now_ms(void) {
    struct timeval tv; gettimeofday(&tv, NULL);
    return tv.tv_sec * 1e3 + tv.tv_usec * 1e-3;
}

static const char *PF_MSL_SOURCE =
"#include <metal_stdlib>\n"
"#include <metal_simdgroup_matrix>\n"
"using namespace metal;\n"
"\n"
"constant int D_C = 640;\n"
"constant int NH_C = 14;\n"
"constant int NKV_C = 2;\n"
"constant int HPG_C = 7;\n"
"constant int HD_C = 64;\n"
"constant int QD_C = 896;\n"
"constant int KVD_C = 128;\n"
"constant int QKVD_C = 1152;\n"
"constant int NE_C = 128;\n"
"constant int TOPK_C = 4;\n"
"constant int NC_C = 33;\n"
"constant int BAND_C = 128;\n"
"constant int BM_MOE_C = 32;\n"
"constant float RMS_EPS_C = 1e-5f;\n"
"constant float QK_SCALE_C = 0.35355339059327379f;\n"
"constant float SWIGLU_ALPHA_C = 1.702f;\n"
"constant float SWIGLU_LIMIT_C = 7.0f;\n"
"constant float LN2_C = 0.69314718055994531f;\n"
"\n"
"struct IndArgs { uint x; uint y; uint z; };\n"
"\n"
"/* 1. Layer 0: embedding gather + RMSNorm -> x (fp32), tbh (bf16). 1 simdgroup/token. */\n"
"kernel void k_embed_norm(\n"
"    device const int *ids [[buffer(0)]],\n"
"    device const bfloat *emb [[buffer(1)]],\n"
"    device const bfloat *norm_w [[buffer(2)]],\n"
"    device float *x [[buffer(3)]],\n"
"    device bfloat *tbh [[buffer(4)]],\n"
"    constant uint &T [[buffer(5)]],\n"
"    uint tgid [[threadgroup_position_in_grid]],\n"
"    uint sid [[simdgroup_index_in_threadgroup]],\n"
"    uint lid [[thread_index_in_simdgroup]]) {\n"
"    uint t = tgid * 4 + sid;\n"
"    if (t >= T) return;\n"
"    ulong id = (ulong)ids[t];\n"
"    device const bfloat *er = emb + id * D_C;\n"
"    device float *xr = x + (ulong)t * D_C;\n"
"    device bfloat *tr = tbh + (ulong)t * D_C;\n"
"    float v[20];\n"
"    float ss = 0.0f;\n"
"    for (int k = 0; k < 20; k++) {\n"
"        uint i = k * 32 + lid;\n"
"        float f = float(er[i]);\n"
"        v[k] = f;\n"
"        xr[i] = f;\n"
"        ss += f * f;\n"
"    }\n"
"    float r = rsqrt(simd_sum(ss) / float(D_C) + RMS_EPS_C);\n"
"    for (int k = 0; k < 20; k++) {\n"
"        uint i = k * 32 + lid;\n"
"        tr[i] = bfloat(v[k] * r * float(norm_w[i]));\n"
"    }\n"
"}\n"
"\n"
"/* 2. Layers 1..7: MoE 4-slot reduce into x + attn RMSNorm -> tbh (bf16). */\n"
"kernel void k_moe_reduce_norm(\n"
"    device float *x [[buffer(0)]],\n"
"    device const float *moe [[buffer(1)]],\n"
"    device const bfloat *norm_w [[buffer(2)]],\n"
"    device bfloat *tbh [[buffer(3)]],\n"
"    constant uint &T [[buffer(4)]],\n"
"    uint tgid [[threadgroup_position_in_grid]],\n"
"    uint sid [[simdgroup_index_in_threadgroup]],\n"
"    uint lid [[thread_index_in_simdgroup]]) {\n"
"    uint t = tgid * 4 + sid;\n"
"    if (t >= T) return;\n"
"    device float *xr = x + (ulong)t * D_C;\n"
"    device const float *mr = moe + (ulong)t * TOPK_C * D_C;\n"
"    device bfloat *tr = tbh + (ulong)t * D_C;\n"
"    float v[20];\n"
"    float ss = 0.0f;\n"
"    for (int k = 0; k < 20; k++) {\n"
"        uint i = k * 32 + lid;\n"
"        float f = xr[i] + mr[i] + mr[D_C + i] + mr[2 * D_C + i] + mr[3 * D_C + i];\n"
"        v[k] = f;\n"
"        xr[i] = f;\n"
"        ss += f * f;\n"
"    }\n"
"    float r = rsqrt(simd_sum(ss) / float(D_C) + RMS_EPS_C);\n"
"    for (int k = 0; k < 20; k++) {\n"
"        uint i = k * 32 + lid;\n"
"        tr[i] = bfloat(v[k] * r * float(norm_w[i]));\n"
"    }\n"
"}\n"
"\n"
"/* 3. Dense BF16 GEMM (NT): C[M][N] = A[M][K] * B[N][K]^T (fp32 out).\n"
" * 1-simdgroup (32 threads) 32x32x16 tile: 4x4 acc, 2.5 KB SRAM, ulong2 A loads, ZERO threadgroup_barrier! */\n"
"kernel void k_gemm_nt(\n"
"    device const bfloat *A [[buffer(0)]],\n"
"    device const bfloat *B [[buffer(1)]],\n"
"    device float *C [[buffer(2)]],\n"
"    constant uint3 &dims [[buffer(3)]],\n"
"    uint3 tgid [[threadgroup_position_in_grid]],\n"
"    uint tid [[thread_index_in_threadgroup]]) {\n"
"    constexpr uint BM = 32, BN = 32, BK = 16, SA_S = 24, SB_S = 20;\n"
"    threadgroup bfloat sa[BM * SA_S];\n"
"    threadgroup bfloat sb[BN * SB_S];\n"
"    uint M = dims.x, N = dims.y, K = dims.z;\n"
"    uint m0 = tgid.y * BM, n0 = tgid.x * BN;\n"
"    simdgroup_matrix<float, 8, 8> acc[4][4];\n"
"    for (int i = 0; i < 4; i++)\n"
"        for (int j = 0; j < 4; j++)\n"
"            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    uint ar0 = tid >> 1, ac = (tid & 1) << 3; /* 16 rows x 2 ulong2 = 32 threads, 2 steps */\n"
"    uint br0 = tid >> 2, bc = (tid & 3) << 2; /* 8 rows x 4 uint2 = 32 threads, 4 steps (8B safe for wbuf) */\n"
"    for (uint k0 = 0; k0 < K; k0 += BK) {\n"
"        for (uint step = 0; step < 2; step++) {\n"
"            uint r = ar0 + step * 16;\n"
"            *(threadgroup ulong2 *)(sa + r * SA_S + ac) =\n"
"                (m0 + r < M) ? *(device const ulong2 *)(A + (ulong)(m0 + r) * K + k0 + ac) : ulong2(0);\n"
"        }\n"
"        for (uint step = 0; step < 4; step++) {\n"
"            uint r = br0 + step * 8;\n"
"            *(threadgroup uint2 *)(sb + r * SB_S + bc) =\n"
"                *(device const uint2 *)(B + (ulong)(n0 + r) * K + k0 + bc);\n"
"        }\n"
"        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint ks = 0; ks < BK; ks += 8) {\n"
"            simdgroup_matrix<bfloat, 8, 8> ma[4], mb[4];\n"
"            for (int i = 0; i < 4; i++) simdgroup_load(ma[i], sa + (i * 8) * SA_S + ks, SA_S);\n"
"            for (int j = 0; j < 4; j++) simdgroup_load(mb[j], sb + (j * 8) * SB_S + ks, SB_S, ulong2(0), true);\n"
"            for (int i = 0; i < 4; i++)\n"
"                for (int j = 0; j < 4; j++)\n"
"                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);\n"
"        }\n"
"        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    for (int i = 0; i < 4; i++)\n"
"        for (int j = 0; j < 4; j++)\n"
"            if (m0 + i * 8 < M && n0 + j * 8 < N)\n"
"                simdgroup_store(acc[i][j], C + (ulong)(m0 + i * 8) * N + n0 + j * 8, N);\n"
"}\n"
"\n"
"/* 4. In-place QKV bias + YaRN RoPE + QK_SCALE in full FP32. 1 simdgroup/token (lane = pair 0..31). */\n"
"kernel void k_qkv_rope_f32(\n"
"    device float *qkv [[buffer(0)]],\n"
"    device const bfloat *bias [[buffer(1)]],\n"
"    device const int *pos [[buffer(2)]],\n"
"    device const float *rc [[buffer(3)]],\n"
"    device const float *rs [[buffer(4)]],\n"
"    constant uint &T [[buffer(5)]],\n"
"    uint tgid [[threadgroup_position_in_grid]],\n"
"    uint sid [[simdgroup_index_in_threadgroup]],\n"
"    uint lid [[thread_index_in_simdgroup]]) {\n"
"    uint t = tgid * 4 + sid;\n"
"    if (t >= T) return;\n"
"    int p = pos[t];\n"
"    float c = rc[(ulong)p * 32 + lid];\n"
"    float s = rs[(ulong)p * 32 + lid];\n"
"    device float *row = qkv + (ulong)t * QKVD_C;\n"
"    /* 14 Q heads + 2 K heads: bias + RoPE + QK_SCALE (FP32) */\n"
"    for (int h = 0; h < NH_C + NKV_C; h++) {\n"
"        uint o0 = h * HD_C + 2 * lid;\n"
"        float x1 = row[o0]     + float(bias[o0]);\n"
"        float x2 = row[o0 + 1] + float(bias[o0 + 1]);\n"
"        row[o0]     = (x1 * c - x2 * s) * QK_SCALE_C;\n"
"        row[o0 + 1] = (x2 * c + x1 * s) * QK_SCALE_C;\n"
"    }\n"
"    /* 2 V heads: bias only (FP32) */\n"
"    for (int h = 0; h < NKV_C; h++) {\n"
"        uint o0 = QD_C + KVD_C + h * HD_C + 2 * lid;\n"
"        row[o0]     += float(bias[o0]);\n"
"        row[o0 + 1] += float(bias[o0 + 1]);\n"
"    }\n"
"}\n"
"\n"
"/* 5. Flash-style Banded Bidirectional +-128 GQA 7:1 Attention with Sinks (Full FP32).\n"
" * Threadgroup = 8 queries x 1 KV group (7 simdgroups = 224 threads; 1 simdgroup/Q-head).\n"
" * 7x KV reuse in 8 KB threadgroup SRAM; exact FP32 online softmax seeded by log2 sink. */\n"
"kernel void k_attn_gqa_f32(\n"
"    device const float *qkv [[buffer(0)]],\n"
"    device const float *sinks [[buffer(1)]],\n"
"    device const int *sst [[buffer(2)]],\n"
"    device const int *sen [[buffer(3)]],\n"
"    device bfloat *ao [[buffer(4)]],\n"
"    constant uint &T [[buffer(5)]],\n"
"    uint3 tgid [[threadgroup_position_in_grid]],\n"
"    uint tid [[thread_index_in_threadgroup]],\n"
"    uint sid [[simdgroup_index_in_threadgroup]],\n"
"    uint lid [[thread_index_in_simdgroup]]) {\n"
"    constexpr int BQ = 8, BKV = 32;\n"
"    uint t0 = tgid.x * BQ;\n"
"    uint g = tgid.y;\n"
"    if (t0 >= T) return;\n"
"    uint h = g * HPG_C + sid;\n"
"    int m = int(min((uint)BQ, T - t0));\n"
"    int lo[BQ], hi[BQ];\n"
"    int kmin = int(T), kmax = -1;\n"
"    for (int r = 0; r < BQ; r++) {\n"
"        if (r < m) {\n"
"            int t = int(t0) + r;\n"
"            int j0 = max(sst[t], t - BAND_C);\n"
"            int j1 = min(sen[t] - 1, t + BAND_C);\n"
"            lo[r] = j0; hi[r] = j1;\n"
"            kmin = min(kmin, j0); kmax = max(kmax, j1);\n"
"        } else {\n"
"            lo[r] = 1; hi[r] = 0;\n"
"        }\n"
"    }\n"
"    threadgroup float kv_s[BKV * HD_C];         /* 8 KB shared across 7 heads */\n"
"    threadgroup float sp_s[HPG_C * BQ * BKV];   /* 7 KB (1 KB per simdgroup) */\n"
"    threadgroup float o_s[HPG_C * BQ * HD_C];   /* 14 KB -> total 29 KB */\n"
"\n"
"    threadgroup float *my_o = o_s  + sid * (BQ * HD_C);\n"
"    threadgroup float *my_s = sp_s + sid * (BQ * BKV);\n"
"    for (int idx = lid; idx < BQ * HD_C; idx += 32) my_o[idx] = 0.0f;\n"
"\n"
"    simdgroup_matrix<float, 8, 8> mq[8];\n"
"    device const float *qbase = qkv + (ulong)t0 * QKVD_C + h * HD_C;\n"
"    for (int d = 0; d < 8; d++)\n"
"        simdgroup_load(mq[d], qbase + d * 8, QKVD_C);\n"
"\n"
"    float m_row[BQ], l_row[BQ];\n"
"    float sink_val = sinks[h] * LN2_C;\n"
"    for (int r = 0; r < BQ; r++) { m_row[r] = sink_val; l_row[r] = 1.0f; }\n"
"\n"
"    uint k_off = QD_C + g * HD_C;\n"
"    uint v_off = QD_C + KVD_C + g * HD_C;\n"
"\n"
"    for (int j0 = kmin; j0 <= kmax; j0 += BKV) {\n"
"        /* Cooperative load K[j0..j0+31][64] (512 float4 across 224 threads) */\n"
"        for (uint idx = tid; idx < (BKV * HD_C) / 4; idx += 224) {\n"
"            uint kr = idx >> 4, kc = (idx & 15) << 2;\n"
"            int kj = j0 + int(kr);\n"
"            *(threadgroup float4 *)(kv_s + kr * HD_C + kc) =\n"
"                (kj <= kmax) ? *(device const float4 *)(qkv + (ulong)kj * QKVD_C + k_off + kc) : float4(0.0f);\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"        /* S[8][32] = Q[8][64] * K^T[64][32] (FP32) */\n"
"        simdgroup_matrix<float, 8, 8> ms[4];\n"
"        for (int nj = 0; nj < 4; nj++) ms[nj] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"        for (int d = 0; d < 8; d++) {\n"
"            for (int nj = 0; nj < 4; nj++) {\n"
"                simdgroup_matrix<float, 8, 8> mk;\n"
"                simdgroup_load(mk, kv_s + (nj * 8) * HD_C + d * 8, HD_C, ulong2(0), true);\n"
"                simdgroup_multiply_accumulate(ms[nj], mq[d], mk, ms[nj]);\n"
"            }\n"
"        }\n"
"        for (int nj = 0; nj < 4; nj++)\n"
"            simdgroup_store(ms[nj], my_s + nj * 8, BKV);\n"
"        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"        /* Exact FP32 online softmax per query row */\n"
"        int kj = j0 + int(lid);\n"
"        for (int r = 0; r < m; r++) {\n"
"            bool ok = (kj >= lo[r] && kj <= hi[r]);\n"
"            float val = ok ? my_s[r * BKV + lid] : -INFINITY;\n"
"            float rmax = simd_max(val);\n"
"            float m_new = max(m_row[r], rmax);\n"
"            float alpha = exp(m_row[r] - m_new);\n"
"            float p = ok ? exp(val - m_new) : 0.0f;\n"
"            float rsum = simd_sum(p);\n"
"            l_row[r] = l_row[r] * alpha + rsum;\n"
"            m_row[r] = m_new;\n"
"            my_s[r * BKV + lid] = p;\n"
"            if (alpha != 1.0f) {\n"
"                my_o[r * HD_C + lid]      *= alpha;\n"
"                my_o[r * HD_C + lid + 32] *= alpha;\n"
"            }\n"
"        }\n"
"        for (int r = m; r < BQ; r++) my_s[r * BKV + lid] = 0.0f;\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"        /* Cooperative load V[j0..j0+31][64] into kv_s */\n"
"        for (uint idx = tid; idx < (BKV * HD_C) / 4; idx += 224) {\n"
"            uint kr = idx >> 4, kc = (idx & 15) << 2;\n"
"            int kj2 = j0 + int(kr);\n"
"            *(threadgroup float4 *)(kv_s + kr * HD_C + kc) =\n"
"                (kj2 <= kmax) ? *(device const float4 *)(qkv + (ulong)kj2 * QKVD_C + v_off + kc) : float4(0.0f);\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"        /* O[8][64] += P[8][32] * V[32][64] (FP32) */\n"
"        simdgroup_matrix<float, 8, 8> mp[4];\n"
"        for (int ks = 0; ks < 4; ks++) simdgroup_load(mp[ks], my_s + ks * 8, BKV);\n"
"        for (int d = 0; d < 8; d++) {\n"
"            simdgroup_matrix<float, 8, 8> mo;\n"
"            simdgroup_load(mo, my_o + d * 8, HD_C);\n"
"            for (int ks = 0; ks < 4; ks++) {\n"
"                simdgroup_matrix<float, 8, 8> mv;\n"
"                simdgroup_load(mv, kv_s + (ks * 8) * HD_C + d * 8, HD_C);\n"
"                simdgroup_multiply_accumulate(mo, mp[ks], mv, mo);\n"
"            }\n"
"            simdgroup_store(mo, my_o + d * 8, HD_C);\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"\n"
"    /* Normalize and write bfloat ao[t0..t0+m-1][h*64..] */\n"
"    for (int r = 0; r < m; r++) {\n"
"        float inv = 1.0f / l_row[r];\n"
"        device bfloat *dst = ao + (ulong)(t0 + r) * QD_C + h * HD_C;\n"
"        dst[lid]      = bfloat(my_o[r * HD_C + lid]      * inv);\n"
"        dst[lid + 32] = bfloat(my_o[r * HD_C + lid + 32] * inv);\n"
"    }\n"
"}\n"
"\n"
"/* 6. Out bias + residual add into x + MLP RMSNorm -> tbh (bf16). */\n"
"kernel void k_out_res_norm(\n"
"    device float *x [[buffer(0)]],\n"
"    device const float *out_tmp [[buffer(1)]],\n"
"    device const bfloat *out_b [[buffer(2)]],\n"
"    device const bfloat *mlp_norm [[buffer(3)]],\n"
"    device bfloat *tbh [[buffer(4)]],\n"
"    constant uint &T [[buffer(5)]],\n"
"    uint tgid [[threadgroup_position_in_grid]],\n"
"    uint sid [[simdgroup_index_in_threadgroup]],\n"
"    uint lid [[thread_index_in_simdgroup]]) {\n"
"    uint t = tgid * 4 + sid;\n"
"    if (t >= T) return;\n"
"    device float *xr = x + (ulong)t * D_C;\n"
"    device const float *orow = out_tmp + (ulong)t * D_C;\n"
"    device bfloat *tr = tbh + (ulong)t * D_C;\n"
"    float v[20];\n"
"    float ss = 0.0f;\n"
"    for (int k = 0; k < 20; k++) {\n"
"        uint i = k * 32 + lid;\n"
"        float f = xr[i] + orow[i] + float(out_b[i]);\n"
"        v[k] = f;\n"
"        xr[i] = f;\n"
"        ss += f * f;\n"
"    }\n"
"    float r = rsqrt(simd_sum(ss) / float(D_C) + RMS_EPS_C);\n"
"    for (int k = 0; k < 20; k++) {\n"
"        uint i = k * 32 + lid;\n"
"        tr[i] = bfloat(v[k] * r * float(mlp_norm[i]));\n"
"    }\n"
"}\n"
"\n"
"/* 7. Router bias + Top-4 softmax (+ optional CASE contribution-aware expert skipping). */\n"
"kernel void k_router_topk(\n"
"    device const float *logits [[buffer(0)]],\n"
"    device const bfloat *gate_b [[buffer(1)]],\n"
"    device int *eidx [[buffer(2)]],\n"
"    device float *gates [[buffer(3)]],\n"
"    constant uint &T [[buffer(4)]],\n"
"    constant float &skip_beta [[buffer(5)]],\n"
"    device const float *enorm [[buffer(6)]],\n"
"    uint tgid [[threadgroup_position_in_grid]],\n"
"    uint sid [[simdgroup_index_in_threadgroup]],\n"
"    uint lid [[thread_index_in_simdgroup]]) {\n"
"    uint t = tgid * 4 + sid;\n"
"    if (t >= T) return;\n"
"    device const float *lr = logits + (ulong)t * NE_C;\n"
"    float v[4];\n"
"    int idx[4];\n"
"    for (int k = 0; k < 4; k++) {\n"
"        int e = k * 32 + int(lid);\n"
"        v[k] = lr[e] + float(gate_b[e]);\n"
"        idx[k] = e;\n"
"    }\n"
"    int best_e[TOPK_C];\n"
"    float best_v[TOPK_C];\n"
"    for (int s = 0; s < TOPK_C; s++) {\n"
"        float lv = -1e30f; int le = NE_C;\n"
"        for (int k = 0; k < 4; k++) {\n"
"            if (v[k] > lv || (v[k] == lv && idx[k] < le)) { lv = v[k]; le = idx[k]; }\n"
"        }\n"
"        float gmax = simd_max(lv);\n"
"        int cand = (lv == gmax) ? le : NE_C;\n"
"        int win = simd_min(cand);\n"
"        best_e[s] = win; best_v[s] = gmax;\n"
"        for (int k = 0; k < 4; k++) if (idx[k] == win) v[k] = -1e30f;\n"
"    }\n"
"    if (lid == 0) {\n"
"        float mx = best_v[0], den = 0.0f;\n"
"        for (int s = 0; s < TOPK_C; s++) { best_v[s] = exp(best_v[s] - mx); den += best_v[s]; }\n"
"        for (int s = 0; s < TOPK_C; s++) best_v[s] /= den;\n"
"        if (skip_beta > 0.0f) {\n"
"            float thr = skip_beta * best_v[0], kden = 0.0f;\n"
"            int keep = TOPK_C;\n"
"            for (int s = 0; s < TOPK_C; s++) {\n"
"                if (s > 0 && best_v[s] < thr) { keep = s; break; }\n"
"                kden += best_v[s];\n"
"            }\n"
"            for (int s = keep; s < TOPK_C; s++) { best_e[s] = -1; best_v[s] = 0.0f; }\n"
"            for (int s = 0; s < keep; s++) best_v[s] /= kden;\n"
"        } else if (skip_beta < 0.0f) {\n"
"            /* CASE (arXiv:2612.18209): contribution-aware skipping by gate * ||W_down[e]||_rms */\n"
"            float cbeta = -skip_beta;\n"
"            float contrib[TOPK_C];\n"
"            float cmax = 0.0f; int top_s = 0;\n"
"            for (int s = 0; s < TOPK_C; s++) {\n"
"                contrib[s] = best_v[s] * enorm[best_e[s]];\n"
"                if (contrib[s] > cmax) { cmax = contrib[s]; top_s = s; }\n"
"            }\n"
"            float thr = cbeta * cmax, kden = 0.0f;\n"
"            for (int s = 0; s < TOPK_C; s++) {\n"
"                if (s != top_s && contrib[s] < thr) { best_e[s] = -1; best_v[s] = 0.0f; }\n"
"                else kden += best_v[s];\n"
"            }\n"
"            if (kden > 0.0f) for (int s = 0; s < TOPK_C; s++) best_v[s] /= kden;\n"
"        }\n"
"        for (int s = 0; s < TOPK_C; s++) {\n"
"            eidx[(ulong)t * TOPK_C + s] = best_e[s];\n"
"            gates[(ulong)t * TOPK_C + s] = best_v[s];\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"/* 8. On-GPU MoE routing: zero -> hist -> scan -> scatter */\n"
"kernel void k_moe_zero(device uint *counts [[buffer(0)]], uint tid [[thread_position_in_grid]]) {\n"
"    if (tid < NE_C) counts[tid] = 0;\n"
"}\n"
"\n"
"kernel void k_moe_hist(\n"
"    device const int *eidx [[buffer(0)]],\n"
"    device atomic_uint *counts [[buffer(1)]],\n"
"    device float *moe [[buffer(2)]],\n"
"    constant uint &P [[buffer(3)]],\n"
"    uint tid [[thread_index_in_threadgroup]],\n"
"    uint tgid [[threadgroup_position_in_grid]],\n"
"    uint ntg [[threadgroups_per_grid]]) {\n"
"    threadgroup atomic_uint sh[NE_C];\n"
"    if (tid < NE_C) atomic_store_explicit(&sh[tid], 0, memory_order_relaxed);\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    uint stride = ntg * 256;\n"
"    for (uint p = tgid * 256 + tid; p < P; p += stride) {\n"
"        int e = eidx[p];\n"
"        if (e >= 0) atomic_fetch_add_explicit(&sh[e], 1, memory_order_relaxed);\n"
"        else {\n"
"            device float *o = moe + (ulong)p * D_C;\n"
"            for (int j = 0; j < D_C; j++) o[j] = 0.0f;\n"
"        }\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid < NE_C) {\n"
"        uint c = atomic_load_explicit(&sh[tid], memory_order_relaxed);\n"
"        if (c) atomic_fetch_add_explicit(&counts[tid], c, memory_order_relaxed);\n"
"    }\n"
"}\n"
"\n"
"kernel void k_moe_scan(\n"
"    device const uint *counts [[buffer(0)]],\n"
"    device uint *seg [[buffer(1)]],\n"
"    device uint *cursor [[buffer(2)]],\n"
"    device uint4 *tiles [[buffer(3)]],\n"
"    device int *perm [[buffer(4)]],\n"
"    device IndArgs *ind_w1 [[buffer(5)]],\n"
"    device IndArgs *ind_w2 [[buffer(6)]],\n"
"    constant uint &W [[buffer(7)]],\n"
"    uint tid [[thread_index_in_threadgroup]]) {\n"
"    threadgroup uint sp[NE_C], st[NE_C];\n"
"    uint c = counts[tid];\n"
"    uint pc = (c + BM_MOE_C - 1) / BM_MOE_C * BM_MOE_C;\n"
"    uint nt = pc / BM_MOE_C;\n"
"    sp[tid] = pc; st[tid] = nt;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid == 0) {\n"
"        uint a = 0, b = 0;\n"
"        for (int i = 0; i < NE_C; i++) {\n"
"            uint x = sp[i], y = st[i];\n"
"            sp[i] = a; st[i] = b; a += x; b += y;\n"
"        }\n"
"        seg[NE_C] = a;\n"
"        ind_w1->x = (W + 15) / 16; ind_w1->y = b; ind_w1->z = 1;\n"
"        ind_w2->x = D_C / 32;      ind_w2->y = b; ind_w2->z = 1;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    uint off = sp[tid], t0 = st[tid];\n"
"    seg[tid] = off; cursor[tid] = off;\n"
"    for (uint j = 0; j < nt; j++)\n"
"        tiles[t0 + j] = uint4(tid, off + j * BM_MOE_C, off + c, 0);\n"
"    for (uint i = off + c; i < off + pc; i++) perm[i] = -1;\n"
"}\n"
"\n"
"kernel void k_moe_scatter(\n"
"    device const int *eidx [[buffer(0)]],\n"
"    device atomic_uint *cursor [[buffer(1)]],\n"
"    device int *perm [[buffer(2)]],\n"
"    constant uint &P [[buffer(3)]],\n"
"    uint tid [[thread_index_in_threadgroup]],\n"
"    uint tgid [[threadgroup_position_in_grid]]) {\n"
"    uint p = tgid * 256 + tid;\n"
"    if (p >= P) return;\n"
"    int e = eidx[p];\n"
"    if (e >= 0) {\n"
"        uint pos = atomic_fetch_add_explicit(&cursor[e], 1, memory_order_relaxed);\n"
"        perm[pos] = int(p);\n"
"    }\n"
"}\n"
"\n"
"/* 9. Fused Grouped MoE W1 + bias + clamped SwiGLU -> H[sorted_rows][W] (bf16).\n"
" * 1-simdgroup (32 threads), BM=32, BN=16 (16 glu + 16 lin = 32 cols), BK=16.\n"
" * 2.8 KB SRAM, ulong2 A loads (2 steps), ZERO threadgroup_barrier! */\n"
"kernel void k_moe_w1_swiglu(\n"
"    device const bfloat *tbh [[buffer(0)]],\n"
"    device const bfloat *w1 [[buffer(1)]],\n"
"    device const bfloat *b1 [[buffer(2)]],\n"
"    device const uint4 *tiles [[buffer(3)]],\n"
"    device const int *perm [[buffer(4)]],\n"
"    device bfloat *H [[buffer(5)]],\n"
"    constant uint &W [[buffer(6)]],\n"
"    uint3 tgid [[threadgroup_position_in_grid]],\n"
"    uint tid [[thread_index_in_threadgroup]]) {\n"
"    constexpr uint BM = 32, BN = 16, BK = 16, SA_S = 24, SB_S = 20;\n"
"    uint4 tile = tiles[tgid.y];\n"
"    uint e = tile.x, row0 = tile.y, row_end = tile.z;\n"
"    uint n0 = tgid.x * BN;\n"
"    uint W2 = 2 * W;\n"
"    threadgroup union {\n"
"        struct { bfloat sa[BM * SA_S]; bfloat sbg[BK * SB_S]; bfloat sbl[BK * SB_S]; } m;\n"
"        struct { float sg[8 * BN]; float sl[8 * BN]; } e;\n"
"    } smem;\n"
"    threadgroup int row_tok[BM];\n"
"    {\n"
"        uint r = row0 + tid;\n"
"        int p = (r < row_end) ? perm[r] : -1;\n"
"        row_tok[tid] = (p >= 0) ? (p / TOPK_C) : -1;\n"
"    }\n"
"    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"    simdgroup_matrix<float, 8, 8> acc_g[4][2], acc_l[4][2];\n"
"    for (int i = 0; i < 4; i++)\n"
"        for (int j = 0; j < 2; j++) {\n"
"            acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"            acc_l[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"        }\n"
"    device const bfloat *we = w1 + (ulong)e * D_C * W2;\n"
"    uint ar0 = tid >> 1, ac = (tid & 1) << 3; /* 16 rows x 2 ulong2 = 32 threads, 2 steps */\n"
"    uint br0 = tid >> 2, bc = (tid & 3) << 2; /* 8 rows x 4 uint2 = 32 threads, 2 steps */\n"
"    int tok0 = row_tok[ar0], tok1 = row_tok[ar0 + 16];\n"
"    bool c_ok = (n0 + bc < W);\n"
"    for (uint k0 = 0; k0 < (uint)D_C; k0 += BK) {\n"
"        *(threadgroup ulong2 *)(smem.m.sa + ar0 * SA_S + ac) =\n"
"            (tok0 >= 0) ? *(device const ulong2 *)(tbh + (ulong)tok0 * D_C + k0 + ac) : ulong2(0);\n"
"        *(threadgroup ulong2 *)(smem.m.sa + (ar0 + 16) * SA_S + ac) =\n"
"            (tok1 >= 0) ? *(device const ulong2 *)(tbh + (ulong)tok1 * D_C + k0 + ac) : ulong2(0);\n"
"        for (uint step = 0; step < 2; step++) {\n"
"            uint br = br0 + step * 8;\n"
"            uint kr = k0 + br;\n"
"            *(threadgroup uint2 *)(smem.m.sbg + br * SB_S + bc) =\n"
"                c_ok ? *(device const uint2 *)(we + (ulong)kr * W2 + n0 + bc) : uint2(0);\n"
"            *(threadgroup uint2 *)(smem.m.sbl + br * SB_S + bc) =\n"
"                c_ok ? *(device const uint2 *)(we + (ulong)kr * W2 + W + n0 + bc) : uint2(0);\n"
"        }\n"
"        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint ks = 0; ks < BK; ks += 8) {\n"
"            simdgroup_matrix<bfloat, 8, 8> ma[4], mbg[2], mbl[2];\n"
"            for (int i = 0; i < 4; i++) simdgroup_load(ma[i], smem.m.sa + (i * 8) * SA_S + ks, SA_S);\n"
"            for (int j = 0; j < 2; j++) {\n"
"                simdgroup_load(mbg[j], smem.m.sbg + ks * SB_S + j * 8, SB_S);\n"
"                simdgroup_load(mbl[j], smem.m.sbl + ks * SB_S + j * 8, SB_S);\n"
"            }\n"
"            for (int i = 0; i < 4; i++)\n"
"                for (int j = 0; j < 2; j++) {\n"
"                    simdgroup_multiply_accumulate(acc_g[i][j], ma[i], mbg[j], acc_g[i][j]);\n"
"                    simdgroup_multiply_accumulate(acc_l[i][j], ma[i], mbl[j], acc_l[i][j]);\n"
"                }\n"
"        }\n"
"        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    /* Streamed epilogue: 8 rows x 16 cols per step (1 KB union SRAM), fused bias + SwiGLU */\n"
"    device const bfloat *be = b1 + (ulong)e * W2;\n"
"    for (int st = 0; st < 4; st++) {\n"
"        for (int j = 0; j < 2; j++) {\n"
"            simdgroup_store(acc_g[st][j], smem.e.sg + j * 8, BN);\n"
"            simdgroup_store(acc_l[st][j], smem.e.sl + j * 8, BN);\n"
"        }\n"
"        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint idx = tid; idx < 8 * BN; idx += 32) {\n"
"            uint r = st * 8 + (idx >> 4), col = idx & 15;\n"
"            if (n0 + col < W) {\n"
"                bfloat outv = bfloat(0);\n"
"                if (row0 + r < row_end) {\n"
"                    float g = min(smem.e.sg[idx] + float(be[n0 + col]), SWIGLU_LIMIT_C);\n"
"                    float l = clamp(smem.e.sl[idx] + float(be[W + n0 + col]), -SWIGLU_LIMIT_C, SWIGLU_LIMIT_C);\n"
"                    outv = bfloat((g / (1.0f + exp(-SWIGLU_ALPHA_C * g))) * (l + 1.0f));\n"
"                }\n"
"                H[(ulong)(row0 + r) * W + n0 + col] = outv;\n"
"            }\n"
"        }\n"
"        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"}\n"
"\n"
"/* 10. Fused Grouped MoE W2 + bias + gate scatter -> moe[p][640] (fp32).\n"
" * 1-simdgroup (32 threads), BM=32, BN=32, BK=16: 4x4 acc, 2.7 KB SRAM, ulong2 H loads! */\n"
"kernel void k_moe_w2_scatter(\n"
"    device const bfloat *H [[buffer(0)]],\n"
"    device const bfloat *w2 [[buffer(1)]],\n"
"    device const bfloat *b2 [[buffer(2)]],\n"
"    device const uint4 *tiles [[buffer(3)]],\n"
"    device const int *perm [[buffer(4)]],\n"
"    device const float *gates [[buffer(5)]],\n"
"    device float *moe [[buffer(6)]],\n"
"    constant uint &W [[buffer(7)]],\n"
"    uint3 tgid [[threadgroup_position_in_grid]],\n"
"    uint tid [[thread_index_in_threadgroup]]) {\n"
"    constexpr uint BM = 32, BN = 32, BK = 16, SA_S = 24, SB_S = 36;\n"
"    uint4 tile = tiles[tgid.y];\n"
"    uint e = tile.x, row0 = tile.y, row_end = tile.z;\n"
"    uint n0 = tgid.x * BN;\n"
"    threadgroup union {\n"
"        struct { bfloat sa[BM * SA_S]; bfloat sb[BK * SB_S]; } m;\n"
"        float sc[8 * BN];\n"
"    } smem;\n"
"    simdgroup_matrix<float, 8, 8> acc[4][4];\n"
"    for (int i = 0; i < 4; i++)\n"
"        for (int j = 0; j < 4; j++)\n"
"            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    device const bfloat *we = w2 + (ulong)e * W * D_C;\n"
"    uint ar0 = tid >> 1, ac = (tid & 1) << 3; /* 16 rows x 2 ulong2 = 32 threads, 2 steps */\n"
"    uint br0 = tid >> 3, bc = (tid & 7) << 2; /* 4 rows x 8 uint2 = 32 threads, 4 steps */\n"
"    for (uint k0 = 0; k0 < W; k0 += BK) {\n"
"        *(threadgroup ulong2 *)(smem.m.sa + ar0 * SA_S + ac) =\n"
"            *(device const ulong2 *)(H + (ulong)(row0 + ar0) * W + k0 + ac);\n"
"        *(threadgroup ulong2 *)(smem.m.sa + (ar0 + 16) * SA_S + ac) =\n"
"            *(device const ulong2 *)(H + (ulong)(row0 + ar0 + 16) * W + k0 + ac);\n"
"        for (uint step = 0; step < 4; step++) {\n"
"            uint rb = br0 + step * 4;\n"
"            *(threadgroup uint2 *)(smem.m.sb + rb * SB_S + bc) =\n"
"                *(device const uint2 *)(we + (ulong)(k0 + rb) * D_C + n0 + bc);\n"
"        }\n"
"        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint ks = 0; ks < BK; ks += 8) {\n"
"            simdgroup_matrix<bfloat, 8, 8> ma[4], mb[4];\n"
"            for (int i = 0; i < 4; i++) simdgroup_load(ma[i], smem.m.sa + (i * 8) * SA_S + ks, SA_S);\n"
"            for (int j = 0; j < 4; j++) simdgroup_load(mb[j], smem.m.sb + ks * SB_S + j * 8, SB_S);\n"
"            for (int i = 0; i < 4; i++)\n"
"                for (int j = 0; j < 4; j++)\n"
"                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);\n"
"        }\n"
"        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    /* Streamed epilogue: 8 rows x 32 cols per step (1 KB union SRAM), fused bias + gate scatter */\n"
"    device const bfloat *be = b2 + (ulong)e * D_C;\n"
"    for (int st = 0; st < 4; st++) {\n"
"        for (int j = 0; j < 4; j++)\n"
"            simdgroup_store(acc[st][j], smem.sc + j * 8, BN);\n"
"        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint idx = tid; idx < 8 * BN; idx += 32) {\n"
"            uint r = st * 8 + (idx >> 5), col = idx & 31;\n"
"            if (row0 + r < row_end) {\n"
"                int p = perm[row0 + r];\n"
"                if (p >= 0)\n"
"                    moe[(ulong)p * D_C + n0 + col] = (smem.sc[idx] + float(be[n0 + col])) * gates[p];\n"
"            }\n"
"        }\n"
"        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"}\n"
"\n"
"/* 11. Final layer MoE-reduce + Final RMSNorm + Unembedding (640->33) + log-softmax. */\n"
"kernel void k_final_head(\n"
"    device float *x [[buffer(0)]],\n"
"    device const float *moe [[buffer(1)]],\n"
"    device const bfloat *fnorm [[buffer(2)]],\n"
"    device const bfloat *unemb [[buffer(3)]],\n"
"    device float *lp [[buffer(4)]],\n"
"    constant uint &T [[buffer(5)]],\n"
"    uint tgid [[threadgroup_position_in_grid]],\n"
"    uint sid [[simdgroup_index_in_threadgroup]],\n"
"    uint lid [[thread_index_in_simdgroup]]) {\n"
"    uint t = tgid * 4 + sid;\n"
"    if (t >= T) return;\n"
"    device float *xr = x + (ulong)t * D_C;\n"
"    device const float *mr = moe + (ulong)t * TOPK_C * D_C;\n"
"    float v[20];\n"
"    float ss = 0.0f;\n"
"    for (int k = 0; k < 20; k++) {\n"
"        uint i = k * 32 + lid;\n"
"        float f = xr[i] + mr[i] + mr[D_C + i] + mr[2 * D_C + i] + mr[3 * D_C + i];\n"
"        v[k] = f;\n"
"        ss += f * f;\n"
"    }\n"
"    float r = rsqrt(simd_sum(ss) / float(D_C) + RMS_EPS_C);\n"
"    float th[20];\n"
"    for (int k = 0; k < 20; k++) {\n"
"        uint i = k * 32 + lid;\n"
"        th[k] = float(bfloat(v[k] * r * float(fnorm[i])));\n"
"    }\n"
"    float logits[NC_C];\n"
"    float mx = -1e30f;\n"
"    for (int c = 0; c < NC_C; c++) {\n"
"        device const bfloat *ur = unemb + (ulong)c * D_C;\n"
"        float dot = 0.0f;\n"
"        for (int k = 0; k < 20; k++) dot += th[k] * float(ur[k * 32 + lid]);\n"
"        float s = simd_sum(dot);\n"
"        logits[c] = s;\n"
"        mx = max(mx, s);\n"
"    }\n"
"    if (lid == 0) {\n"
"        float den = 0.0f;\n"
"        for (int c = 0; c < NC_C; c++) den += exp(logits[c] - mx);\n"
"        float lden = log(den) + mx;\n"
"        device float *dst = lp + (ulong)t * NC_C;\n"
"        for (int c = 0; c < NC_C; c++) dst[c] = logits[c] - lden;\n"
"    }\n"
"}\n";

typedef struct {
    size_t attn_norm, qkv_w, qkv_b, sinks;
    size_t attn_out_w, attn_out_b, mlp_norm, gate_w, gate_b;
    size_t w1, b1, w2, b2;
    id<MTLBuffer> tw1, tb1, tw2;   /* only used when --trim */
} MLayer;

static struct {
    int ready, cap, ff, trimmed;
    char dev_name[128];
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> p_embed_norm, p_moe_reduce_norm, p_gemm_nt;
    id<MTLComputePipelineState> p_qkv_rope_f32, p_attn_gqa_f32, p_out_res_norm;
    id<MTLComputePipelineState> p_router_topk, p_moe_zero, p_moe_hist, p_moe_scan;
    id<MTLComputePipelineState> p_moe_scatter, p_moe_w1_swiglu, p_moe_w2_scatter, p_final_head;

    id<MTLBuffer> wbuf;
    size_t off_emb, off_fnorm, off_unemb;
    MLayer L[NL];

    /* Double-buffered I/O slots */
    id<MTLBuffer> ids[2], pos[2], sst[2], sen[2], lp[2];
    id<MTLCommandBuffer> cb[2];

    /* RoPE tables + private activations / MoE workspace */
    id<MTLBuffer> rc, rs, enorm;
    int enorm_ready;
    id<MTLBuffer> x, tbh, qkv, ao, tmp, eidx, gates, moe;
    id<MTLBuffer> counts, seg, cursor, tiles, perm, H, ind_w1, ind_w2;

    double total_gpu_ms;
    double ph_ms[12];
    int profile;
    size_t total_toks;
    int n_fwd;
} MG;

static id<MTLComputePipelineState> make_pso(id<MTLLibrary> lib, const char *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) { fprintf(stderr, "pf-metal: missing kernel %s\n", name); return nil; }
    id<MTLComputePipelineState> pso = [MG.dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { fprintf(stderr, "pf-metal: PSO %s error: %s\n", name, err.localizedDescription.UTF8String); return nil; }
    return pso;
}

int metal_init(const MetalWeights *w, int cap, int max_rope, const float *rc, const float *rs) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 0;
        if (![dev supportsFamily:MTLGPUFamilyApple9]) return 0; /* requires native bfloat */

        MG.dev = dev;
        strncpy(MG.dev_name, dev.name.UTF8String, sizeof(MG.dev_name) - 1);
        MG.queue = [dev newCommandQueue];
        if (!MG.queue) return 0;

        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion3_1;
        if (@available(macOS 15.0, *)) opts.mathMode = MTLMathModeSafe;
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:PF_MSL_SOURCE]
                                               options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "pf-metal: shader compile failed: %s\n", err.localizedDescription.UTF8String);
            return 0;
        }

#define PSO(field, nm) if (!(MG.field = make_pso(lib, nm))) return 0
        PSO(p_embed_norm,      "k_embed_norm");
        PSO(p_moe_reduce_norm, "k_moe_reduce_norm");
        PSO(p_gemm_nt,         "k_gemm_nt");
        PSO(p_qkv_rope_f32,    "k_qkv_rope_f32");
        PSO(p_attn_gqa_f32,    "k_attn_gqa_f32");
        PSO(p_out_res_norm,    "k_out_res_norm");
        PSO(p_router_topk,     "k_router_topk");
        PSO(p_moe_zero,        "k_moe_zero");
        PSO(p_moe_hist,        "k_moe_hist");
        PSO(p_moe_scan,        "k_moe_scan");
        PSO(p_moe_scatter,     "k_moe_scatter");
        PSO(p_moe_w1_swiglu,   "k_moe_w1_swiglu");
        PSO(p_moe_w2_scatter,  "k_moe_w2_scatter");
        PSO(p_final_head,      "k_final_head");
#undef PSO

        /* Zero-copy wrap of mmap'd model.safetensors */
        size_t pg = (size_t)getpagesize();
        size_t aligned_st = (w->st_size + pg - 1) & ~(pg - 1);
        MG.wbuf = [dev newBufferWithBytesNoCopy:w->st_base length:aligned_st
                                        options:MTLResourceStorageModeShared deallocator:nil];
        if (!MG.wbuf) {
            fprintf(stderr, "pf-metal: newBufferWithBytesNoCopy failed\n");
            return 0;
        }
        const uint8_t *base = (const uint8_t *)w->st_base;
#define OFF(ptr) ((size_t)((const uint8_t *)(ptr) - base))
        MG.off_emb   = OFF(w->emb);
        MG.off_fnorm = OFF(w->fnorm);
        MG.off_unemb = OFF(w->unemb);
        MG.ff = w->ff;
        MG.trimmed = w->trimmed;
        for (int l = 0; l < NL; l++) {
            MG.L[l].attn_norm  = OFF(w->L[l].attn_norm);
            MG.L[l].qkv_w      = OFF(w->L[l].qkv_w);
            MG.L[l].qkv_b      = OFF(w->L[l].qkv_b);
            MG.L[l].sinks      = OFF(w->L[l].sinks);
            MG.L[l].attn_out_w = OFF(w->L[l].attn_out_w);
            MG.L[l].attn_out_b = OFF(w->L[l].attn_out_b);
            MG.L[l].mlp_norm   = OFF(w->L[l].mlp_norm);
            MG.L[l].gate_w     = OFF(w->L[l].gate_w);
            MG.L[l].gate_b     = OFF(w->L[l].gate_b);
            MG.L[l].b2         = OFF(w->L[l].b2);
            if (w->trimmed) {
                MG.L[l].tw1 = [dev newBufferWithBytes:w->L[l].w1 length:(size_t)NE * D * 2 * (size_t)w->ff * 2 options:MTLResourceStorageModeShared];
                MG.L[l].tb1 = [dev newBufferWithBytes:w->L[l].b1 length:(size_t)NE * 2 * (size_t)w->ff * 2 options:MTLResourceStorageModeShared];
                MG.L[l].tw2 = [dev newBufferWithBytes:w->L[l].w2 length:(size_t)NE * (size_t)w->ff * D * 2 options:MTLResourceStorageModeShared];
            } else {
                MG.L[l].w1 = OFF(w->L[l].w1);
                MG.L[l].b1 = OFF(w->L[l].b1);
                MG.L[l].w2 = OFF(w->L[l].w2);
            }
        }
#undef OFF

        MG.cap = cap;
        size_t cap_pad = (size_t)cap + 64;  /* safe slack for 64x64 / 8x8 simdgroup loads/stores */
        size_t max_tiles = ((size_t)cap * TOPK + (size_t)NE * (BM_MOE - 1)) / BM_MOE + 1;
        size_t max_rows = max_tiles * BM_MOE;

        MTLResourceOptions sh = MTLResourceStorageModeShared;
        MTLResourceOptions pr = MTLResourceStorageModePrivate;
        for (int s = 0; s < 2; s++) {
            MG.ids[s] = [dev newBufferWithLength:cap_pad * 4 options:sh];
            MG.pos[s] = [dev newBufferWithLength:cap_pad * 4 options:sh];
            MG.sst[s] = [dev newBufferWithLength:cap_pad * 4 options:sh];
            MG.sen[s] = [dev newBufferWithLength:cap_pad * 4 options:sh];
            MG.lp[s]  = [dev newBufferWithLength:cap_pad * NC * 4 options:sh];
        }
        MG.rc = [dev newBufferWithBytes:rc length:(size_t)max_rope * (HD / 2) * 4 options:sh];
        MG.rs = [dev newBufferWithBytes:rs length:(size_t)max_rope * (HD / 2) * 4 options:sh];
        MG.enorm = [dev newBufferWithLength:(size_t)NL * NE * 4 options:sh];
        {
            float *en = (float *)MG.enorm.contents;
            for (int i = 0; i < NL * NE; i++) en[i] = 1.0f;
            MG.enorm_ready = 0;
        }

        MG.x     = [dev newBufferWithLength:cap_pad * D * 4 options:pr];
        MG.tbh   = [dev newBufferWithLength:cap_pad * D * 2 options:pr];
        MG.qkv   = [dev newBufferWithLength:cap_pad * QKVD * 4 options:pr];
        MG.ao    = [dev newBufferWithLength:cap_pad * QD * 2 options:pr];
        MG.tmp   = [dev newBufferWithLength:cap_pad * D * 4 options:pr];
        MG.eidx  = [dev newBufferWithLength:cap_pad * TOPK * 4 options:pr];
        MG.gates = [dev newBufferWithLength:cap_pad * TOPK * 4 options:pr];
        MG.moe   = [dev newBufferWithLength:cap_pad * TOPK * D * 4 options:pr];

        MG.counts = [dev newBufferWithLength:NE * 4 options:pr];
        MG.seg    = [dev newBufferWithLength:(NE + 1) * 4 options:pr];
        MG.cursor = [dev newBufferWithLength:NE * 4 options:pr];
        MG.tiles  = [dev newBufferWithLength:max_tiles * 16 options:pr];
        MG.perm   = [dev newBufferWithLength:max_rows * 4 options:pr];
        MG.H      = [dev newBufferWithLength:max_rows * (size_t)w->ff * 2 options:pr];
        MG.ind_w1 = [dev newBufferWithLength:16 options:pr];
        MG.ind_w2 = [dev newBufferWithLength:16 options:pr];

        MG.profile = (getenv("PF_METAL_PROFILE") && strcmp(getenv("PF_METAL_PROFILE"), "0") != 0);
        MG.ready = 1;
        return 1;
    }
}

void metal_submit(int slot, const int32_t *ids, const int *pos, const int *sst, const int *sen,
                  int T, float skip_beta) {
    @autoreleasepool {
        memcpy(MG.ids[slot].contents, ids, (size_t)T * 4);
        memcpy(MG.pos[slot].contents, pos, (size_t)T * 4);
        memcpy(MG.sst[slot].contents, sst, (size_t)T * 4);
        memcpy(MG.sen[slot].contents, sen, (size_t)T * 4);

        id<MTLCommandBuffer> cb = [MG.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

#define PROF_MARK(idx) do { \
    if (MG.profile) { \
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted]; \
        if (cb.GPUEndTime > cb.GPUStartTime) MG.ph_ms[idx] += (cb.GPUEndTime - cb.GPUStartTime) * 1e3; \
        cb = [MG.queue commandBuffer]; enc = [cb computeCommandEncoder]; \
    } \
} while (0)

        uint32_t uT = (uint32_t)T;
        uint32_t uP = (uint32_t)(T * TOPK);
        uint32_t uW = (uint32_t)MG.ff;
        MTLSize tg_tok = MTLSizeMake((uT + 3) / 4, 1, 1);
        MTLSize th128  = MTLSizeMake(128, 1, 1);
        MTLSize th32   = MTLSizeMake(32, 1, 1);

        for (int l = 0; l < NL; l++) {
            const MLayer *L = &MG.L[l];
            /* 1. Embed (layer 0) or MoE-reduce (layer > 0) + attn RMSNorm */
            if (l == 0) {
                [enc setComputePipelineState:MG.p_embed_norm];
                [enc setBuffer:MG.ids[slot] offset:0 atIndex:0];
                [enc setBuffer:MG.wbuf offset:MG.off_emb atIndex:1];
                [enc setBuffer:MG.wbuf offset:L->attn_norm atIndex:2];
                [enc setBuffer:MG.x offset:0 atIndex:3];
                [enc setBuffer:MG.tbh offset:0 atIndex:4];
                [enc setBytes:&uT length:4 atIndex:5];
                [enc dispatchThreadgroups:tg_tok threadsPerThreadgroup:th128];
            } else {
                [enc setComputePipelineState:MG.p_moe_reduce_norm];
                [enc setBuffer:MG.x offset:0 atIndex:0];
                [enc setBuffer:MG.moe offset:0 atIndex:1];
                [enc setBuffer:MG.wbuf offset:L->attn_norm atIndex:2];
                [enc setBuffer:MG.tbh offset:0 atIndex:3];
                [enc setBytes:&uT length:4 atIndex:4];
                [enc dispatchThreadgroups:tg_tok threadsPerThreadgroup:th128];
            }
            PROF_MARK(0);

            /* 2. QKV GEMM: [T][640] x [1152][640]^T -> qkv[T][1152] */
            {
                uint32_t dims[3] = {uT, QKVD, D};
                [enc setComputePipelineState:MG.p_gemm_nt];
                [enc setBuffer:MG.tbh offset:0 atIndex:0];
                [enc setBuffer:MG.wbuf offset:L->qkv_w atIndex:1];
                [enc setBuffer:MG.qkv offset:0 atIndex:2];
                [enc setBytes:dims length:12 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((QKVD + 31) / 32, (uT + 31) / 32, 1)
                    threadsPerThreadgroup:th32];
            }
            PROF_MARK(1);

            /* 3. In-place QKV bias + RoPE + QK_SCALE (FP32) */
            [enc setComputePipelineState:MG.p_qkv_rope_f32];
            [enc setBuffer:MG.qkv offset:0 atIndex:0];
            [enc setBuffer:MG.wbuf offset:L->qkv_b atIndex:1];
            [enc setBuffer:MG.pos[slot] offset:0 atIndex:2];
            [enc setBuffer:MG.rc offset:0 atIndex:3];
            [enc setBuffer:MG.rs offset:0 atIndex:4];
            [enc setBytes:&uT length:4 atIndex:5];
            [enc dispatchThreadgroups:tg_tok threadsPerThreadgroup:th128];
            PROF_MARK(2);

            /* 4. Banded bidirectional GQA 7:1 attention (Full FP32 -> bf16 ao) */
            [enc setComputePipelineState:MG.p_attn_gqa_f32];
            [enc setBuffer:MG.qkv offset:0 atIndex:0];
            [enc setBuffer:MG.wbuf offset:L->sinks atIndex:1];
            [enc setBuffer:MG.sst[slot] offset:0 atIndex:2];
            [enc setBuffer:MG.sen[slot] offset:0 atIndex:3];
            [enc setBuffer:MG.ao offset:0 atIndex:4];
            [enc setBytes:&uT length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((uT + 7) / 8, NKV, 1)
                threadsPerThreadgroup:MTLSizeMake(224, 1, 1)];
            PROF_MARK(3);

            /* 5. Out proj GEMM: [T][896] x [640][896]^T -> tmp[T][640] */
            {
                uint32_t dims[3] = {uT, D, QD};
                [enc setComputePipelineState:MG.p_gemm_nt];
                [enc setBuffer:MG.ao offset:0 atIndex:0];
                [enc setBuffer:MG.wbuf offset:L->attn_out_w atIndex:1];
                [enc setBuffer:MG.tmp offset:0 atIndex:2];
                [enc setBytes:dims length:12 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((D + 31) / 32, (uT + 31) / 32, 1)
                    threadsPerThreadgroup:th32];
            }
            PROF_MARK(4);

            /* 6. Out bias + residual add + MLP RMSNorm -> tbh (bf16) */
            [enc setComputePipelineState:MG.p_out_res_norm];
            [enc setBuffer:MG.x offset:0 atIndex:0];
            [enc setBuffer:MG.tmp offset:0 atIndex:1];
            [enc setBuffer:MG.wbuf offset:L->attn_out_b atIndex:2];
            [enc setBuffer:MG.wbuf offset:L->mlp_norm atIndex:3];
            [enc setBuffer:MG.tbh offset:0 atIndex:4];
            [enc setBytes:&uT length:4 atIndex:5];
            [enc dispatchThreadgroups:tg_tok threadsPerThreadgroup:th128];
            PROF_MARK(5);

            /* 7. Router GEMM: tbh[T][640] x gate_w[128][640]^T -> tmp[T][128] */
            {
                uint32_t dims[3] = {uT, NE, D};
                [enc setComputePipelineState:MG.p_gemm_nt];
                [enc setBuffer:MG.tbh offset:0 atIndex:0];
                [enc setBuffer:MG.wbuf offset:L->gate_w atIndex:1];
                [enc setBuffer:MG.tmp offset:0 atIndex:2];
                [enc setBytes:dims length:12 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((NE + 31) / 32, (uT + 31) / 32, 1)
                    threadsPerThreadgroup:th32];
            }
            PROF_MARK(6);

            /* 8. Router bias + Top-4 softmax (+ optional CASE contribution-aware skipping) */
            if (skip_beta < 0.0f && !MG.enorm_ready) {
                /* Lazily compute RMS scale of each expert's W_down (sampled every 16th weight -> ~2ms once) */
                float *en = (float *)MG.enorm.contents;
                const uint8_t *wb = (const uint8_t *)MG.wbuf.contents;
                size_t nelem = (size_t)MG.ff * D;
                for (int ll = 0; ll < NL; ll++) {
                    const uint16_t *w2base = MG.trimmed ? (const uint16_t *)MG.L[ll].tw2.contents
                                                        : (const uint16_t *)(wb + MG.L[ll].w2);
                    for (int ee = 0; ee < NE; ee++) {
                        const uint16_t *we = w2base + (size_t)ee * nelem;
                        double ss = 0.0;
                        size_t cnt = 0;
                        for (size_t k = 0; k < nelem; k += 16) {
                            uint32_t u = (uint32_t)we[k] << 16;
                            float fv; memcpy(&fv, &u, 4);
                            ss += (double)fv * (double)fv;
                            cnt++;
                        }
                        en[ll * NE + ee] = (float)sqrt(ss / (double)(cnt ? cnt : 1));
                    }
                }
                MG.enorm_ready = 1;
            }
            [enc setComputePipelineState:MG.p_router_topk];
            [enc setBuffer:MG.tmp offset:0 atIndex:0];
            [enc setBuffer:MG.wbuf offset:L->gate_b atIndex:1];
            [enc setBuffer:MG.eidx offset:0 atIndex:2];
            [enc setBuffer:MG.gates offset:0 atIndex:3];
            [enc setBytes:&uT length:4 atIndex:4];
            [enc setBytes:&skip_beta length:4 atIndex:5];
            [enc setBuffer:MG.enorm offset:(size_t)l * NE * 4 atIndex:6];
            [enc dispatchThreadgroups:tg_tok threadsPerThreadgroup:th128];

            /* 9. On-GPU MoE routing: zero -> hist -> scan -> scatter */
            [enc setComputePipelineState:MG.p_moe_zero];
            [enc setBuffer:MG.counts offset:0 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:th128];

            [enc setComputePipelineState:MG.p_moe_hist];
            [enc setBuffer:MG.eidx offset:0 atIndex:0];
            [enc setBuffer:MG.counts offset:0 atIndex:1];
            [enc setBuffer:MG.moe offset:0 atIndex:2];
            [enc setBytes:&uP length:4 atIndex:3];
            uint32_t h_tg = (uP + 255) / 256;
            if (h_tg > 256) h_tg = 256;
            [enc dispatchThreadgroups:MTLSizeMake(h_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:MG.p_moe_scan];
            [enc setBuffer:MG.counts offset:0 atIndex:0];
            [enc setBuffer:MG.seg offset:0 atIndex:1];
            [enc setBuffer:MG.cursor offset:0 atIndex:2];
            [enc setBuffer:MG.tiles offset:0 atIndex:3];
            [enc setBuffer:MG.perm offset:0 atIndex:4];
            [enc setBuffer:MG.ind_w1 offset:0 atIndex:5];
            [enc setBuffer:MG.ind_w2 offset:0 atIndex:6];
            [enc setBytes:&uW length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:th128];

            [enc setComputePipelineState:MG.p_moe_scatter];
            [enc setBuffer:MG.eidx offset:0 atIndex:0];
            [enc setBuffer:MG.cursor offset:0 atIndex:1];
            [enc setBuffer:MG.perm offset:0 atIndex:2];
            [enc setBytes:&uP length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((uP + 255) / 256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            PROF_MARK(7);

            /* 10. Fused Grouped MoE W1 + bias + SwiGLU -> H (indirect) */
            [enc setComputePipelineState:MG.p_moe_w1_swiglu];
            [enc setBuffer:MG.tbh offset:0 atIndex:0];
            if (MG.trimmed) {
                [enc setBuffer:L->tw1 offset:0 atIndex:1];
                [enc setBuffer:L->tb1 offset:0 atIndex:2];
            } else {
                [enc setBuffer:MG.wbuf offset:L->w1 atIndex:1];
                [enc setBuffer:MG.wbuf offset:L->b1 atIndex:2];
            }
            [enc setBuffer:MG.tiles offset:0 atIndex:3];
            [enc setBuffer:MG.perm offset:0 atIndex:4];
            [enc setBuffer:MG.H offset:0 atIndex:5];
            [enc setBytes:&uW length:4 atIndex:6];
            [enc dispatchThreadgroupsWithIndirectBuffer:MG.ind_w1 indirectBufferOffset:0
                                  threadsPerThreadgroup:th32];
            PROF_MARK(8);

            /* 11. Fused Grouped MoE W2 + bias + gate scatter -> moe (indirect) */
            [enc setComputePipelineState:MG.p_moe_w2_scatter];
            [enc setBuffer:MG.H offset:0 atIndex:0];
            if (MG.trimmed) [enc setBuffer:L->tw2 offset:0 atIndex:1];
            else            [enc setBuffer:MG.wbuf offset:L->w2 atIndex:1];
            [enc setBuffer:MG.wbuf offset:L->b2 atIndex:2];
            [enc setBuffer:MG.tiles offset:0 atIndex:3];
            [enc setBuffer:MG.perm offset:0 atIndex:4];
            [enc setBuffer:MG.gates offset:0 atIndex:5];
            [enc setBuffer:MG.moe offset:0 atIndex:6];
            [enc setBytes:&uW length:4 atIndex:7];
            [enc dispatchThreadgroupsWithIndirectBuffer:MG.ind_w2 indirectBufferOffset:0
                                  threadsPerThreadgroup:th32];
            PROF_MARK(9);
        }

        /* 12. Final MoE reduce + RMSNorm + Unembedding + log-softmax -> lp[slot] */
        [enc setComputePipelineState:MG.p_final_head];
        [enc setBuffer:MG.x offset:0 atIndex:0];
        [enc setBuffer:MG.moe offset:0 atIndex:1];
        [enc setBuffer:MG.wbuf offset:MG.off_fnorm atIndex:2];
        [enc setBuffer:MG.wbuf offset:MG.off_unemb atIndex:3];
        [enc setBuffer:MG.lp[slot] offset:0 atIndex:4];
        [enc setBytes:&uT length:4 atIndex:5];
        [enc dispatchThreadgroups:tg_tok threadsPerThreadgroup:th128];
        PROF_MARK(10);
#undef PROF_MARK

        [enc endEncoding];
        [cb commit];
        MG.cb[slot] = cb;
    }
}

void metal_wait(int slot, float *lp_out, int T) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = MG.cb[slot];
        if (!cb) return;
        double t0 = mtl_now_ms();
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "pf-metal: command buffer failed: %s\n",
                    cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
            exit(1);
        }
        double gpu_ms = (cb.GPUEndTime > cb.GPUStartTime)
                            ? (cb.GPUEndTime - cb.GPUStartTime) * 1e3
                            : (mtl_now_ms() - t0);
        MG.total_gpu_ms += gpu_ms;
        MG.total_toks += (size_t)T;
        MG.n_fwd++;
        memcpy(lp_out, MG.lp[slot].contents, (size_t)T * NC * 4);
        MG.cb[slot] = nil;
    }
}

void metal_forward(const int32_t *ids, const int *pos, const int *sst, const int *sen,
                   int T, float skip_beta, float *lp_out) {
    metal_submit(0, ids, pos, sst, sen, T, skip_beta);
    metal_wait(0, lp_out, T);
}

const char *metal_device_name(void) { return MG.ready ? MG.dev_name : ""; }

void metal_print_stats(void) {
    if (!MG.ready || MG.n_fwd == 0) return;
    fprintf(stderr, "metal (%s): %d forwards, %zu tok | gpu %.1fms (%.1f tok/s)\n",
            MG.dev_name, MG.n_fwd, MG.total_toks, MG.total_gpu_ms,
            MG.total_gpu_ms > 0 ? MG.total_toks / (MG.total_gpu_ms / 1e3) : 0.0);
    if (MG.profile) {
        fprintf(stderr, "metal phases (ms): red+norm %.1f | qkv %.1f | rope %.1f | attn %.1f | out %.1f | outnorm %.1f | rtr %.1f | route %.1f | w1 %.1f | w2 %.1f | head %.1f\n",
                MG.ph_ms[0], MG.ph_ms[1], MG.ph_ms[2], MG.ph_ms[3], MG.ph_ms[4],
                MG.ph_ms[5], MG.ph_ms[6], MG.ph_ms[7], MG.ph_ms[8], MG.ph_ms[9], MG.ph_ms[10]);
    }
}
