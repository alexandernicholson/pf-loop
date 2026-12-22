/* pf.c — OpenAI Privacy Filter (openai/privacy-filter) CPU inference in one file.
 *
 * Reimplements the reference Python stack (github.com/openai/privacy-filter):
 *   o200k_base BPE tokenizer -> bidirectional banded-attention MoE transformer
 *   (bf16 weights mmap'd in place, fp32 math) -> log_softmax -> constrained
 *   BIOES Viterbi -> span masking.
 *
 * Build: make        Run: ./pf "Hi Jordan, call me at +1 (415) 555-0124."
 * Weights: ./model/{config.json,model.safetensors,o200k_base.tiktoken}
 *          (original-format checkpoint from HF openai/privacy-filter, original/)
 */
#define _GNU_SOURCE       /* glibc/musl: expose memmem, usleep, strncasecmp under -std=c11 */
#define _DEFAULT_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <pthread.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <netdb.h>
#include <sys/uio.h>
#include <signal.h>
#include <poll.h>
#include <errno.h>
#include <regex.h>
#if defined(__APPLE__)
#include <sys/event.h>
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
/* SME2 code is built when the target already has SME2, or on clang via a
 * per-function target region (GCC's target pragma leaks SVE into the rest of
 * the file); it is used only if the CPU and OS support it (sme2_usable). */
#if defined(__ARM_FEATURE_BF16) && !defined(PF_NO_BFDOT) && !defined(PF_NO_SME) && defined(__has_include)
#if __has_include(<arm_sme.h>) && (defined(__ARM_FEATURE_SME2) || defined(__clang__))
#define HAVE_SME 1
#endif
#endif
#if defined(__ARM_FEATURE_DOTPROD)
#define HAVE_SDOT 1                /* --int8 expert GEMMs on NEON SDOT */
#endif
#endif
#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <dispatch/dispatch.h>
#elif defined(HAVE_SME) && defined(__linux__)
#include <sys/auxv.h>
#ifndef HWCAP2_SME2
#define HWCAP2_SME2 (1UL << 37)
#endif
#endif

#include "unicode_tables.h"
#if defined(PF_METAL)
#include "pf_metal.h"
#endif
#if defined(PF_ANE)
#include "pf_ane.h"
#include "pf_loop.h"
#endif
#if defined(PF_PROXY)
#include "pf_proxy.h"
#endif

#if defined(__aarch64__) && defined(__ARM_FEATURE_BF16) && !defined(PF_NO_BFDOT)
#define DOT_X(xf, xh, w, n)            dot_bfx(xh, w, n)
#define AXPY8_X(xf, xh, w, stride, y, n) axpy8_bfx(xh, w, stride, y, n)
#define CVT_H(x, y, n)                 cvt_f32_bf16(x, y, n)
#else
#define DOT_X(xf, xh, w, n)            dot_bf16(xf, w, n)
#define AXPY8_X(xf, xh, w, stride, y, n) axpy8_bf16(xf, w, stride, y, n)
#define CVT_H(x, y, n)                 ((void)(y))
#endif

/* ------------------------------------------------------------------ config */
#define D      640   /* d_model */
#define NL     8     /* layers */
#define NH     14    /* query heads */
#define NKV    2     /* kv heads */
#define HD     64    /* head dim */
#define QD     (NH * HD)          /* 896 */
#define KVD    (NKV * HD)         /* 128 */
#define QKVD   (QD + 2 * KVD)     /* 1152 */
#define NE     128   /* experts */
#define TOPK   4
#define FF     640   /* intermediate size per expert */
#define NC     33    /* label classes */
#define NCAT   8     /* span categories */
#define BAND   128   /* bidirectional left/right context */
#define VOCAB  200064
#define ROPE_THETA   150000.0
#define YARN_FACTOR  32.0
#define YARN_ORIG    4096.0
#define YARN_ALPHA   1.0
#define YARN_BETA    32.0
#define SWIGLU_ALPHA 1.702f
#define SWIGLU_LIMIT 7.0f
#define RMS_EPS      1e-5f
#define QK_SCALE     0.35355339059327379f /* 64^-0.25 */
#define NEG_INF      (-1e9f)
#ifndef MOE_B
#define MOE_B  16    /* tokens per BFDOT expert block */
#endif
#define MOE_B_SME 32 /* tokens per SME2/int8 expert block (L1d-resident + 2x2 ZA tiles) */
#define DB     32    /* tokens per SME dense block (QKV, Out, Router) */
#define AT_DB  16    /* tokens per SME attention sub-block (keeps union key window tight) */
#define KW     (AT_DB + 2 * BAND) /* widest union key window of one attention sub-block */
#define Q8_FIRST 2   /* --int8 quantizes the experts of layers >= this (see q8_pack) */

static float g_skip_beta = 0.0f;   /* --skip-beta (>0) or --case-beta (<0): expert skipping */
static int   g_slice_pad = 256;    /* --slice-pad: ±token padding around ANE-flagged windows */
static int   g_seg_cache = 0;      /* --seg-cache / --no-seg-cache: exact inter-cascade cache */
static const char *g_upstream = NULL; /* --upstream: reverse proxy base URL */
static int   g_session_ttl_s = 1800;  /* --session-ttl: X-PF-Session-Id vault TTL in seconds */
static FILE *g_audit_fp = NULL;       /* --audit-log: zero-PII JSONL audit log */
static pthread_mutex_t g_audit_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_rules_matches = 0;
static int   g_has_rules = 0;
static int   g_ff = FF;            /* expert intermediate width; < FF after --trim */
static double (*g_calib)[NE][FF];  /* --calib: per-neuron sum of gate * |swiglu out| */
static int    g_q8;                /* int8 expert weights and activations (layers >= Q8_FIRST) */
static int    g_metal;             /* 1 when running on custom Metal GPU backend */
static int    g_hetero;            /* 1 when running Metal GPU + CPU SME2 concurrently */
static int    g_ane;               /* 1 when ANE fast-path PII screener is active */
static int    g_pf_loop;           /* 1 when standalone pf-Loop 3-tier ANE cascade is active */
static const char *g_judge_url;    /* optional Tier-3 Decision API endpoint (--judge-url / PF_JUDGE_URL) */
static const char *g_judge_model;  /* optional Tier-3 Decision API model (--judge-model / PF_JUDGE_MODEL) */
static int    g_no_cache;          /* --no-cache / PF_NO_CACHE=1 */
static uint64_t g_trim_hash;       /* FNV1a hash of --trim mask bits (0 if untrimmed) */
static uint8_t  g_trim_bits[NL * NE * FF / 8];
static int      g_has_trim;
static pthread_mutex_t g_calib_mu = PTHREAD_MUTEX_INITIALIZER;
static const char *CAT[NCAT] = {"account_number","private_address","private_date",
    "private_email","private_person","private_phone","private_url","secret"};

typedef uint16_t bf16;

static void die(const char *msg) { fprintf(stderr, "pf: %s\n", msg); exit(1); }
static double now_ms(void) {
    struct timeval tv; gettimeofday(&tv, NULL);
    return tv.tv_sec * 1e3 + tv.tv_usec * 1e-3;
}

/* ------------------------------------------------------------ SIMD kernels */
static inline float b2f(bf16 h) {
    union { uint32_t u; float f; } v; v.u = (uint32_t)h << 16; return v.f;
}

#if defined(__aarch64__)
/* dot(x_f32[n], w_bf16[n]) */
static __attribute__((unused)) float dot_bf16(const float *x, const bf16 *w, int n) {
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
    float32x4_t a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        uint16x8_t h0 = vld1q_u16(w + i), h1 = vld1q_u16(w + i + 8);
        a0 = vfmaq_f32(a0, vld1q_f32(x + i),
                       vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h0), 16)));
        a1 = vfmaq_f32(a1, vld1q_f32(x + i + 4),
                       vreinterpretq_f32_u32(vshll_high_n_u16(h0, 16)));
        a2 = vfmaq_f32(a2, vld1q_f32(x + i + 8),
                       vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h1), 16)));
        a3 = vfmaq_f32(a3, vld1q_f32(x + i + 12),
                       vreinterpretq_f32_u32(vshll_high_n_u16(h1, 16)));
    }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; i < n; i++) s += x[i] * b2f(w[i]);
    return s;
}
/* y[n] += a * w_bf16[n] */
static __attribute__((unused)) void axpy_bf16(float a, const bf16 *w, float *y, int n) {
    float32x4_t va = vdupq_n_f32(a);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        uint16x8_t h = vld1q_u16(w + i);
        float32x4_t w0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h), 16));
        float32x4_t w1 = vreinterpretq_f32_u32(vshll_high_n_u16(h, 16));
        vst1q_f32(y + i,     vfmaq_f32(vld1q_f32(y + i),     va, w0));
        vst1q_f32(y + i + 4, vfmaq_f32(vld1q_f32(y + i + 4), va, w1));
    }
    for (; i < n; i++) y[i] += a * b2f(w[i]);
}
static float dot_f32(const float *x, const float *y, int n) {
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        a0 = vfmaq_f32(a0, vld1q_f32(x + i), vld1q_f32(y + i));
        a1 = vfmaq_f32(a1, vld1q_f32(x + i + 4), vld1q_f32(y + i + 4));
    }
    float s = vaddvq_f32(vaddq_f32(a0, a1));
    for (; i < n; i++) s += x[i] * y[i];
    return s;
}
/* y[j] += sum_r a[r] * w[r*stride + j], 8 rows fused; n % 16 == 0 */
static __attribute__((unused)) void axpy8_bf16(const float *a, const bf16 *w, size_t stride, float *y, int n) {
    float32x4_t va[8];
    for (int r = 0; r < 8; r++) va[r] = vdupq_n_f32(a[r]);
    for (int j = 0; j < n; j += 16) {
        float32x4_t y0 = vld1q_f32(y + j),      y1 = vld1q_f32(y + j + 4);
        float32x4_t y2 = vld1q_f32(y + j + 8),  y3 = vld1q_f32(y + j + 12);
        float32x4_t z0 = vdupq_n_f32(0), z1 = vdupq_n_f32(0);
        float32x4_t z2 = vdupq_n_f32(0), z3 = vdupq_n_f32(0);
        for (int r = 0; r < 8; r += 2) {
            const bf16 *w0 = w + r * stride + j, *w1 = w0 + stride;
            uint16x8_t ha = vld1q_u16(w0), hb = vld1q_u16(w0 + 8);
            uint16x8_t hc = vld1q_u16(w1), hd = vld1q_u16(w1 + 8);
            y0 = vfmaq_f32(y0, va[r], vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(ha), 16)));
            y1 = vfmaq_f32(y1, va[r], vreinterpretq_f32_u32(vshll_high_n_u16(ha, 16)));
            y2 = vfmaq_f32(y2, va[r], vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(hb), 16)));
            y3 = vfmaq_f32(y3, va[r], vreinterpretq_f32_u32(vshll_high_n_u16(hb, 16)));
            z0 = vfmaq_f32(z0, va[r+1], vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(hc), 16)));
            z1 = vfmaq_f32(z1, va[r+1], vreinterpretq_f32_u32(vshll_high_n_u16(hc, 16)));
            z2 = vfmaq_f32(z2, va[r+1], vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(hd), 16)));
            z3 = vfmaq_f32(z3, va[r+1], vreinterpretq_f32_u32(vshll_high_n_u16(hd, 16)));
        }
        vst1q_f32(y + j,      vaddq_f32(y0, z0));
        vst1q_f32(y + j + 4,  vaddq_f32(y1, z1));
        vst1q_f32(y + j + 8,  vaddq_f32(y2, z2));
        vst1q_f32(y + j + 12, vaddq_f32(y3, z3));
    }
}
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
static inline __m256 bf8(const bf16 *p) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)p)), 16));
}
static float dot_bf16(const float *x, const bf16 *w, int n) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), bf8(w + i), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 8), bf8(w + i + 8), a1);
    }
    a0 = _mm256_add_ps(a0, a1);
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
    lo = _mm_hadd_ps(lo, lo); lo = _mm_hadd_ps(lo, lo);
    float s = _mm_cvtss_f32(lo);
    for (; i < n; i++) s += x[i] * b2f(w[i]);
    return s;
}
static float dot_f32(const float *x, const float *y, int n) {
    __m256 a0 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8)
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i), a0);
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
    lo = _mm_hadd_ps(lo, lo); lo = _mm_hadd_ps(lo, lo);
    float s = _mm_cvtss_f32(lo);
    for (; i < n; i++) s += x[i] * y[i];
    return s;
}
static void axpy8_bf16(const float *a, const bf16 *w, size_t stride, float *y, int n) {
    for (int j = 0; j < n; j += 16) {
        __m256 y0 = _mm256_loadu_ps(y + j), y1 = _mm256_loadu_ps(y + j + 8);
        for (int r = 0; r < 8; r++) {
            __m256 va = _mm256_set1_ps(a[r]);
            const bf16 *wr = w + r * stride + j;
            y0 = _mm256_fmadd_ps(va, bf8(wr), y0);
            y1 = _mm256_fmadd_ps(va, bf8(wr + 8), y1);
        }
        _mm256_storeu_ps(y + j, y0); _mm256_storeu_ps(y + j + 8, y1);
    }
}
static __attribute__((unused)) void axpy_bf16(float a, const bf16 *w, float *y, int n) {
    int i = 0;
    __m256 va = _mm256_set1_ps(a);
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, bf8(w + i), _mm256_loadu_ps(y + i)));
    for (; i < n; i++) y[i] += a * b2f(w[i]);
}
#else
static __attribute__((unused)) float dot_bf16(const float *x, const bf16 *w, int n) {
    float s = 0; for (int i = 0; i < n; i++) s += x[i] * b2f(w[i]); return s;
}
static __attribute__((unused)) void axpy_bf16(float a, const bf16 *w, float *y, int n) {
    for (int i = 0; i < n; i++) y[i] += a * b2f(w[i]);
}
static float dot_f32(const float *x, const float *y, int n) {
    float s = 0; for (int i = 0; i < n; i++) s += x[i] * y[i]; return s;
}
static __attribute__((unused)) void axpy8_bf16(const float *a, const bf16 *w, size_t stride, float *y, int n) {
    for (int r = 0; r < 8; r++) axpy_bf16(a[r], w + r * stride, y, n);
}
#endif

/* copy bf16 -> f32 */
#if defined(__aarch64__)
static void cvt_bf16(const bf16 *w, float *y, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        uint16x8_t h = vld1q_u16(w + i);
        vst1q_f32(y + i,     vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h), 16)));
        vst1q_f32(y + i + 4, vreinterpretq_f32_u32(vshll_high_n_u16(h, 16)));
    }
    for (; i < n; i++) y[i] = b2f(w[i]);
}
/* exp for 4 lanes, Cephes-style: ~1 ulp fp32, |x| clamped to +-87 */
static inline float32x4_t exp4(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.0f)), vdupq_n_f32(87.0f));
    float32x4_t n = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.44269504088896341f)));
    float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.693359375f));
    r = vfmsq_f32(r, n, vdupq_n_f32(-2.12194440e-4f));
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    float32x4_t r2 = vmulq_f32(r, r);
    p = vaddq_f32(vfmaq_f32(r, p, r2), vdupq_n_f32(1.0f));
    int32x4_t e = vshlq_n_s32(vcvtq_s32_f32(n), 23);
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), e));
}
#elif defined(__AVX2__)
static void cvt_bf16(const bf16 *w, float *y, int n);   /* defined after kernels */
#define CVT_BF16_AVX2 1
#else
static void cvt_bf16(const bf16 *w, float *y, int n) {
    for (int i = 0; i < n; i++) y[i] = b2f(w[i]);
}
#endif

#if defined(__aarch64__) && defined(__ARM_FEATURE_BF16) && !defined(PF_NO_BFDOT)
/* BFDOT kernels: weights stay mmap'd bf16, activations rounded to bf16 (RNE),
 * products exact, accumulation fp32 — matches the reference's bf16 semantics. */
#define HAVE_BFDOT 1
static inline bfloat16x8_t ldbf(const bf16 *p) { return vld1q_bf16((const bfloat16_t *)p); }

static void cvt_f32_bf16(const float *x, bf16 *y, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        bfloat16x8_t v = vcombine_bf16(vcvt_bf16_f32(vld1q_f32(x + i)),
                                       vcvt_bf16_f32(vld1q_f32(x + i + 4)));
        vst1q_bf16((bfloat16_t *)(y + i), v);
    }
    for (; i < n; i++) { float f = x[i]; uint32_t u; memcpy(&u, &f, 4);
        uint32_t r = (u + 0x7FFF + ((u >> 16) & 1)) >> 16; y[i] = (bf16)r; }
}

/* dot of two bf16 vectors, fp32 accumulate */
static float dot_bfx(const bf16 *x, const bf16 *w, int n) {
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
    float32x4_t a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        a0 = vbfdotq_f32(a0, ldbf(x + i),      ldbf(w + i));
        a1 = vbfdotq_f32(a1, ldbf(x + i + 8),  ldbf(w + i + 8));
        a2 = vbfdotq_f32(a2, ldbf(x + i + 16), ldbf(w + i + 16));
        a3 = vbfdotq_f32(a3, ldbf(x + i + 24), ldbf(w + i + 24));
    }
    for (; i + 8 <= n; i += 8) a0 = vbfdotq_f32(a0, ldbf(x + i), ldbf(w + i));
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; i < n; i++) s += b2f(x[i]) * b2f(w[i]);
    return s;
}

/* Blocked expert GEMM: ys[i][j] += sum_k xs[i][k] * w[k*n_out + j] for i < B.
 * Per 8-row k-tile the weight rows are pair-interleaved once into an L1-resident
 * buffer, then swept by up to MOE_B tokens (BFDOT lane form), so mmap'd expert
 * weights stream from L2/DRAM once per 16-token block instead of once per token. */
static void moe_gemm(const bf16 *w, const bf16 *const *xs, float *const *ys,
                     int B, int n_in, int n_out) {
    bf16 zbuf[8 * 2 * FF];
    for (int kt = 0; kt < n_in; kt += 8) {
        const bf16 *wk = w + (size_t)kt * n_out;
        for (int j = 0; j < n_out; j += 8) {
            uint16x8_t r0 = vld1q_u16(wk + j),             r1 = vld1q_u16(wk + n_out + j);
            uint16x8_t r2 = vld1q_u16(wk + 2 * n_out + j), r3 = vld1q_u16(wk + 3 * n_out + j);
            uint16x8_t r4 = vld1q_u16(wk + 4 * n_out + j), r5 = vld1q_u16(wk + 5 * n_out + j);
            uint16x8_t r6 = vld1q_u16(wk + 6 * n_out + j), r7 = vld1q_u16(wk + 7 * n_out + j);
            bf16 *z = zbuf + (size_t)j * 8;
            vst1q_u16(z,      vzip1q_u16(r0, r1)); vst1q_u16(z + 8,  vzip2q_u16(r0, r1));
            vst1q_u16(z + 16, vzip1q_u16(r2, r3)); vst1q_u16(z + 24, vzip2q_u16(r2, r3));
            vst1q_u16(z + 32, vzip1q_u16(r4, r5)); vst1q_u16(z + 40, vzip2q_u16(r4, r5));
            vst1q_u16(z + 48, vzip1q_u16(r6, r7)); vst1q_u16(z + 56, vzip2q_u16(r6, r7));
        }
        for (int i = 0; i < B; i++) {
            bfloat16x8_t xp = ldbf(xs[i] + kt);
            float *y = ys[i];
            const bf16 *z = zbuf;
            for (int j = 0; j < n_out; j += 8, z += 64) {
                float32x4_t a0 = vld1q_f32(y + j), a1 = vld1q_f32(y + j + 4);
                a0 = vbfdotq_laneq_f32(a0, ldbf(z),      xp, 0);
                a1 = vbfdotq_laneq_f32(a1, ldbf(z + 8),  xp, 0);
                a0 = vbfdotq_laneq_f32(a0, ldbf(z + 16), xp, 1);
                a1 = vbfdotq_laneq_f32(a1, ldbf(z + 24), xp, 1);
                a0 = vbfdotq_laneq_f32(a0, ldbf(z + 32), xp, 2);
                a1 = vbfdotq_laneq_f32(a1, ldbf(z + 40), xp, 2);
                a0 = vbfdotq_laneq_f32(a0, ldbf(z + 48), xp, 3);
                a1 = vbfdotq_laneq_f32(a1, ldbf(z + 56), xp, 3);
                vst1q_f32(y + j, a0); vst1q_f32(y + j + 4, a1);
            }
        }
    }
}

#if defined(HAVE_SME)
/* clang target region: streaming-mode functions only, so no SVE reaches
 * normal code (M4 has no non-streaming SVE) */
#if !defined(__ARM_FEATURE_SME2)
#pragma clang attribute push(__attribute__((target("sme2"))), apply_to = function)
#endif
#include <arm_sme.h>

/* SME2 GEMM: y[MP][N] = x * W, fp32 rows of stride N.
 * x packed [K/2][MP][2], W packed [K/2][N][2] (k-pair interleaved bf16).
 * Uses 2x2 (32x32) ZA tiles whenever MP >= 32 and N >= 32 (4 loads per 4 MOPAs,
 * 2x weight reuse), falling back to 16x64 / 16x16 on remainder tiles. */
__arm_locally_streaming __arm_new("za")
static void sme_gemm(const bf16 *xp, int MP, const bf16 *wp, float *y, int K, int N) {
    const svbool_t pt = svptrue_b16(), p32 = svptrue_b32();
    const svcount_t pc = svptrue_c16();
    int t0 = 0;
    for (; t0 + 32 <= MP; t0 += 32) {
        int n0 = 0;
        for (; n0 + 32 <= N; n0 += 32) {
            svzero_za();
            const bf16 *a = xp + t0 * 2, *b = wp + n0 * 2;
            for (int p = 0; p < K / 2; p++, a += MP * 2, b += N * 2) {
                svbfloat16x2_t va = svld1_bf16_x2(pc, (const bfloat16_t *)a);
                svbfloat16x2_t vb = svld1_bf16_x2(pc, (const bfloat16_t *)b);
                svbfloat16_t a0 = svget2(va, 0), a1 = svget2(va, 1);
                svbfloat16_t b0 = svget2(vb, 0), b1 = svget2(vb, 1);
                svmopa_za32_bf16_m(0, pt, pt, a0, b0);
                svmopa_za32_bf16_m(1, pt, pt, a0, b1);
                svmopa_za32_bf16_m(2, pt, pt, a1, b0);
                svmopa_za32_bf16_m(3, pt, pt, a1, b1);
            }
            for (int r = 0; r < 16; r++) {
                float *o0 = y + (size_t)(t0 + r) * N + n0;
                float *o1 = y + (size_t)(t0 + 16 + r) * N + n0;
                svst1_f32(p32, o0,      svread_hor_za32_f32_m(svundef_f32(), p32, 0, r));
                svst1_f32(p32, o0 + 16, svread_hor_za32_f32_m(svundef_f32(), p32, 1, r));
                svst1_f32(p32, o1,      svread_hor_za32_f32_m(svundef_f32(), p32, 2, r));
                svst1_f32(p32, o1 + 16, svread_hor_za32_f32_m(svundef_f32(), p32, 3, r));
            }
        }
        for (; n0 < N; n0 += 16) {
            svzero_za();
            const bf16 *a = xp + t0 * 2, *b = wp + n0 * 2;
            for (int p = 0; p < K / 2; p++, a += MP * 2, b += N * 2) {
                svbfloat16x2_t va = svld1_bf16_x2(pc, (const bfloat16_t *)a);
                svbfloat16_t vb = svld1_bf16(pt, (const bfloat16_t *)b);
                svmopa_za32_bf16_m(0, pt, pt, svget2(va, 0), vb);
                svmopa_za32_bf16_m(1, pt, pt, svget2(va, 1), vb);
            }
            for (int r = 0; r < 16; r++) {
                svst1_f32(p32, y + (size_t)(t0 + r) * N + n0,
                          svread_hor_za32_f32_m(svundef_f32(), p32, 0, r));
                svst1_f32(p32, y + (size_t)(t0 + 16 + r) * N + n0,
                          svread_hor_za32_f32_m(svundef_f32(), p32, 1, r));
            }
        }
    }
    for (; t0 < MP; t0 += 16) {
        int n0 = 0;
        for (; n0 + 64 <= N; n0 += 64) {
            svzero_za();
            const bf16 *a = xp + t0 * 2, *b = wp + n0 * 2;
            for (int p = 0; p < K / 2; p++, a += MP * 2, b += N * 2) {
                svbfloat16_t va = svld1_bf16(pt, (const bfloat16_t *)a);
                svbfloat16x4_t vb = svld1_bf16_x4(pc, (const bfloat16_t *)b);
                svmopa_za32_bf16_m(0, pt, pt, va, svget4(vb, 0));
                svmopa_za32_bf16_m(1, pt, pt, va, svget4(vb, 1));
                svmopa_za32_bf16_m(2, pt, pt, va, svget4(vb, 2));
                svmopa_za32_bf16_m(3, pt, pt, va, svget4(vb, 3));
            }
            for (int r = 0; r < 16; r++) {
                float *o = y + (size_t)(t0 + r) * N + n0;
                svst1_f32(p32, o,      svread_hor_za32_f32_m(svundef_f32(), p32, 0, r));
                svst1_f32(p32, o + 16, svread_hor_za32_f32_m(svundef_f32(), p32, 1, r));
                svst1_f32(p32, o + 32, svread_hor_za32_f32_m(svundef_f32(), p32, 2, r));
                svst1_f32(p32, o + 48, svread_hor_za32_f32_m(svundef_f32(), p32, 3, r));
            }
        }
        for (; n0 < N; n0 += 16) {      /* leftover column tiles (narrow --trim widths) */
            svzero_za();
            const bf16 *a = xp + t0 * 2, *b = wp + n0 * 2;
            for (int p = 0; p < K / 2; p++, a += MP * 2, b += N * 2)
                svmopa_za32_bf16_m(0, pt, pt, svld1_bf16(pt, (const bfloat16_t *)a),
                                   svld1_bf16(pt, (const bfloat16_t *)b));
            for (int r = 0; r < 16; r++)
                svst1_f32(p32, y + (size_t)(t0 + r) * N + n0,
                          svread_hor_za32_f32_m(svundef_f32(), p32, 0, r));
        }
    }
}

/* int8 expert GEMM (--int8): y[MP][N] = x * W, int32 rows of stride N.
 * x [K/4][MP][4], W [K/4][N][4]: 2x2 (32x32) ZA tiles when MP >= 32. */
__arm_locally_streaming __arm_new("za")
static void sme_gemm_s8(const int8_t *xp, int MP, const int8_t *wp, int32_t *y, int K, int N) {
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();
    const svcount_t pc = svptrue_c8();
    int t0 = 0;
    for (; t0 + 32 <= MP; t0 += 32) {
        int n0 = 0;
        for (; n0 + 32 <= N; n0 += 32) {
            svzero_za();
            const int8_t *a = xp + t0 * 4, *b = wp + n0 * 4;
            for (int p = 0; p < K / 4; p++, a += MP * 4, b += N * 4) {
                svint8x2_t va = svld1_s8_x2(pc, a);
                svint8x2_t vb = svld1_s8_x2(pc, b);
                svint8_t a0 = svget2(va, 0), a1 = svget2(va, 1);
                svint8_t b0 = svget2(vb, 0), b1 = svget2(vb, 1);
                svmopa_za32_s8_m(0, p8, p8, a0, b0);
                svmopa_za32_s8_m(1, p8, p8, a0, b1);
                svmopa_za32_s8_m(2, p8, p8, a1, b0);
                svmopa_za32_s8_m(3, p8, p8, a1, b1);
            }
            for (int r = 0; r < 16; r++) {
                int32_t *o0 = y + (size_t)(t0 + r) * N + n0;
                int32_t *o1 = y + (size_t)(t0 + 16 + r) * N + n0;
                svst1_s32(p32, o0,      svread_hor_za32_s32_m(svundef_s32(), p32, 0, r));
                svst1_s32(p32, o0 + 16, svread_hor_za32_s32_m(svundef_s32(), p32, 1, r));
                svst1_s32(p32, o1,      svread_hor_za32_s32_m(svundef_s32(), p32, 2, r));
                svst1_s32(p32, o1 + 16, svread_hor_za32_s32_m(svundef_s32(), p32, 3, r));
            }
        }
        for (; n0 < N; n0 += 16) {
            svzero_za();
            const int8_t *a = xp + t0 * 4, *b = wp + n0 * 4;
            for (int p = 0; p < K / 4; p++, a += MP * 4, b += N * 4) {
                svint8x2_t va = svld1_s8_x2(pc, a);
                svint8_t vb = svld1_s8(p8, b);
                svmopa_za32_s8_m(0, p8, p8, svget2(va, 0), vb);
                svmopa_za32_s8_m(1, p8, p8, svget2(va, 1), vb);
            }
            for (int r = 0; r < 16; r++) {
                svst1_s32(p32, y + (size_t)(t0 + r) * N + n0,
                          svread_hor_za32_s32_m(svundef_s32(), p32, 0, r));
                svst1_s32(p32, y + (size_t)(t0 + 16 + r) * N + n0,
                          svread_hor_za32_s32_m(svundef_s32(), p32, 1, r));
            }
        }
    }
    for (; t0 < MP; t0 += 16) {
        int n0 = 0;
        for (; n0 + 64 <= N; n0 += 64) {
            svzero_za();
            const int8_t *a = xp + t0 * 4, *b = wp + n0 * 4;
            for (int p = 0; p < K / 4; p++, a += MP * 4, b += N * 4) {
                svint8_t va = svld1_s8(p8, a);
                svint8x4_t vb = svld1_s8_x4(pc, b);
                svmopa_za32_s8_m(0, p8, p8, va, svget4(vb, 0));
                svmopa_za32_s8_m(1, p8, p8, va, svget4(vb, 1));
                svmopa_za32_s8_m(2, p8, p8, va, svget4(vb, 2));
                svmopa_za32_s8_m(3, p8, p8, va, svget4(vb, 3));
            }
            for (int r = 0; r < 16; r++) {
                int32_t *o = y + (size_t)(t0 + r) * N + n0;
                svst1_s32(p32, o,      svread_hor_za32_s32_m(svundef_s32(), p32, 0, r));
                svst1_s32(p32, o + 16, svread_hor_za32_s32_m(svundef_s32(), p32, 1, r));
                svst1_s32(p32, o + 32, svread_hor_za32_s32_m(svundef_s32(), p32, 2, r));
                svst1_s32(p32, o + 48, svread_hor_za32_s32_m(svundef_s32(), p32, 3, r));
            }
        }
        for (; n0 < N; n0 += 16) {
            svzero_za();
            const int8_t *a = xp + t0 * 4, *b = wp + n0 * 4;
            for (int p = 0; p < K / 4; p++, a += MP * 4, b += N * 4)
                svmopa_za32_s8_m(0, p8, p8, svld1_s8(p8, a), svld1_s8(p8, b));
            for (int r = 0; r < 16; r++)
                svst1_s32(p32, y + (size_t)(t0 + r) * N + n0,
                          svread_hor_za32_s32_m(svundef_s32(), p32, 0, r));
        }
    }
}

/* fp32 FMOPA GEMM for attention: y[MP][N] = sum_k a[k] (x) b[k].
 * Uses 2x2 (32x32) ZA tiles whenever MP >= 32 and N >= 32 (optimal for GQA 7:1
 * batched K Q^T [nkp x 112] and P V [112 x 64]). */
__arm_locally_streaming __arm_new("za")
static void sme_gemm_f32(const float *a, int lda, int MP, const float *b, int ldb,
                         float *y, int ldy, int K, int N) {
    const svbool_t p32 = svptrue_b32();
    const svcount_t pc = svptrue_c32();
    int t0 = 0;
    for (; t0 + 32 <= MP; t0 += 32) {
        int n0 = 0;
        for (; n0 + 32 <= N; n0 += 32) {
            svzero_za();
            for (int k = 0; k < K; k++) {
                svfloat32x2_t va = svld1_f32_x2(pc, a + (size_t)k * lda + t0);
                svfloat32x2_t vb = svld1_f32_x2(pc, b + (size_t)k * ldb + n0);
                svfloat32_t a0 = svget2(va, 0), a1 = svget2(va, 1);
                svfloat32_t b0 = svget2(vb, 0), b1 = svget2(vb, 1);
                svmopa_za32_f32_m(0, p32, p32, a0, b0);
                svmopa_za32_f32_m(1, p32, p32, a0, b1);
                svmopa_za32_f32_m(2, p32, p32, a1, b0);
                svmopa_za32_f32_m(3, p32, p32, a1, b1);
            }
            for (int r = 0; r < 16; r++) {
                float *o0 = y + (size_t)(t0 + r) * ldy + n0;
                float *o1 = y + (size_t)(t0 + 16 + r) * ldy + n0;
                svst1_f32(p32, o0,      svread_hor_za32_f32_m(svundef_f32(), p32, 0, r));
                svst1_f32(p32, o0 + 16, svread_hor_za32_f32_m(svundef_f32(), p32, 1, r));
                svst1_f32(p32, o1,      svread_hor_za32_f32_m(svundef_f32(), p32, 2, r));
                svst1_f32(p32, o1 + 16, svread_hor_za32_f32_m(svundef_f32(), p32, 3, r));
            }
        }
        for (; n0 < N; n0 += 16) {
            svzero_za();
            for (int k = 0; k < K; k++) {
                svfloat32x2_t va = svld1_f32_x2(pc, a + (size_t)k * lda + t0);
                svfloat32_t vb = svld1_f32(p32, b + (size_t)k * ldb + n0);
                svmopa_za32_f32_m(0, p32, p32, svget2(va, 0), vb);
                svmopa_za32_f32_m(1, p32, p32, svget2(va, 1), vb);
            }
            for (int r = 0; r < 16; r++) {
                svst1_f32(p32, y + (size_t)(t0 + r) * ldy + n0,
                          svread_hor_za32_f32_m(svundef_f32(), p32, 0, r));
                svst1_f32(p32, y + (size_t)(t0 + 16 + r) * ldy + n0,
                          svread_hor_za32_f32_m(svundef_f32(), p32, 1, r));
            }
        }
    }
    for (; t0 < MP; t0 += 16) {
        int n0 = 0;
        for (; n0 + 64 <= N; n0 += 64) {
            svzero_za();
            for (int k = 0; k < K; k++) {
                svfloat32_t va = svld1_f32(p32, a + (size_t)k * lda + t0);
                svfloat32x4_t vb = svld1_f32_x4(pc, b + (size_t)k * ldb + n0);
                svmopa_za32_f32_m(0, p32, p32, va, svget4(vb, 0));
                svmopa_za32_f32_m(1, p32, p32, va, svget4(vb, 1));
                svmopa_za32_f32_m(2, p32, p32, va, svget4(vb, 2));
                svmopa_za32_f32_m(3, p32, p32, va, svget4(vb, 3));
            }
            for (int r = 0; r < 16; r++) {
                float *o = y + (size_t)(t0 + r) * ldy + n0;
                svst1_f32(p32, o,      svread_hor_za32_f32_m(svundef_f32(), p32, 0, r));
                svst1_f32(p32, o + 16, svread_hor_za32_f32_m(svundef_f32(), p32, 1, r));
                svst1_f32(p32, o + 32, svread_hor_za32_f32_m(svundef_f32(), p32, 2, r));
                svst1_f32(p32, o + 48, svread_hor_za32_f32_m(svundef_f32(), p32, 3, r));
            }
        }
        for (; n0 < N; n0 += 16) {
            svzero_za();
            for (int k = 0; k < K; k++)
                svmopa_za32_f32_m(0, p32, p32, svld1_f32(p32, a + (size_t)k * lda + t0),
                                  svld1_f32(p32, b + (size_t)k * ldb + n0));
            for (int r = 0; r < 16; r++)
                svst1_f32(p32, y + (size_t)(t0 + r) * ldy + n0,
                          svread_hor_za32_f32_m(svundef_f32(), p32, 0, r));
        }
    }
}

__arm_locally_streaming static int sme_svl_words(void) { return (int)svcntsw(); }
#if !defined(__ARM_FEATURE_SME2)
#pragma clang attribute pop
#endif

/* run-time check: CPU + OS support SME2, with the 512-bit streaming vectors
 * (16 fp32 lanes) that sme_gemm's tile layout assumes */
static int sme2_usable(void) {
    int hw = 0;
#if defined(__APPLE__)
    size_t n = sizeof hw;
    if (sysctlbyname("hw.optional.arm.FEAT_SME2", &hw, &n, NULL, 0)) hw = 0;
#elif defined(__linux__)
    hw = (getauxval(AT_HWCAP2) & HWCAP2_SME2) != 0;
#endif
    return hw && sme_svl_words() == 16;
}

/* [K][N] -> [K/2][N][2]: rows 2p and 2p+1 interleaved per column */
static void pack_kpairs(const bf16 *s, bf16 *d, int K, int N) {
    for (int p = 0; p < K / 2; p++)
        for (int j = 0; j < N; j++) {
            d[((size_t)p * N + j) * 2]     = s[(size_t)(2 * p) * N + j];
            d[((size_t)p * N + j) * 2 + 1] = s[(size_t)(2 * p + 1) * N + j];
        }
}

/* [N][K] (output-major, as stored) -> [K/2][N][2]; memcpy: tensors may be 2-byte aligned */
static void pack_omajor(const bf16 *w, int N, int K, bf16 *d) {
    uint32_t *d32 = (uint32_t *)d;
    for (int o = 0; o < N; o++)
        for (int p = 0; p < K / 2; p++)
            memcpy(&d32[(size_t)p * N + o], w + (size_t)o * K + 2 * p, 4);
}

/* NEON 4x4 uint32 transpose helper: packs 4 rows of 4 uint32 (each = 2 bf16 or 4 int8)
 * into transposed [k][MP] layout without strided scalar writes. */
static inline void tr4x4_u32(const uint32_t *r0, const uint32_t *r1,
                             const uint32_t *r2, const uint32_t *r3,
                             uint32_t *d, size_t stride) {
    uint32x4_t a0 = vld1q_u32(r0), a1 = vld1q_u32(r1);
    uint32x4_t a2 = vld1q_u32(r2), a3 = vld1q_u32(r3);
    uint32x4_t t0 = vtrn1q_u32(a0, a1), t1 = vtrn2q_u32(a0, a1);
    uint32x4_t t2 = vtrn1q_u32(a2, a3), t3 = vtrn2q_u32(a2, a3);
    vst1q_u32(d,              vcombine_u32(vget_low_u32(t0), vget_low_u32(t2)));
    vst1q_u32(d + stride,     vcombine_u32(vget_low_u32(t1), vget_low_u32(t3)));
    vst1q_u32(d + 2 * stride, vcombine_u32(vget_high_u32(t0), vget_high_u32(t2)));
    vst1q_u32(d + 3 * stride, vcombine_u32(vget_high_u32(t1), vget_high_u32(t3)));
}

/* m bf16 rows of n -> [n/2][MP][2], rows m..MP zero-padded (NEON 4x4 tiled) */
static void pack_rows(const bf16 *const *rows, int m, int MP, int n, bf16 *d) {
    static const uint32_t zero_row[QD / 2] = {0};
    uint32_t *d32 = (uint32_t *)d;
    const int np = n / 2;
    for (int i = 0; i < MP; i += 4) {
        const uint32_t *r0 = (i     < m) ? (const uint32_t *)rows[i]     : zero_row;
        const uint32_t *r1 = (i + 1 < m) ? (const uint32_t *)rows[i + 1] : zero_row;
        const uint32_t *r2 = (i + 2 < m) ? (const uint32_t *)rows[i + 2] : zero_row;
        const uint32_t *r3 = (i + 3 < m) ? (const uint32_t *)rows[i + 3] : zero_row;
        int p = 0;
        for (; p + 4 <= np; p += 4)
            tr4x4_u32(r0 + p, r1 + p, r2 + p, r3 + p, d32 + (size_t)p * MP + i, (size_t)MP);
        for (; p < np; p++) {
            d32[(size_t)p * MP + i]     = r0[p];
            d32[(size_t)p * MP + i + 1] = r1[p];
            d32[(size_t)p * MP + i + 2] = r2[p];
            d32[(size_t)p * MP + i + 3] = r3[p];
        }
    }
}
#endif
#endif

/* int8 expert GEMM on the vector unit, same operands as sme_gemm_s8 (rows
 * m..MP of x must be zero or are ignored; only rows < m are guaranteed). On
 * NEON a 16-byte W load is 4 columns x 4 k: the SDOT-by-lane operand, with
 * each lane of an x load one token's 4 k. 8 tokens x 8 columns per pass. */
#if defined(HAVE_SDOT)
static void gemm_s8_vec(const int8_t *xp, int MP, int m, const int8_t *wp, int32_t *y, int K, int N) {
    for (int n0 = 0; n0 < N; n0 += 8)
        for (int t0 = 0; t0 < m; t0 += 8) {
            int32x4_t c[8][2];
            for (int i = 0; i < 8; i++) c[i][0] = c[i][1] = vdupq_n_s32(0);
            const int8_t *a = xp + t0 * 4, *b = wp + n0 * 4;
            for (int p = 0; p < K / 4; p++, a += MP * 4, b += N * 4) {
                const int8x16_t x0 = vld1q_s8(a), x1 = vld1q_s8(a + 16);
                const int8x16_t w0 = vld1q_s8(b), w1 = vld1q_s8(b + 16);
#define SD(i, x, l) c[i][0] = vdotq_laneq_s32(c[i][0], w0, x, l); \
                    c[i][1] = vdotq_laneq_s32(c[i][1], w1, x, l);
                SD(0, x0, 0) SD(1, x0, 1) SD(2, x0, 2) SD(3, x0, 3)
                SD(4, x1, 0) SD(5, x1, 1) SD(6, x1, 2) SD(7, x1, 3)
#undef SD
            }
            for (int i = 0; i < 8; i++) {
                vst1q_s32(y + (size_t)(t0 + i) * N + n0,     c[i][0]);
                vst1q_s32(y + (size_t)(t0 + i) * N + n0 + 4, c[i][1]);
            }
        }
}
#else
static void gemm_s8_vec(const int8_t *xp, int MP, int m, const int8_t *wp, int32_t *y, int K, int N) {
    for (int t = 0; t < m; t++)
        for (int n = 0; n < N; n++) {
            int32_t s = 0;
            for (int p = 0; p < K / 4; p++)
                for (int j = 0; j < 4; j++)
                    s += xp[((size_t)p * MP + t) * 4 + j] * wp[((size_t)p * N + n) * 4 + j];
            y[(size_t)t * N + n] = s;
        }
}
#endif

#if defined(CVT_BF16_AVX2)
static void cvt_bf16(const bf16 *w, float *y, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, bf8(w + i));
    for (; i < n; i++) y[i] = b2f(w[i]);
}
#endif

/* --------------------------------------------------------------- parallel */
static int pf_serial = -1;

/* threads that run model code get 8 MiB stacks: the kernels keep ~150 KB of
 * per-block buffers on the stack, and musl's default thread stack is 128 KB */
static void spawn(void *(*fn)(void *), void *arg, int detached) {
    pthread_t th;
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setstacksize(&at, (size_t)8 << 20);
    if (detached) pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
    if (pthread_create(&th, &at, fn, arg)) die("pthread_create failed");
    pthread_attr_destroy(&at);
}

/* P-core-only pthread worker pool (8 MiB stacks, QOS_CLASS_USER_INTERACTIVE on
 * Apple Silicon so E-cores don't cause barrier stragglers or SME contention;
 * caller thread also participates to avoid wake latency on short dispatches). */
#include <stdatomic.h>
static struct {
    pthread_mutex_t mu;
    pthread_cond_t go, done;
    void (*fn)(void *, size_t); void *ctx;
    size_t n; _Atomic size_t next;
    int epoch, running, nworkers, started;
} PP = { .mu = PTHREAD_MUTEX_INITIALIZER,
         .go = PTHREAD_COND_INITIALIZER, .done = PTHREAD_COND_INITIALIZER };

static void *pp_worker(void *arg) {
    (void)arg;
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    int seen = 0;
    for (;;) {
        pthread_mutex_lock(&PP.mu);
        while (PP.epoch == seen) pthread_cond_wait(&PP.go, &PP.mu);
        seen = PP.epoch;
        pthread_mutex_unlock(&PP.mu);
        for (size_t i; (i = atomic_fetch_add_explicit(&PP.next, 1, memory_order_relaxed)) < PP.n; )
            PP.fn(PP.ctx, i);
        pthread_mutex_lock(&PP.mu);
        if (--PP.running == 0) pthread_cond_signal(&PP.done);
        pthread_mutex_unlock(&PP.mu);
    }
    return NULL;
}

static void pool_pfor(size_t n, void (*fn)(void *, size_t), void *ctx) {
    if (n <= 1) { if (n == 1) fn(ctx, 0); return; }
    if (!PP.started) {
        int nth = 0;
        const char *env = getenv("PF_THREADS");
        if (env && *env) nth = atoi(env);
#if defined(__APPLE__)
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        if (nth <= 0) {
            size_t sz = sizeof nth;
            if (sysctlbyname("hw.perflevel0.physicalcpu", &nth, &sz, NULL, 0) != 0 || nth <= 0)
                nth = (int)sysconf(_SC_NPROCESSORS_ONLN);
        }
#else
        if (nth <= 0) nth = (int)sysconf(_SC_NPROCESSORS_ONLN);
#endif
        if (nth < 1) nth = 1;
        if (nth > 64) nth = 64;
        PP.nworkers = nth - 1;
        for (int i = 0; i < PP.nworkers; i++)
            spawn(pp_worker, NULL, 1);
        PP.started = 1;
    }
    if (PP.nworkers == 0) { for (size_t i = 0; i < n; i++) fn(ctx, i); return; }
    pthread_mutex_lock(&PP.mu);
    PP.fn = fn; PP.ctx = ctx; PP.n = n;
    atomic_store_explicit(&PP.next, 0, memory_order_relaxed);
    PP.running = PP.nworkers;
    PP.epoch++;
    pthread_cond_broadcast(&PP.go);
    pthread_mutex_unlock(&PP.mu);
    for (size_t i; (i = atomic_fetch_add_explicit(&PP.next, 1, memory_order_relaxed)) < n; )
        fn(ctx, i);
    pthread_mutex_lock(&PP.mu);
    while (PP.running) pthread_cond_wait(&PP.done, &PP.mu);
    pthread_mutex_unlock(&PP.mu);
}

static void pfor(size_t n, void (*fn)(void *, size_t), void *ctx) {
    if (pf_serial < 0) pf_serial = getenv("PF_SERIAL") != NULL;
    if (!pf_serial) {
#if defined(__APPLE__)
        static int use_pool = -1;
        if (use_pool < 0) { const char *e = getenv("PF_THREADS"); use_pool = (e && *e) ? 1 : 0; }
        if (!use_pool) { dispatch_apply_f(n, DISPATCH_APPLY_AUTO, ctx, fn); return; }
#endif
        pool_pfor(n, fn, ctx);
        return;
    }
    for (size_t i = 0; i < n; i++) fn(ctx, i);
}

/* ------------------------------------------------------------- safetensors */
static void    *st_mmap;   /* page-aligned mmap base of model.safetensors */
static uint8_t *st_base;   /* start of tensor data area */
static char    *st_hdr;    /* JSON header (NUL-terminated copy) */
static size_t  st_size;
static int64_t st_mtime_sec;

#define TOUCH_CHUNK (8u << 20)
typedef struct { const uint8_t *base; size_t len; } TouchCtx;
static void touch_pages(void *ctx, size_t i) {
    const TouchCtx *tc = (const TouchCtx *)ctx;
    volatile const uint8_t *p = tc->base + i * TOUCH_CHUNK;
    size_t n = tc->len - i * TOUCH_CHUNK;
    if (n > TOUCH_CHUNK) n = TOUCH_CHUNK;
    volatile uint8_t s = 0;
    for (size_t o = 0; o < n; o += 16384) s ^= p[o];
    (void)s;
}
static void touch_mem(void *m, size_t len, int do_mlock) {
    madvise(m, len, MADV_WILLNEED);
    TouchCtx tc = { (const uint8_t *)m, len };
    pfor((len + TOUCH_CHUNK - 1) / TOUCH_CHUNK, touch_pages, &tc);
    if (do_mlock) mlock(m, len);   /* best-effort pin; matters for long-running use */
}

static void st_open(const char *path, int eager) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) die("cannot open model.safetensors");
    struct stat sb; fstat(fd, &sb);
    uint64_t hlen;
    if (read(fd, &hlen, 8) != 8) die("bad safetensors");
    void *m = mmap(NULL, (size_t)sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m == MAP_FAILED) die("mmap failed");
    close(fd);
    st_hdr = malloc(hlen + 1);
    memcpy(st_hdr, (uint8_t *)m + 8, hlen);
    st_hdr[hlen] = 0;
    st_mmap = m;
    st_base = (uint8_t *)m + 8 + hlen;
    st_size = (size_t)sb.st_size;
    st_mtime_sec = (int64_t)sb.st_mtime;
    if (eager) touch_mem(m, st_size, 1);
}

/* find tensor by name; verify dtype/element count; return pointer */
static void *st_get(const char *name, const char *dtype, size_t numel) {
    char key[128];
    snprintf(key, sizeof key, "\"%s\":", name);
    char *p = strstr(st_hdr, key);
    if (!p) { fprintf(stderr, "missing tensor %s\n", name); exit(1); }
    p += strlen(key);
    char *dt = strstr(p, "\"dtype\":\"");
    if (!dt || strncmp(dt + 9, dtype, strlen(dtype)) != 0)
        { fprintf(stderr, "dtype mismatch for %s\n", name); exit(1); }
    char *sh = strstr(p, "\"shape\":[");
    size_t n = 1;
    for (char *q = sh + 9; *q && *q != ']'; ) {
        n *= strtoull(q, &q, 10);
        while (*q == ',' || *q == ' ') q++;
    }
    if (n != numel) { fprintf(stderr, "shape mismatch for %s\n", name); exit(1); }
    char *off = strstr(p, "\"data_offsets\":[");
    uint64_t o = strtoull(off + 16, NULL, 10);
    return st_base + o;
}

/* ------------------------------------------------------------------ model */
typedef struct {
    bf16 *attn_norm, *qkv_w, *qkv_b, *attn_out_w, *attn_out_b;
    float *sinks;                      /* [NH] F32, log2 space */
    bf16 *mlp_norm, *gate_w, *gate_b;
    bf16 *w1, *b1;                     /* [NE][D][2W], [NE][2W]  (W = g_ff) */
    bf16 *w2, *b2;                     /* [NE][W][D],  [NE][D]  */
    bf16 *qkv_p, *out_p, *gate_p;      /* SME packings of qkv_w, attn_out_w, gate_w */
} Layer;

static struct {
    bf16 *emb;                         /* [VOCAB][D] */
    Layer L[NL];
    bf16 *fnorm, *unemb;               /* [D], [NC][D] */
} M;

static void model_load(const char *dir, int eager) {
    char path[1024];
    snprintf(path, sizeof path, "%s/model.safetensors", dir);
    st_open(path, eager);
    M.emb   = st_get("embedding.weight", "BF16", (size_t)VOCAB * D);
    M.fnorm = st_get("norm.scale", "BF16", D);
    M.unemb = st_get("unembedding.weight", "BF16", (size_t)NC * D);
    for (int l = 0; l < NL; l++) {
        char nm[64]; Layer *y = &M.L[l];
#define GET(field, suffix, dt, n) \
        (snprintf(nm, sizeof nm, "block.%d.%s", l, suffix), \
         y->field = st_get(nm, dt, n))
        GET(attn_norm,  "attn.norm.scale", "BF16", D);
        GET(qkv_w,      "attn.qkv.weight", "BF16", (size_t)QKVD * D);
        GET(qkv_b,      "attn.qkv.bias",   "BF16", QKVD);
        GET(sinks,      "attn.sinks",      "F32",  NH);
        GET(attn_out_w, "attn.out.weight", "BF16", (size_t)D * QD);
        GET(attn_out_b, "attn.out.bias",   "BF16", D);
        GET(mlp_norm,   "mlp.norm.scale",  "BF16", D);
        GET(gate_w,     "mlp.gate.weight", "BF16", (size_t)NE * D);
        GET(gate_b,     "mlp.gate.bias",   "BF16", NE);
        GET(w1,         "mlp.swiglu.weight","BF16",(size_t)NE * D * 2 * FF);
        GET(b1,         "mlp.swiglu.bias", "BF16", (size_t)NE * 2 * FF);
        GET(w2,         "mlp.out.weight",  "BF16", (size_t)NE * FF * D);
        GET(b2,         "mlp.out.bias",    "BF16", (size_t)NE * D);
#undef GET
    }
}

static uint64_t fnv1a_raw(const uint8_t *s, size_t n) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < n; i++) { h ^= s[i]; h *= 0x100000001b3ULL; }
    return h;
}

/* --trim: keep g_ff of the FF intermediate neurons of every expert, re-packing
 * the expert weights densely so the MoE GEMMs shrink by g_ff/FF. Mask file:
 * "PFTRIM1\0", u32 width, then NL*NE*FF keep bits (LSB first), built by trim.py. */
static void trim_read_mask(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open --trim mask");
    char magic[8]; uint32_t w = 0;
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "PFTRIM1", 8) ||
        fread(&w, 4, 1, f) != 1 || fread(g_trim_bits, 1, sizeof g_trim_bits, f) != sizeof g_trim_bits || fgetc(f) != EOF)
        die("bad --trim mask file");
    fclose(f);
    if (w == 0 || w > FF || w % 8) die("--trim width must be a multiple of 8 in 8..640");
    g_ff = (int)w;
    g_trim_hash = fnv1a_raw(g_trim_bits, sizeof g_trim_bits);
    g_has_trim = 1;
}

static void trim_apply(void) {
    if (!g_has_trim) return;
    uint32_t w = (uint32_t)g_ff;
    for (int l = 0; l < NL; l++) {
        Layer *y = &M.L[l];
        bf16 *w1 = malloc((size_t)NE * D * 2 * w * 2), *b1 = malloc((size_t)NE * 2 * w * 2);
        bf16 *w2 = malloc((size_t)NE * w * D * 2);
        if (!w1 || !b1 || !w2) die("out of memory");
        for (int e = 0; e < NE; e++) {
            int idx[FF], n = 0;
            for (int j = 0; j < FF; j++) {
                size_t b = ((size_t)l * NE + e) * FF + j;
                if (g_trim_bits[b >> 3] >> (b & 7) & 1) idx[n++] = j;
            }
            if (n != (int)w) die("--trim mask: kept-neuron count differs from width");
            const bf16 *s1 = y->w1 + (size_t)e * D * 2 * FF, *sb = y->b1 + (size_t)e * 2 * FF;
            const bf16 *s2 = y->w2 + (size_t)e * FF * D;
            bf16 *d1 = w1 + (size_t)e * D * 2 * w, *db = b1 + (size_t)e * 2 * w;
            for (int k = 0; k < D; k++)
                for (int i = 0; i < n; i++) {   /* gate half, then linear half */
                    d1[(size_t)k * 2 * w + i]     = s1[(size_t)k * 2 * FF + idx[i]];
                    d1[(size_t)k * 2 * w + w + i] = s1[(size_t)k * 2 * FF + FF + idx[i]];
                }
            for (int i = 0; i < n; i++) {
                db[i] = sb[idx[i]]; db[w + i] = sb[FF + idx[i]];
                memcpy(w2 + ((size_t)e * w + i) * D, s2 + (size_t)idx[i] * D, D * sizeof(bf16));
            }
        }
        y->w1 = w1; y->b1 = b1; y->w2 = w2;
    }
}

static void unpin(const void *p, size_t n) {
    uintptr_t pg = (uintptr_t)getpagesize();
    uintptr_t a = ((uintptr_t)p + pg - 1) & ~(pg - 1), b = ((uintptr_t)p + n) & ~(pg - 1);
    if (b > a) { munlock((void *)a, b - a); madvise((void *)a, b - a, MADV_DONTNEED); }
}

#if defined(HAVE_SME)
/* SME (used when sme2_usable(); --exact keeps the reference-matching BFDOT path):
 * re-pack expert weights k-pair interleaved (sme_gemm layout) once at load,
 * after --trim; the mmap'd originals are unpinned so RSS doesn't double. */
static int g_sme;
static bf16 *g_pk[NL][2];
static void pack_expert(void *ctx, size_t i) {
    (void)ctx;
    const int l = (int)(i / NE), W = g_ff;
    const size_t e = i % NE;
    const Layer *y = &M.L[l];
    pack_kpairs(y->w1 + e * D * 2 * W, g_pk[l][0] + e * D * 2 * W, D, 2 * W);
    pack_kpairs(y->w2 + e * W * D,     g_pk[l][1] + e * W * D,     W, D);
}
static void sme_pack(void) {
    if (!sme2_usable()) return;
    const size_t W = (size_t)g_ff;
    const int nl = g_q8 ? Q8_FIRST : NL;   /* --int8 replaced the later experts */
    for (int l = 0; l < nl; l++)
        if (!(g_pk[l][0] = malloc(NE * D * 2 * W * 2)) || !(g_pk[l][1] = malloc(NE * W * D * 2)))
            die("out of memory");
    pfor((size_t)nl * NE, pack_expert, NULL);
    for (int l = 0; l < NL; l++) {     /* dense projections, stored [out][in] */
        Layer *y = &M.L[l];
        if (!(y->qkv_p = malloc((size_t)QKVD * D * 2)) || !(y->out_p = malloc((size_t)D * QD * 2)) ||
            !(y->gate_p = malloc((size_t)NE * D * 2)))
            die("out of memory");
        pack_omajor(y->qkv_w, QKVD, D, y->qkv_p);
        pack_omajor(y->attn_out_w, D, QD, y->out_p);
        pack_omajor(y->gate_w, NE, D, y->gate_p);
    }
    for (int l = 0; l < nl; l++) {
        Layer *y = &M.L[l];
        if (W != FF) { free(y->w1); free(y->w2); }   /* trim_load's copies */
        else { unpin(y->w1, NE * D * 2 * W * 2); unpin(y->w2, NE * W * D * 2); }
        y->w1 = g_pk[l][0]; y->w2 = g_pk[l][1];
    }
    g_sme = 1;
}
#else
#define sme_pack() ((void)0)
#define g_sme 0
#define sme2_usable() 0
#endif

/* --int8 (layers >= Q8_FIRST): expert GEMMs in int8 with exact int32
 * accumulation. Both GEMM inputs are first rotated by an orthonormal
 * Walsh-Hadamard transform H along k (x W = (x H)(H W), H = H^T; the weight
 * side is folded in at load), which spreads outlier channels so max/rms of
 * a row drops to the Gaussian ~3.3 (from 4-20 for x, 11-17 for the SwiGLU
 * output). Then symmetric int8: weights per output column, activations per
 * row, scale max|v| / 127. Weights are stored [K/4][N][4] for sme_gemm_s8 /
 * gemm_s8_vec; both kernels give identical results. Layers 0-1 stay bf16:
 * quantizing either one alone moves the output 3-10x more than any later
 * layer does. */
static int8_t *g_w8[NL][2];
static float  *g_s8[NL][2];
/* in-place orthonormal Walsh-Hadamard transform on blocks of the largest
 * power of two (<= 128) dividing n: n rows of stride s, cols columns each */
static int had_blk(int n) { int b = n & -n; return b > 128 ? 128 : b; }
static void fwht(float *x, int n, size_t s, int cols) {
    const int B = had_blk(n);
    const float sc = 1.0f / sqrtf((float)B);
    for (int o = 0; o < n; o += B)
        for (int len = 1; len < B; len <<= 1)
            for (int i = o; i < o + B; i += 2 * len)
                for (int j = i; j < i + len; j++) {
                    float *a = x + (size_t)j * s, *b = x + (size_t)(j + len) * s;
                    for (int c = 0; c < cols; c++) { float u = a[c], v = b[c]; a[c] = u + v; b[c] = u - v; }
                }
    for (int j = 0; j < n; j++)
        for (int c = 0; c < cols; c++) x[(size_t)j * s + c] *= sc;
}
/* fwht of one contiguous row (n % 8 == 0): butterflies of span 1 and 2 inside
 * each 4-lane vector, wider spans between vectors */
static void fwht_row(float *x, int n) {
#if defined(__aarch64__)
    const int B = had_blk(n);
    for (int i = 0; i < n; i += 4) {
        float32x4_t v = vld1q_f32(x + i), r = vrev64q_f32(v);
        v = vtrn1q_f32(vaddq_f32(v, r), vsubq_f32(v, r));          /* span 1 */
        float32x4_t w = vextq_f32(v, v, 2);
        vst1q_f32(x + i, vcombine_f32(vget_low_f32(vaddq_f32(v, w)),
                                      vget_low_f32(vsubq_f32(v, w)))); /* span 2 */
    }
    for (int len = 4; len < B; len <<= 1)
        for (int o = 0; o < n; o += 2 * len)
            for (int j = o; j < o + len; j += 4) {
                float32x4_t a = vld1q_f32(x + j), b = vld1q_f32(x + j + len);
                vst1q_f32(x + j, vaddq_f32(a, b));
                vst1q_f32(x + j + len, vsubq_f32(a, b));
            }
    const float32x4_t sc = vdupq_n_f32(1.0f / sqrtf((float)B));
    for (int i = 0; i < n; i += 4) vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), sc));
#else
    fwht(x, n, 1, 1);
#endif
}
static void q8_mat(const bf16 *w, int K, int N, int8_t *d, float *s) {   /* w [K][N] */
    float mx[2 * FF] = {0};
    float *f = malloc((size_t)K * N * 4);
    if (!f) die("out of memory");
    for (size_t i = 0; i < (size_t)K * N; i++) f[i] = b2f(w[i]);
    fwht(f, K, (size_t)N, N);
    for (int k = 0; k < K; k++)
        for (int n = 0; n < N; n++) mx[n] = fmaxf(mx[n], fabsf(f[(size_t)k * N + n]));
    for (int n = 0; n < N; n++) s[n] = mx[n] > 0 ? mx[n] / 127 : 1;
    for (int k = 0; k < K; k++)
        for (int n = 0; n < N; n++)
            d[((size_t)(k / 4) * N + n) * 4 + k % 4] = (int8_t)lrintf(f[(size_t)k * N + n] / s[n]);
    free(f);
}
static void q8_expert(void *ctx, size_t i) {
    (void)ctx;
    const int l = Q8_FIRST + (int)(i / NE), W = g_ff;
    const size_t e = i % NE;
    const Layer *y = &M.L[l];
    q8_mat(y->w1 + e * D * 2 * W, D, 2 * W, g_w8[l][0] + e * D * 2 * W, g_s8[l][0] + e * 2 * W);
    q8_mat(y->w2 + e * W * D,     W, D,     g_w8[l][1] + e * W * D,     g_s8[l][1] + e * D);
}
static void q8_pack_into(void) {
    const size_t W = (size_t)g_ff;
    pfor((size_t)(NL - Q8_FIRST) * NE, q8_expert, NULL);
    for (int l = Q8_FIRST; l < NL; l++) {
        Layer *y = &M.L[l];
        if (W != FF) { if (!g_metal) { free(y->w1); free(y->w2); } }
        else if (!g_metal) { unpin(y->w1, NE * D * 2 * W * 2); unpin(y->w2, NE * W * D * 2); }
        y->w1 = y->w2 = NULL;
    }
}
static void q8_pack(void) {
    const size_t W = (size_t)g_ff;
    for (int l = Q8_FIRST; l < NL; l++)
        if (!(g_w8[l][0] = malloc(NE * D * 2 * W)) || !(g_w8[l][1] = malloc(NE * W * D)) ||
            !(g_s8[l][0] = malloc(NE * 2 * W * 4)) || !(g_s8[l][1] = malloc(NE * D * 4)))
            die("out of memory");
    q8_pack_into();
}

/* Pre-packed weight cache: mmap'd directly into packed SME / int8 layout,
 * skipping runtime FWHT + quantization + k-pair repacking on every launch. */
typedef struct {
    char     magic[8];     /* "PFWC0001" */
    uint64_t src_size;
    int64_t  src_mtime;
    uint64_t trim_hash;
    uint32_t flags;        /* bit0: sme, bit1: q8, bit2: trim, bits 8..15: Q8_FIRST */
    uint32_t ff;
    uint64_t total_bytes;
} WCacheHdr;

static size_t al64(size_t n) { return (n + 63u) & ~(size_t)63u; }

/* Compute total cache size and (if base != NULL) bind packed tensor pointers.
 * When bind_layer_w is set, also binds M.L[l].w1/w2/b1 (cache-hit path); on
 * cache-miss, leaves M.L[l].w1/w2 pointing at raw safetensors until packed. */
static size_t wcache_layout(uint8_t *base, int want_sme, int want_q8, int has_trim, int bind_layer_w) {
    const size_t W = (size_t)g_ff;
    size_t off = al64(sizeof(WCacheHdr));
#define TAKE(ptr, type, bytes) do { \
        if (base) (ptr) = (type *)(base + off); \
        off += al64(bytes); \
    } while (0)
    if (has_trim) {
        for (int l = 0; l < NL; l++) {
            bf16 *p = NULL;
            TAKE(p, bf16, (size_t)NE * 2 * W * 2);
            if (base && bind_layer_w) M.L[l].b1 = p;
        }
    }
#if defined(HAVE_SME)
    if (want_sme) {
        const int nl = want_q8 ? Q8_FIRST : NL;
        for (int l = 0; l < NL; l++) {
            TAKE(M.L[l].qkv_p,  bf16, (size_t)QKVD * D * 2);
            TAKE(M.L[l].out_p,  bf16, (size_t)D * QD * 2);
            TAKE(M.L[l].gate_p, bf16, (size_t)NE * D * 2);
        }
        for (int l = 0; l < nl; l++) {
            TAKE(g_pk[l][0], bf16, (size_t)NE * D * 2 * W * 2);
            TAKE(g_pk[l][1], bf16, (size_t)NE * W * D * 2);
            if (base && bind_layer_w) { M.L[l].w1 = g_pk[l][0]; M.L[l].w2 = g_pk[l][1]; }
        }
    }
#else
    (void)want_sme; (void)bind_layer_w;
#endif
    if (want_q8) {
        for (int l = Q8_FIRST; l < NL; l++) {
            TAKE(g_w8[l][0], int8_t, (size_t)NE * D * 2 * W);
            TAKE(g_w8[l][1], int8_t, (size_t)NE * W * D);
            TAKE(g_s8[l][0], float,  (size_t)NE * 2 * W * 4);
            TAKE(g_s8[l][1], float,  (size_t)NE * D * 4);
            if (base && bind_layer_w) { M.L[l].w1 = M.L[l].w2 = NULL; }
        }
    }
#undef TAKE
    return off;
}

static void write_all(int fd, const uint8_t *p, size_t n) {
    while (n > 0) {
        size_t chunk = n > (64u << 20) ? (64u << 20) : n;
        ssize_t w = write(fd, p, chunk);
        if (w <= 0) return;
        p += (size_t)w; n -= (size_t)w;
    }
}

static void weights_prepare(const char *dir, int exact, int eager) {
    int want_sme = !exact && sme2_usable();
    int want_q8 = g_q8;
    int use_cache = !g_no_cache && !g_calib && (want_sme || want_q8);
    if (!use_cache) {
        if (g_has_trim) trim_apply();
        if (want_q8) q8_pack();
        if (want_sme) sme_pack();
        return;
    }
    uint32_t flags = (uint32_t)(want_sme ? 1 : 0) | (uint32_t)(want_q8 ? 2 : 0) |
                     (uint32_t)(g_has_trim ? 4 : 0) | ((uint32_t)Q8_FIRST << 8);
    size_t total = wcache_layout(NULL, want_sme, want_q8, g_has_trim, 0);
    char cpath[1200];
    snprintf(cpath, sizeof cpath, "%s/.pf_w_s%d_q%d_w%d.cache", dir, want_sme, want_q8, g_ff);

    int fd = open(cpath, O_RDONLY);
    if (fd >= 0) {
        struct stat sb;
        if (fstat(fd, &sb) == 0 && (size_t)sb.st_size == total) {
            void *m = mmap(NULL, total, PROT_READ, MAP_PRIVATE, fd, 0);
            if (m != MAP_FAILED) {
                const WCacheHdr *h = (const WCacheHdr *)m;
                if (memcmp(h->magic, "PFWC0001", 8) == 0 &&
                    h->src_size == (uint64_t)st_size && h->src_mtime == st_mtime_sec &&
                    h->trim_hash == g_trim_hash && h->flags == flags &&
                    h->ff == (uint32_t)g_ff && h->total_bytes == (uint64_t)total) {
                    close(fd);
                    wcache_layout((uint8_t *)m, want_sme, want_q8, g_has_trim, 1);
#if defined(HAVE_SME)
                    if (want_sme) g_sme = 1;
#endif
                    if (eager) touch_mem(m, total, 1);
                    return;
                }
                munmap(m, total);
            }
        }
        close(fd);
    }

    /* Cache miss: pack into one contiguous buffer, then persist atomically. */
    uint8_t *buf = malloc(total);
    if (!buf) die("out of memory");
    memset(buf, 0, al64(sizeof(WCacheHdr)));
    if (g_has_trim) trim_apply();
    wcache_layout(buf, want_sme, want_q8, g_has_trim, 0);
    if (g_has_trim) {
        size_t off = al64(sizeof(WCacheHdr));
        for (int l = 0; l < NL; l++) {
            size_t nb = (size_t)NE * 2 * (size_t)g_ff * 2;
            memcpy(buf + off, M.L[l].b1, nb);
            free(M.L[l].b1);
            M.L[l].b1 = (bf16 *)(buf + off);
            off += al64(nb);
        }
    }
    if (want_q8) q8_pack_into();
#if defined(HAVE_SME)
    if (want_sme) {
        const size_t W = (size_t)g_ff;
        const int nl = want_q8 ? Q8_FIRST : NL;
        pfor((size_t)nl * NE, pack_expert, NULL);
        for (int l = 0; l < NL; l++) {
            Layer *y = &M.L[l];
            pack_omajor(y->qkv_w, QKVD, D, y->qkv_p);
            pack_omajor(y->attn_out_w, D, QD, y->out_p);
            pack_omajor(y->gate_w, NE, D, y->gate_p);
        }
        for (int l = 0; l < nl; l++) {
            Layer *y = &M.L[l];
            if (W != FF) { if (!g_metal) { free(y->w1); free(y->w2); } }
            else if (!g_metal) { unpin(y->w1, NE * D * 2 * W * 2); unpin(y->w2, NE * W * D * 2); }
            y->w1 = g_pk[l][0]; y->w2 = g_pk[l][1];
        }
        g_sme = 1;
    }
#endif
    WCacheHdr hdr = { .src_size = (uint64_t)st_size,
                      .src_mtime = st_mtime_sec, .trim_hash = g_trim_hash,
                      .flags = flags, .ff = (uint32_t)g_ff, .total_bytes = (uint64_t)total };
    memcpy(hdr.magic, "PFWC0001", 8);
    memcpy(buf, &hdr, sizeof hdr);
    char tpath[1280];
    snprintf(tpath, sizeof tpath, "%s.tmp.%d", cpath, (int)getpid());
    int wfd = open(tpath, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (wfd >= 0) {
        write_all(wfd, buf, total);
        struct stat wsb;
        int ok = (fstat(wfd, &wsb) == 0 && (size_t)wsb.st_size == total);
        close(wfd);
        if (ok) rename(tpath, cpath);
        else unlink(tpath);
    }
}
static void gemm_s8(const int8_t *xp, int MP, int m, const int8_t *wp, int32_t *y, int K, int N) {
#if defined(HAVE_SME)
    if (g_sme) { sme_gemm_s8(xp, MP, wp, y, K, N); return; }
#endif
    gemm_s8_vec(xp, MP, m, wp, y, K, N);
}
/* symmetric per-row int8 (n % 8 == 0): q = round(x * 127 / max|x|), *s = max|x| / 127 */
static void q8_row(const float *x, int n, int8_t *q, float *s) {
#if defined(__aarch64__)
    float32x4_t vm = vdupq_n_f32(0);
    for (int i = 0; i < n; i += 4) vm = vmaxq_f32(vm, vabsq_f32(vld1q_f32(x + i)));
    const float mx = vmaxvq_f32(vm);
    const float32x4_t inv = vdupq_n_f32(mx > 0 ? 127.0f / mx : 0.0f);
    for (int i = 0; i < n; i += 8) {       /* round to nearest even, like rintf */
        int32x4_t a = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i), inv));
        int32x4_t b = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 4), inv));
        vst1_s8(q + i, vqmovn_s16(vcombine_s16(vqmovn_s32(a), vqmovn_s32(b))));
    }
#else
    float mx = 0;
    for (int i = 0; i < n; i++) mx = fmaxf(mx, fabsf(x[i]));
    const float inv = mx > 0 ? 127.0f / mx : 0.0f;
    for (int i = 0; i < n; i++) q[i] = (int8_t)(int32_t)rintf(x[i] * inv);
#endif
    *s = mx / 127.0f;
}

/* --calib: per-neuron importance E[gate * |h_j|] * ||W2 row j||, normalized per
 * token so stats from several corpora can be summed with equal weight (trim.py).
 * A tiny ||W2|| term breaks ties for neurons the corpus never reached. Needs
 * the bf16 experts: main rejects --calib with --trim or --int8. */
static void calib_write(const char *path, size_t ntok) {
    FILE *f = fopen(path, "wb");
    if (!f) die("cannot write --calib stats");
    for (int l = 0; l < NL; l++)
        for (int e = 0; e < NE; e++)
            for (int j = 0; j < FF; j++) {
                const bf16 *w2 = M.L[l].w2 + (size_t)e * FF * D;
                double n2 = 0;
                for (int i = 0; i < D; i++) {   /* row j of [FF][D], or of its SME [FF/2][D][2] packing */
                    size_t k = g_sme ? ((size_t)(j / 2) * D + i) * 2 + (j & 1) : (size_t)j * D + i;
                    float v = b2f(w2[k]);
                    n2 += (double)v * v;
                }
                float s = (float)((g_calib[l][e][j] / (double)(ntok ? ntok : 1) + 1e-12) * sqrt(n2));
                fwrite(&s, sizeof s, 1, f);
            }
    if (fclose(f)) die("cannot write --calib stats");
}

/* --------------------------------------------------------- unicode classes */
#define FL_L  1
#define FL_N  2
#define FL_U  4   /* Lu|Lt|Lm|Lo|M  */
#define FL_D  8   /* Ll|Lm|Lo|M     */
#define FL_WS 16

static uint8_t uc_ascii[128];
static int uc_ascii_ready;
static int uc_flags_slow(uint32_t cp) {
    int lo = 0, hi = UC_NRUNS;
    while (lo + 1 < hi) {           /* last run with start <= cp */
        int mid = (lo + hi) / 2;
        if (uc_start[mid] <= cp) lo = mid; else hi = mid;
    }
    return uc_flag[lo];
}
static void uc_init(void) {
    if (uc_ascii_ready) return;
    for (uint32_t c = 0; c < 128; c++) uc_ascii[c] = (uint8_t)uc_flags_slow(c);
    uc_ascii_ready = 1;
}
static inline int uc_flags(uint32_t cp) {
    return cp < 128 ? uc_ascii[cp] : uc_flags_slow(cp);
}

/* decode one UTF-8 codepoint at s[0..n); returns bytes consumed (1 on error) */
static int utf8_dec(const uint8_t *s, size_t n, uint32_t *cp) {
    uint8_t c = s[0];
    if (c < 0x80) { *cp = c; return 1; }
    int len = (c >= 0xF0) ? 4 : (c >= 0xE0) ? 3 : (c >= 0xC0) ? 2 : 1;
    if (len == 1 || (size_t)len > n) { *cp = 0xFFFD; return 1; }
    static const uint32_t mask[5] = {0, 0x7F, 0x1F, 0x0F, 0x07};
    uint32_t v = c & mask[len];
    for (int i = 1; i < len; i++) {
        if ((s[i] & 0xC0) != 0x80) { *cp = 0xFFFD; return 1; }
        v = (v << 6) | (s[i] & 0x3F);
    }
    *cp = v;
    return len;
}

/* -------------------------------------------------------------- tokenizer */
#define HASH_BITS 19
#define HASH_SLOTS (1u << HASH_BITS)
/* 16-byte cache-line-aligned slot (4 slots/cacheline, 8 MB total fits in M4 L2!):
 *   key8    = exact first min(len, 8) bytes zero-padded (eliminates arena chase + memcmp on ~95% of lookups!)
 *   rank    = BPE rank (-1 = empty)
 *   off_len = (arena_off << 8) | (len & 0xFF)  (supports <=16 MB arena, <=255-byte tokens) */
typedef struct { uint64_t key8; int32_t rank; uint32_t off_len; } TkSlot;
static TkSlot  *tk_slot;
static uint8_t *tk_arena;
static int32_t *tk_rank1;   /* [256]   direct O(1) 1-byte rank table (1 KB, L1 resident!) */
static int32_t *tk_rank2;   /* [65536] direct O(1) 2-byte rank table (256 KB, L2 resident!) */
static int tk_max_len;

static inline uint64_t tk_pack_key8(const uint8_t *s, size_t n) {
    uint64_t k = 0;
    size_t m = n < 8 ? n : 8;
    /* Branchless-friendly small copy compiled to 1-2 ldr instructions on arm64 */
    memcpy(&k, s, m);
    return k;
}

static inline uint64_t tk_hash(const uint8_t *s, size_t n, uint64_t k8) {
    uint64_t h = k8 ^ ((uint64_t)n * 0x9e3779b97f4a7c15ULL);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    if (__builtin_expect(n > 8, 0)) {
        for (size_t i = 8; i < n; i++) { h ^= s[i]; h *= 0x100000001b3ULL; }
    }
    return h ^ (h >> 27);
}

static inline int32_t tk_rank(const uint8_t *s, size_t n) {
    if (__builtin_expect(n == 1, 0)) return tk_rank1[s[0]];
    if (n == 2) return tk_rank2[((uint32_t)s[0] << 8) | s[1]];
    if (__builtin_expect(n == 0 || (int)n > tk_max_len, 0)) return -1;
    uint64_t k8 = tk_pack_key8(s, n);
    uint64_t h  = tk_hash(s, n, k8);
    uint32_t mask = HASH_SLOTS - 1u;
    for (uint32_t i = (uint32_t)h & mask; ; i = (i + 1u) & mask) {
        int32_t r = tk_slot[i].rank;
        if (r < 0) return -1;
        if (tk_slot[i].key8 == k8 && (tk_slot[i].off_len & 0xFFu) == (uint32_t)n) {
            if (n <= 8 || memcmp(tk_arena + (tk_slot[i].off_len >> 8) + 8, s + 8, n - 8) == 0)
                return r;
        }
    }
}

static void tk_insert(const uint8_t *s, size_t n, int32_t rank, uint32_t arena_off) {
    if (n == 1) tk_rank1[s[0]] = rank;
    else if (n == 2) tk_rank2[((uint32_t)s[0] << 8) | s[1]] = rank;
    uint64_t k8 = tk_pack_key8(s, n);
    uint64_t h  = tk_hash(s, n, k8);
    uint32_t mask = HASH_SLOTS - 1u;
    for (uint32_t i = (uint32_t)h & mask; ; i = (i + 1u) & mask) {
        if (tk_slot[i].rank < 0) {
            tk_slot[i].key8 = k8;
            tk_slot[i].rank = rank;
            tk_slot[i].off_len = (arena_off << 8) | ((uint32_t)n & 0xFFu);
            return;
        }
    }
}

static const int B64[256] = {
    ['A']=0,['B']=1,['C']=2,['D']=3,['E']=4,['F']=5,['G']=6,['H']=7,['I']=8,
    ['J']=9,['K']=10,['L']=11,['M']=12,['N']=13,['O']=14,['P']=15,['Q']=16,
    ['R']=17,['S']=18,['T']=19,['U']=20,['V']=21,['W']=22,['X']=23,['Y']=24,
    ['Z']=25,['a']=26,['b']=27,['c']=28,['d']=29,['e']=30,['f']=31,['g']=32,
    ['h']=33,['i']=34,['j']=35,['k']=36,['l']=37,['m']=38,['n']=39,['o']=40,
    ['p']=41,['q']=42,['r']=43,['s']=44,['t']=45,['u']=46,['v']=47,['w']=48,
    ['x']=49,['y']=50,['z']=51,['0']=52,['1']=53,['2']=54,['3']=55,['4']=56,
    ['5']=57,['6']=58,['7']=59,['8']=60,['9']=61,['+']=62,['/']=63,
};

typedef struct {
    char     magic[8];     /* "PFTK0002" */
    uint64_t src_size;
    int64_t  src_mtime;
    uint32_t arena_len;
    int32_t  max_len;
} TkCacheHdr;

static void tk_load(const char *dir) {
    uc_init();
    char path[1024], cpath[1200];
    snprintf(path, sizeof path, "%s/o200k_base.tiktoken", dir);
    struct stat sb;
    if (stat(path, &sb) != 0) die("cannot open o200k_base.tiktoken");
    snprintf(cpath, sizeof cpath, "%s/.pf_tk.cache", dir);
    size_t r1_bytes = 256u * sizeof(int32_t);
    size_t r2_bytes = 65536u * sizeof(int32_t);
    size_t base_sz = al64(sizeof(TkCacheHdr)) + HASH_SLOTS * sizeof(TkSlot) + r1_bytes + r2_bytes;
    if (!g_no_cache) {
        int cfd = open(cpath, O_RDONLY);
        if (cfd >= 0) {
            struct stat csb;
            if (fstat(cfd, &csb) == 0 && (size_t)csb.st_size > base_sz) {
                void *m = mmap(NULL, (size_t)csb.st_size, PROT_READ, MAP_PRIVATE, cfd, 0);
                if (m != MAP_FAILED) {
                    const TkCacheHdr *h = (const TkCacheHdr *)m;
                    if (memcmp(h->magic, "PFTK0002", 8) == 0 &&
                        h->src_size == (uint64_t)sb.st_size && h->src_mtime == (int64_t)sb.st_mtime &&
                        base_sz + h->arena_len == (size_t)csb.st_size) {
                        close(cfd);
                        uint8_t *p = (uint8_t *)m + al64(sizeof(TkCacheHdr));
                        tk_slot  = (TkSlot *)p;  p += HASH_SLOTS * sizeof(TkSlot);
                        tk_rank1 = (int32_t *)p; p += r1_bytes;
                        tk_rank2 = (int32_t *)p; p += r2_bytes;
                        tk_arena = p;
                        tk_max_len = h->max_len;
                        return;
                    }
                    munmap(m, (size_t)csb.st_size);
                }
            }
            close(cfd);
        }
    }
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open o200k_base.tiktoken");
    long sz = (long)sb.st_size;
    char *buf = malloc((size_t)sz + 1);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) die("short read on tiktoken file");
    buf[sz] = 0; fclose(f);
    tk_slot  = malloc(HASH_SLOTS * sizeof(TkSlot));
    tk_rank1 = malloc(r1_bytes);
    tk_rank2 = malloc(r2_bytes);
    tk_arena = malloc((size_t)sz);  /* decoded tokens are smaller than base64 text */
    if (!tk_slot || !tk_rank1 || !tk_rank2 || !tk_arena) die("out of memory");
    for (uint32_t i = 0; i < HASH_SLOTS; i++) { tk_slot[i].key8 = 0; tk_slot[i].rank = -1; tk_slot[i].off_len = 0; }
    for (uint32_t i = 0; i < 256u; i++) tk_rank1[i] = -1;
    for (uint32_t i = 0; i < 65536u; i++) tk_rank2[i] = -1;
    uint32_t apos = 0;
    for (char *line = buf; line < buf + sz; ) {
        char *sp = strchr(line, ' ');
        char *nl = strchr(line, '\n');
        if (!sp || !nl) break;
        uint32_t start = apos;
        uint32_t acc = 0; int nb = 0;
        for (char *q = line; q < sp; q++) {
            if (*q == '=') break;
            acc = (acc << 6) | (uint32_t)B64[(uint8_t)*q];
            if (++nb == 4) {
                tk_arena[apos++] = acc >> 16;
                tk_arena[apos++] = (acc >> 8) & 0xFF;
                tk_arena[apos++] = acc & 0xFF;
                acc = 0; nb = 0;
            }
        }
        if (nb == 3) { tk_arena[apos++] = acc >> 10; tk_arena[apos++] = (acc >> 2) & 0xFF; }
        else if (nb == 2) { tk_arena[apos++] = acc >> 4; }
        int32_t rank = (int32_t)strtol(sp + 1, NULL, 10);
        int len = (int)(apos - start);
        if (len > 255 || start >= (1u << 24)) die("tiktoken vocab exceeds slot limits");
        if (len > tk_max_len) tk_max_len = len;
        tk_insert(tk_arena + start, apos - start, rank, start);
        line = nl + 1;
    }
    free(buf);
    if (!g_no_cache) {
        char tpath[1280];
        snprintf(tpath, sizeof tpath, "%s.tmp.%d", cpath, (int)getpid());
        int wfd = open(tpath, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (wfd >= 0) {
            uint8_t hbuf[64] = {0};
            TkCacheHdr hdr = { .src_size = (uint64_t)sb.st_size,
                               .src_mtime = (int64_t)sb.st_mtime, .arena_len = apos,
                               .max_len = tk_max_len };
            memcpy(hdr.magic, "PFTK0002", 8);
            memcpy(hbuf, &hdr, sizeof hdr);
            size_t expect = base_sz + apos;
            write_all(wfd, hbuf, al64(sizeof(TkCacheHdr)));
            write_all(wfd, (const uint8_t *)tk_slot, HASH_SLOTS * sizeof(TkSlot));
            write_all(wfd, (const uint8_t *)tk_rank1, r1_bytes);
            write_all(wfd, (const uint8_t *)tk_rank2, r2_bytes);
            write_all(wfd, tk_arena, apos);
            struct stat wsb;
            int ok = (fstat(wfd, &wsb) == 0 && (size_t)wsb.st_size == expect);
            close(wfd);
            if (ok) rename(tpath, cpath);
            else unlink(tpath);
        }
    }
}

/* --- o200k_base pretokenizer: hand-compiled scanner for
 * [^\r\nLN]?[U]*[D]+('s..)?|[^\r\nLN]?[U]+[D]*('s..)?|N{1,3}| ?[^\sLN]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
 */
typedef struct { uint32_t cp; int len, flags; } Ch;
static inline Ch peek(const uint8_t *s, size_t i, size_t n) {
    Ch c = {0, 0, 0};
    if (i >= n) return c;
    c.len = utf8_dec(s + i, n - i, &c.cp);
    c.flags = uc_flags(c.cp);
    return c;
}

/* optional (?i:'s|'t|'re|'ve|'m|'ll|'d) */
static size_t suffix_len(const uint8_t *s, size_t i, size_t n) {
    if (i >= n || s[i] != '\'') return 0;
    if (i + 1 < n) {
        uint8_t a = s[i + 1] | 0x20;
        if (a == 's' || a == 't' || a == 'm' || a == 'd') {
            if (a == 't' || a == 'r' || a == 'v' || a == 'l') { /* unreachable for t */ }
            /* 're / 've / 'll take priority handling below */
        }
        uint8_t b = (i + 2 < n) ? (s[i + 2] | 0x20) : 0;
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l'))
            return 3;
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
    }
    return 0;
}

/* word alt: U*D+ (v=1) or U+D* (v=2) starting at i; returns end or 0 */
static size_t word_body(const uint8_t *s, size_t i, size_t n, int v) {
    size_t ustart = i;
    size_t upos[512]; int nup = 0;          /* codepoint boundaries in U-run */
    while (i < n && nup < 511) {
        Ch c = peek(s, i, n);
        if (!(c.flags & FL_U)) break;
        upos[nup++] = i;
        i += c.len;
    }
    size_t uend = i;
    if (v == 2) {                            /* U+D*: need >=1 U, then greedy D */
        if (nup == 0) return 0;
        while (i < n) {
            Ch c = peek(s, i, n);
            if (!(c.flags & FL_D)) break;
            i += c.len;
        }
        return i + suffix_len(s, i, n) - 0;
    }
    /* v==1: U*D+ with backtracking: largest q in [ustart..uend] with s[q] in D */
    size_t q = uend; int found = 0;
    Ch c = peek(s, q, n);
    if (q < n && (c.flags & FL_D)) found = 1;
    if (!found) {
        for (int k = nup - 1; k >= 0; k--) {
            c = peek(s, upos[k], n);
            if (c.flags & FL_D) { q = upos[k]; found = 1; break; }
        }
    }
    if (!found) return 0;
    (void)ustart;
    i = q;
    while (i < n) {
        c = peek(s, i, n);
        if (!(c.flags & FL_D)) break;
        i += c.len;
    }
    return i + suffix_len(s, i, n);
}

/* next pretoken starting at i; returns end (>i) */
static size_t pretok_next(const uint8_t *s, size_t i, size_t n) {
    /* Pure-ASCII fast path (exact match to o200k_base regex for ~85% of tokens; falls back on >=0x80!) */
    uint8_t b0 = s[i];
    if (b0 < 0x80) {
        /* Fast alt3: ASCII digits N{1,3} (provided next byte isn't non-ASCII Unicode digit) */
        if (b0 >= '0' && b0 <= '9') {
            size_t p = i + 1;
            if (p < n && s[p] >= '0' && s[p] <= '9') {
                p++;
                if (p < n && s[p] >= '0' && s[p] <= '9') p++;
            }
            if (p >= n || s[p] < 0x80 || (p - i) == 3) return p;
        }
        /* Fast alt1: optional non-letter/digit/CR/LF ASCII prefix + optional 1 ASCII upper + [a-z]+ + suffix */
        int is_lo0 = (b0 >= 'a' && b0 <= 'z');
        int is_up0 = (b0 >= 'A' && b0 <= 'Z');
        int is_pfx0 = (!is_lo0 && !is_up0 && !(b0 >= '0' && b0 <= '9') && b0 != '\r' && b0 != '\n');
        if (is_lo0) {
            size_t p = i + 1;
            while (p < n && s[p] >= 'a' && s[p] <= 'z') p++;
            if (p >= n || s[p] < 0x80) return p + suffix_len(s, p, n);
        } else if (is_pfx0 && i + 1 < n && s[i + 1] < 0x80) {
            uint8_t b1 = s[i + 1];
            if (b1 >= 'a' && b1 <= 'z') {
                size_t p = i + 2;
                while (p < n && s[p] >= 'a' && s[p] <= 'z') p++;
                if (p >= n || s[p] < 0x80) return p + suffix_len(s, p, n);
            } else if (b1 >= 'A' && b1 <= 'Z' && i + 2 < n && s[i + 2] >= 'a' && s[i + 2] <= 'z') {
                size_t p = i + 3;
                while (p < n && s[p] >= 'a' && s[p] <= 'z') p++;
                if (p >= n || s[p] < 0x80) return p + suffix_len(s, p, n);
            }
        } else if (is_up0 && i + 1 < n && s[i + 1] >= 'a' && s[i + 1] <= 'z') {
            size_t p = i + 2;
            while (p < n && s[p] >= 'a' && s[p] <= 'z') p++;
            if (p >= n || s[p] < 0x80) return p + suffix_len(s, p, n);
        }
    }
    Ch c0 = peek(s, i, n);
    int pfx_ok = c0.cp != '\r' && c0.cp != '\n' && !(c0.flags & (FL_L | FL_N));
    size_t e;
    /* alt1: [^\r\nLN]? U* D+ sfx? — with prefix, then without */
    if (pfx_ok && (e = word_body(s, i + c0.len, n, 1)) > 0) return e;
    if ((e = word_body(s, i, n, 1)) > i) return e;
    /* alt2: [^\r\nLN]? U+ D* sfx? */
    if (pfx_ok && (e = word_body(s, i + c0.len, n, 2)) > 0) return e;
    if ((e = word_body(s, i, n, 2)) > i) return e;
    /* alt3: N{1,3} */
    if (c0.flags & FL_N) {
        size_t p = i;
        for (int k = 0; k < 3 && p < n; k++) {
            Ch c = peek(s, p, n);
            if (!(c.flags & FL_N)) break;
            p += c.len;
        }
        return p;
    }
    /* alt4: " "? [^\s L N]+ [\r\n/]* */
    {
        size_t p = i;
        if (s[p] == ' ') p++;
        size_t run = p;
        while (run < n) {
            Ch c = peek(s, run, n);
            if ((c.flags & (FL_WS | FL_L | FL_N))) break;
            run += c.len;
        }
        if (run > p) {
            while (run < n && (s[run] == '\r' || s[run] == '\n' || s[run] == '/')) run++;
            return run;
        }
    }
    /* whitespace alts: maximal \s run */
    if (c0.flags & FL_WS) {
        size_t j = i, last_nl_end = 0, nws = 0, prev = i;
        while (j < n) {
            Ch c = peek(s, j, n);
            if (!(c.flags & FL_WS)) break;
            prev = j;
            j += c.len;
            nws++;
            if (c.cp == '\r' || c.cp == '\n') last_nl_end = j;
        }
        if (last_nl_end > 0) return last_nl_end;          /* alt5: \s*[\r\n]+ */
        if (j >= n) return j;                             /* alt6 at EOT      */
        if (nws >= 2) return prev;                        /* alt6: drop last  */
        return j;                                         /* alt7: \s+        */
    }
    /* fallback: single (invalid?) byte/codepoint */
    return i + (c0.len > 0 ? (size_t)c0.len : 1);
}

/* BPE-encode s[a..b) appending token ids + byte ranges */
typedef struct { int32_t *id; uint32_t *bs, *be; size_t n, cap; } TokBuf;
static void tok_push(TokBuf *t, int32_t id, uint32_t bs, uint32_t be) {
    if (t->n == t->cap) {
        t->cap = t->cap ? t->cap * 2 : 128;
        t->id = realloc(t->id, t->cap * 4);
        t->bs = realloc(t->bs, t->cap * 4);
        t->be = realloc(t->be, t->cap * 4);
    }
    t->id[t->n] = id; t->bs[t->n] = bs; t->be[t->n] = be; t->n++;
}

static void bpe_chunk(const uint8_t *s, size_t a, size_t b, TokBuf *out) {
    size_t n = b - a;
    if (n == 1) { tok_push(out, tk_rank1[s[a]], (uint32_t)a, (uint32_t)b); return; }
    if (n == 2) {
        int32_t r2 = tk_rank2[((uint32_t)s[a] << 8) | s[a + 1]];
        if (r2 >= 0) { tok_push(out, r2, (uint32_t)a, (uint32_t)b); return; }
        tok_push(out, tk_rank1[s[a]], (uint32_t)a, (uint32_t)(a + 1));
        tok_push(out, tk_rank1[s[a + 1]], (uint32_t)(a + 1), (uint32_t)b);
        return;
    }
    int32_t whole = tk_rank(s + a, n);
    if (whole >= 0) { tok_push(out, whole, (uint32_t)a, (uint32_t)b); return; }
    /* stack fast path for normal words (n <= 256); linked parts avoid O(n^2) memmove */
    uint32_t s_st[257], s_en[257];
    int32_t  s_pr[257], s_prv[257], s_nxt[257];
    uint32_t *st = n <= 256 ? s_st : malloc((n + 1) * 4);
    uint32_t *en = n <= 256 ? s_en : malloc((n + 1) * 4);
    int32_t  *pr = n <= 256 ? s_pr : malloc((n + 1) * 4);
    int32_t  *prv = n <= 256 ? s_prv : malloc((n + 1) * 4);
    int32_t  *nxt = n <= 256 ? s_nxt : malloc((n + 1) * 4);
    for (size_t i = 0; i < n; i++) {
        st[i] = (uint32_t)(a + i);
        en[i] = (uint32_t)(a + i + 1);
        prv[i] = (int32_t)i - 1;
        nxt[i] = (i + 1 < n) ? (int32_t)(i + 1) : -1;
        pr[i]  = (i + 1 < n) ? tk_rank2[((uint32_t)s[a + i] << 8) | s[a + i + 1]] : -1;
    }
    for (;;) {
        int32_t best = INT32_MAX; int bi = -1;
        for (int i = 0; i >= 0; i = nxt[i])
            if (pr[i] >= 0 && pr[i] < best) { best = pr[i]; bi = i; }
        if (bi < 0) break;
        int j = nxt[bi], k = nxt[j], p = prv[bi];
        en[bi] = en[j];
        nxt[bi] = k;
        if (k >= 0) prv[k] = bi;
        pr[bi] = (k >= 0) ? tk_rank(s + st[bi], en[k] - st[bi]) : -1;
        if (p >= 0) pr[p] = tk_rank(s + st[p], en[bi] - st[p]);
    }
    for (int i = 0; i >= 0; i = nxt[i]) {
        int32_t r = tk_rank(s + st[i], en[i] - st[i]);
        if (r < 0) die("BPE: unknown token piece");
        tok_push(out, r, st[i], en[i]);
    }
    if (n > 256) { free(st); free(en); free(pr); free(prv); free(nxt); }
}

static const struct { const char *lit; size_t len; int32_t id; } SPECIALS[] = {
    {"<|endoftext|>", 13, 199999}, {"<|endofprompt|>", 15, 200018},
};

static void tokenize(const uint8_t *s, size_t n, TokBuf *out) {
    if (out->cap == 0 && n > 0) {
        size_t est = (n / 3) + 16;
        if (est < 32) est = 32;
        out->cap = est;
        out->id = malloc(est * 4);
        out->bs = malloc(est * 4);
        out->be = malloc(est * 4);
    }
    size_t i = 0;
    while (i < n) {
        /* allowed_special="all": fast-scan for '<' before checking special literals */
        size_t sp_end = 0; int32_t sp_id = -1;
        size_t next_sp = n;
        const uint8_t *lt = memchr(s + i, '<', n - i);
        while (lt) {
            size_t pos = (size_t)(lt - s);
            if (pos + 1 < n && s[pos + 1] == '|') {
                for (size_t k = 0; k < sizeof SPECIALS / sizeof *SPECIALS; k++) {
                    size_t ll = SPECIALS[k].len;
                    if (pos + ll <= n && memcmp(lt, SPECIALS[k].lit, ll) == 0) {
                        next_sp = pos; sp_end = pos + ll; sp_id = SPECIALS[k].id;
                        goto found_sp;
                    }
                }
            }
            lt = memchr(lt + 1, '<', n - (pos + 1));
        }
    found_sp:;
        /* pretokenize + BPE up to the next special (or end) */
        size_t stop = next_sp;
        while (i < stop) {
            size_t e = pretok_next(s, i, stop);
            if (e > stop) e = stop;
            bpe_chunk(s, i, e, out);
            i = e;
        }
        if (sp_id >= 0) {
            tok_push(out, sp_id, (uint32_t)next_sp, (uint32_t)sp_end);
            i = sp_end;
        }
    }
}

/* ---------------------------------------------------------------- forward */
static struct {
    int T;                 /* window tokens */
    float *x;              /* [T][D] residual  */
    float *tb;             /* [T][D] normed    */
    bf16  *tbh;            /* [T][D] normed, bf16 */
    int8_t *xq; float *xs; /* --int8: [T][D] tb quantized per token, [T] scales */
    float *q;              /* [T][QD]          */
    float *k, *v;          /* [T][KVD]         */
    float *ao;             /* [T][QD]          */
    float *kt; int ktld;   /* SME: [KVD][ktld] k transposed (ph_a_sme), ktld = T + KW */
    float *rc, *rs;        /* [T][HD/2] rope   */
    float *gates;          /* [T][TOPK]        */
    int   *eidx;           /* [T][TOPK]        */
    float *moe;            /* [T][TOPK][D]     */
    float *lp;             /* [T][NC] logprobs */
    int   *bucket;         /* [NE] heads into chain */
    int   *chain;          /* [T*TOPK] next    */
    int   *wlist;          /* [T*TOPK] items grouped by expert */
    struct WChunk { int e, off, cnt; } *wchunk;
    int   nchunk;
    int   *pos, *sst, *sen; /* [T] rope position, segment start/end (packed batching) */
    const int32_t *ids;
    int layer;
} R;

static void buf_alloc(int T) {
    R.x  = malloc((size_t)T * D * 4);   R.tb = malloc((size_t)T * D * 4);
    R.tbh = malloc((size_t)T * D * 2);
    R.q  = malloc((size_t)T * QD * 4);  R.ao = malloc((size_t)T * QD * 4);
    R.k  = malloc((size_t)T * KVD * 4); R.v  = malloc((size_t)T * KVD * 4);
    R.rc = malloc((size_t)T * HD / 2 * 4); R.rs = malloc((size_t)T * HD / 2 * 4);
    R.gates = malloc((size_t)T * TOPK * 4); R.eidx = malloc((size_t)T * TOPK * 4);
    R.moe = malloc((size_t)T * TOPK * D * 4);
    if (g_sme) {           /* zero tail: attention reads up to KW past the batch end */
        R.ktld = T + KW;
        if (!(R.kt = calloc((size_t)KVD * R.ktld, 4))) die("out of memory");
    }
    if (g_q8 && (!(R.xq = malloc((size_t)T * D)) || !(R.xs = malloc((size_t)T * 4))))
        die("out of memory");
    R.lp  = malloc((size_t)T * NC * 4);
    R.bucket = malloc(NE * 4); R.chain = malloc((size_t)T * TOPK * 4);
    R.wlist = malloc((size_t)T * TOPK * 4);
    R.wchunk = malloc(((size_t)T * TOPK / MOE_B + NE + 1) * sizeof *R.wchunk);
    R.pos = malloc((size_t)T * 4);
    R.sst = malloc((size_t)T * 4);
    R.sen = malloc((size_t)T * 4);
}

static void rope_init(int T) {
    /* YaRN (see reference RotaryEmbedding) */
    double conc = 0.1 * log(YARN_FACTOR) + 1.0;
    double inv[HD / 2];
    double d_half = HD / 2.0;
    double low  = d_half * log(YARN_ORIG / (YARN_BETA  * 2 * M_PI)) / log(ROPE_THETA);
    double high = d_half * log(YARN_ORIG / (YARN_ALPHA * 2 * M_PI)) / log(ROPE_THETA);
    for (int i = 0; i < HD / 2; i++) {
        double freq = pow(ROPE_THETA, (2.0 * i) / HD);
        double interp = 1.0 / (YARN_FACTOR * freq), extrap = 1.0 / freq;
        double ramp = (i - low) / (high - low);
        double mask = 1.0 - fmin(fmax(ramp, 0.0), 1.0);
        inv[i] = interp * (1 - mask) + extrap * mask;
    }
    for (int t = 0; t < T; t++)
        for (int i = 0; i < HD / 2; i++) {
            R.rc[t * (HD / 2) + i] = (float)(cos(t * inv[i]) * conc);
            R.rs[t * (HD / 2) + i] = (float)(sin(t * inv[i]) * conc);
        }
}

static void rms_norm(const float *x, const bf16 *scale, float *y) {
    float ss = dot_f32(x, x, D);
    float r = 1.0f / sqrtf(ss / D + RMS_EPS);
#if defined(__aarch64__)
    float32x4_t vr = vdupq_n_f32(r);
    for (int i = 0; i < D; i += 8) {
        uint16x8_t h = vld1q_u16(scale + i);
        float32x4_t s0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h), 16));
        float32x4_t s1 = vreinterpretq_f32_u32(vshll_high_n_u16(h, 16));
        vst1q_f32(y + i,     vmulq_f32(vmulq_f32(vld1q_f32(x + i),     vr), s0));
        vst1q_f32(y + i + 4, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vr), s1));
    }
#else
    for (int i = 0; i < D; i++) y[i] = x[i] * r * b2f(scale[i]);
#endif
}

static void rope_apply_scaled(float *vec, int nheads, const float *rc, const float *rs, float sc) {
    for (int h = 0; h < nheads; h++) {
        float *p = vec + h * HD;
        for (int i = 0; i < HD / 2; i++) {
            float x1 = p[2 * i], x2 = p[2 * i + 1];
            p[2 * i]     = (x1 * rc[i] - x2 * rs[i]) * sc;
            p[2 * i + 1] = (x2 * rc[i] + x1 * rs[i]) * sc;
        }
    }
}

/* phase A: moe-reduce (layer>0) + attn norm + qkv + rope */
static void a_pre(size_t t) {      /* residual + norm -> R.tb / R.tbh */
    Layer *y = &M.L[R.layer];
    float *x = R.x + t * D;
    if (R.layer > 0) {
        const float *m = R.moe + t * TOPK * D;
#if defined(__aarch64__)
        for (int i = 0; i < D; i += 4) {
            float32x4_t v = vld1q_f32(x + i);
            v = vaddq_f32(v, vld1q_f32(m + i));
            v = vaddq_f32(v, vld1q_f32(m + D + i));
            v = vaddq_f32(v, vld1q_f32(m + 2 * D + i));
            v = vaddq_f32(v, vld1q_f32(m + 3 * D + i));
            vst1q_f32(x + i, v);
        }
#else
        for (int s = 0; s < TOPK; s++)
            for (int i = 0; i < D; i++) x[i] += m[s * D + i];
#endif
    }
    float *tb = R.tb + t * D;
    rms_norm(x, y->attn_norm, tb);
    CVT_H(tb, R.tbh + t * D, D);
}
static void a_post(size_t t) {     /* rope + score scale on projected q, k */
    float *q = R.q + t * QD, *k = R.k + t * KVD;
    const float *rc = R.rc + (size_t)R.pos[t] * (HD / 2);
    const float *rs = R.rs + (size_t)R.pos[t] * (HD / 2);
    rope_apply_scaled(q, NH, rc, rs, QK_SCALE);
    rope_apply_scaled(k, NKV, rc, rs, QK_SCALE);
}
static void ph_a(void *ctx, size_t t) {
    (void)ctx;
    Layer *y = &M.L[R.layer];
    a_pre(t);
    const float *tb = R.tb + t * D;
    const bf16 *th = R.tbh + t * D;
    (void)tb; (void)th;            /* DOT_X reads one of them, depending on the build */
    float *q = R.q + t * QD, *k = R.k + t * KVD, *v = R.v + t * KVD;
    for (int o = 0; o < QD; o++)
        q[o] = DOT_X(tb, th, y->qkv_w + (size_t)o * D, D) + b2f(y->qkv_b[o]);
    for (int o = 0; o < KVD; o++)
        k[o] = DOT_X(tb, th, y->qkv_w + (size_t)(QD + o) * D, D) + b2f(y->qkv_b[QD + o]);
    for (int o = 0; o < KVD; o++)
        v[o] = DOT_X(tb, th, y->qkv_w + (size_t)(QD + KVD + o) * D, D)
               + b2f(y->qkv_b[QD + KVD + o]);
    a_post(t);
}
#if defined(HAVE_SME)
static void ph_a_sme(void *ctx, size_t b) {
    (void)ctx;
    Layer *y = &M.L[R.layer];
    const size_t t0 = b * DB;
    const int m = R.T - (int)t0 < DB ? R.T - (int)t0 : DB;
    const int MP = (m + 15) & ~15;
    bf16 xp[DB * D];
    float out[DB * QKVD], qb[QKVD];
    const bf16 *rows[DB] = {0};
    for (int i = 0; i < m; i++) { a_pre(t0 + i); rows[i] = R.tbh + (t0 + i) * D; }
    pack_rows(rows, m, MP, D, xp);
    sme_gemm(xp, MP, y->qkv_p, out, D, QKVD);
    cvt_bf16(y->qkv_b, qb, QKVD);
    for (int i = 0; i < m; i++) {
        const size_t t = t0 + i;
        const float *r = out + (size_t)i * QKVD;
        float *q = R.q + t * QD, *k = R.k + t * KVD, *v = R.v + t * KVD;
        for (int o = 0; o < QD; o += 4)
            vst1q_f32(q + o, vaddq_f32(vld1q_f32(r + o), vld1q_f32(qb + o)));
        for (int o = 0; o < KVD; o += 4) {
            vst1q_f32(k + o, vaddq_f32(vld1q_f32(r + QD + o),       vld1q_f32(qb + QD + o)));
            vst1q_f32(v + o, vaddq_f32(vld1q_f32(r + QD + KVD + o), vld1q_f32(qb + QD + KVD + o)));
        }
        a_post(t);
    }
    /* L1-tiled 4x4 transpose of k[m][KVD] -> R.kt[KVD][t0..t0+m) avoids 65KB-strided scalar scatter */
    for (int i = 0; i + 4 <= m; i += 4) {
        const uint32_t *k0 = (const uint32_t *)(R.k + (t0 + i) * KVD);
        const uint32_t *k1 = (const uint32_t *)(R.k + (t0 + i + 1) * KVD);
        const uint32_t *k2 = (const uint32_t *)(R.k + (t0 + i + 2) * KVD);
        const uint32_t *k3 = (const uint32_t *)(R.k + (t0 + i + 3) * KVD);
        for (int c = 0; c < KVD; c += 4)
            tr4x4_u32(k0 + c, k1 + c, k2 + c, k3 + c,
                      (uint32_t *)(R.kt + (size_t)c * R.ktld + t0 + i), (size_t)R.ktld);
    }
    for (int i = m & ~3; i < m; i++) {
        const float *k = R.k + (t0 + i) * KVD;
        for (int c = 0; c < KVD; c++) R.kt[(size_t)c * R.ktld + t0 + i] = k[c];
    }
}
#endif

/* phase B: banded attention + out proj + residual + mlp norm + router */
static void b_attn(size_t t) {     /* banded attention -> R.ao */
    int j0 = (int)t - BAND; if (j0 < R.sst[t]) j0 = R.sst[t];
    int j1 = (int)t + BAND; if (j1 >= R.sen[t]) j1 = R.sen[t] - 1;
    float *ao = R.ao + t * QD;
    float sc[2 * BAND + 1];
    for (int h = 0; h < NH; h++) {
        const float *qh = R.q + t * QD + h * HD;
        int g = h / (NH / NKV);
        float sink = M.L[R.layer].sinks[h] * (float)M_LN2;
        float mx = sink;
        for (int j = j0; j <= j1; j++) {
            float s = dot_f32(qh, R.k + (size_t)j * KVD + g * HD, HD);
            sc[j - j0] = s;
            if (s > mx) mx = s;
        }
        float den = expf(sink - mx);
        int W = j1 - j0 + 1;
        float *o = ao + h * HD;
#if defined(__aarch64__)
        {   /* vectorized exp over the window, then V-accumulation with the
             * 64-float output held in 16 NEON registers across the sweep */
            float32x4_t vden = vdupq_n_f32(0), vmx = vdupq_n_f32(mx);
            int j = 0;
            for (; j + 4 <= W; j += 4) {
                float32x4_t e = exp4(vsubq_f32(vld1q_f32(sc + j), vmx));
                vst1q_f32(sc + j, e);
                vden = vaddq_f32(vden, e);
            }
            den += vaddvq_f32(vden);
            for (; j < W; j++) { sc[j] = expf(sc[j] - mx); den += sc[j]; }
            float32x4_t acc[HD / 4];
            for (int i = 0; i < HD / 4; i++) acc[i] = vdupq_n_f32(0);
            const float *vj = R.v + (size_t)j0 * KVD + g * HD;
            for (j = 0; j < W; j++, vj += KVD) {
                float32x4_t wv = vdupq_n_f32(sc[j]);
                for (int i = 0; i < HD / 4; i++)
                    acc[i] = vfmaq_f32(acc[i], wv, vld1q_f32(vj + 4 * i));
            }
            float32x4_t inv = vdupq_n_f32(1.0f / den);
            for (int i = 0; i < HD / 4; i++)
                vst1q_f32(o + 4 * i, vmulq_f32(acc[i], inv));
        }
#else
        for (int j = 0; j < W; j++) { sc[j] = expf(sc[j] - mx); den += sc[j]; }
        for (int i = 0; i < HD; i++) o[i] = 0;
        for (int j = 0; j < W; j++) {
            float w = sc[j] / den;
            const float *vj = R.v + (size_t)(j0 + j) * KVD + g * HD;
            for (int i = 0; i < HD; i++) o[i] += w * vj[i];
        }
#endif
    }
}
static void b_norm(size_t t) {     /* mlp norm (+ --int8 rotated quantized copy) */
    Layer *y = &M.L[R.layer];
    float *tb = R.tb + t * D;
    rms_norm(R.x + t * D, y->mlp_norm, tb);
    CVT_H(tb, R.tbh + t * D, D);
    if (g_q8 && R.layer >= Q8_FIRST) {   /* rotated copy: the router reads tb as is */
        float xr[D];
        memcpy(xr, tb, sizeof xr);
        fwht_row(xr, D);
        q8_row(xr, D, R.xq + t * D, R.xs + t);
    }
}
static void b_route(size_t t, float *g) {   /* router logits g[NE] -> top-k gates */
    int   *ei = R.eidx + t * TOPK;
    float *gw = R.gates + t * TOPK;
    for (int s = 0; s < TOPK; s++) {
        int bi = 0; float bv = -1e30f;
        for (int e = 0; e < NE; e++)
            if (g[e] > bv) { bv = g[e]; bi = e; }
        ei[s] = bi; gw[s] = bv; g[bi] = -1e30f;
    }
    float mx = gw[0], den = 0;
    for (int s = 0; s < TOPK; s++) { gw[s] = expf(gw[s] - mx); den += gw[s]; }
    for (int s = 0; s < TOPK; s++) gw[s] /= den;
    if (g_skip_beta > 0.0f) {
        /* dynamic expert skipping (Lu et al. 2024): drop slot s when its
         * routing weight is far below the top expert's, renormalize the rest */
        float thr = g_skip_beta * gw[0], kden = 0;
        int keep = TOPK;
        for (int s = 0; s < TOPK; s++) {
            if (s > 0 && gw[s] < thr) { keep = s; break; }
            kden += gw[s];
        }
        for (int s = keep; s < TOPK; s++) {
            ei[s] = -1;
            memset(R.moe + ((size_t)t * TOPK + s) * D, 0, D * 4);
        }
        for (int s = 0; s < keep; s++) gw[s] /= kden;
    }
}
static void b_post(size_t t) {     /* mlp norm + router + top-k gates */
    Layer *y = &M.L[R.layer];
    const float *tb = R.tb + t * D;
    const bf16 *th = R.tbh + t * D;
    (void)tb; (void)th;            /* DOT_X reads one of them, depending on the build */
    b_norm(t);
    float g[NE];
    for (int e = 0; e < NE; e++)
        g[e] = DOT_X(tb, th, y->gate_w + (size_t)e * D, D) + b2f(y->gate_b[e]);
    b_route(t, g);
}
static void ph_b(void *ctx, size_t t) {
    (void)ctx;
    Layer *y = &M.L[R.layer];
    b_attn(t);
    const float *ao = R.ao + t * QD;
    float *x = R.x + t * D;
    bf16 aoh[QD];
    CVT_H(ao, aoh, QD);
    for (int o = 0; o < D; o++)
        x[o] += DOT_X(ao, aoh, y->attn_out_w + (size_t)o * QD, QD) + b2f(y->attn_out_b[o]);
    b_post(t);
}
#if defined(HAVE_SME)
/* GQA 7:1 batched SME attention for m <= AT_DB query tokens t0..:
 * Batches all 7 query heads of each KV group (112 queries total) into ONE
 * K Q_grp^T and ONE P_grp V call per KV group: 7x fewer K/V loads, 4 streaming
 * transitions instead of 28, full 2x2 ZA tiling, and unmasked interior softmax. */
#define HPG   (NH / NKV)          /* 7 query heads per KV group */
#define GQA_N (HPG * AT_DB)       /* 112 queries per KV group */
static void attn_sme(size_t t0, int m) {
    int32_t lo[AT_DB], hi[AT_DB];
    int kmin = R.T, kmax = -1, in_lo = -1, in_hi = R.T;
    for (int i = 0; i < AT_DB; i++) {
        if (i >= m) { lo[i] = INT32_MAX; hi[i] = INT32_MIN; in_lo = INT32_MAX; continue; }
        const int t = (int)t0 + i;
        int j0 = t - BAND, j1 = t + BAND;
        if (j0 < R.sst[t]) j0 = R.sst[t];
        if (j1 >= R.sen[t]) j1 = R.sen[t] - 1;
        lo[i] = j0; hi[i] = j1;
        if (j0 < kmin) kmin = j0;
        if (j1 > kmax) kmax = j1;
        if (j0 > in_lo) in_lo = j0;
        if (j1 < in_hi) in_hi = j1;
    }
    const int nk = kmax - kmin + 1, nkp = (nk + 15) & ~15;
    const int j_in0 = (in_lo <= in_hi && m == AT_DB) ? (in_lo - kmin) : nk;
    const int j_in1 = (in_lo <= in_hi && m == AT_DB) ? (in_hi - kmin + 1) : nk;
    float qt[HD * GQA_N], st[KW * GQA_N], o[GQA_N * HD], dn[GQA_N];
    const float *sinks = M.L[R.layer].sinks;
    int32x4_t vlo[AT_DB / 4], vhi[AT_DB / 4];
    for (int q = 0; q < AT_DB / 4; q++) { vlo[q] = vld1q_s32(lo + 4 * q); vhi[q] = vld1q_s32(hi + 4 * q); }
    const float32x4_t ninf = vdupq_n_f32(-INFINITY), zero = vdupq_n_f32(0);
    static const uint32_t zq[HD] = {0};

    for (int g = 0; g < NKV; g++) {
        /* pack Q for all 7 heads of group g -> qt[HD][GQA_N] using NEON 4x4 transpose */
        for (int hl = 0; hl < HPG; hl++) {
            const int h = g * HPG + hl;
            for (int i = 0; i < AT_DB; i += 4) {
                const uint32_t *r0 = (i     < m) ? (const uint32_t *)(R.q + (t0 + i)     * QD + h * HD) : zq;
                const uint32_t *r1 = (i + 1 < m) ? (const uint32_t *)(R.q + (t0 + i + 1) * QD + h * HD) : zq;
                const uint32_t *r2 = (i + 2 < m) ? (const uint32_t *)(R.q + (t0 + i + 2) * QD + h * HD) : zq;
                const uint32_t *r3 = (i + 3 < m) ? (const uint32_t *)(R.q + (t0 + i + 3) * QD + h * HD) : zq;
                for (int d = 0; d < HD; d += 4)
                    tr4x4_u32(r0 + d, r1 + d, r2 + d, r3 + d,
                              (uint32_t *)(qt + (size_t)d * GQA_N + hl * AT_DB + i), GQA_N);
            }
        }
        sme_gemm_f32(R.kt + (size_t)g * HD * R.ktld + kmin, R.ktld, nkp, qt, GQA_N, st, GQA_N, HD, GQA_N);

        for (int hl = 0; hl < HPG; hl++) {
            const int h = g * HPG + hl, hoff = hl * AT_DB;
            const float32x4_t sink = vdupq_n_f32(sinks[h] * (float)M_LN2);
            float32x4_t mx[AT_DB / 4], den[AT_DB / 4];
            for (int q = 0; q < AT_DB / 4; q++) mx[q] = sink;
            int j = 0;
            for (; j < j_in0; j++) {
                const int32x4_t kj = vdupq_n_s32(kmin + j);
                const float *sp = st + (size_t)j * GQA_N + hoff;
                for (int q = 0; q < AT_DB / 4; q++) {
                    uint32x4_t ok = vandq_u32(vcgeq_s32(kj, vlo[q]), vcleq_s32(kj, vhi[q]));
                    mx[q] = vmaxq_f32(mx[q], vbslq_f32(ok, vld1q_f32(sp + 4 * q), ninf));
                }
            }
            for (; j < j_in1; j++) {
                const float *sp = st + (size_t)j * GQA_N + hoff;
                for (int q = 0; q < AT_DB / 4; q++)
                    mx[q] = vmaxq_f32(mx[q], vld1q_f32(sp + 4 * q));
            }
            for (; j < nk; j++) {
                const int32x4_t kj = vdupq_n_s32(kmin + j);
                const float *sp = st + (size_t)j * GQA_N + hoff;
                for (int q = 0; q < AT_DB / 4; q++) {
                    uint32x4_t ok = vandq_u32(vcgeq_s32(kj, vlo[q]), vcleq_s32(kj, vhi[q]));
                    mx[q] = vmaxq_f32(mx[q], vbslq_f32(ok, vld1q_f32(sp + 4 * q), ninf));
                }
            }
            for (int q = 0; q < AT_DB / 4; q++) den[q] = exp4(vsubq_f32(sink, mx[q]));
            j = 0;
            for (; j < j_in0; j++) {
                const int32x4_t kj = vdupq_n_s32(kmin + j);
                float *sp = st + (size_t)j * GQA_N + hoff;
                for (int q = 0; q < AT_DB / 4; q++) {
                    uint32x4_t ok = vandq_u32(vcgeq_s32(kj, vlo[q]), vcleq_s32(kj, vhi[q]));
                    float32x4_t e = vbslq_f32(ok, exp4(vsubq_f32(vld1q_f32(sp + 4 * q), mx[q])), zero);
                    vst1q_f32(sp + 4 * q, e);
                    den[q] = vaddq_f32(den[q], e);
                }
            }
            for (; j < j_in1; j++) {
                float *sp = st + (size_t)j * GQA_N + hoff;
                for (int q = 0; q < AT_DB / 4; q++) {
                    float32x4_t e = exp4(vsubq_f32(vld1q_f32(sp + 4 * q), mx[q]));
                    vst1q_f32(sp + 4 * q, e);
                    den[q] = vaddq_f32(den[q], e);
                }
            }
            for (; j < nk; j++) {
                const int32x4_t kj = vdupq_n_s32(kmin + j);
                float *sp = st + (size_t)j * GQA_N + hoff;
                for (int q = 0; q < AT_DB / 4; q++) {
                    uint32x4_t ok = vandq_u32(vcgeq_s32(kj, vlo[q]), vcleq_s32(kj, vhi[q]));
                    float32x4_t e = vbslq_f32(ok, exp4(vsubq_f32(vld1q_f32(sp + 4 * q), mx[q])), zero);
                    vst1q_f32(sp + 4 * q, e);
                    den[q] = vaddq_f32(den[q], e);
                }
            }
            for (int q = 0; q < AT_DB / 4; q++) vst1q_f32(dn + hoff + 4 * q, den[q]);
        }

        sme_gemm_f32(st, GQA_N, GQA_N, R.v + (size_t)kmin * KVD + g * HD, KVD, o, HD, nk, HD);

        for (int hl = 0; hl < HPG; hl++) {
            const int h = g * HPG + hl, hoff = hl * AT_DB;
            for (int i = 0; i < m; i++) {
                const float32x4_t inv = vdupq_n_f32(1.0f / dn[hoff + i]);
                const float *src = o + (size_t)(hoff + i) * HD;
                float *dst = R.ao + (t0 + i) * QD + h * HD;
                for (int d = 0; d < HD; d += 4)
                    vst1q_f32(dst + d, vmulq_f32(vld1q_f32(src + d), inv));
            }
        }
    }
}

static void ph_b_sme(void *ctx, size_t b) {
    (void)ctx;
    Layer *y = &M.L[R.layer];
    const size_t t0 = b * DB;
    const int m = R.T - (int)t0 < DB ? R.T - (int)t0 : DB;
    const int MP = (m + 15) & ~15;
    bf16 xp[DB * QD], hb[DB][QD];
    float out[DB * D], ob[D], gb[NE];
    const bf16 *rows[DB] = {0};
    for (int sub = 0; sub < m; sub += AT_DB)
        attn_sme(t0 + sub, m - sub < AT_DB ? m - sub : AT_DB);
    for (int i = 0; i < m; i++) {
        cvt_f32_bf16(R.ao + (t0 + i) * QD, hb[i], QD);
        rows[i] = hb[i];
    }
    pack_rows(rows, m, MP, QD, xp);
    sme_gemm(xp, MP, y->out_p, out, QD, D);
    cvt_bf16(y->attn_out_b, ob, D);
    for (int i = 0; i < m; i++) {
        float *x = R.x + (t0 + i) * D;
        const float *r = out + (size_t)i * D;
        for (int o = 0; o < D; o += 4)
            vst1q_f32(x + o, vaddq_f32(vld1q_f32(x + o), vaddq_f32(vld1q_f32(r + o), vld1q_f32(ob + o))));
        b_norm(t0 + i);
        rows[i] = R.tbh + (t0 + i) * D;
    }
    pack_rows(rows, m, MP, D, xp);  /* router: [MP][D] x [D][NE] */
    sme_gemm(xp, MP, y->gate_p, out, D, NE);
    cvt_bf16(y->gate_b, gb, NE);
    for (int i = 0; i < m; i++) {
        float *g = out + (size_t)i * NE;
        for (int e = 0; e < NE; e += 4)
            vst1q_f32(g + e, vaddq_f32(vld1q_f32(g + e), vld1q_f32(gb + e)));
        b_route(t0 + i, g);
    }
}
#endif

/* swiglu halves -> h (chunked layout, gpt-oss clamps and +1 linear bias) */
static void swiglu_act(const float *h1, float *h, int n) {
#if defined(__aarch64__)
    const float32x4_t lim = vdupq_n_f32(SWIGLU_LIMIT), nlim = vdupq_n_f32(-SWIGLU_LIMIT);
    const float32x4_t one = vdupq_n_f32(1.0f), nalpha = vdupq_n_f32(-SWIGLU_ALPHA);
    for (int i = 0; i < n; i += 4) {
        float32x4_t glu = vminq_f32(vld1q_f32(h1 + i), lim);
        float32x4_t lin = vminq_f32(vmaxq_f32(vld1q_f32(h1 + n + i), nlim), lim);
        float32x4_t sig = vdivq_f32(one, vaddq_f32(one, exp4(vmulq_f32(nalpha, glu))));
        vst1q_f32(h + i, vmulq_f32(vmulq_f32(glu, sig), vaddq_f32(lin, one)));
    }
#else
    for (int i = 0; i < n; i++) {
        float glu = h1[i], lin = h1[n + i];
        if (glu > SWIGLU_LIMIT) glu = SWIGLU_LIMIT;
        if (lin > SWIGLU_LIMIT) lin = SWIGLU_LIMIT;
        if (lin < -SWIGLU_LIMIT) lin = -SWIGLU_LIMIT;
        h[i] = glu / (1.0f + expf(-SWIGLU_ALPHA * glu)) * (lin + 1.0f);
    }
#endif
}

/* --calib: fold one chunk's per-neuron importance into the global totals */
static void calib_add(int e, const double *imp) {
    pthread_mutex_lock(&g_calib_mu);
    double *c = g_calib[R.layer][e];
    for (int j = 0; j < FF; j++) c[j] += imp[j];
    pthread_mutex_unlock(&g_calib_mu);
}

/* phase C: experts (parallel over experts, chained token lists) */
#define MOE_BP ((MOE_B_SME + 15) & ~15)   /* expert block rows, padded to the 16-row tile */
/* --int8 expert block: m <= MOE_B_SME (token, slot) items of expert e */
static void moe_block_q8(int e, const int *blk, int m) {
    const int l = R.layer, W = g_ff, MP = (m + 15) & ~15;
    const Layer *y = &M.L[l];
    const int8_t *w1 = g_w8[l][0] + (size_t)e * D * 2 * W, *w2 = g_w8[l][1] + (size_t)e * W * D;
    const float *s1 = g_s8[l][0] + (size_t)e * 2 * W, *s2 = g_s8[l][1] + (size_t)e * D;
    int32_t acc[MOE_BP * 2 * FF];
    int8_t xp[MOE_BP * D] __attribute__((aligned(64)));   /* D == FF: either GEMM's input */
    int8_t hq[MOE_BP][FF];
    float xs[MOE_BP], b1[2 * FF], b2[D], f[2 * FF], h[FF];
    static const uint32_t zq8[D / 4] = {0};
    for (int i = 0; i < m; i++) xs[i] = R.xs[blk[i] / TOPK];
#if defined(__aarch64__)
    for (int i = 0; i < MP; i += 4) {  /* NEON 4x4 uint32 gather+pack [D/4][MP][4] */
        const uint32_t *r0 = (i     < m) ? (const uint32_t *)(R.xq + (size_t)(blk[i]     / TOPK) * D) : zq8;
        const uint32_t *r1 = (i + 1 < m) ? (const uint32_t *)(R.xq + (size_t)(blk[i + 1] / TOPK) * D) : zq8;
        const uint32_t *r2 = (i + 2 < m) ? (const uint32_t *)(R.xq + (size_t)(blk[i + 2] / TOPK) * D) : zq8;
        const uint32_t *r3 = (i + 3 < m) ? (const uint32_t *)(R.xq + (size_t)(blk[i + 3] / TOPK) * D) : zq8;
        uint32_t *d32 = (uint32_t *)xp;
        for (int k = 0; k < D / 4; k += 4)
            tr4x4_u32(r0 + k, r1 + k, r2 + k, r3 + k, d32 + (size_t)k * MP + i, (size_t)MP);
    }
#else
    for (int i = 0; i < MP; i++) {
        const int8_t *src = i < m ? R.xq + (size_t)(blk[i] / TOPK) * D : NULL;
        for (int k = 0; k < D / 4; k++) {
            if (src) memcpy(xp + ((size_t)k * MP + i) * 4, src + 4 * k, 4);
            else memset(xp + ((size_t)k * MP + i) * 4, 0, 4);
        }
    }
#endif
    gemm_s8(xp, MP, m, w1, acc, D, 2 * W);
    cvt_bf16(y->b1 + (size_t)e * 2 * W, b1, 2 * W);
    cvt_bf16(y->b2 + (size_t)e * D, b2, D);
    for (int i = 0; i < m; i++) {
        const int32_t *r = acc + (size_t)i * 2 * W;
#if defined(__aarch64__)
        const float32x4_t vxs = vdupq_n_f32(xs[i]);
        for (int j = 0; j < 2 * W; j += 4) {
            float32x4_t rf = vcvtq_f32_s32(vld1q_s32(r + j));
            float32x4_t sc = vmulq_f32(vxs, vld1q_f32(s1 + j));
            vst1q_f32(f + j, vfmaq_f32(vld1q_f32(b1 + j), rf, sc));
        }
#else
        for (int j = 0; j < 2 * W; j++) f[j] = (float)r[j] * (xs[i] * s1[j]) + b1[j];
#endif
        swiglu_act(f, h, W);
        fwht_row(h, W);
        q8_row(h, W, hq[i], &xs[i]);
    }
#if defined(__aarch64__)
    for (int i = 0; i < MP; i += 4) {
        const uint32_t *r0 = (i     < m) ? (const uint32_t *)hq[i]     : zq8;
        const uint32_t *r1 = (i + 1 < m) ? (const uint32_t *)hq[i + 1] : zq8;
        const uint32_t *r2 = (i + 2 < m) ? (const uint32_t *)hq[i + 2] : zq8;
        const uint32_t *r3 = (i + 3 < m) ? (const uint32_t *)hq[i + 3] : zq8;
        uint32_t *d32 = (uint32_t *)xp;
        int k = 0;
        for (; k + 4 <= W / 4; k += 4)
            tr4x4_u32(r0 + k, r1 + k, r2 + k, r3 + k, d32 + (size_t)k * MP + i, (size_t)MP);
        for (; k < W / 4; k++) {
            d32[(size_t)k * MP + i]     = r0[k];
            d32[(size_t)k * MP + i + 1] = r1[k];
            d32[(size_t)k * MP + i + 2] = r2[k];
            d32[(size_t)k * MP + i + 3] = r3[k];
        }
    }
#else
    for (int i = 0; i < m; i++)
        for (int k = 0; k < W / 4; k++) memcpy(xp + ((size_t)k * MP + i) * 4, hq[i] + 4 * k, 4);
#endif
    gemm_s8(xp, MP, m, w2, acc, W, D);
    for (int i = 0; i < m; i++) {
        const float gw = R.gates[blk[i]];
        float *o = R.moe + (size_t)blk[i] * D;
        const int32_t *r = acc + (size_t)i * D;
#if defined(__aarch64__)
        const float32x4_t vxs = vdupq_n_f32(xs[i]), vgw = vdupq_n_f32(gw);
        for (int j = 0; j < D; j += 4) {
            float32x4_t rf = vcvtq_f32_s32(vld1q_s32(r + j));
            float32x4_t sc = vmulq_f32(vxs, vld1q_f32(s2 + j));
            vst1q_f32(o + j, vmulq_f32(vfmaq_f32(vld1q_f32(b2 + j), rf, sc), vgw));
        }
#else
        for (int j = 0; j < D; j++) o[j] = ((float)r[j] * (xs[i] * s2[j]) + b2[j]) * gw;
#endif
    }
}
static void ph_c_q8(void *ctx, size_t c) {
    (void)ctx;
    moe_block_q8(R.wchunk[c].e, R.wlist + R.wchunk[c].off, R.wchunk[c].cnt);
}

#if defined(HAVE_SME)
static void moe_block_sme(const bf16 *w1, const bf16 *b1, const bf16 *w2, const bf16 *b2,
                      const int *blk, int m, int e) {
    const int W = g_ff, MP = (m + 15) & ~15;
    float y1[MOE_BP * 2 * FF], y2[MOE_BP * D], bias[2 * FF], h[FF];
    bf16 xp[MOE_BP * FF], hb[MOE_BP][FF];    /* D == FF: xp fits either GEMM's input */
    double imp[FF];
    const bf16 *rows[MOE_BP] = {0};    /* only [0, m) read; init quiets gcc */
    if (g_calib) memset(imp, 0, sizeof imp);
    for (int i = 0; i < m; i++) rows[i] = R.tbh + (size_t)(blk[i] / TOPK) * D;
    pack_rows(rows, m, MP, D, xp);
    sme_gemm(xp, MP, w1, y1, D, 2 * W);
    cvt_bf16(b1, bias, 2 * W);
    for (int i = 0; i < m; i++) {
        float *r = y1 + (size_t)i * 2 * W;
        for (int j = 0; j < 2 * W; j += 4)
            vst1q_f32(r + j, vaddq_f32(vld1q_f32(r + j), vld1q_f32(bias + j)));
        swiglu_act(r, h, W);
        if (g_calib) {
            float gw = R.gates[blk[i]];
            for (int j = 0; j < W; j++) imp[j] += gw * fabsf(h[j]);
        }
        cvt_f32_bf16(h, hb[i], W);
        rows[i] = hb[i];
    }
    pack_rows(rows, m, MP, W, xp);
    sme_gemm(xp, MP, w2, y2, W, D);
    cvt_bf16(b2, bias, D);
    for (int i = 0; i < m; i++) {
        float32x4_t vgw = vdupq_n_f32(R.gates[blk[i]]);
        float *o = R.moe + (size_t)blk[i] * D;
        const float *r = y2 + (size_t)i * D;
        for (int j = 0; j < D; j += 4)
            vst1q_f32(o + j, vmulq_f32(vaddq_f32(vld1q_f32(r + j), vld1q_f32(bias + j)), vgw));
    }
    if (g_calib) calib_add(e, imp);
}
#endif
#if defined(HAVE_BFDOT)
static void moe_block(const bf16 *w1, const bf16 *b1, const bf16 *w2, const bf16 *b2,
                      const int *blk, int m, int e) {
    const int W = g_ff;
    float h1s[MOE_B][2 * FF], outs[MOE_B][D], h[FF];
    bf16 hhs[MOE_B][FF];
    double imp[FF];
    const bf16 *xh[MOE_B] = {0}; float *yp[MOE_B] = {0};   /* only [0, m) read; init quiets gcc */
    if (g_calib) memset(imp, 0, sizeof imp);
    for (int i = 0; i < m; i++) {
        xh[i] = R.tbh + (size_t)(blk[i] / TOPK) * D;
        yp[i] = h1s[i];
        cvt_bf16(b1, h1s[i], 2 * W);
    }
    moe_gemm(w1, xh, yp, m, D, 2 * W);
    for (int i = 0; i < m; i++) {
        swiglu_act(h1s[i], h, W);
        if (g_calib) {
            float gw = R.gates[blk[i]];
            for (int j = 0; j < W; j++) imp[j] += gw * fabsf(h[j]);
        }
        cvt_f32_bf16(h, hhs[i], W);
        cvt_bf16(b2, outs[i], D);
        xh[i] = hhs[i]; yp[i] = outs[i];
    }
    moe_gemm(w2, xh, yp, m, W, D);
    for (int i = 0; i < m; i++) {
        float gw = R.gates[blk[i]];
        float *o = R.moe + (size_t)blk[i] * D;
        for (int j = 0; j < D; j++) o[j] = outs[i][j] * gw;
    }
    if (g_calib) calib_add(e, imp);
}
#endif

#if defined(HAVE_BFDOT)
static void ph_c(void *ctx, size_t c) {
    (void)ctx;
    Layer *y = &M.L[R.layer];
    size_t e = (size_t)R.wchunk[c].e, W = (size_t)g_ff;
#if defined(HAVE_SME)
    void (*blk)(const bf16 *, const bf16 *, const bf16 *, const bf16 *, const int *, int, int) =
        g_sme ? moe_block_sme : moe_block;
#else
    void (*blk)(const bf16 *, const bf16 *, const bf16 *, const bf16 *, const int *, int, int) = moe_block;
#endif
    blk(y->w1 + e * D * 2 * W, y->b1 + e * 2 * W,
        y->w2 + e * W * D,     y->b2 + e * D,
        R.wlist + R.wchunk[c].off, R.wchunk[c].cnt, (int)e);
}
#else
static void ph_c(void *ctx, size_t c) {
    (void)ctx;
    Layer *y = &M.L[R.layer];
    size_t e = (size_t)R.wchunk[c].e;
    const int W = g_ff;
    const bf16 *w1 = y->w1 + e * D * 2 * W;
    const bf16 *b1 = y->b1 + e * 2 * W;
    const bf16 *w2 = y->w2 + e * W * D;
    const bf16 *b2 = y->b2 + e * D;
    float h1[2 * FF], h[FF];
    double imp[FF];
    if (g_calib) memset(imp, 0, sizeof imp);
    const int *blk = R.wlist + R.wchunk[c].off;
    for (int i2 = 0; i2 < R.wchunk[c].cnt; i2++) {
        int it = blk[i2], t = it / TOPK;
        const float *tb = R.tb + (size_t)t * D;
        cvt_bf16(b1, h1, 2 * W);
        for (int i = 0; i < D; i += 8)
            axpy8_bf16(tb + i, w1 + (size_t)i * 2 * W, 2 * W, h1, 2 * W);
        swiglu_act(h1, h, W);
        float gw = R.gates[it];
        if (g_calib) for (int j = 0; j < W; j++) imp[j] += gw * fabsf(h[j]);
        float *o = R.moe + (size_t)it * D;
        cvt_bf16(b2, o, D);
        for (int i = 0; i < W; i += 8)
            axpy8_bf16(h + i, w2 + (size_t)i * D, D, o, D);
        for (int i = 0; i < D; i++) o[i] *= gw;
    }
    if (g_calib) calib_add((int)e, imp);
}
#endif

/* final phase: moe reduce + final norm + head + log_softmax, per token */
static void ph_f(void *ctx, size_t t) {
    (void)ctx;
    float *x = R.x + t * D;
    const float *m = R.moe + t * TOPK * D;
    for (int s = 0; s < TOPK; s++)
        for (int i = 0; i < D; i++) x[i] += m[s * D + i];
    float tb[D];
    bf16 th[D];
    (void)th;
    rms_norm(x, M.fnorm, tb);
    CVT_H(tb, th, D);
    float *lp = R.lp + t * NC;
    float mx = -1e30f;
    for (int c = 0; c < NC; c++) {
        lp[c] = DOT_X(tb, th, M.unemb + (size_t)c * D, D);
        if (lp[c] > mx) mx = lp[c];
    }
    float den = 0;
    for (int c = 0; c < NC; c++) den += expf(lp[c] - mx);
    float lden = logf(den) + mx;
    for (int c = 0; c < NC; c++) lp[c] -= lden;
}

static void ph_embed(void *ctx, size_t t) {
    (void)ctx;
    cvt_bf16(M.emb + (size_t)R.ids[t] * D, R.x + t * D, D);
}

/* run one window of T tokens; log-probs land in R.lp */
static double ph_ms[4];
/* one packed batch: R.pos/sst/sen must describe the segment layout */
static void forward(const int32_t *ids, int T) {
    R.ids = ids; R.T = T;
    pfor(T, ph_embed, NULL);
    for (int l = 0; l < NL; l++) {
        R.layer = l;
        double u0 = now_ms();
#if defined(HAVE_SME)
        if (g_sme) pfor(((size_t)T + DB - 1) / DB, ph_a_sme, NULL);
        else
#endif
        pfor(T, ph_a, NULL);
        double u1 = now_ms();
#if defined(HAVE_SME)
        if (g_sme) pfor(((size_t)T + DB - 1) / DB, ph_b_sme, NULL);
        else
#endif
        pfor(T, ph_b, NULL);
        double u2 = now_ms();
        /* bucket (token,slot) pairs by expert, then split into <=MOE_B chunks
         * so hot experts don't serialize on one core */
        for (int e = 0; e < NE; e++) R.bucket[e] = -1;
        for (int it = T * TOPK - 1; it >= 0; it--) {
            int e = R.eidx[it];
            if (e < 0) continue;                 /* skipped by --skip-beta */
            R.chain[it] = R.bucket[e];
            R.bucket[e] = it;
        }
        int w = 0, nc = 0;
        const int chunk_b = (g_sme || (g_q8 && l >= Q8_FIRST)) ? MOE_B_SME : MOE_B;
        for (int e = 0; e < NE; e++) {
            int start = w;
            for (int it = R.bucket[e]; it >= 0; it = R.chain[it]) {
                R.wlist[w++] = it;
                if (w - start == chunk_b) {
                    R.wchunk[nc++] = (struct WChunk){e, start, chunk_b};
                    start = w;
                }
            }
            if (w > start)
                R.wchunk[nc++] = (struct WChunk){e, start, w - start};
        }
        R.nchunk = nc;
        pfor((size_t)nc, g_q8 && l >= Q8_FIRST ? ph_c_q8 : ph_c, NULL);
        double u3 = now_ms();
        ph_ms[0] += u1 - u0; ph_ms[1] += u2 - u1; ph_ms[2] += u3 - u2;
    }
    double u3 = now_ms();
    pfor(T, ph_f, NULL);
    ph_ms[3] += now_ms() - u3;
}

/* ---------------------------------------------------------------- viterbi */
/* label id: 0=O, else 1+cat*4+tag with tag 0..3 = B,I,E,S */
#define TAG(c)  (((c) - 1) & 3)
#define CATOF(c) (((c) - 1) >> 2)
#define IS_O(c) ((c) == 0)

static float vt_trans[NC][NC], vt_start[NC], vt_end[NC];

static void viterbi_init(void) {
    for (int c = 0; c < NC; c++) {
        int tag = IS_O(c) ? -1 : TAG(c);
        vt_start[c] = (IS_O(c) || tag == 0 || tag == 3) ? 0 : NEG_INF; /* O,B,S */
        vt_end[c]   = (IS_O(c) || tag == 2 || tag == 3) ? 0 : NEG_INF; /* O,E,S */
        for (int d = 0; d < NC; d++) {
            int ok, dt = IS_O(d) ? -1 : TAG(d);
            if (IS_O(c) || tag == 2 || tag == 3)          /* O,E,S -> O,B,S   */
                ok = IS_O(d) || dt == 0 || dt == 3;
            else                                          /* B,I -> I,E same  */
                ok = !IS_O(d) && CATOF(c) == CATOF(d) && (dt == 1 || dt == 2);
            vt_trans[c][d] = ok ? 0 : NEG_INF;
            /* six calibration biases would be added here; shipped values are 0 */
        }
    }
}

/* Sparse BIOES Viterbi: O/B/S share one argmax over the 17 closed states
 * (O, E, S); I/E of a category pick between its B and I. Falls back to the
 * dense 33x33 step whenever a disallowed transition could tie or win: bit-identical. */
static void viterbi(const float *lp, int T, uint8_t *out) {
    float s0[NC], s1[NC];
    uint8_t s_bp[512 * NC];
    uint8_t *bp = T <= 512 ? s_bp : malloc((size_t)T * NC);
    for (int c = 0; c < NC; c++) s0[c] = lp[c] + vt_start[c];
    for (int t = 1; t < T; t++) {
        const float *l = lp + (size_t)t * NC;
        uint8_t *b = bp + (size_t)t * NC;
        float bc = s0[0], mx = s0[0]; int ac = 0;
        for (int k = 0; k < NCAT; k++) {
            int e = 3 + 4 * k, s = 4 + 4 * k;
            if (s0[e] > bc) { bc = s0[e]; ac = e; }
            if (s0[s] > bc) { bc = s0[s]; ac = s; }
        }
        float lo = bc;
        uint8_t pk[NCAT];
        for (int k = 0; k < NCAT; k++) {
            int bi = 1 + 4 * k, ii = 2 + 4 * k;
            int p = s0[ii] > s0[bi] ? ii : bi;
            pk[k] = (uint8_t)p;
            if (s0[p] < lo) lo = s0[p];
        }
        for (int c = 0; c < NC; c++) if (s0[c] > mx) mx = s0[c];
        if (!(mx + NEG_INF < lo) || !(lo > NEG_INF * 2)) {
            for (int d = 0; d < NC; d++) {
                float best = NEG_INF * 2; int barg = 0;
                for (int c = 0; c < NC; c++) {
                    float v = s0[c] + vt_trans[c][d];
                    if (v > best) { best = v; barg = c; }
                }
                s1[d] = best + l[d];
                b[d] = (uint8_t)barg;
            }
        } else {
            s1[0] = bc + l[0]; b[0] = (uint8_t)ac;
            for (int k = 0; k < NCAT; k++) {
                int bi = 1 + 4 * k;
                float v = s0[pk[k]];
                s1[bi]     = bc + l[bi];     b[bi]     = (uint8_t)ac;   /* B */
                s1[bi + 1] = v + l[bi + 1];  b[bi + 1] = pk[k];         /* I */
                s1[bi + 2] = v + l[bi + 2];  b[bi + 2] = pk[k];         /* E */
                s1[bi + 3] = bc + l[bi + 3]; b[bi + 3] = (uint8_t)ac;   /* S */
            }
        }
        memcpy(s0, s1, sizeof s0);
    }
    int best = 0; float bv = -1e30f;
    for (int c = 0; c < NC; c++)
        if (s0[c] + vt_end[c] > bv) { bv = s0[c] + vt_end[c]; best = c; }
    out[T - 1] = (uint8_t)best;
    for (int t = T - 1; t > 0; t--) out[t - 1] = bp[t * NC + out[t]];
    if (T > 512) free(bp);
}

static void argmax_labels(const float *lp, int T, uint8_t *out) {
    for (int t = 0; t < T; t++) {
        int best = 0;
        for (int c = 1; c < NC; c++)
            if (lp[t * NC + c] > lp[t * NC + best]) best = c;
        out[t] = (uint8_t)best;
    }
}

/* ------------------------------------------------------------------ spans */
typedef struct { int cat; uint32_t bs, be; } Span;

/* mirror of reference labels_to_spans over contiguous labels */
static size_t labels_to_spans(const uint8_t *lab, const TokBuf *tk, Span *sp) {
    size_t ns = 0;
    int cur = -1; uint32_t start = 0; uint32_t prev_end = 0;
#define CLOSE() do { if (cur >= 0) { sp[ns++] = (Span){cur, start, prev_end}; cur = -1; } } while (0)
    for (size_t t = 0; t < tk->n; t++) {
        int c = lab[t];
        if (IS_O(c)) { CLOSE(); prev_end = tk->be[t]; continue; }
        int cat = CATOF(c), tag = TAG(c);
        if (tag == 3) {                       /* S */
            CLOSE();
            sp[ns++] = (Span){cat, tk->bs[t], tk->be[t]};
        } else if (tag == 0) {                /* B */
            CLOSE();
            cur = cat; start = tk->bs[t];
        } else if (tag == 1) {                /* I */
            if (cur != cat) { CLOSE(); cur = cat; start = tk->bs[t]; }
        } else {                              /* E */
            if (cur == cat) {
                sp[ns++] = (Span){cat, start, tk->be[t]};
                cur = -1;
            } else {
                CLOSE();
                sp[ns++] = (Span){cat, tk->bs[t], tk->be[t]};
            }
        }
        prev_end = tk->be[t];
    }
    CLOSE();
#undef CLOSE
    return ns;
}

/* snap byte range outward to UTF-8 char boundaries (reference char-span semantics) */
static void snap_utf8(const uint8_t *s, size_t n, Span *sp) {
    while (sp->bs > 0 && (s[sp->bs] & 0xC0) == 0x80) sp->bs--;
    while (sp->be < n && (s[sp->be] & 0xC0) == 0x80) sp->be++;
}

static int is_trim_ws(uint32_t cp) {
    /* python str.isspace(): White_Space plus 0x1c-0x1f */
    return (uc_flags(cp) & FL_WS) || (cp >= 0x1C && cp <= 0x1F);
}

static void trim_ws(const uint8_t *s, Span *sp) {
    while (sp->bs < sp->be) {
        uint32_t cp; int l = utf8_dec(s + sp->bs, sp->be - sp->bs, &cp);
        if (!is_trim_ws(cp)) break;
        sp->bs += l;
    }
    while (sp->be > sp->bs) {
        uint32_t e = sp->be - 1;
        while (e > sp->bs && (s[e] & 0xC0) == 0x80) e--;
        uint32_t cp; utf8_dec(s + e, sp->be - e, &cp);
        if (!is_trim_ws(cp)) break;
        sp->be = e;
    }
}

static int span_cmp_render(const void *a, const void *b) {
    const Span *x = a, *y = b;
    if (x->bs != y->bs) return x->bs < y->bs ? -1 : 1;
    uint32_t lx = x->be - x->bs, ly = y->be - y->bs;
    if (lx != ly) return lx > ly ? -1 : 1;   /* longer first */
    return strcmp(CAT[x->cat], CAT[y->cat]);
}

/* discard_overlapping_spans_by_label + _select_non_overlapping_spans */
static size_t select_spans(Span *sp, size_t ns) {
    if (ns == 0) return 0;
    /* per-label overlap discard: sort (start, -len) within label, keep greedily */
    Span *kept = malloc(ns * sizeof *sp);
    Span *tmp  = malloc(ns * sizeof *sp);
    size_t nk = 0;
    for (int cat = 0; cat < NCAT; cat++) {
        size_t nt = 0;
        for (size_t i = 0; i < ns; i++)
            if (sp[i].cat == cat) tmp[nt++] = sp[i];
        qsort(tmp, nt, sizeof *tmp, span_cmp_render);
        for (size_t i = 0; i < nt; i++) {
            int ov = 0;
            for (size_t j = nk; j-- > 0; ) {
                if (kept[j].cat != cat) continue;
                if (!(tmp[i].be <= kept[j].bs || tmp[i].bs >= kept[j].be)) { ov = 1; break; }
            }
            if (!ov) kept[nk++] = tmp[i];
        }
    }
    free(tmp);
    /* global non-overlap selection, left-to-right */
    qsort(kept, nk, sizeof *kept, span_cmp_render);
    size_t no = 0; uint32_t cursor = 0;
    for (size_t i = 0; i < nk; i++) {
        if (kept[i].bs < cursor || kept[i].be <= kept[i].bs) continue;
        sp[no++] = kept[i];
        cursor = kept[i].be;
    }
    free(kept);
    return no;
}

/* ------------------------------------------------------------------- main */
static void print_placeholder(int cat) {
    putchar('<');
    for (const char *p = CAT[cat]; *p; p++) putchar(*p & ~0x20);
    putchar('>');
}

/* ------------------------------------------- Deterministic Rules Engine (--rules) */
typedef struct { int cat; regex_t re; } RuleDeny;
typedef struct { char *lit; size_t len; int is_re; regex_t re; } RuleAllow;
static RuleDeny  *g_rdeny;
static size_t     g_nrdeny;
static RuleAllow *g_rallow;
static size_t     g_nrallow;

static int cat_from_name(const char *s, size_t n) {
    for (int c = 0; c < NCAT; c++)
        if (strlen(CAT[c]) == n && !strncasecmp(CAT[c], s, n)) return c;
    return -1;
}

static size_t rules_apply(const char *text, size_t text_len, Span *sp, size_t ns, size_t cap) {
    if (!g_has_rules || text_len == 0) return ns;
    /* 1. Denylist regex matches -> append guaranteed spans */
    if (g_nrdeny > 0) {
        char sbuf[4096];
        char *tmp = text_len < sizeof sbuf ? sbuf : malloc(text_len + 1);
        memcpy(tmp, text, text_len);
        tmp[text_len] = 0;
        uint64_t added = 0;
        for (size_t r = 0; r < g_nrdeny; r++) {
            size_t off = 0;
            regmatch_t m;
            while (off < text_len && ns < cap && regexec(&g_rdeny[r].re, tmp + off, 1, &m, off ? REG_NOTBOL : 0) == 0) {
                if (m.rm_so < 0 || m.rm_eo <= m.rm_so) { off++; continue; }
                sp[ns++] = (Span){ .cat = g_rdeny[r].cat,
                                   .bs = (uint32_t)(off + (size_t)m.rm_so),
                                   .be = (uint32_t)(off + (size_t)m.rm_eo) };
                added++;
                off += (size_t)m.rm_eo;
            }
        }
        if (tmp != sbuf) free(tmp);
        if (added) __atomic_fetch_add(&g_rules_matches, added, __ATOMIC_RELAXED);
        ns = select_spans(sp, ns);
    }
    /* 2. Allowlist filter -> suppress spans matching allowlist literal (case-insensitive) or regex */
    if (g_nrallow > 0 && ns > 0) {
        size_t w = 0;
        for (size_t i = 0; i < ns; i++) {
            size_t sl = sp[i].be - sp[i].bs;
            const char *st = text + sp[i].bs;
            int allowed = 0;
            for (size_t a = 0; a < g_nrallow; a++) {
                if (!g_rallow[a].is_re) {
                    if (g_rallow[a].len == sl && !strncasecmp(st, g_rallow[a].lit, sl)) { allowed = 1; break; }
                } else {
                    char sb[512];
                    char *t = sl < sizeof sb ? sb : malloc(sl + 1);
                    memcpy(t, st, sl); t[sl] = 0;
                    regmatch_t m;
                    if (regexec(&g_rallow[a].re, t, 1, &m, 0) == 0 && m.rm_so == 0 && (size_t)m.rm_eo == sl)
                        allowed = 1;
                    if (t != sb) free(t);
                    if (allowed) break;
                }
            }
            if (!allowed) sp[w++] = sp[i];
        }
        ns = w;
    }
    return ns;
}

/* labels -> final render-ready spans for one document */
static size_t doc_spans_from_labels(const char *text, size_t text_len, const TokBuf *tk,
                                    const uint8_t *lab, Span *sp) {
    size_t ns = 0;
    if (tk->n > 0 && lab) {
        ns = labels_to_spans(lab, tk, sp);
        for (size_t i = 0; i < ns; i++) {
            snap_utf8((const uint8_t *)text, text_len, &sp[i]);
            trim_ws((const uint8_t *)text, &sp[i]);
            if (g_pf_loop && sp[i].cat == 7) {
                /* Strip BPE-glued leading assignment/quote delimiters and trailing quote/list punctuation on secrets. */
                while (sp[i].bs < sp[i].be) {
                    uint8_t c = (uint8_t)text[sp[i].bs];
                    if (c == '=' || c == ':' || c == '"' || c == '\'' || c == '`') sp[i].bs++;
                    else break;
                }
                while (sp[i].be > sp[i].bs) {
                    uint8_t c = (uint8_t)text[sp[i].be - 1];
                    if (c == '"' || c == '\'' || c == '`' || c == ',' || c == ';') sp[i].be--;
                    else break;
                }
                trim_ws((const uint8_t *)text, &sp[i]);
            }
        }
        size_t w = 0;
        for (size_t i = 0; i < ns; i++) if (sp[i].be > sp[i].bs) sp[w++] = sp[i];
        ns = select_spans(sp, w);
    }
    if (g_has_rules) ns = rules_apply(text, text_len, sp, ns, tk->n + 64);
    return ns;
}

static size_t doc_spans_ex(const char *text, size_t text_len, const TokBuf *tk,
                           const float *lp, const uint8_t *pre_lab, int use_argmax, Span *sp) {
    if (tk->n == 0 || (!lp && !pre_lab)) {
        return g_has_rules ? rules_apply(text, text_len, sp, 0, tk->n + 64) : 0;
    }
    if (pre_lab) {
        return doc_spans_from_labels(text, text_len, tk, pre_lab, sp);
    }
    uint8_t s_lab[512];
    uint8_t *lab = tk->n <= 512 ? s_lab : malloc(tk->n);
    if (use_argmax) argmax_labels(lp, (int)tk->n, lab);
    else            viterbi(lp, (int)tk->n, lab);
    size_t ns = doc_spans_from_labels(text, text_len, tk, lab, sp);
    if (tk->n > 512) free(lab);
    return ns;
}

/* growable byte buffer */
typedef struct { char *p; size_t n, cap; } SB;
static void sb_put(SB *b, const void *s, size_t n) {
    if (b->n + n > b->cap) {
        b->cap = (b->cap ? b->cap * 2 : 4096);
        while (b->cap < b->n + n) b->cap *= 2;
        b->p = realloc(b->p, b->cap);
    }
    memcpy(b->p + b->n, s, n); b->n += n;
}
static void sb_str(SB *b, const char *s) { sb_put(b, s, strlen(s)); }
static void sb_u32(SB *b, uint32_t v) {
    char t[10]; int n = 0;
    do { t[9 - n++] = (char)('0' + v % 10); v /= 10; } while (v);
    sb_put(b, t + 10 - n, (size_t)n);
}

/* byte-identical to emit_doc's output for one document */
static void format_doc_sb(SB *o, const char *text, size_t text_len,
                          const Span *sp, size_t ns, int json) {
    if (json) {
        sb_str(o, "{\"spans\":[");
        for (size_t i = 0; i < ns; i++) {
            sb_str(o, i ? ",{\"label\":\"" : "{\"label\":\"");
            sb_str(o, CAT[sp[i].cat]);
            sb_str(o, "\",\"start\":"); sb_u32(o, sp[i].bs);
            sb_str(o, ",\"end\":");     sb_u32(o, sp[i].be);
            sb_str(o, ",\"text\":\"");
            uint32_t run = sp[i].bs;
            for (uint32_t b = sp[i].bs; b < sp[i].be; b++) {
                uint8_t c = (uint8_t)text[b];
                if (c != '"' && c != '\\' && c >= 0x20) continue;
                sb_put(o, text + run, b - run);
                char e[6] = {'\\', (char)c};
                if (c < 0x20) {
                    static const char hx[] = "0123456789abcdef";
                    e[1] = 'u'; e[2] = '0'; e[3] = '0'; e[4] = hx[c >> 4]; e[5] = hx[c & 15];
                    sb_put(o, e, 6);
                } else sb_put(o, e, 2);
                run = b + 1;
            }
            sb_put(o, text + run, sp[i].be - run);
            sb_str(o, "\"}");
        }
        sb_str(o, "]}\n");
    } else {
        uint32_t pos = 0;
        for (size_t i = 0; i < ns; i++) {
            sb_put(o, text + pos, sp[i].bs - pos);
            sb_str(o, "<");
            for (const char *p = CAT[sp[i].cat]; *p; p++) { char c = *p & ~0x20; sb_put(o, &c, 1); }
            sb_str(o, ">");
            pos = sp[i].be;
        }
        sb_put(o, text + pos, text_len - pos);
        sb_put(o, "\n", 1);
    }
}

/* masked text for one document from precomputed spans */
static void mask_doc_spans_sb(const char *text, size_t text_len, const Span *sp, size_t ns, SB *out) {
    size_t pos = 0;
    for (size_t i = 0; i < ns; i++) {
        sb_put(out, text + pos, sp[i].bs - pos);
        sb_str(out, "<");
        for (const char *p = CAT[sp[i].cat]; *p; p++) { char c = *p & ~0x20; sb_put(out, &c, 1); }
        sb_str(out, ">");
        pos = sp[i].be;
    }
    sb_put(out, text + pos, text_len - pos);
}

/* ------------------------------------------- Exact 128-bit Inter-Cascade SegCache */
#define SEG_CACHE_SETS  1024u
#define SEG_CACHE_WAYS  4u
#define SEG_CACHE_MAX_T 2048u

typedef struct {
    uint64_t h1, h2;
    uint32_t n;
    uint8_t  valid, all_o, has_scores;
    float    cat_scores[NCAT];
    int32_t *ids;
    uint8_t *tags;
} SegSlot;

static SegSlot  g_sc[SEG_CACHE_SETS * SEG_CACHE_WAYS];
static uint8_t  g_sc_rr[SEG_CACHE_SETS];
static uint64_t g_sc_hits, g_sc_misses;
static pthread_mutex_t g_sc_mu = PTHREAD_MUTEX_INITIALIZER;

static void seg_hash128(const int32_t *ids, size_t n, uint64_t *o1, uint64_t *o2) {
    uint64_t h1 = 0xcbf29ce484222325ULL ^ (uint64_t)n;
    uint64_t h2 = 0x9e3779b97f4a7c15ULL ^ ((uint64_t)n * 0xbf58476d1ce4e5b9ULL);
    for (size_t i = 0; i < n; i++) {
        uint64_t v = (uint32_t)ids[i];
        h1 ^= v;
        h1 *= 0x100000001b3ULL;
        h2 = (h2 ^ (v + 0x9e3779b97f4a7c15ULL + (h2 << 6) + (h2 >> 2))) * 0x94d049bb133111ebULL;
    }
    h1 ^= h1 >> 33; h1 *= 0xff51afd7ed558ccdULL; h1 ^= h1 >> 33;
    h2 ^= h2 >> 30; h2 *= 0xbf58476d1ce4e5b9ULL; h2 ^= h2 >> 27;
    *o1 = h1; *o2 = h2;
}

/* Returns 1 on exact token-ID hit; sets *out_all_o (if 0, copies n tags into out_tags). */
static int seg_cache_get(const int32_t *ids, size_t n, uint8_t *out_tags, int *out_all_o, float *out_scores) {
    if (!g_seg_cache || n == 0 || n > SEG_CACHE_MAX_T) return 0;
    uint64_t h1, h2;
    seg_hash128(ids, n, &h1, &h2);
    size_t set = (size_t)(h1 & (SEG_CACHE_SETS - 1u));
    pthread_mutex_lock(&g_sc_mu);
    SegSlot *base = g_sc + set * SEG_CACHE_WAYS;
    for (size_t w = 0; w < SEG_CACHE_WAYS; w++) {
        SegSlot *s = &base[w];
        if (s->valid && s->n == (uint32_t)n && s->h1 == h1 && s->h2 == h2 &&
            memcmp(s->ids, ids, n * sizeof(int32_t)) == 0) {
            *out_all_o = s->all_o;
            if (!s->all_o && out_tags) memcpy(out_tags, s->tags, n);
            if (out_scores) {
                if (s->has_scores) memcpy(out_scores, s->cat_scores, sizeof s->cat_scores);
                else memset(out_scores, 0, sizeof s->cat_scores);
            }
            g_sc_hits++;
            pthread_mutex_unlock(&g_sc_mu);
            return 1;
        }
    }
    g_sc_misses++;
    pthread_mutex_unlock(&g_sc_mu);
    return 0;
}

static void seg_cache_put(const int32_t *ids, size_t n, const uint8_t *tags, int all_o, const float *scores) {
    if (!g_seg_cache || n == 0 || n > SEG_CACHE_MAX_T) return;
    uint64_t h1, h2;
    seg_hash128(ids, n, &h1, &h2);
    size_t set = (size_t)(h1 & (SEG_CACHE_SETS - 1u));
    pthread_mutex_lock(&g_sc_mu);
    SegSlot *base = g_sc + set * SEG_CACHE_WAYS;
    SegSlot *dst = NULL;
    for (size_t w = 0; w < SEG_CACHE_WAYS; w++) {
        if (base[w].valid && base[w].n == (uint32_t)n && base[w].h1 == h1 && base[w].h2 == h2 &&
            memcmp(base[w].ids, ids, n * sizeof(int32_t)) == 0) {
            dst = &base[w];
            break;
        }
        if (!base[w].valid && !dst) dst = &base[w];
    }
    if (!dst) {
        size_t w = g_sc_rr[set]++ & (SEG_CACHE_WAYS - 1u);
        dst = &base[w];
    }
    if (!dst->valid || dst->n != (uint32_t)n) {
        free(dst->ids);
        dst->ids = malloc(n * sizeof(int32_t));
    }
    memcpy(dst->ids, ids, n * sizeof(int32_t));
    free(dst->tags);
    dst->tags = NULL;
    if (!all_o) {
        dst->tags = malloc(n);
        memcpy(dst->tags, tags, n);
    }
    if (scores) {
        memcpy(dst->cat_scores, scores, sizeof dst->cat_scores);
        dst->has_scores = 1;
    } else {
        memset(dst->cat_scores, 0, sizeof dst->cat_scores);
        dst->has_scores = (uint8_t)(all_o ? 1 : 0);
    }
    dst->h1 = h1; dst->h2 = h2;
    dst->n = (uint32_t)n;
    dst->all_o = (uint8_t)all_o;
    dst->valid = 1;
    pthread_mutex_unlock(&g_sc_mu);
}

/* decode one document's logprobs and print masked text / JSON */
static void emit_doc_ex(const char *text, size_t text_len, const TokBuf *tk,
                        const float *lp, const uint8_t *pre_lab, int json, int use_argmax) {
    if (tk->n == 0 && !json) {
        fwrite(text, 1, text_len, stdout); putchar('\n');
        return;
    }
    Span *sp = malloc((tk->n + 65) * sizeof *sp);
    size_t ns = doc_spans_ex(text, text_len, tk, lp, pre_lab, use_argmax, sp);
    if (json) {
        printf("{\"spans\":[");
        for (size_t i = 0; i < ns; i++) {
            printf("%s{\"label\":\"%s\",\"start\":%u,\"end\":%u,\"text\":\"",
                   i ? "," : "", CAT[sp[i].cat], sp[i].bs, sp[i].be);
            for (uint32_t b = sp[i].bs; b < sp[i].be; b++) {
                uint8_t c = (uint8_t)text[b];
                if (c == '"' || c == '\\') printf("\\%c", c);
                else if (c < 0x20) printf("\\u%04x", c);
                else putchar(c);
            }
            printf("\"}");
        }
        printf("]}\n");
    } else {
        uint32_t pos = 0;
        for (size_t i = 0; i < ns; i++) {
            fwrite(text + pos, 1, sp[i].bs - pos, stdout);
            print_placeholder(sp[i].cat);
            pos = sp[i].be;
        }
        fwrite(text + pos, 1, text_len - pos, stdout);
        putchar('\n');   /* reference CLI always terminates with a newline */
    }
    free(sp);
}

/* ----------------------------------------------------------------- engine */
typedef struct { const char *txt; size_t len; TokBuf tk; float *lp; uint8_t *lab; } Doc;

static int g_cap, g_nbatch;
static int32_t *g_bids;

static void engine_init(int n_ctx, int cap, int max_rope) {
    if (cap < 1) cap = 1;
    if (max_rope < 1) max_rope = 1;
    if (max_rope > n_ctx) max_rope = n_ctx;
    g_cap = cap;
    if (g_metal) {
        R.rc  = malloc((size_t)max_rope * (HD / 2) * 4);
        R.rs  = malloc((size_t)max_rope * (HD / 2) * 4);
        R.lp  = malloc((size_t)cap * NC * 4);
        R.pos = malloc((size_t)cap * 4);
        R.sst = malloc((size_t)cap * 4);
        R.sen = malloc((size_t)cap * 4);
        rope_init(max_rope);
        g_bids = malloc((size_t)cap * 4);
#if defined(PF_METAL)
        MetalWeights mw = { .st_base = st_mmap, .st_size = st_size,
                            .emb = M.emb, .fnorm = M.fnorm, .unemb = M.unemb,
                            .ff = g_ff, .trimmed = g_has_trim };
        for (int l = 0; l < NL; l++) {
            mw.L[l] = (MetalLayerPtrs){
                M.L[l].attn_norm, M.L[l].qkv_w, M.L[l].qkv_b, M.L[l].sinks,
                M.L[l].attn_out_w, M.L[l].attn_out_b, M.L[l].mlp_norm,
                M.L[l].gate_w, M.L[l].gate_b, M.L[l].w1, M.L[l].b1, M.L[l].w2, M.L[l].b2
            };
        }
        if (!metal_init(&mw, cap, max_rope, R.rc, R.rs)) g_metal = 0;
#endif
        if (g_metal) return;
        free(R.rc); free(R.rs); free(R.lp); free(R.pos); free(R.sst); free(R.sen); free(g_bids);
        return; /* caller will run weights_prepare + engine_init for CPU fallback */
    }
    buf_alloc(cap);
    rope_init(max_rope);
    g_bids = malloc((size_t)cap * 4);
}

#if defined(PF_METAL)
/* Heterogeneous work-stealing batch queue: GPU claims large chunks (up to gpu_cap),
 * CPU SME2 concurrently claims L2-hot chunks (<= cpu_cap, shrinking near the tail
 * so both silicon engines finish together with zero load imbalance). */
typedef struct { size_t doc, off; int len, bat_off; } HSeg;
typedef struct {
    pthread_mutex_t mu;
    Doc *docs; size_t ndoc, d, doff, rem_tok;
    int n_ctx, cpu_cap;
    size_t gpu_tok, cpu_tok;
    int gpu_batches, cpu_batches;
} HeteroQ;

static int hq_claim(HeteroQ *q, int max_tok, int is_cpu, int32_t *ids, int *pos, int *sst, int *sen,
                    HSeg *segq, int *out_nseg) {
    pthread_mutex_lock(&q->mu);
    if (is_cpu) {
        /* Leave small final tail to the faster GPU so CPU never straggles past GPU */
        if (q->rem_tok < 4096) { pthread_mutex_unlock(&q->mu); *out_nseg = 0; return 0; }
        size_t lim = q->rem_tok / 4;
        if (lim < 1024) lim = 1024;
        if ((size_t)max_tok > lim) max_tok = (int)lim;
    }
    int bt = 0, nseg = 0;
    while (q->d < q->ndoc) {
        if (q->doff >= q->docs[q->d].tk.n) { q->d++; q->doff = 0; continue; }
        int len = (int)(q->docs[q->d].tk.n - q->doff);
        if (len > q->n_ctx) len = q->n_ctx;
        if (bt + len > max_tok) {
            if (bt > 0) break;
            if (is_cpu) { pthread_mutex_unlock(&q->mu); *out_nseg = 0; return 0; }
            break;
        }
        segq[nseg] = (HSeg){ q->d, q->doff, len, bt };
        memcpy(ids + bt, q->docs[q->d].tk.id + q->doff, (size_t)len * 4);
        for (int i = 0; i < len; i++) {
            pos[bt + i] = i; sst[bt + i] = bt; sen[bt + i] = bt + len;
        }
        bt += len; nseg++; q->doff += len;
    }
    q->rem_tok -= (size_t)bt;
    if (bt > 0) {
        if (is_cpu) { q->cpu_tok += (size_t)bt; q->cpu_batches++; }
        else        { q->gpu_tok += (size_t)bt; q->gpu_batches++; }
    }
    pthread_mutex_unlock(&q->mu);
    *out_nseg = nseg;
    return bt;
}

static void *hetero_cpu_worker(void *arg) {
    HeteroQ *q = (HeteroQ *)arg;
    HSeg *segq = malloc(((size_t)q->cpu_cap + 1) * sizeof *segq);
    for (;;) {
        int nseg = 0;
        int bt = hq_claim(q, q->cpu_cap, 1, g_bids, R.pos, R.sst, R.sen, segq, &nseg);
        if (bt == 0) break;
        forward(g_bids, bt);
        for (int s = 0; s < nseg; s++)
            memcpy(q->docs[segq[s].doc].lp + segq[s].off * NC,
                   R.lp + (size_t)segq[s].bat_off * NC, (size_t)segq[s].len * NC * 4);
    }
    free(segq);
    return NULL;
}
#endif

#if defined(PF_ANE)
static void run_docs_pf_loop(Doc *docs, size_t ndoc) {
    PfLoopDoc *ld = (PfLoopDoc *)malloc((ndoc ? ndoc : 1) * sizeof *ld);
    PfLoopSpan **sps = (PfLoopSpan **)calloc(ndoc ? ndoc : 1, sizeof *sps);
    size_t *nsps = (size_t *)calloc(ndoc ? ndoc : 1, sizeof *nsps);
    for (size_t d = 0; d < ndoc; d++) {
        ld[d] = (PfLoopDoc){ docs[d].txt, docs[d].len, docs[d].tk.id, docs[d].tk.bs, docs[d].tk.be, docs[d].tk.n };
    }
    pf_loop_run_docs(ld, ndoc, sps, nsps, 5000);
    for (size_t d = 0; d < ndoc; d++) {
        size_t T = docs[d].tk.n;
        docs[d].lp = NULL;
        if (T == 0 || nsps[d] == 0) {
            docs[d].lab = NULL; /* Clean all-O doc: zero allocation, zero 2nd Viterbi! */
            free(sps[d]);
            continue;
        }
        uint8_t *lab = (uint8_t *)calloc(T, 1);
        const uint32_t *tk_bs = docs[d].tk.bs;
        const uint32_t *tk_be = docs[d].tk.be;
        for (size_t i = 0; i < nsps[d]; i++) {
            size_t bs = sps[d][i].start, be = sps[d][i].end;
            int cat = sps[d][i].cat;
            if (cat < 0 || cat >= NCAT || bs >= be) continue;
            /* Binary search first token with tk_be[lo] > bs */
            size_t lo = 0, hi = T;
            while (lo < hi) {
                size_t mid = lo + ((hi - lo) >> 1);
                if ((size_t)tk_be[mid] <= bs) lo = mid + 1;
                else hi = mid;
            }
            size_t ts = lo, te = lo;
            while (te < T && (size_t)tk_bs[te] < be) te++;
            if (ts >= te || ts >= T) continue;
            if (te - ts == 1) {
                lab[ts] = (uint8_t)(1 + 4 * cat + 3); /* S */
            } else {
                for (size_t t = ts; t < te; t++) {
                    lab[t] = (uint8_t)(1 + 4 * cat + ((t == ts) ? 0 : ((t + 1 == te) ? 2 : 1)));
                }
            }
        }
        docs[d].lab = lab;
        free(sps[d]);
    }
    free(ld); free(sps); free(nsps);
}
#endif

/* tokenized docs in -> per-doc logprobs out, packing segments into batches */
static void run_docs(Doc *docs, size_t ndoc, int n_ctx) {
#if defined(PF_ANE)
    if (g_pf_loop) {
        (void)n_ctx;
        run_docs_pf_loop(docs, ndoc);
        return;
    }
#endif
    size_t total = 0;
    for (size_t d = 0; d < ndoc; d++) {
        docs[d].lp = malloc(docs[d].tk.n * NC * 4 + 4);
        docs[d].lab = NULL;
        total += docs[d].tk.n;
    }
    struct Seg { size_t doc, off; int len, bat_off; };
#if defined(PF_METAL)
    if (g_metal && g_hetero) {
        /* Heterogeneous concurrent Metal GPU + CPU SME2 execution */
        int gpu_chunk = g_cap;
        if (gpu_chunk > 32768) gpu_chunk = 32768;   /* finer granularity for balanced stealing */
        if (gpu_chunk < n_ctx) gpu_chunk = n_ctx;
        HeteroQ hq = { .mu = PTHREAD_MUTEX_INITIALIZER, .docs = docs, .ndoc = ndoc,
                       .d = 0, .doff = 0, .rem_tok = total, .n_ctx = n_ctx,
                       .cpu_cap = 8192 < n_ctx ? n_ctx : 8192 };
        pthread_t cth;
        pthread_attr_t at;
        pthread_attr_init(&at);
        pthread_attr_setstacksize(&at, (size_t)8 << 20);
        if (pthread_create(&cth, &at, hetero_cpu_worker, &hq)) die("pthread_create failed");
        pthread_attr_destroy(&at);

        struct Slot { int32_t *ids; int *pos, *sst, *sen; float *lp; HSeg *segq; int nseg, bt; } sl[2];
        for (int s = 0; s < 2; s++) {
            sl[s].ids  = malloc((size_t)gpu_chunk * 4);
            sl[s].pos  = malloc((size_t)gpu_chunk * 4);
            sl[s].sst  = malloc((size_t)gpu_chunk * 4);
            sl[s].sen  = malloc((size_t)gpu_chunk * 4);
            sl[s].lp   = malloc((size_t)gpu_chunk * NC * 4);
            sl[s].segq = malloc(((size_t)gpu_chunk + 1) * sizeof *sl[s].segq);
            sl[s].nseg = sl[s].bt = 0;
        }
        int ps = 0, fly = -1;
        for (;;) {
            struct Slot *S = &sl[ps];
            int nseg = 0;
            int bt = hq_claim(&hq, gpu_chunk, 0, S->ids, S->pos, S->sst, S->sen, S->segq, &nseg);
            S->bt = bt; S->nseg = nseg;
            if (bt > 0) metal_submit(ps, S->ids, S->pos, S->sst, S->sen, bt, g_skip_beta);
            if (fly >= 0) {
                struct Slot *F = &sl[fly];
                metal_wait(fly, F->lp, F->bt);
                for (int s = 0; s < F->nseg; s++)
                    memcpy(docs[F->segq[s].doc].lp + F->segq[s].off * NC,
                           F->lp + (size_t)F->segq[s].bat_off * NC, (size_t)F->segq[s].len * NC * 4);
            }
            if (bt == 0) break;
            fly = ps; ps ^= 1;
        }
        pthread_join(cth, NULL);
        g_nbatch += hq.gpu_batches + hq.cpu_batches;
        for (int s = 0; s < 2; s++) {
            free(sl[s].ids); free(sl[s].pos); free(sl[s].sst); free(sl[s].sen);
            free(sl[s].lp); free(sl[s].segq);
        }
        return;
    }
    if (g_metal) {
        /* Double-buffered async Metal dispatch: pack batch k+1 while batch k runs on GPU */
        struct Slot {
            int32_t *ids; int *pos, *sst, *sen; float *lp;
            struct Seg *segq; int nseg, bt;
        } sl[2];
        size_t max_seg = total / (size_t)n_ctx + ndoc + 1;
        for (int s = 0; s < 2; s++) {
            sl[s].ids  = (s == 0) ? g_bids : malloc((size_t)g_cap * 4);
            sl[s].pos  = (s == 0) ? R.pos  : malloc((size_t)g_cap * 4);
            sl[s].sst  = (s == 0) ? R.sst  : malloc((size_t)g_cap * 4);
            sl[s].sen  = (s == 0) ? R.sen  : malloc((size_t)g_cap * 4);
            sl[s].lp   = (s == 0) ? R.lp   : malloc((size_t)g_cap * NC * 4);
            sl[s].segq = malloc(max_seg * sizeof *sl[s].segq);
            sl[s].nseg = sl[s].bt = 0;
        }
        size_t d = 0, doff = 0;
        int ps = 0, fly = -1;
        for (;;) {
            struct Slot *S = &sl[ps];
            int bt = 0, nseg = 0;
            while (d < ndoc) {
                if (doff >= docs[d].tk.n) { d++; doff = 0; continue; }
                int len = (int)(docs[d].tk.n - doff);
                if (len > n_ctx) len = n_ctx;
                if (bt + len > g_cap) break;
                S->segq[nseg] = (struct Seg){d, doff, len, bt};
                memcpy(S->ids + bt, docs[d].tk.id + doff, (size_t)len * 4);
                for (int i = 0; i < len; i++) {
                    S->pos[bt + i] = i; S->sst[bt + i] = bt; S->sen[bt + i] = bt + len;
                }
                bt += len; nseg++; doff += len;
            }
            S->bt = bt; S->nseg = nseg;
            if (bt > 0) {
                metal_submit(ps, S->ids, S->pos, S->sst, S->sen, bt, g_skip_beta);
                g_nbatch++;
            }
            if (fly >= 0) {
                struct Slot *F = &sl[fly];
                metal_wait(fly, F->lp, F->bt);
                for (int s = 0; s < F->nseg; s++)
                    memcpy(docs[F->segq[s].doc].lp + F->segq[s].off * NC,
                           F->lp + (size_t)F->segq[s].bat_off * NC, (size_t)F->segq[s].len * NC * 4);
            }
            if (bt == 0) break;
            fly = ps; ps ^= 1;
        }
        free(sl[0].segq); free(sl[1].segq);
        free(sl[1].ids); free(sl[1].pos); free(sl[1].sst); free(sl[1].sen); free(sl[1].lp);
        return;
    }
#endif
    struct Seg *segq = malloc((total / (size_t)n_ctx + ndoc + 1) * sizeof *segq);
    size_t d = 0, doff = 0;
    while (d < ndoc) {
        int bt = 0, nseg = 0;
        while (d < ndoc) {                       /* fill one packed batch */
            if (doff >= docs[d].tk.n) { d++; doff = 0; continue; }
            int len = (int)(docs[d].tk.n - doff);
            if (len > n_ctx) len = n_ctx;
            if (bt + len > g_cap) break;
            segq[nseg] = (struct Seg){d, doff, len, bt};
            memcpy(g_bids + bt, docs[d].tk.id + doff, (size_t)len * 4);
            for (int i = 0; i < len; i++) {
                R.pos[bt + i] = i; R.sst[bt + i] = bt; R.sen[bt + i] = bt + len;
            }
            bt += len; nseg++; doff += len;
        }
        if (bt == 0) break;
        forward(g_bids, bt);
        g_nbatch++;
        for (int s = 0; s < nseg; s++)
            memcpy(docs[segq[s].doc].lp + segq[s].off * NC,
                   R.lp + (size_t)segq[s].bat_off * NC, (size_t)segq[s].len * NC * 4);
    }
    free(segq);
}

static void doc_free(Doc *d) {
    free(d->tk.id); free(d->tk.bs); free(d->tk.be); free(d->lp); free(d->lab);
    memset(&d->tk, 0, sizeof d->tk); d->lp = NULL; d->lab = NULL;
}

/* -------------------------------------------------------- JSON field walker
 * Minimal JSON parser recording every string VALUE whose dotted path matches
 * an adapter pattern ('*' = any one object key or array index). */
typedef struct { size_t vs, ve; char *txt; size_t len; } JField;
typedef struct {
    const char *s; size_t n, i;
    const char *const *pats;
    const char *seg[32]; int seglen[32]; int depth;
    JField *f; size_t nf, fcap;
    int err;
} JW;

static void jw_ws(JW *w) {
    while (w->i < w->n && (w->s[w->i] == ' ' || w->s[w->i] == '\t' ||
                           w->s[w->i] == '\n' || w->s[w->i] == '\r')) w->i++;
}

static int jw_rawstring(JW *w, size_t *vs, size_t *ve) {
    *vs = w->i; w->i++;
    while (w->i < w->n) {
        char c = w->s[w->i];
        if (c == '\\') { w->i += 2; continue; }
        w->i++;
        if (c == '"') { *ve = w->i; return 1; }
    }
    w->err = 1; return 0;
}

static int jw_match(const JW *w) {
    for (int p = 0; w->pats[p]; p++) {
        const char *q = w->pats[p]; int d = 0, ok = 1;
        for (;;) {
            const char *seg = q;
            while (*q && *q != '.') q++;
            int sl = (int)(q - seg);
            if (sl == 2 && seg[0] == '*' && seg[1] == '*' && !*q) {
                if (d < w->depth) return 1;
                ok = 0; break;
            }
            if (d >= w->depth || d >= 32) { ok = 0; break; }
            if (!(sl == 1 && seg[0] == '*') &&
                (w->seglen[d] != sl || memcmp(w->seg[d], seg, (size_t)sl) != 0)) { ok = 0; break; }
            d++;
            if (!*q) break;
            q++;
        }
        if (ok && d == w->depth) return 1;
    }
    return 0;
}

/* decode JSON string contents (between quotes) to UTF-8 */
static char *json_decode(const char *s, size_t n, size_t *outlen) {
    char *o = malloc(n + 4); size_t k = 0;
    for (size_t i = 0; i < n; ) {
        if (s[i] != '\\') { o[k++] = s[i++]; continue; }
        if (++i >= n) break;
        char c = s[i++];
        switch (c) {
        case 'b': o[k++] = '\b'; break; case 'f': o[k++] = '\f'; break;
        case 'n': o[k++] = '\n'; break; case 'r': o[k++] = '\r'; break;
        case 't': o[k++] = '\t'; break;
        case 'u': {
            if (i + 4 > n) { i = n; break; }
            uint32_t cp = (uint32_t)strtoul((char[]){s[i],s[i+1],s[i+2],s[i+3],0}, NULL, 16);
            i += 4;
            if (cp >= 0xD800 && cp < 0xDC00 && i + 6 <= n && s[i] == '\\' && s[i+1] == 'u') {
                uint32_t lo = (uint32_t)strtoul((char[]){s[i+2],s[i+3],s[i+4],s[i+5],0}, NULL, 16);
                if (lo >= 0xDC00 && lo < 0xE000) {
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    i += 6;
                }
            }
            if (cp < 0x80) o[k++] = (char)cp;
            else if (cp < 0x800) { o[k++] = (char)(0xC0|(cp>>6)); o[k++] = (char)(0x80|(cp&0x3F)); }
            else if (cp < 0x10000) { o[k++] = (char)(0xE0|(cp>>12)); o[k++] = (char)(0x80|((cp>>6)&0x3F)); o[k++] = (char)(0x80|(cp&0x3F)); }
            else { o[k++] = (char)(0xF0|(cp>>18)); o[k++] = (char)(0x80|((cp>>12)&0x3F)); o[k++] = (char)(0x80|((cp>>6)&0x3F)); o[k++] = (char)(0x80|(cp&0x3F)); }
            break;
        }
        default: o[k++] = c;    /* covers \" \\ \/ */
        }
    }
    o[k] = 0; *outlen = k;
    return o;
}

static void json_encode_sb(SB *b, const char *s, size_t n) {
    for (size_t i = 0; i < n; i++) {
        uint8_t c = (uint8_t)s[i];
        if (c == '"') sb_str(b, "\\\"");
        else if (c == '\\') sb_str(b, "\\\\");
        else if (c == '\n') sb_str(b, "\\n");
        else if (c == '\r') sb_str(b, "\\r");
        else if (c == '\t') sb_str(b, "\\t");
        else if (c < 0x20) { char u[8]; snprintf(u, sizeof u, "\\u%04x", c); sb_str(b, u); }
        else sb_put(b, &c, 1);
    }
}

/* ------------------------------------------- Reversible Indexed Vault & Re-hydration */
typedef struct {
    int cat;
    char *tok;  size_t tok_len;
    char *orig; size_t orig_len;
} VaultEntry;

typedef struct {
    VaultEntry *e;
    size_t n, cap;
    int counts[NCAT];
} Vault;

static void vault_free(Vault *v) {
    for (size_t i = 0; i < v->n; i++) { free(v->e[i].tok); free(v->e[i].orig); }
    free(v->e);
    memset(v, 0, sizeof *v);
}

static const VaultEntry *vault_intern(Vault *v, int cat, const char *orig, size_t orig_len) {
    for (size_t i = 0; i < v->n; i++) {
        if (v->e[i].cat == cat && v->e[i].orig_len == orig_len &&
            memcmp(v->e[i].orig, orig, orig_len) == 0)
            return &v->e[i];
    }
    if (v->n == v->cap) {
        v->cap = v->cap ? v->cap * 2 : 16;
        v->e = realloc(v->e, v->cap * sizeof *v->e);
    }
    int idx = ++v->counts[cat];
    char buf[64];
    int n = 0;
    buf[n++] = '<';
    for (const char *p = CAT[cat]; *p && n < 50; p++) buf[n++] = (char)(*p & ~0x20);
    n += snprintf(buf + n, sizeof buf - (size_t)n, "_%d>", idx);
    VaultEntry *en = &v->e[v->n++];
    en->cat = cat;
    en->tok = malloc((size_t)n + 1);
    memcpy(en->tok, buf, (size_t)n + 1);
    en->tok_len = (size_t)n;
    en->orig = malloc(orig_len + 1);
    memcpy(en->orig, orig, orig_len);
    en->orig[orig_len] = 0;
    en->orig_len = orig_len;
    return en;
}

static void vault_add_pair(Vault *v, const char *tok, size_t tok_len, const char *orig, size_t orig_len) {
    if (tok_len == 0) return;
    if (v->n == v->cap) {
        v->cap = v->cap ? v->cap * 2 : 16;
        v->e = realloc(v->e, v->cap * sizeof *v->e);
    }
    VaultEntry *en = &v->e[v->n++];
    en->cat = -1;
    en->tok = malloc(tok_len + 1); memcpy(en->tok, tok, tok_len); en->tok[tok_len] = 0; en->tok_len = tok_len;
    en->orig = malloc(orig_len + 1); memcpy(en->orig, orig, orig_len); en->orig[orig_len] = 0; en->orig_len = orig_len;
}

static void mask_doc_spans_vault_sb(const char *text, size_t text_len, const Span *sp, size_t ns,
                                    Vault *v, SB *out) {
    if (!v) { mask_doc_spans_sb(text, text_len, sp, ns, out); return; }
    size_t pos = 0;
    for (size_t i = 0; i < ns; i++) {
        sb_put(out, text + pos, sp[i].bs - pos);
        const VaultEntry *en = vault_intern(v, sp[i].cat, text + sp[i].bs, sp[i].be - sp[i].bs);
        sb_put(out, en->tok, en->tok_len);
        pos = sp[i].be;
    }
    sb_put(out, text + pos, text_len - pos);
}

static void vault_json_sb(const Vault *v, SB *out) {
    sb_str(out, "{");
    for (size_t i = 0; i < v->n; i++) {
        if (i) sb_str(out, ",");
        sb_str(out, "\""); json_encode_sb(out, v->e[i].tok, v->e[i].tok_len); sb_str(out, "\":\"");
        json_encode_sb(out, v->e[i].orig, v->e[i].orig_len); sb_str(out, "\"");
    }
    sb_str(out, "}");
}

/* Re-hydrate all vault placeholders in s[0..n]. If json_escape != 0, JSON-escapes orig values. */
static void vault_rehydrate_sb(const Vault *v, const char *s, size_t n, int json_escape, SB *out) {
    if (!v || v->n == 0) { sb_put(out, s, n); return; }
    size_t i = 0;
    while (i < n) {
        if (s[i] == '<') {
            int matched = 0;
            for (size_t k = 0; k < v->n; k++) {
                size_t tl = v->e[k].tok_len;
                if (i + tl <= n && memcmp(s + i, v->e[k].tok, tl) == 0) {
                    if (json_escape) json_encode_sb(out, v->e[k].orig, v->e[k].orig_len);
                    else             sb_put(out, v->e[k].orig, v->e[k].orig_len);
                    i += tl;
                    matched = 1;
                    break;
                }
            }
            if (matched) continue;
        }
        sb_put(out, s + i, 1);
        i++;
    }
}

/* Check if s[0..n] ends with a strict prefix of any vault token (e.g. "<PRIVATE_").
 * Returns length of trailing partial prefix (0 if none). */
static size_t vault_trailing_prefix(const Vault *v, const char *s, size_t n) {
    if (!v || v->n == 0 || n == 0) return 0;
    size_t scan = n < 48 ? n : 48;
    for (size_t len = scan; len >= 1; len--) {
        const char *p = s + n - len;
        if (p[0] != '<') continue;
        for (size_t k = 0; k < v->n; k++) {
            if (len < v->e[k].tok_len && memcmp(p, v->e[k].tok, len) == 0)
                return len;
        }
    }
    return 0;
}

/* Parse top-level "vault": {"<KEY>": "VAL", ...} object from JSON body s[0..n]. */
static int vault_parse_json(const char *s, size_t n, Vault *v) {
    size_t i = 0;
    while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) i++;
    if (i >= n || s[i] != '{') return 0;
    i++;
    int depth = 1;
    while (i < n && depth > 0) {
        while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n' || s[i] == ',')) i++;
        if (i >= n) break;
        if (s[i] == '}') { depth--; i++; continue; }
        if (depth == 1 && s[i] == '"') {
            size_t ks = ++i;
            while (i < n && s[i] != '"') { if (s[i] == '\\' && i + 1 < n) i++; i++; }
            size_t ke = i; if (i < n) i++;
            while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) i++;
            if (i >= n || s[i] != ':') continue;
            i++;
            while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) i++;
            if (ke - ks == 5 && !memcmp(s + ks, "vault", 5) && i < n && s[i] == '{') {
                i++;
                while (i < n) {
                    while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n' || s[i] == ',')) i++;
                    if (i >= n || s[i] == '}') { if (i < n) i++; return 1; }
                    if (s[i] != '"') return 0;
                    size_t tk_s = ++i;
                    while (i < n && s[i] != '"') { if (s[i] == '\\' && i + 1 < n) i++; i++; }
                    size_t tk_e = i; if (i < n) i++;
                    while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) i++;
                    if (i >= n || s[i] != ':') return 0;
                    i++;
                    while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) i++;
                    if (i >= n || s[i] != '"') return 0;
                    size_t vl_s = ++i;
                    while (i < n && s[i] != '"') { if (s[i] == '\\' && i + 1 < n) i++; i++; }
                    size_t vl_e = i; if (i < n) i++;
                    size_t dl1 = 0, dl2 = 0;
                    char *k_dec = json_decode(s + tk_s, tk_e - tk_s, &dl1);
                    char *v_dec = json_decode(s + vl_s, vl_e - vl_s, &dl2);
                    vault_add_pair(v, k_dec, dl1, v_dec, dl2);
                    free(k_dec); free(v_dec);
                }
                return 1;
            }
        }
        if (s[i] == '"') { i++; while (i < n && s[i] != '"') { if (s[i] == '\\' && i + 1 < n) i++; i++; } if (i < n) i++; }
        else if (s[i] == '{' || s[i] == '[') { depth++; i++; }
        else if (s[i] == '}' || s[i] == ']') { depth--; i++; }
        else i++;
    }
    return 0;
}

/* Parse rules JSON file: {"allowlist":["lit", "/regex/"], "denylist":[{"label":"secret","regex":"..."}]} */
static void rules_load(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open --rules file");
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz > (16 << 20)) die("invalid --rules file size");
    char *s = malloc((size_t)sz + 1);
    size_t n = fread(s, 1, (size_t)sz, f);
    fclose(f);
    s[n] = 0;

    size_t i = 0;
    while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) i++;
    if (i >= n || s[i] != '{') die("--rules must be a JSON object");
    i++;
    int depth = 1;
    while (i < n && depth > 0) {
        while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n' || s[i] == ',')) i++;
        if (i >= n) break;
        if (s[i] == '}') { depth--; i++; continue; }
        if (depth == 1 && s[i] == '"') {
            size_t ks = ++i;
            while (i < n && s[i] != '"') { if (s[i] == '\\' && i + 1 < n) i++; i++; }
            size_t ke = i; if (i < n) i++;
            while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) i++;
            if (i >= n || s[i] != ':') continue;
            i++;
            while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) i++;
            if (ke - ks == 9 && !memcmp(s + ks, "allowlist", 9) && i < n && s[i] == '[') {
                i++;
                while (i < n && s[i] != ']') {
                    while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n' || s[i] == ',')) i++;
                    if (i >= n || s[i] == ']') break;
                    if (s[i] == '"') {
                        size_t vs = ++i;
                        while (i < n && s[i] != '"') { if (s[i] == '\\' && i + 1 < n) i++; i++; }
                        size_t ve = i; if (i < n) i++;
                        size_t dl = 0;
                        char *dec = json_decode(s + vs, ve - vs, &dl);
                        if (dl > 0) {
                            g_rallow = realloc(g_rallow, (g_nrallow + 1) * sizeof *g_rallow);
                            RuleAllow *ra = &g_rallow[g_nrallow];
                            memset(ra, 0, sizeof *ra);
                            if (dl >= 2 && dec[0] == '/' && dec[dl - 1] == '/') {
                                dec[dl - 1] = 0;
                                if (regcomp(&ra->re, dec + 1, REG_EXTENDED | REG_ICASE) == 0) {
                                    ra->is_re = 1; g_nrallow++;
                                }
                                free(dec);
                            } else {
                                ra->lit = dec; ra->len = dl; g_nrallow++;
                            }
                        } else free(dec);
                    } else i++;
                }
                if (i < n && s[i] == ']') i++;
                continue;
            }
            if (ke - ks == 8 && !memcmp(s + ks, "denylist", 8) && i < n && s[i] == '[') {
                i++;
                while (i < n && s[i] != ']') {
                    while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n' || s[i] == ',')) i++;
                    if (i >= n || s[i] == ']') break;
                    if (s[i] == '{') {
                        i++;
                        int cat = 7; /* default: secret */
                        char *pat = NULL;
                        while (i < n && s[i] != '}') {
                            while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n' || s[i] == ',')) i++;
                            if (i >= n || s[i] == '}') break;
                            if (s[i] == '"') {
                                size_t fks = ++i;
                                while (i < n && s[i] != '"') { if (s[i] == '\\' && i + 1 < n) i++; i++; }
                                size_t fke = i; if (i < n) i++;
                                while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) i++;
                                if (i >= n || s[i] != ':') continue;
                                i++;
                                while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) i++;
                                if (i < n && s[i] == '"') {
                                    size_t fvs = ++i;
                                    while (i < n && s[i] != '"') { if (s[i] == '\\' && i + 1 < n) i++; i++; }
                                    size_t fve = i; if (i < n) i++;
                                    size_t dl = 0;
                                    char *val = json_decode(s + fvs, fve - fvs, &dl);
                                    if (fke - fks == 5 && !memcmp(s + fks, "label", 5)) {
                                        int c = cat_from_name(val, dl);
                                        if (c >= 0) cat = c;
                                        free(val);
                                    } else if (fke - fks == 5 && !memcmp(s + fks, "regex", 5)) {
                                        free(pat); pat = val;
                                    } else free(val);
                                }
                            } else i++;
                        }
                        if (i < n && s[i] == '}') i++;
                        if (pat) {
                            regex_t re;
                            if (regcomp(&re, pat, REG_EXTENDED) == 0) {
                                g_rdeny = realloc(g_rdeny, (g_nrdeny + 1) * sizeof *g_rdeny);
                                g_rdeny[g_nrdeny++] = (RuleDeny){ cat, re };
                            } else {
                                fprintf(stderr, "pf: warning: invalid denylist regex '%s'\n", pat);
                            }
                            free(pat);
                        }
                    } else i++;
                }
                if (i < n && s[i] == ']') i++;
                continue;
            }
        }
        if (s[i] == '"') { i++; while (i < n && s[i] != '"') { if (s[i] == '\\' && i + 1 < n) i++; i++; } if (i < n) i++; }
        else if (s[i] == '{' || s[i] == '[') { depth++; i++; }
        else if (s[i] == '}' || s[i] == ']') { depth--; i++; }
        else i++;
    }
    free(s);
    g_has_rules = (g_nrdeny > 0 || g_nrallow > 0);
}

/* ------------------------------------------- Session-Sticky Vault LRU/TTL Store */
#define SESSION_MAX 256
typedef struct {
    int used;
    char sid[128];
    double last_ms;
    Vault v;
} SessionSlot;
static SessionSlot g_sess[SESSION_MAX];
static pthread_mutex_t g_sess_mu = PTHREAD_MUTEX_INITIALIZER;

static void vault_copy_into(const Vault *src, Vault *dst) {
    for (int c = 0; c < NCAT; c++)
        if (src->counts[c] > dst->counts[c]) dst->counts[c] = src->counts[c];
    for (size_t i = 0; i < src->n; i++) {
        int dup = 0;
        for (size_t j = 0; j < dst->n; j++)
            if (dst->e[j].tok_len == src->e[i].tok_len &&
                memcmp(dst->e[j].tok, src->e[i].tok, src->e[i].tok_len) == 0) { dup = 1; break; }
        if (dup) continue;
        if (dst->n == dst->cap) {
            dst->cap = dst->cap ? dst->cap * 2 : 16;
            dst->e = realloc(dst->e, dst->cap * sizeof *dst->e);
        }
        VaultEntry *en = &dst->e[dst->n++];
        en->cat = src->e[i].cat;
        en->tok_len = src->e[i].tok_len;
        en->tok = malloc(en->tok_len + 1); memcpy(en->tok, src->e[i].tok, en->tok_len + 1);
        en->orig_len = src->e[i].orig_len;
        en->orig = malloc(en->orig_len + 1); memcpy(en->orig, src->e[i].orig, en->orig_len + 1);
    }
}

static int session_vault_load(const char *sid, Vault *dst) {
    if (!sid || !*sid) return 0;
    double now = now_ms(), ttl = (double)g_session_ttl_s * 1000.0;
    int hit = 0;
    pthread_mutex_lock(&g_sess_mu);
    for (int i = 0; i < SESSION_MAX; i++) {
        if (!g_sess[i].used) continue;
        if (ttl > 0 && now - g_sess[i].last_ms > ttl) {
            vault_free(&g_sess[i].v); g_sess[i].used = 0; continue;
        }
        if (!strcmp(g_sess[i].sid, sid)) {
            g_sess[i].last_ms = now;
            vault_copy_into(&g_sess[i].v, dst);
            hit = 1;
            break;
        }
    }
    pthread_mutex_unlock(&g_sess_mu);
    return hit;
}

static void session_vault_save(const char *sid, const Vault *src) {
    if (!sid || !*sid || src->n == 0) return;
    double now = now_ms(), ttl = (double)g_session_ttl_s * 1000.0;
    pthread_mutex_lock(&g_sess_mu);
    int slot = -1, oldest = 0;
    double oldest_t = 1e30;
    for (int i = 0; i < SESSION_MAX; i++) {
        if (g_sess[i].used && ttl > 0 && now - g_sess[i].last_ms > ttl) {
            vault_free(&g_sess[i].v); g_sess[i].used = 0;
        }
        if (g_sess[i].used && !strcmp(g_sess[i].sid, sid)) { slot = i; break; }
        if (!g_sess[i].used && slot < 0) slot = i;
        if (g_sess[i].used && g_sess[i].last_ms < oldest_t) { oldest_t = g_sess[i].last_ms; oldest = i; }
    }
    if (slot < 0) { slot = oldest; vault_free(&g_sess[slot].v); g_sess[slot].used = 0; }
    if (!g_sess[slot].used) {
        g_sess[slot].used = 1;
        snprintf(g_sess[slot].sid, sizeof g_sess[slot].sid, "%s", sid);
        memset(&g_sess[slot].v, 0, sizeof g_sess[slot].v);
    }
    g_sess[slot].last_ms = now;
    vault_copy_into(src, &g_sess[slot].v);
    pthread_mutex_unlock(&g_sess_mu);
}

static size_t session_vault_active(void) {
    double now = now_ms(), ttl = (double)g_session_ttl_s * 1000.0;
    size_t cnt = 0;
    pthread_mutex_lock(&g_sess_mu);
    for (int i = 0; i < SESSION_MAX; i++) {
        if (!g_sess[i].used) continue;
        if (ttl > 0 && now - g_sess[i].last_ms > ttl) {
            vault_free(&g_sess[i].v); g_sess[i].used = 0; continue;
        }
        cnt++;
    }
    pthread_mutex_unlock(&g_sess_mu);
    return cnt;
}

static void audit_log_write(const char *route, size_t ndoc, size_t ntok, size_t nspans,
                            uint32_t cat_mask, int sess_hit, double lat_ms) {
    if (!g_audit_fp) return;
    char buf[512];
    int n = snprintf(buf, sizeof buf,
                     "{\"ts_ms\":%.3f,\"route\":\"%s\",\"docs\":%zu,\"tokens\":%zu,\"spans\":%zu,"
                     "\"session_hit\":%s,\"latency_ms\":%.3f,\"categories\":[",
                     now_ms(), route, ndoc, ntok, nspans, sess_hit ? "true" : "false", lat_ms);
    int first = 1;
    for (int c = 0; c < NCAT && n < (int)sizeof(buf) - 32; c++) {
        if (!(cat_mask & (1u << c))) continue;
        n += snprintf(buf + n, sizeof(buf) - (size_t)n, "%s\"%s\"", first ? "" : ",", CAT[c]);
        first = 0;
    }
    n += snprintf(buf + n, sizeof(buf) - (size_t)n, "]}\n");
    pthread_mutex_lock(&g_audit_mu);
    fwrite(buf, 1, (size_t)n, g_audit_fp);
    fflush(g_audit_fp);
    pthread_mutex_unlock(&g_audit_mu);
}

static void emit_doc_vault_ex(const char *text, size_t text_len, const TokBuf *tk,
                              const float *lp, const uint8_t *pre_lab, int use_argmax) {
    Span *sp = malloc((tk->n + 65) * sizeof *sp);
    size_t ns = doc_spans_ex(text, text_len, tk, lp, pre_lab, use_argmax, sp);
    Vault v = {0};
    SB masked = {0}, out = {0};
    mask_doc_spans_vault_sb(text, text_len, sp, ns, &v, &masked);
    sb_str(&out, "{\"redacted\":\"");
    json_encode_sb(&out, masked.p, masked.n);
    sb_str(&out, "\",\"vault\":");
    vault_json_sb(&v, &out);
    sb_str(&out, "}\n");
    fwrite(out.p, 1, out.n, stdout);
    free(out.p); free(masked.p); free(sp);
    vault_free(&v);
}

static void jw_value(JW *w) {
    jw_ws(w);
    if (w->err || w->i >= w->n) { w->err = 1; return; }
    char c = w->s[w->i];
    if (c == '"') {
        size_t vs, ve;
        if (!jw_rawstring(w, &vs, &ve)) return;
        if (jw_match(w)) {
            if (w->nf == w->fcap) {
                w->fcap = w->fcap ? w->fcap * 2 : 16;
                w->f = realloc(w->f, w->fcap * sizeof *w->f);
            }
            JField *fl = &w->f[w->nf++];
            fl->vs = vs; fl->ve = ve;
            fl->txt = json_decode(w->s + vs + 1, ve - vs - 2, &fl->len);
        }
    } else if (c == '{') {
        w->i++; jw_ws(w);
        if (w->i < w->n && w->s[w->i] == '}') { w->i++; return; }
        for (;;) {
            jw_ws(w);
            if (w->i >= w->n || w->s[w->i] != '"') { w->err = 1; return; }
            size_t ks, ke;
            if (!jw_rawstring(w, &ks, &ke)) return;
            jw_ws(w);
            if (w->i >= w->n || w->s[w->i] != ':') { w->err = 1; return; }
            w->i++;
            if (w->depth < 32) {
                w->seg[w->depth] = w->s + ks + 1;
                w->seglen[w->depth] = (int)(ke - ks - 2);
            }
            w->depth++;
            jw_value(w);
            w->depth--;
            if (w->err) return;
            jw_ws(w);
            if (w->i < w->n && w->s[w->i] == ',') { w->i++; continue; }
            if (w->i < w->n && w->s[w->i] == '}') { w->i++; return; }
            w->err = 1; return;
        }
    } else if (c == '[') {
        w->i++; jw_ws(w);
        if (w->i < w->n && w->s[w->i] == ']') { w->i++; return; }
        for (;;) {
            if (w->depth < 32) w->seglen[w->depth] = -1;
            w->depth++;
            jw_value(w);
            w->depth--;
            if (w->err) return;
            jw_ws(w);
            if (w->i < w->n && w->s[w->i] == ',') { w->i++; continue; }
            if (w->i < w->n && w->s[w->i] == ']') { w->i++; return; }
            w->err = 1; return;
        }
    } else {   /* number / true / false / null */
        while (w->i < w->n && !strchr(",]} \t\n\r", w->s[w->i])) w->i++;
    }
}

/* --------------------------------------------------------- format adapters
 * An adapter is a route plus the JSON paths whose string values carry user
 * text. The server depends only on this interface; adding a format is one
 * table row. The response is the request payload with those values masked. */
typedef struct { const char *route; const char *const *pats; int mode; } Adapter;
/* mode: 0=redact splice, 1=/v1/moderations, 2=/v1/decisions, 3=OpenAI proxy, 4=Anthropic proxy */
static const char *const PAT_PLAIN[]    = {"text", "texts.*", NULL};
static const char *const PAT_OPENAI[]   = {
    "messages.*.content", "messages.*.content.*.text",
    "messages.*.tool_calls.*.function.arguments", NULL
};
static const char *const PAT_ANTHROPIC[] = {
    "system", "system.*.text", "messages.*.content", "messages.*.content.*.text",
    "messages.*.content.*.content", "messages.*.content.*.content.*.text",
    "messages.*.content.*.input.**", NULL
};
static const char *const PAT_DECISION[] = {"input", "input.*", "input.*.text", NULL};
static const Adapter ADAPTERS[] = {
    {"/redact",              PAT_PLAIN,     0},
    {"/redact/openai",       PAT_OPENAI,    0},
    {"/redact/anthropic",    PAT_ANTHROPIC, 0},
    {"/v1/moderations",      PAT_DECISION,  1},
    {"/v1/decisions",        PAT_DECISION,  2},
    {"/v1/chat/completions", PAT_OPENAI,    3},
    {"/v1/messages",         PAT_ANTHROPIC, 4},
};

/* Non-blocking client disconnect / deadline check (pipeline-safe via MSG_PEEK).
 * Returns 0 = active, 1 = client disconnected (cancelled), 2 = deadline exceeded. */
static int job_aborted(int fd, double deadline_ms) {
    if (deadline_ms > 0.0 && now_ms() >= deadline_ms) return 2;
    if (fd < 0) return 0;
    struct pollfd pfd = { .fd = fd, .events = POLLIN | POLLHUP | POLLERR };
    int r = poll(&pfd, 1, 0);
    if (r <= 0) return 0;
    if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) return 1;
    if (pfd.revents & POLLIN) {
        char c;
        ssize_t n = recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK)) return 1;
    }
    return 0;
}

/* ---------------------------------------------------- cross-request batchers
 * 1) ANE micro-batcher: packs concurrent HTTP docs into B=16 ANE direct calls
 *    (0 us linger at C=1; adaptive <=600 us linger under concurrency).
 * 2) Metal/CPU MoE batcher: packs flagged docs into large GPU forwards.
 * Both evict disconnected or past-deadline requests before touching ANE/GPU. */
typedef struct Job {
    Doc *docs; size_t ndoc, ntok;
    int fd; double deadline_ms;
    int done, status; /* status: 0=ok, 1=cancelled, 2=timed_out */
    pthread_cond_t *cv;
    struct Job *next;
} Job;
static pthread_mutex_t bq_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  bq_new  = PTHREAD_COND_INITIALIZER;
static Job *bq_head, *bq_tail;
static size_t bq_tok;
static int bq_presub;
static int g_nctx_srv, g_argmax_srv, g_linger_us = 8000, g_linger_fixed, g_gap_us = 1000;
static int g_ane_linger_us = 600;
#if defined(PF_ANE)
static int g_ane_gap_us = 150;
#endif
static long g_dispatch_tok;
static __thread int t_presub;
static struct {
    double fwd_ms, wait_ms, ane_ms;
    size_t reqs, fwd, jobs, docs, tok;
    size_t ane_batches, ane_docs, cancelled, timed_out, decisions;
} bq_st;
static uint64_t g_dec_seq;

#if defined(PF_ANE)
typedef struct AneJob {
    AneDoc *ad; size_t ndoc, ntok;
    uint8_t *fl; float *scores; float *cat_scores;
    int fd; double deadline_ms;
    int done, status;
    pthread_cond_t cv;
    struct AneJob *next;
} AneJob;
static pthread_cond_t aq_new = PTHREAD_COND_INITIALIZER;
static AneJob *aq_head, *aq_tail;
static size_t aq_tok;
static int aq_queued;

static void *ane_batcher_main(void *arg) {
    (void)arg;
    for (;;) {
        pthread_mutex_lock(&bq_mu);
        while (!aq_head) pthread_cond_wait(&aq_new, &bq_mu);
        double tw = now_ms();
        if (g_ane_linger_us > 0) {
            double t_end = tw + g_ane_linger_us / 1e3, t_last = tw;
            AneJob *seen = aq_tail;
            /* Linger only while peer connections are still mid-read/tokenize (bq_presub > aq_queued)
             * and queued tokens haven't filled a full B=16 ANE slot (4096 tok). */
            while (aq_tok < 4096 && bq_presub > aq_queued) {
                double t = now_ms();
                if (aq_tail != seen) { seen = aq_tail; t_last = t; }
                double dl = t_end;
                if (g_ane_gap_us > 0 && t_last + g_ane_gap_us / 1e3 < dl) dl = t_last + g_ane_gap_us / 1e3;
                if (t >= dl) break;
                struct timespec ts = { (time_t)(dl / 1e3), (long)(fmod(dl, 1e3) * 1e6) };
                pthread_cond_timedwait(&aq_new, &bq_mu, &ts);
            }
        }
        /* Drain up to 4096 tokens (or at least 1 job) */
        AneJob *jobs = aq_head, *last = aq_head;
        size_t tok = last->ntok; int nj = 1;
        while (last->next && tok + last->next->ntok <= 4096) {
            last = last->next; tok += last->ntok; nj++;
        }
        aq_head = last->next;
        if (!aq_head) aq_tail = NULL;
        last->next = NULL;
        aq_tok -= tok;
        aq_queued -= nj;
        pthread_mutex_unlock(&bq_mu);

        /* Pre-ANE cooperative cancellation & deadline eviction */
        AneJob *live_h = NULL, *live_t = NULL;
        size_t total = 0, n_canc = 0, n_to = 0;
        int want_cat = 0;
        for (AneJob *j = jobs, *nx; j; j = nx) {
            nx = j->next; j->next = NULL;
            int ab = job_aborted(j->fd, j->deadline_ms);
            if (ab) {
                pthread_mutex_lock(&bq_mu);
                j->status = ab; j->done = 1;
                if (ab == 1) n_canc++; else n_to++;
                pthread_cond_signal(&j->cv);
                pthread_mutex_unlock(&bq_mu);
            } else {
                if (live_t) live_t->next = j; else live_h = j;
                live_t = j;
                total += j->ndoc;
                if (j->cat_scores) want_cat = 1;
            }
        }
        if (n_canc || n_to) {
            pthread_mutex_lock(&bq_mu);
            bq_st.cancelled += n_canc; bq_st.timed_out += n_to;
            pthread_mutex_unlock(&bq_mu);
        }
        if (!live_h) continue;

        AneDoc  *all_ad = malloc((total ? total : 1) * sizeof *all_ad);
        uint8_t *all_fl = malloc(total ? total : 1);
        float   *all_sc = malloc((total ? total : 1) * sizeof(float));
        float   *all_cs = want_cat ? malloc((total ? total : 1) * NCAT * sizeof(float)) : NULL;
        size_t k = 0;
        for (AneJob *j = live_h; j; j = j->next)
            for (size_t d = 0; d < j->ndoc; d++) all_ad[k++] = j->ad[d];

        double ta = now_ms();
        ane_screen_docs_ex(all_ad, total, all_fl, all_sc, all_cs);
        double dt = now_ms() - ta;

        k = 0;
        pthread_mutex_lock(&bq_mu);
        for (AneJob *j = live_h, *nx; j; j = nx) {
            nx = j->next;
            for (size_t d = 0; d < j->ndoc; d++, k++) {
                j->fl[d] = all_fl[k];
                if (j->scores) j->scores[d] = all_sc[k];
                if (j->cat_scores && all_cs)
                    memcpy(j->cat_scores + d * NCAT, all_cs + k * NCAT, NCAT * sizeof(float));
            }
            j->status = 0; j->done = 1;
            pthread_cond_signal(&j->cv);
        }
        bq_st.ane_batches++; bq_st.ane_docs += total; bq_st.ane_ms += dt;
        pthread_mutex_unlock(&bq_mu);
        free(all_ad); free(all_fl); free(all_sc); free(all_cs);
    }
    return NULL;
}

static int ane_submit_and_wait(AneDoc *ad, size_t ndoc, uint8_t *fl, float *scores,
                               float *cat_scores, int fd, double deadline_ms) {
    AneJob job = { ad, ndoc, 0, fl, scores, cat_scores, fd, deadline_ms, 0, 0,
                   PTHREAD_COND_INITIALIZER, NULL };
    for (size_t d = 0; d < ndoc; d++) job.ntok += ad[d].n;
    pthread_mutex_lock(&bq_mu);
    if (aq_tail) aq_tail->next = &job; else aq_head = &job;
    aq_tail = &job;
    aq_tok += job.ntok;
    aq_queued++;
    pthread_cond_signal(&aq_new);
    while (!job.done) pthread_cond_wait(&job.cv, &bq_mu);
    int st = job.status;
    pthread_mutex_unlock(&bq_mu);
    pthread_cond_destroy(&job.cv);
    return st;
}
#endif

static void *batcher_main(void *arg) {
    (void)arg;
    size_t thr = g_dispatch_tok > 0 ? (size_t)g_dispatch_tok : (size_t)g_cap;
    for (;;) {
        pthread_mutex_lock(&bq_mu);
        int idle = !bq_head;
        while (!bq_head) pthread_cond_wait(&bq_new, &bq_mu);
        double tw = now_ms();
        if (g_linger_fixed) {
            pthread_mutex_unlock(&bq_mu);
            if (g_linger_us > 0) usleep((useconds_t)g_linger_us);
            pthread_mutex_lock(&bq_mu);
        } else if (idle && g_linger_us > 0) {
            double t_end = tw + g_linger_us / 1e3, t_last = tw;
            Job *seen = bq_tail;
            while (bq_tok < thr && bq_presub > 0) {
                double t = now_ms();
                if (bq_tail != seen) { seen = bq_tail; t_last = t; }
                double dl = t_end;
                if (g_gap_us > 0 && t_last + g_gap_us / 1e3 < dl) dl = t_last + g_gap_us / 1e3;
                if (t >= dl) break;
                struct timespec ts = { (time_t)(dl / 1e3), (long)(fmod(dl, 1e3) * 1e6) };
                pthread_cond_timedwait(&bq_new, &bq_mu, &ts);
            }
        }
        bq_st.wait_ms += now_ms() - tw;
        Job *jobs = bq_head, *last = bq_head;
        size_t tok = last->ntok;
        if (g_linger_fixed) { last = bq_tail; tok = bq_tok; }
        else while (last->next && tok + last->next->ntok <= (size_t)g_cap) {
            last = last->next; tok += last->ntok;
        }
        bq_head = last->next;
        if (!bq_head) bq_tail = NULL;
        last->next = NULL;
        bq_tok -= tok;
        pthread_mutex_unlock(&bq_mu);

        /* Pre-GPU cooperative cancellation & deadline eviction */
        Job *live_h = NULL, *live_t = NULL;
        size_t total = 0, njob = 0, live_tok = 0, n_canc = 0, n_to = 0;
        for (Job *j = jobs, *nx; j; j = nx) {
            nx = j->next; j->next = NULL;
            int ab = (j->deadline_ms > 0.0 || (now_ms() - tw) > 0.5) ? job_aborted(j->fd, j->deadline_ms) : 0;
            if (ab) {
                pthread_mutex_lock(&bq_mu);
                j->status = ab; j->done = 1;
                if (ab == 1) n_canc++; else n_to++;
                pthread_cond_signal(j->cv);
                pthread_mutex_unlock(&bq_mu);
            } else {
                if (live_t) live_t->next = j; else live_h = j;
                live_t = j;
                total += j->ndoc; live_tok += j->ntok; njob++;
            }
        }
        if (n_canc || n_to) {
            pthread_mutex_lock(&bq_mu);
            bq_st.cancelled += n_canc; bq_st.timed_out += n_to;
            pthread_mutex_unlock(&bq_mu);
        }
        if (!live_h) continue;

        Doc *all = malloc((total ? total : 1) * sizeof *all);
        size_t k = 0;
        for (Job *j = live_h; j; j = j->next)
            for (size_t d = 0; d < j->ndoc; d++) all[k++] = j->docs[d];
        double tf = now_ms();
        run_docs(all, total, g_nctx_srv);
        double tr = now_ms() - tf;
        k = 0;
        pthread_mutex_lock(&bq_mu);
        for (Job *j = live_h, *nx; j; j = nx) {
            nx = j->next;
            for (size_t d = 0; d < j->ndoc; d++) {
                j->docs[d].lp  = all[k].lp;
                j->docs[d].lab = all[k].lab;
                k++;
            }
            j->status = 0; j->done = 1;
            pthread_cond_signal(j->cv);
        }
        bq_st.fwd_ms += tr; bq_st.fwd++; bq_st.docs += total; bq_st.tok += live_tok; bq_st.jobs += njob;
        pthread_mutex_unlock(&bq_mu);
        free(all);
    }
    return NULL;
}

static __thread pthread_cond_t t_job_cv;
static __thread int t_job_cv_init = 0;

static int submit_and_wait(Doc *docs, size_t ndoc, int fd, double deadline_ms) {
    if (!t_job_cv_init) { pthread_cond_init(&t_job_cv, NULL); t_job_cv_init = 1; }
    Job job = { docs, ndoc, 0, fd, deadline_ms, 0, 0, &t_job_cv, NULL };
    for (size_t d = 0; d < ndoc; d++) job.ntok += docs[d].tk.n;
    pthread_mutex_lock(&bq_mu);
    if (bq_tail) bq_tail->next = &job; else bq_head = &job;
    bq_tail = &job;
    bq_tok += job.ntok;
    if (t_presub) { bq_presub--; t_presub = 0; }
    pthread_cond_signal(&bq_new);
#if defined(PF_ANE)
    if (g_ane) pthread_cond_signal(&aq_new);
#endif
    while (!job.done) pthread_cond_wait(job.cv, &bq_mu);
    int st = job.status;
    pthread_mutex_unlock(&bq_mu);
    return st;
}

/* ------------------------------------------------------------- HTTP server */
static int g_keepalive = 1;
static __thread int t_keep;
static void http_send_ct(int fd, const char *status, const char *ctype, const char *body, size_t blen) {
    char hdr[320];
    int hl = snprintf(hdr, sizeof hdr,
        "HTTP/1.1 %s\r\nContent-Type: %s\r\n"
        "Content-Length: %zu\r\nConnection: %s\r\n\r\n", status, ctype, blen,
        t_keep ? "keep-alive" : "close");
    struct iovec v[2] = { { hdr, (size_t)hl }, { (void *)body, blen } };
    int nv = 2; struct iovec *p = v;
    while (nv) {
        ssize_t w = writev(fd, p, nv);
        if (w < 0) { t_keep = 0; return; }
        while (nv && (size_t)w >= p->iov_len) { w -= (ssize_t)p->iov_len; p++; nv--; }
        if (nv) { p->iov_base = (char *)p->iov_base + w; p->iov_len -= (size_t)w; }
    }
}
static void http_send(int fd, const char *status, const char *body, size_t blen) {
    http_send_ct(fd, status, "application/json", body, blen);
}

static int hdr_has(const char *h, size_t n, const char *name, const char *tok) {
    size_t nl = strlen(name), tl = strlen(tok);
    for (size_t i = 0; i + nl < n; i++)
        if ((i == 0 || h[i - 1] == '\n') && !strncasecmp(h + i, name, nl))
            for (size_t j = i + nl; j + tl <= n && h[j] != '\r' && h[j] != '\n'; j++)
                if (!strncasecmp(h + j, tok, tl)) return 1;
    return 0;
}

static void presub_count(void) {
    if (t_presub) return;
    pthread_mutex_lock(&bq_mu); bq_presub++; t_presub = 1; pthread_mutex_unlock(&bq_mu);
}
static void presub_release(void) {
    if (!t_presub) return;
    pthread_mutex_lock(&bq_mu);
    bq_presub--; t_presub = 0;
    pthread_cond_signal(&bq_new);
#if defined(PF_ANE)
    if (g_ane) pthread_cond_signal(&aq_new);
#endif
    pthread_mutex_unlock(&bq_mu);
}

static double hdr_double(const char *h, size_t n, const char *name) {
    size_t nl = strlen(name);
    for (size_t i = 0; i + nl < n; i++)
        if ((i == 0 || h[i - 1] == '\n') && !strncasecmp(h + i, name, nl))
            return strtod(h + i + nl, NULL);
    return 0.0;
}

static void lp_cat_scores(const float *lp, size_t n, float scores[NCAT]) {
    memset(scores, 0, NCAT * sizeof(float));
    if (!lp || n == 0) return;
    for (size_t t = 0; t < n; t++) {
        const float *p = lp + t * NC;
        if (p[0] > -1e-4f) continue; /* P(O) > 0.9999 -> skip expf */
        for (int c = 0; c < NCAT; c++) {
            float sc = expf(p[1 + 4 * c]) + expf(p[2 + 4 * c]) +
                       expf(p[3 + 4 * c]) + expf(p[4 + 4 * c]);
            if (sc > 1.0f) sc = 1.0f;
            if (sc > scores[c]) scores[c] = sc;
        }
    }
}

typedef struct {
    int tier;             /* 0=cascade, 1=ane/decision_only, 2=moe */
    int policy;           /* 0=redact, 1=block, 2=allow */
    int include_redacted; /* 1 to emit "redacted" string */
    int include_spans;    /* 1 to emit "spans" array */
    uint32_t block_mask;  /* category bitmask forcing decision="block" */
} DecOpts;

/* Lightweight top-level JSON option scan for /v1/moderations & /v1/decisions */
static void parse_decision_opts(const char *s, size_t n, DecOpts *o) {
    memset(o, 0, sizeof *o);
    size_t i = 0;
    while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) i++;
    if (i >= n || s[i] != '{') return;
    i++;
    int depth = 1;
    while (i < n && depth > 0) {
        while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n' || s[i] == ',')) i++;
        if (i >= n) break;
        if (s[i] == '}') { depth--; i++; continue; }
        if (depth == 1 && s[i] == '"') {
            size_t ks = ++i;
            while (i < n && s[i] != '"') { if (s[i] == '\\' && i + 1 < n) i++; i++; }
            size_t ke = i; if (i < n) i++;
            while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) i++;
            if (i >= n || s[i] != ':') continue;
            i++;
            while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) i++;
            size_t kl = ke - ks;
            if (kl == 4 && !memcmp(s + ks, "tier", 4) && i < n && s[i] == '"') {
                size_t vs = ++i; while (i < n && s[i] != '"') i++;
                size_t vl = i - vs; if (i < n) i++;
                if ((vl == 3 && !memcmp(s + vs, "ane", 3)) ||
                    (vl == 13 && !memcmp(s + vs, "decision_only", 13))) o->tier = 1;
                else if (vl == 3 && !memcmp(s + vs, "moe", 3)) o->tier = 2;
                continue;
            }
            if (kl == 6 && !memcmp(s + ks, "policy", 6) && i < n && s[i] == '"') {
                size_t vs = ++i; while (i < n && s[i] != '"') i++;
                size_t vl = i - vs; if (i < n) i++;
                if (vl == 5 && !memcmp(s + vs, "block", 5)) o->policy = 1;
                else if (vl == 5 && !memcmp(s + vs, "allow", 5)) o->policy = 2;
                continue;
            }
            if (kl == 16 && !memcmp(s + ks, "include_redacted", 16)) {
                if (i + 4 <= n && !memcmp(s + i, "true", 4)) { o->include_redacted = 1; i += 4; }
                continue;
            }
            if (kl == 13 && !memcmp(s + ks, "include_spans", 13)) {
                if (i + 4 <= n && !memcmp(s + i, "true", 4)) { o->include_spans = 1; i += 4; }
                continue;
            }
            if (kl == 13 && !memcmp(s + ks, "decision_only", 13)) {
                if (i + 4 <= n && !memcmp(s + i, "true", 4)) { o->tier = 1; i += 4; }
                continue;
            }
            if (kl == 16 && !memcmp(s + ks, "block_categories", 16) && i < n && s[i] == '[') {
                i++;
                while (i < n && s[i] != ']') {
                    if (s[i] == '"') {
                        size_t vs = ++i; while (i < n && s[i] != '"') i++;
                        size_t vl = i - vs; if (i < n) i++;
                        for (int c = 0; c < NCAT; c++)
                            if (strlen(CAT[c]) == vl && !memcmp(CAT[c], s + vs, vl)) o->block_mask |= (1u << c);
                    } else i++;
                }
                if (i < n) i++;
                continue;
            }
        }
        /* skip value */
        if (s[i] == '"') { i++; while (i < n && s[i] != '"') { if (s[i] == '\\' && i + 1 < n) i++; i++; } if (i < n) i++; }
        else if (s[i] == '{' || s[i] == '[') { depth++; i++; }
        else if (s[i] == '}' || s[i] == ']') { depth--; i++; }
        else i++;
    }
}

static void sb_f4(SB *b, float v) {
    char t[32];
    int n = snprintf(t, sizeof t, "%.4f", v);
    if (n > 0) sb_put(b, t, (size_t)n);
}

/* Check if top-level JSON body has "vault": true */
static int json_has_vault_true(const char *s, size_t n) {
    size_t i = 0;
    while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) i++;
    if (i >= n || s[i] != '{') return 0;
    i++;
    int depth = 1;
    while (i < n && depth > 0) {
        while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n' || s[i] == ',')) i++;
        if (i >= n) break;
        if (s[i] == '}') { depth--; i++; continue; }
        if (depth == 1 && s[i] == '"') {
            size_t ks = ++i;
            while (i < n && s[i] != '"') { if (s[i] == '\\' && i + 1 < n) i++; i++; }
            size_t ke = i; if (i < n) i++;
            while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) i++;
            if (i >= n || s[i] != ':') continue;
            i++;
            while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) i++;
            if (ke - ks == 5 && !memcmp(s + ks, "vault", 5) && i + 4 <= n && !memcmp(s + i, "true", 4))
                return 1;
        }
        if (s[i] == '"') { i++; while (i < n && s[i] != '"') { if (s[i] == '\\' && i + 1 < n) i++; i++; } if (i < n) i++; }
        else if (s[i] == '{' || s[i] == '[') { depth++; i++; }
        else if (s[i] == '}' || s[i] == ']') { depth--; i++; }
        else i++;
    }
    return 0;
}

static int hdr_extract(const char *h, size_t n, const char *name, char *dst, size_t dst_cap) {
    size_t nl = strlen(name);
    for (size_t i = 0; i + nl < n; i++) {
        if ((i == 0 || h[i - 1] == '\n') && !strncasecmp(h + i, name, nl)) {
            size_t j = i + nl;
            while (j < n && (h[j] == ' ' || h[j] == '\t')) j++;
            size_t k = j;
            while (k < n && h[k] != '\r' && h[k] != '\n') k++;
            size_t len = k - j;
            if (len >= dst_cap) len = dst_cap - 1;
            memcpy(dst, h + j, len);
            dst[len] = 0;
            return 1;
        }
    }
    return 0;
}

#if !defined(PF_PROXY)
/* Portable pure-C POSIX HTTP/1.1 streaming reverse-proxy transport (Linux / non-macOS).
 * Supports http://host[:port]/path (ideal for local/sidecar vLLM, Ollama, LiteLLM, nginx TLS). */
typedef struct { const char *name; const char *val; } ProxyHeader;
typedef int (*ProxyHdrCb)(int status_code, const char *content_type, void *ctx);
typedef int (*ProxyDataCb)(const uint8_t *data, size_t len, void *ctx);

static int pf_proxy_post(const char *url,
                         const ProxyHeader *headers, size_t nheaders,
                         const uint8_t *body, size_t body_len,
                         ProxyHdrCb on_hdr, ProxyDataCb on_data, void *ctx) {
    if (strncmp(url, "http://", 7) != 0) return -1; /* HTTPS requires macOS NSURLSession or TLS sidecar */
    const char *p = url + 7;
    const char *slash = strchr(p, '/');
    const char *path = slash ? slash : "/";
    size_t hlen = slash ? (size_t)(slash - p) : strlen(p);
    char host[256] = {0}, port[16] = "80";
    const char *colon = memchr(p, ':', hlen);
    if (colon) {
        size_t hl = (size_t)(colon - p);
        if (hl >= sizeof host) hl = sizeof host - 1;
        memcpy(host, p, hl);
        size_t pl = hlen - hl - 1;
        if (pl >= sizeof port) pl = sizeof port - 1;
        memcpy(port, colon + 1, pl); port[pl] = 0;
    } else {
        if (hlen >= sizeof host) hlen = sizeof host - 1;
        memcpy(host, p, hlen);
    }
    struct addrinfo hints = {0}, *res = NULL;
    hints.ai_family = AF_UNSPEC; hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host, port, &hints, &res) != 0 || !res) return -1;
    int s = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (s < 0 || connect(s, res->ai_addr, res->ai_addrlen) != 0) {
        if (s >= 0) close(s);
        freeaddrinfo(res);
        return -1;
    }
    freeaddrinfo(res);
    int one = 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);

    SB req = {0};
    char line[512];
    int ln = snprintf(line, sizeof line,
                      "POST %s HTTP/1.1\r\nHost: %s:%s\r\nContent-Type: application/json\r\n"
                      "Content-Length: %zu\r\nConnection: close\r\n",
                      path, host, port, body_len);
    sb_put(&req, line, (size_t)ln);
    for (size_t i = 0; i < nheaders; i++) {
        if (!headers[i].name || !headers[i].val) continue;
        sb_str(&req, headers[i].name); sb_str(&req, ": ");
        sb_str(&req, headers[i].val); sb_str(&req, "\r\n");
    }
    sb_str(&req, "\r\n");
    size_t sent = 0;
    while (sent < req.n) {
        ssize_t w = write(s, req.p + sent, req.n - sent);
        if (w <= 0) { free(req.p); close(s); return -1; }
        sent += (size_t)w;
    }
    free(req.p);
    sent = 0;
    while (sent < body_len) {
        ssize_t w = write(s, body + sent, body_len - sent);
        if (w <= 0) { close(s); return -1; }
        sent += (size_t)w;
    }

    SB rb = {0};
    size_t hdr_end = 0;
    int is_chunked = 0, aborted = 0;
    char buf[16384];
    for (;;) {
        ssize_t r = read(s, buf, sizeof buf);
        if (r <= 0) break;
        if (!hdr_end) {
            sb_put(&rb, buf, (size_t)r);
            for (size_t i = 3; i < rb.n; i++) {
                if (!memcmp(rb.p + i - 3, "\r\n\r\n", 4)) { hdr_end = i + 1; break; }
            }
            if (!hdr_end) continue;
            int status = 200;
            const char *sp = memchr(rb.p, ' ', hdr_end);
            if (sp) status = atoi(sp + 1);
            char ctype[128] = "application/json";
            hdr_extract(rb.p, hdr_end, "content-type:", ctype, sizeof ctype);
            is_chunked = hdr_has(rb.p, hdr_end, "transfer-encoding:", "chunked");
            if (on_hdr && on_hdr(status, ctype, ctx) != 0) { aborted = 1; break; }
            size_t rem = rb.n - hdr_end;
            if (rem > 0) memmove(rb.p, rb.p + hdr_end, rem);
            rb.n = rem;
        } else {
            sb_put(&rb, buf, (size_t)r);
        }
        if (!is_chunked) {
            if (rb.n > 0) {
                if (on_data && on_data((const uint8_t *)rb.p, rb.n, ctx) != 0) { aborted = 1; break; }
                rb.n = 0;
            }
        } else {
            for (;;) {
                char *crlf = memmem(rb.p, rb.n, "\r\n", 2);
                if (!crlf) break;
                size_t csz = strtoull(rb.p, NULL, 16);
                size_t hsz = (size_t)(crlf - rb.p) + 2;
                if (csz == 0) { aborted = 2; break; }
                if (rb.n < hsz + csz + 2) break;
                if (on_data && on_data((const uint8_t *)(rb.p + hsz), csz, ctx) != 0) { aborted = 1; break; }
                size_t cons = hsz + csz + 2;
                memmove(rb.p, rb.p + cons, rb.n - cons);
                rb.n -= cons;
            }
            if (aborted) break;
        }
    }
    free(rb.p);
    close(s);
    return (hdr_end == 0) ? -1 : 0;
}
#endif

static int write_all_fd(int fd, const char *p, size_t n) {
    while (n > 0) {
        ssize_t w = write(fd, p, n);
        if (w <= 0) return -1;
        p += w; n -= (size_t)w;
    }
    return 0;
}

static int write_http_chunk(int fd, const char *p, size_t n) {
    if (n == 0) return 0;
    char hdr[32];
    int hl = snprintf(hdr, sizeof hdr, "%zx\r\n", n);
    if (write_all_fd(fd, hdr, (size_t)hl) < 0) return -1;
    if (write_all_fd(fd, p, n) < 0) return -1;
    return write_all_fd(fd, "\r\n", 2);
}

typedef struct {
    int fd;
    const Vault *v;
    int status;
    int is_sse;
    int hdr_sent;
    int write_err;
    char ctype[128];
    SB body;       /* buffered body when !is_sse */
    SB lbuf;       /* line accumulator when is_sse */
    char carry[64];/* partial "<PRIVATE_..." token carried across SSE deltas */
    size_t carry_len;
} ProxyCtx;

/* Rehydrate a single SSE line (handling both intact placeholders and token-split deltas). */
static void proxy_process_sse_line(ProxyCtx *pc, const char *line, size_t len) {
    if (pc->write_err) return;
    if (!pc->v || pc->v->n == 0) {
        if (write_http_chunk(pc->fd, line, len) < 0) pc->write_err = 1;
        return;
    }
    /* Match "data: {...}" JSON SSE event */
    if (len > 7 && !memcmp(line, "data: {", 7)) {
        /* Find delta text or tool-call argument field (OpenAI & Anthropic SSE) */
        const char *key = NULL;
        size_t klen = 0;
        const char *p1 = memmem(line + 6, len - 6, "\"content\":\"", 11);
        const char *p2 = memmem(line + 6, len - 6, "\"text\":\"", 8);
        const char *p3 = memmem(line + 6, len - 6, "\"arguments\":\"", 13);
        const char *p4 = memmem(line + 6, len - 6, "\"partial_json\":\"", 16);
        if (p1) { key = p1; klen = 11; }
        else if (p2) { key = p2; klen = 8; }
        else if (p3) { key = p3; klen = 13; }
        else if (p4) { key = p4; klen = 16; }
        if (key) {
            size_t vs = (size_t)(key - line) + klen;
            size_t ve = vs;
            while (ve < len && line[ve] != '"') {
                if (line[ve] == '\\' && ve + 1 < len) ve++;
                ve++;
            }
            if (ve < len && line[ve] == '"') {
                size_t dlen = 0;
                char *dec = json_decode(line + vs, ve - vs, &dlen);
                SB combined = {0};
                if (pc->carry_len) sb_put(&combined, pc->carry, pc->carry_len);
                sb_put(&combined, dec, dlen);
                free(dec);
                pc->carry_len = 0;

                SB rehyd = {0};
                vault_rehydrate_sb(pc->v, combined.p, combined.n, 0, &rehyd);
                free(combined.p);

                size_t tail = vault_trailing_prefix(pc->v, rehyd.p, rehyd.n);
                if (tail > 0 && tail < sizeof(pc->carry)) {
                    memcpy(pc->carry, rehyd.p + rehyd.n - tail, tail);
                    pc->carry_len = tail;
                    rehyd.n -= tail;
                }

                SB out_ln = {0};
                sb_put(&out_ln, line, vs);
                json_encode_sb(&out_ln, rehyd.p, rehyd.n);
                sb_put(&out_ln, line + ve, len - ve);
                if (write_http_chunk(pc->fd, out_ln.p, out_ln.n) < 0) pc->write_err = 1;
                free(out_ln.p); free(rehyd.p);
                return;
            }
        }
        /* Fallback for JSON SSE without delta text field: simple JSON-safe rehydrate */
        SB out_ln = {0};
        vault_rehydrate_sb(pc->v, line, len, 1, &out_ln);
        if (write_http_chunk(pc->fd, out_ln.p, out_ln.n) < 0) pc->write_err = 1;
        free(out_ln.p);
        return;
    }
    /* On stream end ("data: [DONE]"), flush any leftover non-matching partial carry */
    if (pc->carry_len && len >= 12 && !memcmp(line, "data: [DONE]", 12)) {
        SB flush_ev = {0};
        sb_str(&flush_ev, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"");
        json_encode_sb(&flush_ev, pc->carry, pc->carry_len);
        sb_str(&flush_ev, "\"}}]}\n\n");
        pc->carry_len = 0;
        if (write_http_chunk(pc->fd, flush_ev.p, flush_ev.n) < 0) pc->write_err = 1;
        free(flush_ev.p);
    }
    if (write_http_chunk(pc->fd, line, len) < 0) pc->write_err = 1;
}

static int proxy_on_hdr(int status_code, const char *content_type, void *ctx) {
    ProxyCtx *pc = (ProxyCtx *)ctx;
    pc->status = status_code;
    snprintf(pc->ctype, sizeof pc->ctype, "%s", content_type ? content_type : "application/json");
    pc->is_sse = (strstr(pc->ctype, "text/event-stream") != NULL);
    if (pc->is_sse) {
        char hdr[320];
        int hl = snprintf(hdr, sizeof hdr,
                          "HTTP/1.1 %d OK\r\nContent-Type: %s\r\n"
                          "Transfer-Encoding: chunked\r\nCache-Control: no-cache\r\n"
                          "Connection: close\r\n\r\n",
                          status_code, pc->ctype);
        if (write_all_fd(pc->fd, hdr, (size_t)hl) < 0) { pc->write_err = 1; return -1; }
        pc->hdr_sent = 1;
    }
    return 0;
}

static int proxy_on_data(const uint8_t *data, size_t len, void *ctx) {
    ProxyCtx *pc = (ProxyCtx *)ctx;
    if (pc->write_err) return -1;
    if (!pc->is_sse) {
        sb_put(&pc->body, data, len);
        return 0;
    }
    sb_put(&pc->lbuf, data, len);
    size_t start = 0;
    for (size_t i = 0; i < pc->lbuf.n; i++) {
        if (pc->lbuf.p[i] == '\n') {
            proxy_process_sse_line(pc, pc->lbuf.p + start, i - start + 1);
            start = i + 1;
            if (pc->write_err) return -1;
        }
    }
    if (start > 0) {
        size_t rem = pc->lbuf.n - start;
        if (rem > 0) memmove(pc->lbuf.p, pc->lbuf.p + start, rem);
        pc->lbuf.n = rem;
    }
    return 0;
}

static void proxy_forward_and_rehydrate(int fd, const char *route, const char *req_hdr, size_t hdr_end,
                                        const char *redacted_body, size_t body_len, const Vault *v) {
    const char *base = g_upstream;
    if (!base) base = (!strcmp(route, "/v1/messages")) ? "https://api.anthropic.com" : "https://api.openai.com";
    char url[512];
    size_t bl = strlen(base);
    while (bl > 0 && base[bl - 1] == '/') bl--;
    snprintf(url, sizeof url, "%.*s%s", (int)bl, base, route);

    static const char *const FWD_HDRS[] = {
        "authorization:", "x-api-key:", "anthropic-version:",
        "anthropic-beta:", "openai-organization:", "openai-project:"
    };
    static const char *const FWD_NAMES[] = {
        "Authorization", "x-api-key", "anthropic-version",
        "anthropic-beta", "OpenAI-Organization", "OpenAI-Project"
    };
    char hvals[6][512];
    ProxyHeader ph[6];
    size_t nph = 0;
    for (size_t i = 0; i < 6; i++) {
        if (hdr_extract(req_hdr, hdr_end, FWD_HDRS[i], hvals[i], sizeof hvals[i])) {
            ph[nph].name = FWD_NAMES[i];
            ph[nph].val = hvals[i];
            nph++;
        }
    }

    ProxyCtx pc;
    memset(&pc, 0, sizeof pc);
    pc.fd = fd; pc.v = v; pc.status = 200;
    int rc = pf_proxy_post(url, ph, nph, (const uint8_t *)redacted_body, body_len,
                           proxy_on_hdr, proxy_on_data, &pc);
    if (rc != 0 && !pc.hdr_sent) {
        http_send(fd, "502 Bad Gateway", "{\"error\":\"upstream request failed\"}", 35);
    } else if (pc.is_sse) {
        if (!pc.write_err && pc.lbuf.n > 0)
            proxy_process_sse_line(&pc, pc.lbuf.p, pc.lbuf.n);
        if (!pc.write_err) write_all_fd(fd, "0\r\n\r\n", 5);
        t_keep = 0;
    } else {
        SB rehyd = {0};
        vault_rehydrate_sb(v, pc.body.p, pc.body.n, 1, &rehyd);
        char st[32];
        snprintf(st, sizeof st, "%d %s", pc.status, pc.status == 200 ? "OK" : "Upstream");
        http_send(fd, st, rehyd.p, rehyd.n);
        free(rehyd.p);
    }
    free(pc.body.p); free(pc.lbuf.p);
}

static int http_handle(int fd, int use_argmax, SB *carry) {
    SB req = *carry;
    *carry = (SB){0};
    size_t hdr_end = 0, body_len = 0;
    t_keep = 0;
    for (;;) {
        if (req.n) presub_count();
        if (!hdr_end && req.n) {
            for (size_t i = 3; i < req.n; i++)
                if (!memcmp(req.p + i - 3, "\r\n\r\n", 4)) { hdr_end = i + 1; break; }
            if (hdr_end) {
                for (size_t i = 0; i + 16 < hdr_end; i++)
                    if (!strncasecmp(req.p + i, "content-length:", 15)) {
                        body_len = strtoull(req.p + i + 15, NULL, 10);
                        break;
                    }
                if (body_len > (64u << 20)) {
                    http_send(fd, "413 Payload Too Large", "{\"error\":\"too large\"}", 21);
                    free(req.p); return 0;
                }
            }
        }
        if (hdr_end && req.n >= hdr_end + body_len) break;
        char buf[65536];
        ssize_t r = read(fd, buf, sizeof buf);
        if (r <= 0) { free(req.p); return 0; }
        sb_put(&req, buf, (size_t)r);
    }
    char method[8] = {0}, path[128] = {0}, ver[16] = {0};
    sscanf(req.p, "%7s %127s %15s", method, path, ver);
    char query[128] = {0};
    {
        char *qm = strchr(path, '?');
        if (qm) { snprintf(query, sizeof query, "%s", qm + 1); *qm = 0; }
    }
    t_keep = g_keepalive && (!strcmp(ver, "HTTP/1.1")
                             ? !hdr_has(req.p, hdr_end, "connection:", "close")
                             : hdr_has(req.p, hdr_end, "connection:", "keep-alive"));
    if (t_keep && req.n > hdr_end + body_len)
        sb_put(carry, req.p + hdr_end + body_len, req.n - hdr_end - body_len);
    double t_req0 = now_ms();
    double timeout_ms = hdr_double(req.p, hdr_end, "x-request-timeout-ms:");
    double deadline_ms = timeout_ms > 0.0 ? t_req0 + timeout_ms : 0.0;
    char session_id[128] = {0};
    hdr_extract(req.p, hdr_end, "x-pf-session-id:", session_id, sizeof session_id);
    if (!strcmp(method, "GET") && !strcmp(path, "/metrics")) {
        char b[2048];
        pthread_mutex_lock(&bq_mu);
        uint64_t sch = 0, scm = 0;
        pthread_mutex_lock(&g_sc_mu); sch = g_sc_hits; scm = g_sc_misses; pthread_mutex_unlock(&g_sc_mu);
        size_t vsess = session_vault_active();
        uint64_t rm = __atomic_load_n(&g_rules_matches, __ATOMIC_RELAXED);
        int n = snprintf(b, sizeof b,
            "# TYPE pf_requests_total counter\npf_requests_total %zu\n"
            "# TYPE pf_tokens_total counter\npf_tokens_total %zu\n"
            "# TYPE pf_gpu_forwards_total counter\npf_gpu_forwards_total %zu\n"
            "# TYPE pf_gpu_forward_ms_total counter\npf_gpu_forward_ms_total %.3f\n"
            "# TYPE pf_ane_batches_total counter\npf_ane_batches_total %zu\n"
            "# TYPE pf_ane_docs_total counter\npf_ane_docs_total %zu\n"
            "# TYPE pf_ane_ms_total counter\npf_ane_ms_total %.3f\n"
            "# TYPE pf_seg_cache_hits_total counter\npf_seg_cache_hits_total %llu\n"
            "# TYPE pf_seg_cache_misses_total counter\npf_seg_cache_misses_total %llu\n"
            "# TYPE pf_cancelled_total counter\npf_cancelled_total %zu\n"
            "# TYPE pf_timed_out_total counter\npf_timed_out_total %zu\n"
            "# TYPE pf_decisions_total counter\npf_decisions_total %zu\n"
            "# TYPE pf_rules_matches_total counter\npf_rules_matches_total %llu\n"
            "# TYPE pf_vault_sessions_active gauge\npf_vault_sessions_active %zu\n",
            bq_st.reqs, bq_st.tok, bq_st.fwd, bq_st.fwd_ms,
            bq_st.ane_batches, bq_st.ane_docs, bq_st.ane_ms,
            (unsigned long long)sch, (unsigned long long)scm,
            bq_st.cancelled, bq_st.timed_out, bq_st.decisions,
            (unsigned long long)rm, vsess);
        pthread_mutex_unlock(&bq_mu);
        http_send_ct(fd, "200 OK", "text/plain; version=0.0.4; charset=utf-8", b, (size_t)n);
        free(req.p); return t_keep;
    }
    if (!strcmp(method, "GET") && !strcmp(path, "/stats")) {
        char b[896];
        pthread_mutex_lock(&bq_mu);
        uint64_t sch = 0, scm = 0;
        pthread_mutex_lock(&g_sc_mu); sch = g_sc_hits; scm = g_sc_misses; pthread_mutex_unlock(&g_sc_mu);
        size_t vsess = session_vault_active();
        uint64_t rm = __atomic_load_n(&g_rules_matches, __ATOMIC_RELAXED);
        int n = snprintf(b, sizeof b,
                         "{\"t_ms\":%.3f,\"requests\":%zu,\"forwards\":%zu,\"jobs\":%zu,\"docs\":%zu,"
                         "\"tokens\":%zu,\"run_docs_ms\":%.3f,\"linger_ms\":%.3f,\"queued_tok\":%zu,"
                         "\"ane_batches\":%zu,\"ane_docs\":%zu,\"ane_ms\":%.3f,"
                         "\"cancelled\":%zu,\"timed_out\":%zu,\"decisions\":%zu,"
                         "\"seg_cache_hits\":%llu,\"seg_cache_misses\":%llu,"
                         "\"rules_matches\":%llu,\"vault_sessions\":%zu}",
                         now_ms(), bq_st.reqs, bq_st.fwd, bq_st.jobs, bq_st.docs, bq_st.tok, bq_st.fwd_ms,
                         bq_st.wait_ms, bq_tok,
                         bq_st.ane_batches, bq_st.ane_docs, bq_st.ane_ms,
                         bq_st.cancelled, bq_st.timed_out, bq_st.decisions,
                         (unsigned long long)sch, (unsigned long long)scm,
                         (unsigned long long)rm, vsess);
        pthread_mutex_unlock(&bq_mu);
        http_send(fd, "200 OK", b, (size_t)n);
        free(req.p); return t_keep;
    }
    if (!strcmp(method, "GET")) {
        http_send(fd, "200 OK", "{\"status\":\"ok\"}", 15);
        free(req.p); return t_keep;
    }
    if (!strcmp(method, "POST") && !strcmp(path, "/rehydrate")) {
        presub_release();
        Vault v = {0};
        if (session_id[0]) session_vault_load(session_id, &v);
        vault_parse_json(req.p + hdr_end, body_len, &v);
        JW rw = { .s = req.p + hdr_end, .n = body_len, .pats = PAT_PLAIN,
                  .i = 0, .depth = 0, .f = NULL, .nf = 0, .fcap = 0, .err = 0 };
        jw_value(&rw);
        if (rw.err) {
            http_send(fd, "400 Bad Request", "{\"error\":\"invalid JSON\"}", 24);
        } else {
            SB out2 = {0};
            size_t pos = 0;
            for (size_t i = 0; i < rw.nf; i++) {
                sb_put(&out2, rw.s + pos, rw.f[i].vs - pos);
                sb_str(&out2, "\"");
                SB rest = {0};
                vault_rehydrate_sb(&v, rw.f[i].txt, rw.f[i].len, 0, &rest);
                json_encode_sb(&out2, rest.p, rest.n);
                free(rest.p);
                sb_str(&out2, "\"");
                pos = rw.f[i].ve;
            }
            sb_put(&out2, rw.s + pos, rw.n - pos);
            http_send(fd, "200 OK", out2.p, out2.n);
            free(out2.p);
        }
        for (size_t i = 0; i < rw.nf; i++) free(rw.f[i].txt);
        free(rw.f); vault_free(&v); free(req.p);
        return t_keep;
    }
    const Adapter *ad = NULL;
    for (size_t i = 0; i < sizeof ADAPTERS / sizeof *ADAPTERS; i++)
        if (!strcmp(path, ADAPTERS[i].route)) ad = &ADAPTERS[i];
    if (strcmp(method, "POST") != 0 || !ad) {
        http_send(fd, "404 Not Found", "{\"error\":\"unknown route\"}", 25);
        free(req.p); return t_keep;
    }
    JW w = { .s = req.p + hdr_end, .n = body_len, .pats = ad->pats,
             .i = 0, .depth = 0, .f = NULL, .nf = 0, .fcap = 0, .err = 0 };
    jw_value(&w);
    if (w.err) {
        http_send(fd, "400 Bad Request", "{\"error\":\"invalid JSON\"}", 24);
        goto out;
    }
    {
        DecOpts dopt = {0};
        if (ad->mode == 1 || ad->mode == 2) parse_decision_opts(w.s, w.n, &dopt);
        int is_proxy = (ad->mode == 3 || ad->mode == 4);
        int want_vault = is_proxy || (ad->mode == 0 && (strstr(query, "vault=1") != NULL ||
                                                        strstr(query, "vault=true") != NULL ||
                                                        json_has_vault_true(w.s, w.n)));
        int allow_cache_read  = g_seg_cache && (dopt.tier != 2);
        int allow_cache_write = g_seg_cache && (dopt.tier == 0);
        int want_cat = (ad->mode == 1 || ad->mode == 2);
        int use_ane = g_ane && (dopt.tier != 2);
        (void)want_cat; (void)use_ane;

        Doc *docs = calloc(w.nf ? w.nf : 1, sizeof *docs);
        uint8_t  s_ch[32] = {0}, s_ao[32] = {0}, s_tier[32] = {0};
        uint8_t *s_ct[32] = {0};
        size_t   s_ui[32];
        float    s_cs[32 * NCAT];
        memset(s_cs, 0, sizeof s_cs);
        uint8_t  *ch   = w.nf <= 32 ? s_ch   : calloc(w.nf, 1);
        uint8_t  *ao   = w.nf <= 32 ? s_ao   : calloc(w.nf, 1);
        uint8_t  *tier = w.nf <= 32 ? s_tier : calloc(w.nf, 1); /* 0=cache, 1=ane, 2=ane_direct, 3=moe */
        uint8_t **ct   = w.nf <= 32 ? s_ct   : calloc(w.nf, sizeof *ct);
        size_t   *ui   = w.nf <= 32 ? s_ui   : malloc(w.nf * sizeof *ui);
        float    *cs   = w.nf <= 32 ? s_cs   : calloc(w.nf * NCAT, sizeof(float));
        size_t nu = 0;
        for (size_t i = 0; i < w.nf; i++) {
            docs[i].txt = w.f[i].txt; docs[i].len = w.f[i].len;
            tokenize((const uint8_t *)docs[i].txt, docs[i].len, &docs[i].tk);
            if (allow_cache_read && docs[i].tk.n > 0 && docs[i].tk.n <= SEG_CACHE_MAX_T) {
                uint8_t tmp_t[SEG_CACHE_MAX_T];
                int is_ao = 0;
                if (seg_cache_get(docs[i].tk.id, docs[i].tk.n, tmp_t, &is_ao, cs + i * NCAT)) {
                    ch[i] = 1; ao[i] = (uint8_t)is_ao; tier[i] = 0;
                    if (!is_ao) { ct[i] = malloc(docs[i].tk.n); memcpy(ct[i], tmp_t, docs[i].tk.n); }
                    continue;
                }
            }
            if (docs[i].tk.n > 0) ui[nu++] = i;
            else { ch[i] = 1; ao[i] = 1; tier[i] = 0; }
        }
        int aborted = 0;
        if (nu == 0) {
            presub_release();
        } else {
#if defined(PF_ANE)
            if (use_ane) {
                AneDoc s_ad[32]; uint8_t s_fl[32]; float s_sc[32];
                AneDoc  *ad_u = nu <= 32 ? s_ad : malloc(nu * sizeof *ad_u);
                uint8_t *fl   = nu <= 32 ? s_fl : malloc(nu);
                float   *sc   = nu <= 32 ? s_sc : malloc(nu * sizeof(float));
                float   *ucs  = want_cat ? calloc(nu * NCAT, sizeof(float)) : NULL;
                for (size_t k = 0; k < nu; k++) {
                    size_t idx = ui[k];
                    ad_u[k] = (AneDoc){ docs[idx].tk.id, docs[idx].tk.n, &docs[idx].lp };
                }
                aborted = ane_submit_and_wait(ad_u, nu, fl, sc, ucs, fd, deadline_ms);
                if (!aborted) {
                    size_t nf = 0;
                    for (size_t k = 0; k < nu; k++) {
                        size_t idx = ui[k];
                        if (ucs) memcpy(cs + idx * NCAT, ucs + k * NCAT, NCAT * sizeof(float));
                        if (fl[k] == 0) {
                            tier[idx] = 1; /* ane clean */
                        } else if (fl[k] == 2) {
                            tier[idx] = 2; /* ane_direct */
                        } else {
                            /* fl[k] == 1: deferred to 1.5B MoE unless System-1 decision_only mode */
                            if ((ad->mode == 1 || ad->mode == 2) && dopt.tier == 1 && !dopt.include_redacted && !dopt.include_spans) {
                                tier[idx] = 1; /* System-1 ANE-only decision */
                            } else {
                                tier[idx] = 3; /* moe */
                                nf++;
                            }
                        }
                    }
                    if (nf == 0) {
                        presub_release();
                    } else {
                        Doc *fd_d = calloc(nf, sizeof *fd_d);
                        size_t *fi = malloc(nf * sizeof *fi);
                        for (size_t k = 0, j = 0; k < nu; k++) {
                            size_t idx = ui[k];
                            if (tier[idx] == 3) { fd_d[j] = docs[idx]; fi[j++] = idx; }
                        }
                        aborted = submit_and_wait(fd_d, nf, fd, deadline_ms);
                        if (!aborted)
                            for (size_t j = 0; j < nf; j++) {
                                docs[fi[j]].lp  = fd_d[j].lp;
                                docs[fi[j]].lab = fd_d[j].lab;
                            }
                        free(fd_d); free(fi);
                    }
                } else {
                    presub_release();
                }
                free(ucs);
                if (nu > 32) { free(ad_u); free(fl); free(sc); }
            } else
#endif
            {
                for (size_t k = 0; k < nu; k++) tier[ui[k]] = 3;
                if (nu == w.nf) {
                    aborted = submit_and_wait(docs, w.nf, fd, deadline_ms);
                } else {
                    Doc *ud = calloc(nu, sizeof *ud);
                    for (size_t k = 0; k < nu; k++) ud[k] = docs[ui[k]];
                    aborted = submit_and_wait(ud, nu, fd, deadline_ms);
                    if (!aborted)
                        for (size_t k = 0; k < nu; k++) {
                            docs[ui[k]].lp  = ud[k].lp;
                            docs[ui[k]].lab = ud[k].lab;
                        }
                    free(ud);
                }
            }
        }

        pthread_mutex_lock(&bq_mu); bq_st.reqs++; pthread_mutex_unlock(&bq_mu);
        if (aborted == 2) {
            http_send(fd, "408 Request Timeout", "{\"error\":\"request timed out\"}", 29);
        } else if (aborted == 1) {
            t_keep = 0; /* client disconnected — drop silently */
        } else if (ad->mode == 0 || is_proxy) {
            /* Standard /redact, /redact/openai, /redact/anthropic JSON splice OR Reverse Proxy */
            Vault vault = {0};
            int sess_hit = 0;
            if (want_vault && session_id[0]) sess_hit = session_vault_load(session_id, &vault);
            Vault *vp = want_vault ? &vault : NULL;
            size_t audit_tok = 0, audit_sp = 0;
            uint32_t audit_cats = 0;
            SB out2 = {0};
            size_t pos = 0;
            for (size_t i = 0; i < w.nf; i++) {
                audit_tok += docs[i].tk.n;
                sb_put(&out2, w.s + pos, w.f[i].vs - pos);
                sb_str(&out2, "\"");
                if (ch[i]) {
                    if (ao[i] && !g_has_rules) {
                        json_encode_sb(&out2, docs[i].txt, docs[i].len);
                    } else {
                        Span *sp = malloc((docs[i].tk.n + 65) * sizeof *sp);
                        size_t ns = ao[i] ? rules_apply(docs[i].txt, docs[i].len, sp, 0, docs[i].tk.n + 64)
                                          : doc_spans_from_labels(docs[i].txt, docs[i].len, &docs[i].tk, ct[i], sp);
                        audit_sp += ns;
                        for (size_t s = 0; s < ns; s++) audit_cats |= (1u << sp[s].cat);
                        if (ns == 0) {
                            json_encode_sb(&out2, docs[i].txt, docs[i].len);
                        } else {
                            SB masked = {0};
                            mask_doc_spans_vault_sb(docs[i].txt, docs[i].len, sp, ns, vp, &masked);
                            json_encode_sb(&out2, masked.p, masked.n);
                            free(masked.p);
                        }
                        free(sp);
                    }
                } else if (!docs[i].lp && !docs[i].lab) {
                    if (allow_cache_write) seg_cache_put(docs[i].tk.id, docs[i].tk.n, NULL, 1, NULL);
                    if (!g_has_rules) {
                        json_encode_sb(&out2, docs[i].txt, docs[i].len);
                    } else {
                        Span *sp = malloc((docs[i].tk.n + 65) * sizeof *sp);
                        size_t ns = rules_apply(docs[i].txt, docs[i].len, sp, 0, docs[i].tk.n + 64);
                        audit_sp += ns;
                        for (size_t s = 0; s < ns; s++) audit_cats |= (1u << sp[s].cat);
                        if (ns == 0) {
                            json_encode_sb(&out2, docs[i].txt, docs[i].len);
                        } else {
                            SB masked = {0};
                            mask_doc_spans_vault_sb(docs[i].txt, docs[i].len, sp, ns, vp, &masked);
                            json_encode_sb(&out2, masked.p, masked.n);
                            free(masked.p);
                        }
                        free(sp);
                    }
                } else {
                    size_t tn = docs[i].tk.n;
                    uint8_t s_lab[512];
                    uint8_t *lab = docs[i].lab ? docs[i].lab : (tn <= 512 ? s_lab : malloc(tn));
                    if (!docs[i].lab) {
                        if (use_argmax) argmax_labels(docs[i].lp, (int)tn, lab);
                        else            viterbi(docs[i].lp, (int)tn, lab);
                    }
                    int is_ao = 1;
                    for (size_t t = 0; t < tn; t++) if (lab[t]) { is_ao = 0; break; }
                    if (allow_cache_write) {
                        float sc8[NCAT] = {0};
                        if (!is_ao) {
                            if (docs[i].lp) lp_cat_scores(docs[i].lp, tn, sc8);
                            else {
                                for (size_t t = 0; t < tn; t++)
                                    if (lab[t]) sc8[(lab[t] - 1) / 4] = 0.999f;
                            }
                        }
                        seg_cache_put(docs[i].tk.id, tn, lab, is_ao, sc8);
                    }
                    if (is_ao && !g_has_rules) {
                        json_encode_sb(&out2, docs[i].txt, docs[i].len);
                    } else {
                        Span *sp = malloc((tn + 65) * sizeof *sp);
                        size_t ns = is_ao ? rules_apply(docs[i].txt, docs[i].len, sp, 0, tn + 64)
                                          : doc_spans_from_labels(docs[i].txt, docs[i].len, &docs[i].tk, lab, sp);
                        audit_sp += ns;
                        for (size_t s = 0; s < ns; s++) audit_cats |= (1u << sp[s].cat);
                        if (ns == 0) {
                            json_encode_sb(&out2, docs[i].txt, docs[i].len);
                        } else {
                            SB masked = {0};
                            mask_doc_spans_vault_sb(docs[i].txt, docs[i].len, sp, ns, vp, &masked);
                            json_encode_sb(&out2, masked.p, masked.n);
                            free(masked.p);
                        }
                        free(sp);
                    }
                    if (!docs[i].lab && tn > 512) free(lab);
                }
                sb_str(&out2, "\"");
                pos = w.f[i].ve;
            }
            sb_put(&out2, w.s + pos, w.n - pos);
            if (want_vault && session_id[0]) session_vault_save(session_id, &vault);
            if (is_proxy) {
                proxy_forward_and_rehydrate(fd, path, req.p, hdr_end, out2.p, out2.n, &vault);
            } else {
                if (want_vault) {
                    /* Inject ,"vault":{...} right before the closing '}' of the JSON object */
                    size_t end = out2.n;
                    while (end > 0 && (out2.p[end - 1] == ' ' || out2.p[end - 1] == '\t' ||
                                       out2.p[end - 1] == '\r' || out2.p[end - 1] == '\n')) end--;
                    if (end > 0 && out2.p[end - 1] == '}') {
                        out2.n = end - 1;
                        sb_str(&out2, ",\"vault\":");
                        vault_json_sb(&vault, &out2);
                        sb_str(&out2, "}");
                    }
                }
                http_send(fd, "200 OK", out2.p, out2.n);
            }
            audit_log_write(path, w.nf, audit_tok, audit_sp, audit_cats, sess_hit, now_ms() - t_req0);
            free(out2.p);
            vault_free(&vault);
        } else {
            /* OpenAI-compatible Decision API: POST /v1/moderations (mode 1) & POST /v1/decisions (mode 2) */
            pthread_mutex_lock(&bq_mu);
            uint64_t seq = ++g_dec_seq;
            bq_st.decisions += w.nf;
            pthread_mutex_unlock(&bq_mu);
            static const char *TIER_NAME[4] = {"cache", "ane", "ane_direct", "moe"};
            size_t audit_tok = 0, audit_sp = 0;
            uint32_t audit_cats = 0;
            SB out2 = {0};
            char hdr_id[96];
            int hn = snprintf(hdr_id, sizeof hdr_id,
                              "{\"id\":\"pf-%s-%llu\",\"model\":\"%s\",\"results\":[",
                              ad->mode == 1 ? "modr" : "dec", (unsigned long long)seq,
                              g_pf_loop ? "pf-loop" : "privacy-filter");
            sb_put(&out2, hdr_id, (size_t)hn);
            for (size_t i = 0; i < w.nf; i++) {
                audit_tok += docs[i].tk.n;
                if (i) sb_str(&out2, ",");
                uint32_t cat_mask = 0;
                float *sc8 = cs + i * NCAT;
                Span *sp = NULL;
                size_t ns = 0;
                int has_sp = 0;
                if (ch[i]) {
                    if (!ao[i] || g_has_rules) {
                        sp = malloc((docs[i].tk.n + 65) * sizeof *sp);
                        ns = ao[i] ? rules_apply(docs[i].txt, docs[i].len, sp, 0, docs[i].tk.n + 64)
                                   : doc_spans_from_labels(docs[i].txt, docs[i].len, &docs[i].tk, ct[i], sp);
                        has_sp = 1;
                        for (size_t s = 0; s < ns; s++) {
                            cat_mask |= (1u << sp[s].cat);
                            if (sc8[sp[s].cat] < 0.5f) sc8[sp[s].cat] = 0.999f;
                        }
                    }
                } else if (docs[i].lp || docs[i].lab) {
                    size_t tn = docs[i].tk.n;
                    uint8_t s_lab[512];
                    uint8_t *lab = docs[i].lab ? docs[i].lab : (tn <= 512 ? s_lab : malloc(tn));
                    if (!docs[i].lab) {
                        if (use_argmax) argmax_labels(docs[i].lp, (int)tn, lab);
                        else            viterbi(docs[i].lp, (int)tn, lab);
                    }
                    int is_ao = 1;
                    for (size_t t = 0; t < tn; t++) if (lab[t]) { is_ao = 0; break; }
                    if (docs[i].lp) lp_cat_scores(docs[i].lp, tn, sc8);
                    else {
                        for (size_t t = 0; t < tn; t++)
                            if (lab[t]) sc8[(lab[t] - 1) / 4] = 0.999f;
                    }
                    if (allow_cache_write) seg_cache_put(docs[i].tk.id, tn, lab, is_ao, sc8);
                    if (!is_ao || g_has_rules) {
                        sp = malloc((tn + 65) * sizeof *sp);
                        ns = is_ao ? rules_apply(docs[i].txt, docs[i].len, sp, 0, tn + 64)
                                   : doc_spans_from_labels(docs[i].txt, docs[i].len, &docs[i].tk, lab, sp);
                        has_sp = 1;
                        for (size_t s = 0; s < ns; s++) {
                            cat_mask |= (1u << sp[s].cat);
                            if (sc8[sp[s].cat] < 0.5f) sc8[sp[s].cat] = 0.999f;
                        }
                    }
                    if (!docs[i].lab && tn > 512) free(lab);
                } else {
                    /* No lp: either ANE clean (tier=1, all sc8 tiny) or ANE decision_only flagged! */
                    for (int c = 0; c < NCAT; c++)
                        if (sc8[c] >= 0.5f) cat_mask |= (1u << c);
                    if (allow_cache_write && cat_mask == 0)
                        seg_cache_put(docs[i].tk.id, docs[i].tk.n, NULL, 1, sc8);
                    if (g_has_rules) {
                        sp = malloc((docs[i].tk.n + 65) * sizeof *sp);
                        ns = rules_apply(docs[i].txt, docs[i].len, sp, 0, docs[i].tk.n + 64);
                        has_sp = 1;
                        for (size_t s = 0; s < ns; s++) {
                            cat_mask |= (1u << sp[s].cat);
                            if (sc8[sp[s].cat] < 0.5f) sc8[sp[s].cat] = 0.999f;
                        }
                    }
                }
                audit_sp += ns;
                audit_cats |= cat_mask;
                int flagged = (cat_mask != 0);
                sb_str(&out2, "{\"flagged\":");
                sb_str(&out2, flagged ? "true" : "false");
                if (ad->mode == 2) {
                    const char *dec = "allow";
                    if (flagged) {
                        if (dopt.policy == 2) dec = "allow";
                        else if (dopt.policy == 1 || (cat_mask & dopt.block_mask)) dec = "block";
                        else dec = "redact";
                    }
                    sb_str(&out2, ",\"decision\":\""); sb_str(&out2, dec);
                    sb_str(&out2, "\",\"tier\":\"");
                    sb_str(&out2, (g_pf_loop && (tier[i] & 3) == 2) ? "ane-loop" : TIER_NAME[tier[i] & 3]);
                    sb_str(&out2, "\"");
                }
                sb_str(&out2, ",\"categories\":{");
                for (int c = 0; c < NCAT; c++) {
                    if (c) sb_str(&out2, ",");
                    sb_str(&out2, "\""); sb_str(&out2, CAT[c]); sb_str(&out2, "\":");
                    sb_str(&out2, (cat_mask & (1u << c)) ? "true" : "false");
                }
                sb_str(&out2, "},\"category_scores\":{");
                for (int c = 0; c < NCAT; c++) {
                    if (c) sb_str(&out2, ",");
                    sb_str(&out2, "\""); sb_str(&out2, CAT[c]); sb_str(&out2, "\":");
                    sb_f4(&out2, sc8[c]);
                }
                sb_str(&out2, "}");
                if (ad->mode == 2 && dopt.include_redacted) {
                    sb_str(&out2, ",\"redacted\":\"");
                    if (has_sp && ns > 0) {
                        SB masked = {0};
                        mask_doc_spans_sb(docs[i].txt, docs[i].len, sp, ns, &masked);
                        json_encode_sb(&out2, masked.p, masked.n);
                        free(masked.p);
                    } else {
                        json_encode_sb(&out2, docs[i].txt, docs[i].len);
                    }
                    sb_str(&out2, "\"");
                }
                if (ad->mode == 2 && dopt.include_spans) {
                    sb_str(&out2, ",\"spans\":[");
                    for (size_t s = 0; s < ns; s++) {
                        sb_str(&out2, s ? ",{\"label\":\"" : "{\"label\":\"");
                        sb_str(&out2, CAT[sp[s].cat]);
                        sb_str(&out2, "\",\"start\":"); sb_u32(&out2, sp[s].bs);
                        sb_str(&out2, ",\"end\":");     sb_u32(&out2, sp[s].be);
                        sb_str(&out2, ",\"text\":\"");
                        json_encode_sb(&out2, docs[i].txt + sp[s].bs, sp[s].be - sp[s].bs);
                        sb_str(&out2, "\"}");
                    }
                    sb_str(&out2, "]");
                }
                sb_str(&out2, "}");
                free(sp);
            }
            sb_str(&out2, "]}");
            http_send(fd, "200 OK", out2.p, out2.n);
            audit_log_write(path, w.nf, audit_tok, audit_sp, audit_cats, 0, now_ms() - t_req0);
            free(out2.p);
        }
        for (size_t i = 0; i < w.nf; i++) { free(ct[i]); doc_free(&docs[i]); }
        if (w.nf > 32) { free(ch); free(ao); free(tier); free(ct); free(ui); free(cs); }
        free(docs);
    }
out:
    for (size_t i = 0; i < w.nf; i++) free(w.f[i].txt);
    free(w.f); free(req.p);
    return t_keep;
}

/* --------------------------------------- Bounded Worker Pool + kqueue Reactor */
static int g_http_workers = 64;
typedef struct ConnNode {
    int fd;
    SB carry;
    struct ConnNode *next;
} ConnNode;
static pthread_mutex_t wq_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  wq_cv = PTHREAD_COND_INITIALIZER;
static ConnNode *wq_head, *wq_tail;
#if defined(__APPLE__)
static int g_kq = -1;
#endif

static void wq_push(ConnNode *c) {
    c->next = NULL;
    pthread_mutex_lock(&wq_mu);
    if (wq_tail) wq_tail->next = c; else wq_head = c;
    wq_tail = c;
    pthread_cond_signal(&wq_cv);
    pthread_mutex_unlock(&wq_mu);
}

static void *http_worker_main(void *arg) {
    (void)arg;
    for (;;) {
        pthread_mutex_lock(&wq_mu);
        while (!wq_head) pthread_cond_wait(&wq_cv, &wq_mu);
        ConnNode *c = wq_head;
        wq_head = c->next;
        if (!wq_head) wq_tail = NULL;
        pthread_mutex_unlock(&wq_mu);

        int keep = 0;
#if defined(__APPLE__)
        /* Handle current request + any already-pipelined requests in carry, then return fd to kqueue! */
        for (;;) {
            presub_count();
            keep = http_handle(c->fd, g_argmax_srv, &c->carry);
            presub_release();
            if (!keep || c->carry.n == 0) break;
        }
        if (keep && g_kq >= 0) {
            struct kevent ev;
            EV_SET(&ev, c->fd, EVFILT_READ, EV_ADD | EV_ENABLE | EV_ONESHOT, 0, 0, c);
            if (kevent(g_kq, &ev, 1, NULL, 0, NULL) == 0) continue;
        }
#else
        presub_count();
        while (http_handle(c->fd, g_argmax_srv, &c->carry)) presub_release();
        presub_release();
        (void)keep;
#endif
        free(c->carry.p);
        close(c->fd);
        free(c);
    }
    return NULL;
}

static void http_serve(int port, int n_ctx, int use_argmax) {
    signal(SIGPIPE, SIG_IGN);
    g_nctx_srv = n_ctx; g_argmax_srv = use_argmax;
    spawn(batcher_main, NULL, 1);
#if defined(PF_ANE)
    if (g_ane) spawn(ane_batcher_main, NULL, 1);
#endif
    int nworkers = g_http_workers > 0 ? g_http_workers : 64;
    for (int i = 0; i < nworkers; i++) spawn(http_worker_main, NULL, 1);

    int s = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a = { .sin_family = AF_INET, .sin_port = htons((uint16_t)port),
                             .sin_addr = { htonl(INADDR_LOOPBACK) } };
    if (bind(s, (struct sockaddr *)&a, sizeof a) || listen(s, 4096)) die("bind/listen failed");
    fprintf(stderr, "pf: serving on http://127.0.0.1:%d  (%d workers%s; POST /redact, /redact/openai, /redact/anthropic, /rehydrate, /v1/moderations, /v1/decisions, /v1/chat/completions, /v1/messages; GET /metrics, /stats)\n",
            port, nworkers,
#if defined(__APPLE__)
            ", kqueue"
#else
            ""
#endif
    );
#if defined(__APPLE__)
    int fl = fcntl(s, F_GETFL, 0);
    if (fl >= 0) fcntl(s, F_SETFL, fl | O_NONBLOCK);
    g_kq = kqueue();
    if (g_kq < 0) die("kqueue failed");
    struct kevent kev;
    EV_SET(&kev, s, EVFILT_READ, EV_ADD | EV_ENABLE, 0, 0, NULL);
    if (kevent(g_kq, &kev, 1, NULL, 0, NULL) < 0) die("kevent register failed");
    struct kevent evs[256];
    for (;;) {
        int nev = kevent(g_kq, NULL, 0, evs, 256, NULL);
        if (nev < 0) { if (errno == EINTR) continue; break; }
        for (int i = 0; i < nev; i++) {
            if ((int)evs[i].ident == s) {
                for (;;) {
                    int fd = accept(s, NULL, NULL);
                    if (fd < 0) break;
                    /* macOS/BSD accept() inherits O_NONBLOCK from listen socket; clear for worker read/write */
                    int cfl = fcntl(fd, F_GETFL, 0);
                    if (cfl >= 0 && (cfl & O_NONBLOCK)) fcntl(fd, F_SETFL, cfl & ~O_NONBLOCK);
                    struct timeval tv = {30, 0};
                    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
                    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
                    ConnNode *cn = calloc(1, sizeof *cn);
                    cn->fd = fd;
                    struct kevent cev;
                    EV_SET(&cev, fd, EVFILT_READ, EV_ADD | EV_ENABLE | EV_ONESHOT, 0, 0, cn);
                    if (kevent(g_kq, &cev, 1, NULL, 0, NULL) < 0) { close(fd); free(cn); }
                }
            } else {
                ConnNode *cn = (ConnNode *)evs[i].udata;
                if (!cn) continue;
                if ((evs[i].flags & EV_EOF) && evs[i].data == 0) {
                    free(cn->carry.p);
                    close(cn->fd);
                    free(cn);
                } else {
                    wq_push(cn);
                }
            }
        }
    }
#else
    for (;;) {
        int fd = accept(s, NULL, NULL);
        if (fd < 0) continue;
        struct timeval tv = {30, 0};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        ConnNode *cn = calloc(1, sizeof *cn);
        cn->fd = fd;
        wq_push(cn);
    }
#endif
}

/* Parallel batch tokenize + parallel batch decode/format helpers */
typedef struct { Doc *docs; size_t ndoc, blk; } ParTokCtx;
static void par_tok_fn(void *ctx, size_t b) {
    ParTokCtx *c = (ParTokCtx *)ctx;
    size_t d0 = b * c->blk, d1 = d0 + c->blk;
    if (d1 > c->ndoc) d1 = c->ndoc;
    for (size_t d = d0; d < d1; d++)
        tokenize((const uint8_t *)c->docs[d].txt, c->docs[d].len, &c->docs[d].tk);
}
typedef struct { Doc *docs; SB *out; size_t ndoc, blk; int json, use_argmax; } ParDecCtx;
static void par_dec_fn(void *ctx, size_t b) {
    ParDecCtx *c = (ParDecCtx *)ctx;
    size_t d0 = b * c->blk, d1 = d0 + c->blk;
    if (d1 > c->ndoc) d1 = c->ndoc;
    SB o = {0};
    for (size_t d = d0; d < d1; d++) {
        Doc *x = &c->docs[d];
        if (x->tk.n == 0 && !c->json) {
            sb_put(&o, x->txt, x->len); sb_put(&o, "\n", 1);
        } else {
            Span s_sp[512];
            Span *sp = (x->tk.n < 448 && !g_has_rules) ? s_sp : malloc((x->tk.n + 65) * sizeof *sp);
            size_t ns = doc_spans_ex(x->txt, x->len, &x->tk, x->lp, x->lab, c->use_argmax, sp);
            format_doc_sb(&o, x->txt, x->len, sp, ns, c->json);
            if (sp != s_sp) free(sp);
        }
    }
    c->out[b] = o;
}


#if defined(PF_ANE)
/* Merge slice logprobs back into parent docs[]. Zero-copy for whole-doc slices;
 * for partial long-doc slices, fills clean unflagged regions with exact O logprobs. */
static void merge_slice_lps(Doc *docs, const AneSlice *sl, Doc *sdocs, size_t nsl) {
    for (size_t k = 0; k < nsl; k++) {
        size_t d = sl[k].doc_idx, st = sl[k].tok_start, en = sl[k].tok_end;
        size_t T = docs[d].tk.n;
        if (st == 0 && en == T && !docs[d].lp) {
            docs[d].lp = sdocs[k].lp;
        } else {
            if (!docs[d].lp) {
                docs[d].lp = malloc(T * NC * sizeof(float));
                for (size_t t = 0; t < T; t++) {
                    float *p = docs[d].lp + t * NC;
                    p[0] = 0.0f;
                    for (int c = 1; c < NC; c++) p[c] = -30.0f;
                }
            }
            if (sdocs[k].lp) {
                memcpy(docs[d].lp + st * NC, sdocs[k].lp, (en - st) * NC * sizeof(float));
                free(sdocs[k].lp);
            }
        }
    }
}

/* Overlapped Tri-Engine Streaming Queue: ANE producer screens 65k-tok chunks
 * concurrently while Metal GPU + CPU SME2 redact flagged slices as they arrive. */
typedef struct AneChunk {
    AneSlice *sl;
    size_t nsl, ntok;
    struct AneChunk *next;
} AneChunk;

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    Doc *docs;
    size_t ndoc;
    AneChunk *head, *tail;
    int done;
} AneStreamQ;

static void *ane_stream_worker(void *arg) {
    AneStreamQ *q = (AneStreamQ *)arg;
    size_t d = 0;
    while (d < q->ndoc) {
        size_t d0 = d, ctok = 0;
        while (d < q->ndoc && (ctok == 0 || ctok + q->docs[d].tk.n <= 65536)) {
            ctok += q->docs[d].tk.n;
            d++;
        }
        size_t n = d - d0;
        AneDoc *ad = malloc(n * sizeof *ad);
        for (size_t i = 0; i < n; i++) ad[i] = (AneDoc){ q->docs[d0 + i].tk.id, q->docs[d0 + i].tk.n, &q->docs[d0 + i].lp };
        AneSlice *sl = NULL; size_t nsl = 0;
        ane_screen_slices(ad, n, g_slice_pad, &sl, &nsl);
        free(ad);
        if (nsl > 0) {
            size_t ftok = 0;
            for (size_t i = 0; i < nsl; i++) {
                sl[i].doc_idx += d0;
                ftok += sl[i].tok_end - sl[i].tok_start;
            }
            AneChunk *ch = malloc(sizeof *ch);
            *ch = (AneChunk){ sl, nsl, ftok, NULL };
            pthread_mutex_lock(&q->mu);
            if (q->tail) q->tail->next = ch; else q->head = ch;
            q->tail = ch;
            pthread_cond_signal(&q->cv);
            pthread_mutex_unlock(&q->mu);
        } else {
            free(sl);
        }
    }
    pthread_mutex_lock(&q->mu);
    q->done = 1;
    pthread_cond_signal(&q->cv);
    pthread_mutex_unlock(&q->mu);
    return NULL;
}
#endif

static uint16_t f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000u;
    int32_t e = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m = (m | 0x800000u) >> (1 - e);
        return (uint16_t)(s | ((m + 0x1000u) >> 13));
    }
    if (e >= 31) return (uint16_t)(s | 0x7BFFu);
    return (uint16_t)(s | ((uint32_t)e << 10) | ((m + 0x1000u) >> 13));
}

static void dump_teacher_bin(const char *path, const Doc *docs, size_t ndoc, size_t total_tok) {
    FILE *f = fopen(path, "wb");
    if (!f) die("cannot open --dump-teacher output");
    static char fbuf[1 << 20];
    setvbuf(f, fbuf, _IOFBF, sizeof fbuf);
    uint8_t hdr[16];
    memcpy(hdr, "PFTR0001", 8);
    uint32_t u_ndoc = (uint32_t)ndoc, u_ntok = (uint32_t)total_tok;
    memcpy(hdr + 8, &u_ndoc, 4);
    memcpy(hdr + 12, &u_ntok, 4);
    fwrite(hdr, 1, 16, f);
    size_t cap_t = 4096;
    uint8_t *tags = malloc(cap_t);
    uint16_t *pr = malloc(cap_t * 9 * sizeof(uint16_t));
    for (size_t d = 0; d < ndoc; d++) {
        uint32_t T = (uint32_t)docs[d].tk.n;
        fwrite(&T, 4, 1, f);
        if (!T) continue;
        if (T > cap_t) {
            cap_t = T;
            tags = realloc(tags, cap_t);
            pr = realloc(pr, cap_t * 9 * sizeof(uint16_t));
        }
        viterbi(docs[d].lp, (int)T, tags);
        for (uint32_t t = 0; t < T; t++) {
            const float *lp = docs[d].lp + (size_t)t * NC;
            float p_any = 1.0f - expf(lp[0]);
            if (p_any < 0.0f) p_any = 0.0f;
            if (p_any > 1.0f) p_any = 1.0f;
            pr[t * 9 + 0] = f32_to_f16(p_any);
            for (int k = 0; k < NCAT; k++) {
                float pk = expf(lp[1 + 4 * k]) + expf(lp[2 + 4 * k]) +
                           expf(lp[3 + 4 * k]) + expf(lp[4 + 4 * k]);
                if (pk > 1.0f) pk = 1.0f;
                pr[t * 9 + 1 + k] = f32_to_f16(pk);
            }
        }
        fwrite(docs[d].tk.id, 4, T, f);
        fwrite(tags, 1, T, f);
        fwrite(pr, 2, (size_t)T * 9, f);
    }
    free(tags); free(pr);
    fclose(f);
}

int main(int argc, char **argv) {
    const char *model_dir = getenv("PF_MODEL") ? getenv("PF_MODEL") : "model";
    int n_ctx = 4096, json = 0, use_argmax = 0, stats = 0, dump = 0, vault_cli = 0;
    int lines = 0, batch_tok = 0, serve_port = 0, exact = 0, q8 = -1, want_metal = -1, want_hetero = -1, want_ane = -1, want_seg_cache = -1, want_loop = -1;
    const char *file = NULL, *trim = NULL, *calib = NULL, *dump_teacher = NULL, *screen_mode = NULL;
    g_judge_url = getenv("PF_JUDGE_URL");
    g_judge_model = getenv("PF_JUDGE_MODEL");
    float screen_thresh = -1000.0f, direct_margin = -1000.0f;
    char *text = NULL; size_t text_len = 0;
    for (int a = 1; a < argc; a++) {
        if (!strcmp(argv[a], "--model") && a + 1 < argc) model_dir = argv[++a];
        else if (!strcmp(argv[a], "--judge-url") && a + 1 < argc) g_judge_url = argv[++a];
        else if (!strcmp(argv[a], "--judge-model") && a + 1 < argc) g_judge_model = argv[++a];
        else if (!strcmp(argv[a], "--no-loop")) want_loop = 0;
        else if (!strcmp(argv[a], "--loop")) want_loop = 1;
        else if (!strcmp(argv[a], "--ctx") && a + 1 < argc) n_ctx = atoi(argv[++a]);
        else if (!strcmp(argv[a], "-j") || !strcmp(argv[a], "--json")) json = 1;
        else if (!strcmp(argv[a], "--vault")) vault_cli = 1;
        else if (!strcmp(argv[a], "--upstream") && a + 1 < argc) g_upstream = argv[++a];
        else if (!strcmp(argv[a], "--rules") && a + 1 < argc) rules_load(argv[++a]);
        else if (!strcmp(argv[a], "--session-ttl") && a + 1 < argc) { g_session_ttl_s = atoi(argv[++a]); if (g_session_ttl_s < 0) g_session_ttl_s = 0; }
        else if (!strcmp(argv[a], "--audit-log") && a + 1 < argc) {
            g_audit_fp = fopen(argv[++a], "ab");
            if (!g_audit_fp) die("cannot open --audit-log path");
        }
        else if (!strcmp(argv[a], "--argmax")) use_argmax = 1;
        else if (!strcmp(argv[a], "--stats")) stats = 1;
        else if (!strcmp(argv[a], "--dump-logprobs")) dump = 1;
        else if (!strcmp(argv[a], "--dump-tokens")) dump = 2;
        else if (!strcmp(argv[a], "--dump-teacher") && a + 1 < argc) dump_teacher = argv[++a];
        else if (!strcmp(argv[a], "--lines") || !strcmp(argv[a], "-l")) lines = 1;
        else if (!strcmp(argv[a], "--serve") && a + 1 < argc) serve_port = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--workers") && a + 1 < argc) { g_http_workers = atoi(argv[++a]); if (g_http_workers < 1) g_http_workers = 1; }
        else if (!strcmp(argv[a], "--linger") && a + 1 < argc) g_linger_us = atoi(argv[++a]) * 1000;
        else if (!strcmp(argv[a], "--linger-fixed")) g_linger_fixed = 1;
        else if (!strcmp(argv[a], "--no-keepalive")) g_keepalive = 0;
        else if (!strcmp(argv[a], "--linger-gap") && a + 1 < argc) g_gap_us = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--ane-linger") && a + 1 < argc) g_ane_linger_us = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--dispatch-tok") && a + 1 < argc) g_dispatch_tok = atol(argv[++a]);
        else if (!strcmp(argv[a], "--skip-beta") && a + 1 < argc) g_skip_beta = (float)atof(argv[++a]);
        else if (!strcmp(argv[a], "--case-beta") && a + 1 < argc) g_skip_beta = -(float)atof(argv[++a]);
        else if (!strcmp(argv[a], "--slice-pad") && a + 1 < argc) { g_slice_pad = atoi(argv[++a]); if (g_slice_pad < 0) g_slice_pad = 0; }
        else if (!strcmp(argv[a], "--seg-cache")) want_seg_cache = 1;
        else if (!strcmp(argv[a], "--no-seg-cache")) want_seg_cache = 0;
        else if (!strcmp(argv[a], "--trim") && a + 1 < argc) trim = argv[++a];
        else if (!strcmp(argv[a], "--calib") && a + 1 < argc) calib = argv[++a];
        else if (!strcmp(argv[a], "--exact")) exact = 1;
        else if (!strcmp(argv[a], "--metal")) want_metal = 1;
        else if (!strcmp(argv[a], "--cpu")) want_metal = 0;
        else if (!strcmp(argv[a], "--hetero")) want_hetero = 1;
        else if (!strcmp(argv[a], "--no-hetero")) want_hetero = 0;
        else if (!strcmp(argv[a], "--int8")) q8 = 1;
        else if (!strcmp(argv[a], "--no-int8")) q8 = 0;
        else if (!strcmp(argv[a], "--no-cache")) g_no_cache = 1;
        else if (!strcmp(argv[a], "--no-screen")) want_ane = 0;
        else if (!strcmp(argv[a], "--screen")) want_ane = 1;
        else if (!strcmp(argv[a], "--screen-mode") && a + 1 < argc) screen_mode = argv[++a];
        else if (!strcmp(argv[a], "--screen-thresh") && a + 1 < argc) screen_thresh = (float)atof(argv[++a]);
        else if (!strcmp(argv[a], "--direct-margin") && a + 1 < argc) direct_margin = (float)atof(argv[++a]);
        else if (!strcmp(argv[a], "--no-direct-pii")) direct_margin = 999.0f;
        else if (!strcmp(argv[a], "--batch") && a + 1 < argc) batch_tok = atoi(argv[++a]);
        else if (!strcmp(argv[a], "-f") && a + 1 < argc) file = argv[++a];
        else {
            size_t l = strlen(argv[a]);
            text = realloc(text, text_len + l + 2);
            if (text_len) text[text_len++] = ' ';
            memcpy(text + text_len, argv[a], l);
            text_len += l; text[text_len] = 0;
        }
    }
    if (getenv("PF_NO_CACHE") && strcmp(getenv("PF_NO_CACHE"), "0") != 0) g_no_cache = 1;
    if (getenv("PF_NO_METAL") && strcmp(getenv("PF_NO_METAL"), "0") != 0) want_metal = 0;
    if (getenv("PF_NO_SCREEN") && strcmp(getenv("PF_NO_SCREEN"), "0") != 0) want_ane = 0;
    if (getenv("PF_NO_LOOP") && strcmp(getenv("PF_NO_LOOP"), "0") != 0) want_loop = 0;
    if (getenv("PF_HETERO")) want_hetero = atoi(getenv("PF_HETERO"));
    if (trim && calib) die("--calib needs the full model (drop --trim)");
    /* Auto-detect standalone pf-Loop / pf-Loop-Nano / pf-Loop-Pico package */
    char loop_dir[1024] = {0};
#if defined(PF_ANE)
    if (want_loop != 0 && !exact && !calib && !dump && !dump_teacher && want_ane != 0) {
        char probe[1200];
        const char *jnames[] = {"pf_loop_v2.json", "pf_loop.json", "pf_loop_nano.json", "pf_loop_pico.json"};
        for (int ji = 0; ji < 4 && !loop_dir[0]; ji++) {
            snprintf(probe, sizeof probe, "%s/%s", model_dir, jnames[ji]);
            if (access(probe, R_OK) == 0) snprintf(loop_dir, sizeof loop_dir, "%s", model_dir);
        }
        for (int ji = 0; ji < 4 && !loop_dir[0]; ji++) {
            snprintf(probe, sizeof probe, "%s/pf_loop/%s", model_dir, jnames[ji]);
            if (access(probe, R_OK) == 0) snprintf(loop_dir, sizeof loop_dir, "%s/pf_loop", model_dir);
        }
    }
#else
    (void)want_loop; (void)loop_dir; (void)g_pf_loop;
#endif
#if defined(PF_ANE)
    if (want_ane < 0) g_ane = !exact && !calib && !dump && !dump_teacher;
    else              g_ane = want_ane && !exact && !calib && !dump && !dump_teacher;
#else
    (void)want_ane; (void)screen_mode; (void)screen_thresh; (void)direct_margin;
    g_ane = 0;
#endif
#if defined(PF_METAL)
    if (want_metal < 0) g_metal = !exact && !calib && (q8 != 1);
    else                g_metal = want_metal;
#else
    (void)want_metal;
    g_metal = 0;
#endif
    if (batch_tok <= 0) batch_tok = g_metal ? 65536 : 16384;
    /* Default to full BF16 + FP32 attention (98.05-98.10% exact, 99.8% tag F1) whenever
     * Metal is active (including auto-routed short CLI & hetero CPU worker). On explicit
     * --cpu / non-Metal SME2 hosts, keep int8 experts unless --no-int8 or --exact. */
    if (q8 < 0) q8 = !exact && !calib && sme2_usable() && !g_metal;
    if (q8 && calib) die("--calib needs the bf16 experts (drop --int8)");
    g_q8 = q8;
    g_seg_cache = (want_seg_cache >= 0) ? want_seg_cache : (serve_port != 0);
    if (exact || calib || dump || dump_teacher) g_seg_cache = 0;
    if (trim) trim_read_mask(trim);
    viterbi_init();
    if (serve_port) {
        if (calib) die("--calib is not supported with --serve");
        tk_load(model_dir);
#if defined(PF_ANE)
        int loop_mm = 0;
#if defined(PF_METAL)
        if (want_metal != 0 && want_hetero != 0) loop_mm = (want_metal == 1) ? 2 : 1;
#endif
        if (loop_dir[0] && pf_loop_init(loop_dir, screen_mode ? screen_mode : "strict", g_judge_url, g_judge_model, 1, loop_mm)) {
            g_pf_loop = 1;
            g_ane = 0;
            g_metal = 0;
            g_cap = batch_tok < n_ctx ? n_ctx : batch_tok;
            /* Tune HTTP batcher defaults for sub-ms C=1 ANE + Hetero ANE+Metal batching */
            if (g_linger_us == 8000) g_linger_us = loop_mm > 0 ? 1000 : 600;
            if (g_gap_us == 1000)    g_gap_us = 150;
            if (g_dispatch_tok == 0) g_dispatch_tok = loop_mm > 0 ? 4096 : 2048;
            http_serve(serve_port, n_ctx, use_argmax);
            return 0;
        }
        if (g_ane) g_ane = ane_init(model_dir, screen_mode ? screen_mode : "strict", screen_thresh, direct_margin, 2);
#endif
        if (g_metal) {
            model_load(model_dir, 1);
            if (g_has_trim) trim_apply();
            viterbi_init();
            engine_init(n_ctx, batch_tok < n_ctx ? n_ctx : batch_tok, n_ctx);
            if (!g_metal) {
                if (q8 < 0 && !exact && !calib && sme2_usable()) g_q8 = 1;
                weights_prepare(model_dir, exact, 1);
                engine_init(n_ctx, batch_tok < n_ctx ? n_ctx : batch_tok, n_ctx);
            }
        } else {
            int will_pack = (!exact && sme2_usable()) || g_q8;
            model_load(model_dir, !will_pack);
            weights_prepare(model_dir, exact, 1);
            viterbi_init();
            engine_init(n_ctx, batch_tok < n_ctx ? n_ctx : batch_tok, n_ctx);
        }
        http_serve(serve_port, n_ctx, use_argmax);
        return 0;
    }
    if (file) {
        FILE *f = strcmp(file, "-") ? fopen(file, "rb") : stdin;
        if (!f) die("cannot open input file");
        size_t cap = 1 << 16; text = malloc(cap); text_len = 0;
        for (size_t r; (r = fread(text + text_len, 1, cap - text_len, f)) > 0; ) {
            text_len += r;
            if (text_len == cap) text = realloc(text, cap *= 2);
        }
        if (f != stdin) fclose(f);
        text = realloc(text, text_len + 1); text[text_len] = 0;
    }
    if (!text) {   /* read stdin */
        size_t cap = 1 << 16; text = malloc(cap); text_len = 0;
        for (size_t r; (r = fread(text + text_len, 1, cap - text_len, stdin)) > 0; ) {
            text_len += r;
            if (text_len == cap) text = realloc(text, cap *= 2);
        }
        text[text_len] = 0;
    }
    if (text_len == 0) return 0;

    /* split into documents: whole input, or one per line with --lines */
    size_t ndoc = 1;
    if (lines) {
        ndoc = 0;
        for (const char *p = text, *e = text + text_len; (p = memchr(p, '\n', (size_t)(e - p))); p++) ndoc++;
        if (text_len && text[text_len - 1] != '\n') ndoc++;
    }
    Doc *docs = calloc(ndoc ? ndoc : 1, sizeof *docs);
    if (lines) {
        size_t d = 0, start = 0;
        for (;;) {
            const char *nl = memchr(text + start, '\n', text_len - start);
            size_t i = nl ? (size_t)(nl - text) : text_len;
            if (!nl && start >= i) break;
            docs[d].txt = text + start; docs[d].len = i - start;
            d++; start = i + 1;
            if (!nl) break;
        }
        ndoc = d;
    } else {
        docs[0].txt = text; docs[0].len = text_len;
    }

    double t0 = now_ms();
    tk_load(model_dir);
    size_t total_tok = 0;
    if (ndoc >= 16) {
        size_t blk = 32, nb = (ndoc + blk - 1) / blk;
        ParTokCtx tc = { docs, ndoc, blk };
        pfor(nb, par_tok_fn, &tc);
        for (size_t d = 0; d < ndoc; d++) total_tok += docs[d].tk.n;
    } else {
        for (size_t d = 0; d < ndoc; d++) {
            tokenize((const uint8_t *)docs[d].txt, docs[d].len, &docs[d].tk);
            total_tok += docs[d].tk.n;
        }
    }
    if (dump == 2) {
        if (stats) fprintf(stderr, "load+tokenize %.1fms | %zu docs, %zu tok (%.2fM tok/s)\n",
                           now_ms() - t0, ndoc, total_tok,
                           total_tok / ((now_ms() - t0) * 1e3));
        for (size_t d = 0; d < ndoc; d++)
            for (size_t t = 0; t < docs[d].tk.n; t++) printf("%d\n", docs[d].tk.id[t]);
        return 0;
    }
    /* Optional CLI exact segment deduplication (--seg-cache): only run unique token sequences! */
    Doc *all_docs = docs;
    size_t all_ndoc = ndoc, all_tok = total_tok;
    size_t *dup_map = NULL;
    size_t dedup_hits = 0;
    if (g_seg_cache && ndoc > 1) {
        size_t cap = 16;
        while (cap < ndoc * 2) cap <<= 1;
        size_t mask = cap - 1;
        size_t *ht = malloc(cap * sizeof *ht);
        uint64_t *hh1 = malloc(ndoc * sizeof *hh1), *hh2 = malloc(ndoc * sizeof *hh2);
        memset(ht, 0xff, cap * sizeof *ht);
        dup_map = malloc(ndoc * sizeof *dup_map);
        Doc *udocs = calloc(ndoc, sizeof *udocs);
        size_t nu = 0, utok = 0;
        for (size_t d = 0; d < ndoc; d++) {
            uint64_t h1, h2;
            seg_hash128(docs[d].tk.id, docs[d].tk.n, &h1, &h2);
            hh1[d] = h1; hh2[d] = h2;
            size_t slot = (size_t)(h1 & mask), found = (size_t)-1;
            while (ht[slot] != (size_t)-1) {
                size_t u = ht[slot];
                if (hh1[u] == h1 && hh2[u] == h2 && udocs[u].tk.n == docs[d].tk.n &&
                    (docs[d].tk.n == 0 || memcmp(udocs[u].tk.id, docs[d].tk.id, docs[d].tk.n * sizeof(int32_t)) == 0)) {
                    found = u; break;
                }
                slot = (slot + 1) & mask;
            }
            if (found != (size_t)-1) {
                dup_map[d] = found;
                dedup_hits++;
            } else {
                ht[slot] = nu;
                hh1[nu] = h1; hh2[nu] = h2;
                udocs[nu] = docs[d];
                dup_map[d] = nu;
                utok += docs[d].tk.n;
                nu++;
            }
        }
        free(ht); free(hh1); free(hh2);
        if (dedup_hits > 0) {
            docs = udocs;
            ndoc = nu;
            total_tok = utok;
        } else {
            free(udocs); free(dup_map); dup_map = NULL;
        }
    }
    /* Optional ANE fast-path PII screener with window-level selective routing (+-256 pad)
     * and overlapped tri-engine streaming (ANE producer || Metal GPU + CPU SME2 consumer). */
    size_t run_ndoc = ndoc, run_tok = total_tok;
    double t1 = now_ms(), t2 = t1;
    int did_stream = 0;
#if defined(PF_ANE)
    int loop_mm_cli = 0;
#if defined(PF_METAL)
    if (want_metal != 0 && want_hetero != 0) loop_mm_cli = (want_metal == 1) ? 2 : 1;
#endif
    if (loop_dir[0] && pf_loop_init(loop_dir, screen_mode ? screen_mode : "strict", g_judge_url, g_judge_model, total_tok >= 1024, loop_mm_cli)) {
        g_pf_loop = 1;
        g_ane = 0;
        g_metal = 0;
        t1 = now_ms();
        run_docs(docs, ndoc, n_ctx);
        t2 = now_ms();
        did_stream = 1;
    }
    AneSlice *sing_sl = NULL;
    Doc *sing_docs = NULL;
    if (g_ane && !g_pf_loop) {
        g_ane = ane_init(model_dir, screen_mode ? screen_mode : "strict", screen_thresh, direct_margin, total_tok >= 1536);
        if (g_ane && total_tok >= 65536 && ndoc >= 32) {
            /* Overlapped Tri-Engine Streaming: ANE thread screens 65k-tok chunks concurrently
             * while Metal GPU + CPU SME2 redact flagged slices as soon as they arrive! */
            did_stream = 1;
            AneStreamQ sq = { PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, docs, ndoc, NULL, NULL, 0 };
            pthread_t ane_th;
            pthread_create(&ane_th, NULL, ane_stream_worker, &sq);
            int engine_ready = 0;
            size_t tot_flag_sl = 0;
            t1 = now_ms();
            for (;;) {
                pthread_mutex_lock(&sq.mu);
                for (;;) {
                    size_t qtok = 0;
                    for (AneChunk *c = sq.head; c; c = c->next) qtok += c->ntok;
                    /* Wait for >=32k flagged tokens (full GPU roofline!) unless ANE is done,
                     * or wake early once to overlap lazy Metal init with ANE screening! */
                    if (sq.done || qtok >= 32768 || (!engine_ready && sq.head != NULL)) break;
                    pthread_cond_wait(&sq.cv, &sq.mu);
                }
                if (!engine_ready && sq.head != NULL && !sq.done) {
                    /* Lazy-init Metal+SME2 now while ANE keeps filling the queue to >=32k tok! */
                    pthread_mutex_unlock(&sq.mu);
                    size_t max_doc_tok = 0;
                    for (size_t dd = 0; dd < ndoc; dd++)
                        if (docs[dd].tk.n > max_doc_tok) max_doc_tok = docs[dd].tk.n;
                    int eff_cap = batch_tok < n_ctx ? n_ctx : batch_tok;
                    int eff_rope = (int)(max_doc_tok < (size_t)n_ctx ? max_doc_tok : (size_t)n_ctx);
                    if (g_metal) {
                        model_load(model_dir, 0);
                        if (g_has_trim) trim_apply();
                        viterbi_init();
                        engine_init(n_ctx, eff_cap, eff_rope);
                        if (!g_metal) {
                            if (q8 < 0 && !exact && !calib && sme2_usable()) g_q8 = 1;
                            weights_prepare(model_dir, exact, 0);
                            engine_init(n_ctx, eff_cap, eff_rope);
                        } else if (sme2_usable() && !exact && !calib && want_hetero != 0) {
                            weights_prepare(model_dir, 0, 0);
                            int cpu_cap = 8192 < n_ctx ? n_ctx : 8192;
                            free(R.rc); free(R.rs); free(R.lp); free(R.pos); free(R.sst); free(R.sen); free(g_bids);
                            buf_alloc(cpu_cap);
                            rope_init(eff_rope);
                            g_bids = malloc((size_t)cpu_cap * 4);
                            g_hetero = 1;
                        }
                    } else {
                        int will_pack = (!exact && sme2_usable()) || g_q8;
                        model_load(model_dir, !will_pack);
                        weights_prepare(model_dir, exact, 0);
                        viterbi_init();
                        engine_init(n_ctx, eff_cap, eff_rope);
                    }
                    engine_ready = 1;
                    t1 = now_ms();
                    continue;
                }
                /* Coalesce all currently queued chunks into one fat batch for peak GPU utilization */
                AneChunk *ch_head = sq.head;
                sq.head = sq.tail = NULL;
                int is_done = sq.done;
                pthread_mutex_unlock(&sq.mu);

                if (ch_head) {
                    size_t nsl = 0;
                    for (AneChunk *c = ch_head; c; c = c->next) nsl += c->nsl;
                    AneSlice *all_sl = malloc(nsl * sizeof *all_sl);
                    Doc *sdocs = calloc(nsl, sizeof *sdocs);
                    size_t pos_k = 0;
                    for (AneChunk *c = ch_head; c; ) {
                        AneChunk *nx = c->next;
                        memcpy(all_sl + pos_k, c->sl, c->nsl * sizeof *all_sl);
                        pos_k += c->nsl;
                        free(c->sl); free(c); c = nx;
                    }
                    for (size_t k = 0; k < nsl; k++) {
                        size_t d = all_sl[k].doc_idx, st = all_sl[k].tok_start, en = all_sl[k].tok_end;
                        sdocs[k].txt = docs[d].txt; sdocs[k].len = docs[d].len;
                        sdocs[k].tk.id = docs[d].tk.id + st;
                        sdocs[k].tk.bs = docs[d].tk.bs + st;
                        sdocs[k].tk.be = docs[d].tk.be + st;
                        sdocs[k].tk.n  = en - st;
                    }
                    if (!engine_ready) {
                        size_t max_doc_tok = 0;
                        for (size_t dd = 0; dd < ndoc; dd++)
                            if (docs[dd].tk.n > max_doc_tok) max_doc_tok = docs[dd].tk.n;
                        int eff_cap = batch_tok < n_ctx ? n_ctx : batch_tok;
                        int eff_rope = (int)(max_doc_tok < (size_t)n_ctx ? max_doc_tok : (size_t)n_ctx);
                        if (g_metal) {
                            model_load(model_dir, 0); /* lazy page-in overlaps with ANE! */
                            if (g_has_trim) trim_apply();
                            viterbi_init();
                            engine_init(n_ctx, eff_cap, eff_rope);
                            if (!g_metal) {
                                weights_prepare(model_dir, exact, 0);
                                engine_init(n_ctx, eff_cap, eff_rope);
                            } else if (sme2_usable() && !exact && !calib && want_hetero != 0) {
                                weights_prepare(model_dir, 0, 0);
                                int cpu_cap = 8192 < n_ctx ? n_ctx : 8192;
                                free(R.rc); free(R.rs); free(R.lp); free(R.pos); free(R.sst); free(R.sen); free(g_bids);
                                buf_alloc(cpu_cap);
                                rope_init(eff_rope);
                                g_bids = malloc((size_t)cpu_cap * 4);
                                g_hetero = 1;
                            }
                        } else {
                            int will_pack = (!exact && sme2_usable()) || g_q8;
                            model_load(model_dir, !will_pack);
                            weights_prepare(model_dir, exact, 0);
                            viterbi_init();
                            engine_init(n_ctx, eff_cap, eff_rope);
                        }
                        engine_ready = 1;
                        t1 = now_ms();
                    }
                    run_docs(sdocs, nsl, n_ctx);
                    merge_slice_lps(docs, all_sl, sdocs, nsl);
                    tot_flag_sl += nsl;
                    free(sdocs); free(all_sl);
                }
                if (is_done) break;
            }
            pthread_join(ane_th, NULL);
            t2 = now_ms();
            run_ndoc = tot_flag_sl;
            pthread_mutex_destroy(&sq.mu);
            pthread_cond_destroy(&sq.cv);
        } else if (g_ane) {
            AneDoc *ad = malloc(ndoc * sizeof *ad);
            for (size_t d = 0; d < ndoc; d++) ad[d] = (AneDoc){ docs[d].tk.id, docs[d].tk.n, &docs[d].lp };
            size_t nsl = 0;
            ane_screen_slices(ad, ndoc, g_slice_pad, &sing_sl, &nsl);
            free(ad);
            run_ndoc = nsl;
            run_tok = 0;
            for (size_t k = 0; k < nsl; k++) run_tok += sing_sl[k].tok_end - sing_sl[k].tok_start;
            if (nsl > 0) {
                sing_docs = calloc(nsl, sizeof *sing_docs);
                for (size_t k = 0; k < nsl; k++) {
                    size_t d = sing_sl[k].doc_idx, st = sing_sl[k].tok_start, en = sing_sl[k].tok_end;
                    sing_docs[k].txt = docs[d].txt; sing_docs[k].len = docs[d].len;
                    sing_docs[k].tk.id = docs[d].tk.id + st;
                    sing_docs[k].tk.bs = docs[d].tk.bs + st;
                    sing_docs[k].tk.be = docs[d].tk.be + st;
                    sing_docs[k].tk.n  = en - st;
                }
            }
        }
    }
#endif
    if (!did_stream && run_ndoc == 0) {
        t1 = t2 = now_ms();
    } else if (!did_stream) {
        Doc *run_list = docs;
#if defined(PF_ANE)
        if (sing_docs) run_list = sing_docs;
#endif
        /* Auto-route short CLI inputs (< 512 tok) to cached CPU SME2 (~58 ms vs GPU cold page-faults)
         * unless --metal was explicitly requested. */
        if (g_metal && want_metal < 0 && run_tok < 512) g_metal = 0;
        int eager = (run_tok >= 16384);
        size_t max_doc_tok = 0;
        for (size_t dd = 0; dd < run_ndoc; dd++)
            if (run_list[dd].tk.n > max_doc_tok) max_doc_tok = run_list[dd].tk.n;
        int eff_cap = batch_tok < n_ctx ? n_ctx : batch_tok;
        if (run_tok < (size_t)eff_cap) eff_cap = (int)(run_tok ? run_tok : 1);
        int eff_rope = (int)(max_doc_tok < (size_t)n_ctx ? max_doc_tok : (size_t)n_ctx);
        if (g_metal) {
            model_load(model_dir, eager);
            if (g_has_trim) trim_apply();
            viterbi_init();
            engine_init(n_ctx, eff_cap, eff_rope);
            if (!g_metal) {
                /* Metal unavailable (e.g. sandbox/older GPU): fall back cleanly to CPU/SME2 */
                if (q8 < 0 && !exact && !calib && sme2_usable()) g_q8 = 1;
                weights_prepare(model_dir, exact, eager);
                engine_init(n_ctx, eff_cap, eff_rope);
            } else if (sme2_usable() && !exact && !calib &&
                       (want_hetero == 1 || (want_hetero < 0 && run_tok >= 32768))) {
                weights_prepare(model_dir, 0, 0);
                int cpu_cap = 8192 < n_ctx ? n_ctx : 8192;
                free(R.rc); free(R.rs); free(R.lp); free(R.pos); free(R.sst); free(R.sen); free(g_bids);
                buf_alloc(cpu_cap);
                rope_init(eff_rope);
                g_bids = malloc((size_t)cpu_cap * 4);
                g_hetero = 1;
            }
        } else {
            int will_pack = (!exact && sme2_usable()) || g_q8;
            model_load(model_dir, eager && !will_pack);
            weights_prepare(model_dir, exact, eager);
            if (calib && !(g_calib = calloc(NL, sizeof *g_calib))) die("out of memory");
            viterbi_init();
            engine_init(n_ctx, eff_cap, eff_rope);
        }
        t1 = now_ms();
        run_docs(run_list, run_ndoc, n_ctx);
        t2 = now_ms();
#if defined(PF_ANE)
        if (sing_docs) {
            merge_slice_lps(docs, sing_sl, sing_docs, run_ndoc);
            free(sing_docs); free(sing_sl);
        }
#endif
    }
    if (calib) calib_write(calib, total_tok);

    if (dump_teacher) {
        dump_teacher_bin(dump_teacher, docs, ndoc, total_tok);
        if (stats) {
            fprintf(stderr, "dump-teacher %s | %zu docs, %zu tok | forward %.0fms (%.1f tok/s)\n",
                    dump_teacher, ndoc, total_tok, t2 - t1,
                    t2 > t1 ? total_tok * 1e3 / (t2 - t1) : 0.0);
        }
        return 0;
    }
    if (dump) {
        for (size_t dd = 0; dd < ndoc; dd++)
            for (size_t t = 0; t < docs[dd].tk.n; t++) {
                printf("%zu %d", t, docs[dd].tk.id[t]);
                for (int c = 0; c < NC; c++) printf(" %.6f", docs[dd].lp[t * NC + c]);
                putchar('\n');
            }
        return 0;
    }
    if (dup_map) {
        for (size_t d = 0; d < all_ndoc; d++) {
            all_docs[d].lp  = docs[dup_map[d]].lp;
            all_docs[d].lab = docs[dup_map[d]].lab;
        }
        free(docs); free(dup_map);
        docs = all_docs; ndoc = all_ndoc; total_tok = all_tok;
    }
    if (vault_cli) {
        for (size_t dd = 0; dd < ndoc; dd++)
            emit_doc_vault_ex(docs[dd].txt, docs[dd].len, &docs[dd].tk, docs[dd].lp, docs[dd].lab, use_argmax);
    } else if (ndoc >= 16) {
        size_t blk = 32, nb = (ndoc + blk - 1) / blk;
        SB *outs = calloc(nb, sizeof *outs);
        ParDecCtx dc = { docs, outs, ndoc, blk, json, use_argmax };
        pfor(nb, par_dec_fn, &dc);
        for (size_t b = 0; b < nb; b++) {
            if (outs[b].n) fwrite(outs[b].p, 1, outs[b].n, stdout);
            free(outs[b].p);
        }
        free(outs);
    } else {
        for (size_t dd = 0; dd < ndoc; dd++)
            emit_doc_ex(docs[dd].txt, docs[dd].len, &docs[dd].tk, docs[dd].lp, docs[dd].lab, json, use_argmax);
    }
    double t3 = now_ms();

    if (stats) {
#if defined(PF_ANE)
        if (g_pf_loop) pf_loop_print_stats();
        if (g_ane) ane_print_stats();
#endif
#if defined(PF_METAL)
        if (g_metal && run_ndoc > 0) {
            metal_print_stats();
            if (g_hetero)
                fprintf(stderr, "hetero cpu (%s%s): norm+qkv %.0fms | attn+router %.0fms | experts %.0fms | head %.0fms\n",
                        g_sme ? "sme2" : "vector", g_q8 ? ", int8 experts" : "", ph_ms[0], ph_ms[1], ph_ms[2], ph_ms[3]);
        } else
#endif
        if (run_ndoc > 0 && !g_pf_loop)
        fprintf(stderr, "phases (%s%s): norm+qkv %.0fms | attn+router %.0fms | experts %.0fms | head %.0fms\n",
                g_sme ? "sme2" : "vector", g_q8 ? ", int8 experts" : "", ph_ms[0], ph_ms[1], ph_ms[2], ph_ms[3]);
        if (dedup_hits > 0)
            fprintf(stderr, "seg-cache: %zu/%zu docs deduplicated (%.1f%% hits)\n",
                    dedup_hits, all_ndoc, 100.0 * dedup_hits / all_ndoc);
        fprintf(stderr,
                "load+tokenize %.0fms | %zu docs, %zu tok, %d batches | forward %.0fms (%.1f tok/s) | decode %.1fms\n",
                t1 - t0, ndoc, total_tok, g_nbatch, t2 - t1,
                total_tok / ((t2 - t1) / 1e3), t3 - t2);
    }
    return 0;
}
