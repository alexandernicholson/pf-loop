/* pf_loop.m — Direct AppleNeuralEngine.framework 3-Tier Conformal pf-Loop Runtime.
 *
 * Zero third-party dependencies. Runs standalone (~250 MB total) with double-buffered
 * Direct _ANEClient IOSurface pipelining + parallel NEON input packing:
 *   - Tier 1 (k=1 ANE Reflex, 0.62 ms B=1 / ~445k tok/s B=16):
 *       Confident clean AND confident PII windows (~70-100%) exit directly in one pass!
 *   - Tier 2 (k=4 ANE Deep Contextualizer, only ~0-30% ambiguous windows):
 *       Full 4-loop contextualization + exact learned 33x33 CRF + <0.01ms SpanDecisionRefiner
 *   - Tier 3 (Optional --judge-url Decision API):
 *       Adjudicates strictly non-singleton conformal sets |C_2(s)| >= 2 via POST /v1/decisions
 */
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <objc/message.h>
#include "pf_loop.h"
#include "pf_sdet.h"
#if defined(PF_METAL)
#include "pf_loop_metal.h"
#include "pf_loop_nano_metal.h"
#endif
#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <sys/time.h>
#include <dispatch/dispatch.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define LOOP_W          256
#define LOOP_GAP        5
#define LOOP_STRIDE     224
#define LOOP_MAX_C      512
#define LOOP_DMEM_ENG   64
#define LOOP_DMEM_TOT   72
#define LOOP_NC         33
#define LOOP_NOUT       35
#define LOOP_QOS        0x21u

#define FP16_ZERO       0x0000u
#define FP16_ONE        0x3C00u
#define FP16_NEG1E4     0xF0E2u

#define ENG_BOS         0u
#define ENG_EOS         1u
#define ENG_PAD         2u
#define ENG_BOS_BYTE    0x11111111u
#define ENG_EOS_BYTE    0x22222222u
#define ENG_M1          0x9E3779B97F4A7C15ULL
#define ENG_M2          0xBF58476D1CE4E5B9ULL
#define ENG_M3          0x94D049BB133111EBULL
#define ENG_SEED_BP     0xC6A4A7935BD1E995ULL
#define ENG_SEED_SH     0x9E3779B185EBCA87ULL
#define ENG_INV_SQRT8   0.3535533905932738f

static const uint64_t LOOP_ENG_SEEDS[6] = {
    0x243F6A8885A308D3ULL,
    0x13198A2E03707344ULL,
    0xA4093822299F31D0ULL,
    0x082EFA98EC4E6C89ULL,
    0x452821E638D01377ULL,
    0xBE5466CF34E90C6CULL,
};

static const char *const LOOP_CATS[8] = {
    "account_number", "private_address", "private_date", "private_email",
    "private_person", "private_phone", "private_url", "secret"
};

typedef struct __attribute__((packed)) {
    uint16_t scale_f16;
    int8_t   q[64];
} LoopEngramRowQ8;

_Static_assert(sizeof(LoopEngramRowQ8) == 66, "LoopEngramRowQ8 must be 66 bytes");

typedef struct {
    size_t width, height, channels, batches;
    size_t row_stride, plane_stride, batch_stride, bytes;
} LoopSurfLayout;

typedef struct {
    id request;
    IOSurfaceRef s_x, s_em, s_vm, s_am, s_out35, s_hread;
    uint8_t *p_x, *p_em, *p_vm, *p_am, *p_out35, *p_hread;
} LoopAneBuf;

typedef struct {
    id in_mem_model;
    id loaded_model;
    LoopSurfLayout l_x, l_em, l_vm, l_am, l_out35, l_hread;
    LoopAneBuf bufs[2];
    int nbuf;
    int B;
    int W;
} LoopAneSlot;

typedef struct {
    int in_d;
    int hid;
    float *w0, *b0;
    float *w1, *b1;
    float *wn, *bn;
    float *wc, *bc;
    float *raw_buf;
} LoopSpanRefiner;

typedef struct {
    float k1_clean_max_pii;
    float k1_exit_thr;     /* strict=0.80, fast=0.50, turbo=0.00 */
    float keep_thr;
    float recat_thr;
    float t3_p_lo;
    float t3_p_hi;
    float t3_cat_thr;
} LoopConfCfg;

#if defined(PF_METAL)
typedef struct {
    int32_t *ids, *seg;
    uint8_t *vm, *status;
    float   *sdet, *o35, *hr;
    int      cap;
    int      has_hr;
} MetalStageBuf;
#endif

static struct {
    int ready;
    int fw_ok;
    id client;
    char dir[1024];
    char mode_name[16];
    char judge_url[512];
    char judge_model[128];
    int vocab;
    int c_dim;
    uint64_t eng_mask;
    size_t emb_bytes, engram_bytes;
    const uint16_t *emb;
    const LoopEngramRowQ8 *engram;
    const uint32_t *canon, *pref3, *suff3, *shape;
    float crf_trans[LOOP_NC * LOOP_NC];
    float crf_start[LOOP_NC];
    float crf_end[LOOP_NC];
    LoopSpanRefiner refiner;
    LoopConfCfg cfg;
    int is_nano;           /* 1 for 2026 SRAM-resident pf-Loop-Nano / pf-Loop-Pico (PFNC) */
    int has_refiner;       /* 1 if span_refiner.bin is present */
    int t1_loops;          /* 0 or 1 for Nano/Pico; always 1 for legacy pf-Loop */
    int t2_loops;          /* 0 (ultra/turbo), 2 (fast: k0/k1->k2), or 4 (strict: k1->k4) */
    int metal_mode;        /* 0=ANE-only (~5W), 1=Auto Hetero ANE+Metal, 2=Metal-preferred */
    int metal_ready;
#if defined(PF_METAL)
    MetalStageBuf mstage;
#endif
    LoopAneSlot k1_w64_b1, k1_w128_b1;
    LoopAneSlot k1_b1, k1_b4;
    LoopAneSlot t2_b1, t2_b4;
    /* Stats */
    size_t total_docs, total_tok, win_k1_clean, win_k1_pii, win_t2_run, t3_spans;
    size_t win_ane, win_metal;
    double total_ms, ane_ms, metal_ms, prep_ms, t3_ms, load_ms;
} LG;

static double loop_now_ms(void) {
    struct timeval tv; gettimeofday(&tv, NULL);
    return tv.tv_sec * 1e3 + tv.tv_usec * 1e-3;
}

static inline float lp_f16_to_f32(uint16_t h) {
#if defined(__aarch64__)
    __fp16 v; memcpy(&v, &h, 2);
    return (float)v;
#else
    uint32_t s = ((uint32_t)h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t out = (e == 0) ? s : (e == 31 ? (s | 0x7F800000u | (m << 13)) : (s | ((e + 112u) << 23) | (m << 13)));
    float f; memcpy(&f, &out, 4);
    return f;
#endif
}

static inline uint16_t lp_f32_to_f16(float f) {
#if defined(__aarch64__)
    __fp16 v = (__fp16)f;
    uint16_t h; memcpy(&h, &v, 2);
    return h;
#else
    uint32_t x; memcpy(&x, &f, 4);
    uint16_t s = (uint16_t)((x >> 16) & 0x8000u);
    int32_t e = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) return s;
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    return (uint16_t)(s | ((uint16_t)e << 10) | (uint16_t)(m >> 13));
#endif
}

static inline float lp_sigmoid(float x) {
    if (x >= 0.0f) { float e = expf(-x); return 1.0f / (1.0f + e); }
    float e = expf(x); return e / (1.0f + e);
}

static inline float lp_silu(float x) { return x * lp_sigmoid(x); }

static inline uint32_t lp_mix2(uint64_t seed, uint32_t a, uint32_t b, uint64_t mask) {
    uint64_t h = seed ^ ((uint64_t)a * ENG_M1) ^ ((uint64_t)b * ENG_M2);
    h = (h ^ (h >> 30)) * ENG_M3;
    return (uint32_t)((h ^ (h >> 31)) & mask);
}

static inline uint32_t lp_mix3(uint64_t seed, uint32_t a, uint32_t b, uint32_t c, uint64_t mask) {
    uint64_t h = seed ^ ((uint64_t)a * ENG_M1) ^ ((uint64_t)b * ENG_M2) ^ ((uint64_t)c * ENG_M3);
    h = (h ^ (h >> 30)) * ENG_M2;
    return (uint32_t)((h ^ (h >> 31)) & mask);
}

static int lp_parse_json_float(const char *s, const char *key, float *out) {
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(s, pat);
    if (!p) return 0;
    p = strchr(p + strlen(pat), ':');
    if (!p) return 0;
    *out = (float)strtod(p + 1, NULL);
    return 1;
}

static LoopSurfLayout lp_read_layout(NSDictionary *d) {
    LoopSurfLayout L;
    L.width        = [d[@"Width"] unsignedLongValue];
    L.height       = [d[@"Height"] unsignedLongValue];
    L.channels     = [d[@"Channels"] unsignedLongValue];
    L.batches      = [d[@"Batches"] unsignedLongValue];
    L.row_stride   = [d[@"RowStride"] unsignedLongValue];
    L.plane_stride = [d[@"PlaneStride"] unsignedLongValue];
    L.batch_stride = [d[@"BatchStride"] unsignedLongValue];
    size_t dep     = [d[@"Depth"] unsignedLongValue];
    size_t n1 = L.plane_stride * (L.channels ? L.channels : 1);
    size_t n2 = L.row_stride * (L.height ? L.height : 1) * (L.channels ? L.channels : 1);
    size_t n3 = L.batch_stride * (L.batches ? L.batches : 1) * (dep ? dep : 1);
    size_t n = n1 > n2 ? n1 : n2;
    if (n3 > n) n = n3;
    L.bytes = n;
    return L;
}

static IOSurfaceRef lp_make_surface(size_t bytes) {
    if (bytes < 4096) bytes = 4096;
    NSDictionary *props = @{
        @"IOSurfaceWidth": @(bytes),
        @"IOSurfaceHeight": @1,
        @"IOSurfaceBytesPerElement": @1,
        @"IOSurfaceBytesPerRow": @(bytes),
    };
    IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef)props);
    if (s) {
        IOSurfaceLock(s, 0, NULL);
        memset(IOSurfaceGetBaseAddress(s), 0, IOSurfaceGetAllocSize(s));
        IOSurfaceUnlock(s, 0, NULL);
    }
    return s;
}

static int lp_load_framework(void) {
    if (LG.fw_ok) return 1;
    void *h = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine",
                     RTLD_NOW | RTLD_GLOBAL);
    if (!h) return 0;
    if (!NSClassFromString(@"_ANEClient") || !NSClassFromString(@"_ANEInMemoryModel") ||
        !NSClassFromString(@"_ANEInMemoryModelDescriptor") || !NSClassFromString(@"_ANERequest") ||
        !NSClassFromString(@"_ANEIOSurfaceObject")) return 0;
    LG.client = ((id(*)(id, SEL))objc_msgSend)(NSClassFromString(@"_ANEClient"), sel_registerName("sharedConnection"));
    if (!LG.client) return 0;
    LG.fw_ok = 1;
    return 1;
}

static void lp_unload_slot(LoopAneSlot *sl) {
    if (!sl->in_mem_model) return;
    @autoreleasepool {
        NSError *err = nil;
        if (sl->loaded_model && LG.client) {
            ((BOOL(*)(id, SEL, id, id, id, id, NSError **))objc_msgSend)(
                LG.client, sel_registerName("sessionHintWithModel:hint:options:report:error:"),
                sl->loaded_model, @"ANEHintClientSessionStop", @{}, nil, &err);
            for (int k = 0; k < sl->nbuf; k++) {
                if (sl->bufs[k].request)
                    ((void(*)(id, SEL, id, id))objc_msgSend)(
                        LG.client, sel_registerName("unmapIOSurfacesWithModel:request:"),
                        sl->loaded_model, sl->bufs[k].request);
            }
        }
        ((BOOL(*)(id, SEL, unsigned int, NSError **))objc_msgSend)(
            sl->in_mem_model, sel_registerName("unloadWithQoS:error:"), LOOP_QOS, &err);
        for (int k = 0; k < 2; k++) {
            sl->bufs[k].request = nil;
            IOSurfaceRef *sfs[] = {&sl->bufs[k].s_x, &sl->bufs[k].s_em, &sl->bufs[k].s_vm,
                                   &sl->bufs[k].s_am, &sl->bufs[k].s_out35, &sl->bufs[k].s_hread};
            for (size_t i = 0; i < sizeof(sfs)/sizeof(sfs[0]); i++) {
                if (*sfs[i]) { CFRelease(*sfs[i]); *sfs[i] = NULL; }
            }
            sl->bufs[k].p_x = sl->bufs[k].p_em = sl->bufs[k].p_vm = NULL;
            sl->bufs[k].p_am = sl->bufs[k].p_out35 = sl->bufs[k].p_hread = NULL;
        }
        memset(&sl->l_am, 0, sizeof(sl->l_am));
        sl->nbuf = 0;
        sl->loaded_model = nil;
        sl->in_mem_model = nil;
    }
}

static void lp_cleanup(void) {
    lp_unload_slot(&LG.k1_w64_b1); lp_unload_slot(&LG.k1_w128_b1);
    lp_unload_slot(&LG.k1_b1); lp_unload_slot(&LG.k1_b4);
    lp_unload_slot(&LG.t2_b1); lp_unload_slot(&LG.t2_b4);
}

static int lp_load_slot(LoopAneSlot *sl, const char *mlmodelc_dir, int B) {
    if (sl->in_mem_model) return 1;
    if (!lp_load_framework()) return 0;
    double t0 = loop_now_ms();
    @autoreleasepool {
        NSString *dir = [NSString stringWithUTF8String:mlmodelc_dir];
        NSData *milData = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"model.mil"]];
        NSData *wData   = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"weights/weight.bin"]];
        if (!milData || !wData) return 0;

        NSDictionary *weights = @{@"@model_path/weights/weight.bin": @{@"offset": @0, @"data": wData}};
        Class cDesc = NSClassFromString(@"_ANEInMemoryModelDescriptor");
        Class cMod  = NSClassFromString(@"_ANEInMemoryModel");
        Class cReq  = NSClassFromString(@"_ANERequest");
        Class cSurf = NSClassFromString(@"_ANEIOSurfaceObject");

        id desc = ((id(*)(id, SEL, id, id, id))objc_msgSend)(
            cDesc, sel_registerName("modelWithMILText:weights:optionsPlist:"), milData, weights, nil);
        if (!desc) return 0;
        id model = ((id(*)(id, SEL, id))objc_msgSend)(
            cMod, sel_registerName("inMemoryModelWithDescriptor:"), desc);
        if (!model) return 0;

        NSError *err = nil;
        BOOL cached = ((BOOL(*)(id, SEL))objc_msgSend)(model, sel_registerName("compiledModelExists"));
        BOOL loaded_ok = NO;
        if (cached) {
            loaded_ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
                model, sel_registerName("loadWithQoS:options:error:"), LOOP_QOS, @{}, &err);
        }
        if (!loaded_ok) {
            NSString *hexId = ((id(*)(id, SEL))objc_msgSend)(model, sel_registerName("hexStringIdentifier"));
            if (!hexId || hexId.length == 0) return 0;
            NSString *tmpDir = [NSTemporaryDirectory() stringByAppendingPathComponent:hexId];
            NSFileManager *fm = [NSFileManager defaultManager];
            [fm createDirectoryAtPath:[tmpDir stringByAppendingPathComponent:@"weights"]
          withIntermediateDirectories:YES attributes:nil error:nil];
            [milData writeToFile:[tmpDir stringByAppendingPathComponent:@"model.mil"] atomically:YES];
            [wData writeToFile:[tmpDir stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];
            err = nil;
            BOOL comp = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
                model, sel_registerName("compileWithQoS:options:error:"), LOOP_QOS, @{}, &err);
            [fm removeItemAtPath:tmpDir error:nil];
            if (!comp) return 0;
            err = nil;
            loaded_ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
                model, sel_registerName("loadWithQoS:options:error:"), LOOP_QOS, @{}, &err);
            if (!loaded_ok) return 0;
        }

        id loaded = ((id(*)(id, SEL))objc_msgSend)(model, sel_registerName("model"));
        if (!loaded) return 0;
        NSDictionary *attrs = ((id(*)(id, SEL))objc_msgSend)(loaded, sel_registerName("modelAttributes"));
        NSArray *nets = attrs[@"NetworkStatusList"];
        if (!nets || nets.count == 0) return 0;
        NSDictionary *net0 = nets[0];
        NSArray *inList  = net0[@"LiveInputList"];
        NSArray *outList = net0[@"LiveOutputList"];
        if (!inList || !outList || (inList.count != 3 && inList.count != 4) || outList.count == 0) {
            ((BOOL(*)(id, SEL, unsigned int, NSError **))objc_msgSend)(
                model, sel_registerName("unloadWithQoS:error:"), LOOP_QOS, &err);
            return 0;
        }

        for (int k = 0; k < 2; k++) {
            sl->bufs[k].request = nil;
            sl->bufs[k].s_x = sl->bufs[k].s_em = sl->bufs[k].s_vm = NULL;
            sl->bufs[k].s_am = sl->bufs[k].s_out35 = sl->bufs[k].s_hread = NULL;
            sl->bufs[k].p_x = sl->bufs[k].p_em = sl->bufs[k].p_vm = NULL;
            sl->bufs[k].p_am = sl->bufs[k].p_out35 = sl->bufs[k].p_hread = NULL;
        }
        memset(&sl->l_x, 0, sizeof(sl->l_x));
        memset(&sl->l_em, 0, sizeof(sl->l_em));
        memset(&sl->l_vm, 0, sizeof(sl->l_vm));
        memset(&sl->l_am, 0, sizeof(sl->l_am));
        memset(&sl->l_out35, 0, sizeof(sl->l_out35));
        memset(&sl->l_hread, 0, sizeof(sl->l_hread));

        int nbuf = (B > 1) ? 2 : 1;
        for (int k = 0; k < nbuf; k++) {
            LoopAneBuf *ab = &sl->bufs[k];
            NSMutableArray *inObjs = [NSMutableArray arrayWithCapacity:inList.count];
            NSMutableArray *inIdx  = [NSMutableArray arrayWithCapacity:inList.count];
            for (NSUInteger i = 0; i < inList.count; i++) {
                NSDictionary *e = inList[i];
                NSString *nm = e[@"Name"];
                LoopSurfLayout L = lp_read_layout(e);
                IOSurfaceRef s = lp_make_surface(L.bytes);
                if (!s) goto fail;
                uint8_t *ptr = (uint8_t *)IOSurfaceGetBaseAddress(s);
                if ([nm isEqualToString:@"x"])           { ab->s_x  = s; sl->l_x  = L; ab->p_x  = ptr; }
                else if ([nm isEqualToString:@"e_mem"])  { ab->s_em = s; sl->l_em = L; ab->p_em = ptr; }
                else if ([nm isEqualToString:@"vmask"])  { ab->s_vm = s; sl->l_vm = L; ab->p_vm = ptr; }
                else if ([nm isEqualToString:@"amask"])  { ab->s_am = s; sl->l_am = L; ab->p_am = ptr; }
                else { CFRelease(s); goto fail; }
                [inObjs addObject:((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(cSurf, sel_registerName("objectWithIOSurface:"), s)];
                [inIdx addObject:@(i)];
            }

            NSMutableArray *outObjs = [NSMutableArray arrayWithCapacity:outList.count];
            NSMutableArray *outIdx  = [NSMutableArray arrayWithCapacity:outList.count];
            for (NSUInteger i = 0; i < outList.count; i++) {
                NSDictionary *e = outList[i];
                NSString *nm = e[@"Name"];
                LoopSurfLayout L = lp_read_layout(e);
                IOSurfaceRef s = lp_make_surface(L.bytes);
                if (!s) goto fail;
                uint8_t *ptr = (uint8_t *)IOSurfaceGetBaseAddress(s);
                if ([nm hasPrefix:@"out35"])       { ab->s_out35 = s; sl->l_out35 = L; ab->p_out35 = ptr; }
                else if ([nm hasPrefix:@"h_read"]) { ab->s_hread = s; sl->l_hread = L; ab->p_hread = ptr; }
                else { CFRelease(s); goto fail; }
                [outObjs addObject:((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(cSurf, sel_registerName("objectWithIOSurface:"), s)];
                [outIdx addObject:@(i)];
            }

            if (!ab->s_x || !ab->s_em || !ab->s_vm || !ab->s_out35 || sl->l_x.width == 0 || sl->l_x.width > LOOP_W) goto fail;

            id req = ((id(*)(id, SEL, id, id, id, id, id, id, id, id))objc_msgSend)(
                cReq, sel_registerName("requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:sharedEvents:"),
                inObjs, inIdx, outObjs, outIdx, nil, nil, @0, nil);
            if (!req) goto fail;
            err = nil;
            BOOL mapped = ((BOOL(*)(id, SEL, id, id, BOOL, NSError **))objc_msgSend)(
                LG.client, sel_registerName("mapIOSurfacesWithModel:request:cacheInference:error:"),
                loaded, req, YES, &err);
            if (!mapped) goto fail;
            ab->request = req;
        }
        ((BOOL(*)(id, SEL, id, id, id, id, NSError **))objc_msgSend)(
            LG.client, sel_registerName("sessionHintWithModel:hint:options:report:error:"),
            loaded, @"ANEHintClientSessionStart", @{}, nil, &err);

        sl->in_mem_model = model;
        sl->loaded_model = loaded;
        sl->nbuf = nbuf;
        sl->B = B;
        sl->W = (int)sl->l_x.width;
        LG.load_ms += loop_now_ms() - t0;
        return 1;

    fail:
        sl->in_mem_model = model;
        sl->loaded_model = loaded;
        sl->nbuf = nbuf;
        lp_unload_slot(sl);
        return 0;
    }
}

static int lp_eval_buf(LoopAneSlot *sl, int bi) {
    static SEL s_eval = NULL;
    static NSDictionary *s_empty = nil;
    if (!s_eval) {
        s_eval = sel_registerName("doEvaluateDirectWithModel:options:request:qos:error:");
        s_empty = @{};
    }
    double t0 = loop_now_ms();
    NSError *err = nil;
    BOOL ok = ((BOOL(*)(id, SEL, id, id, id, unsigned int, NSError **))objc_msgSend)(
        LG.client, s_eval,
        sl->loaded_model, s_empty, sl->bufs[bi].request, LOOP_QOS, &err);
    LG.ane_ms += loop_now_ms() - t0;
    return ok ? 1 : 0;
}

static void *lp_mmap_exact(const char *path, size_t want_bytes) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat sb;
    if (fstat(fd, &sb) != 0 || (size_t)sb.st_size != want_bytes) { close(fd); return NULL; }
    void *m = mmap(NULL, want_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) return NULL;
    madvise(m, want_bytes, MADV_WILLNEED);
    return m;
}

static int lp_load_crf(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    char magic[4]; uint32_t nc = 0;
    int ok = (fread(magic, 1, 4, f) == 4 && memcmp(magic, "PFCF", 4) == 0 &&
              fread(&nc, 4, 1, f) == 1 && nc == LOOP_NC &&
              fread(LG.crf_trans, sizeof(float), LOOP_NC * LOOP_NC, f) == LOOP_NC * LOOP_NC &&
              fread(LG.crf_start, sizeof(float), LOOP_NC, f) == LOOP_NC &&
              fread(LG.crf_end,   sizeof(float), LOOP_NC, f) == LOOP_NC);
    fclose(f);
    return ok;
}

static int lp_load_refiner(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    char magic[4]; uint32_t in_d = 0, hid = 0;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "PFSF", 4) != 0 ||
        fread(&in_d, 4, 1, f) != 1 || fread(&hid, 4, 1, f) != 1) {
        fclose(f); return 0;
    }
    if (in_d != (uint32_t)(3 * LG.c_dim + PF_SDET_CH) || hid == 0 || hid > 256) {
        fprintf(stderr, "pf_loop: invalid refiner dims in_d=%u (want %d) hid=%u (max 256)\n",
                in_d, 3 * LG.c_dim + PF_SDET_CH, hid);
        fclose(f); return 0;
    }
    size_t n_tot = (size_t)hid * in_d + hid + (size_t)hid * hid + hid + hid + 1 + 8 * (size_t)hid + 8;
    float *buf = (float *)malloc(n_tot * sizeof(float));
    if (!buf || fread(buf, sizeof(float), n_tot, f) != n_tot) {
        free(buf); fclose(f); return 0;
    }
    fclose(f);
    LG.refiner.in_d = (int)in_d;
    LG.refiner.hid  = (int)hid;
    LG.refiner.raw_buf = buf;
    float *p = buf;
    LG.refiner.w0 = p; p += (size_t)hid * in_d;
    LG.refiner.b0 = p; p += hid;
    LG.refiner.w1 = p; p += (size_t)hid * hid;
    LG.refiner.b1 = p; p += hid;
    LG.refiner.wn = p; p += hid;
    LG.refiner.bn = p; p += 1;
    LG.refiner.wc = p; p += 8 * (size_t)hid;
    LG.refiner.bc = p;
    return 1;
}

int pf_loop_init(const char *model_dir, const char *mode,
                 const char *judge_url, const char *judge_model,
                 int preload_b4, int metal_mode) {
    if (LG.ready) return 1;
    char jpath[1200];
    FILE *jf = NULL;
    LG.is_nano = 0;
    snprintf(jpath, sizeof jpath, "%s/pf_loop.json", model_dir);
    jf = fopen(jpath, "rb");
    if (!jf) {
        snprintf(jpath, sizeof jpath, "%s/pf_loop_v2.json", model_dir);
        jf = fopen(jpath, "rb");
        if (jf) LG.is_nano = 1;
    }
    if (!jf) {
        snprintf(jpath, sizeof jpath, "%s/pf_loop_nano.json", model_dir);
        jf = fopen(jpath, "rb");
        if (jf) LG.is_nano = 1;
    }
    if (!jf) {
        snprintf(jpath, sizeof jpath, "%s/pf_loop_pico.json", model_dir);
        jf = fopen(jpath, "rb");
        if (jf) LG.is_nano = 1;
    }
    if (!jf) return 0;
    char jbuf[4096];
    size_t jn = fread(jbuf, 1, sizeof(jbuf) - 1, jf);
    fclose(jf);
    jbuf[jn] = 0;

    float vocab_f = 200064.0f, c_f = 384.0f, eslots_f = 1048576.0f, maxl_f = 4.0f;
    lp_parse_json_float(jbuf, "vocab", &vocab_f);
    lp_parse_json_float(jbuf, "c_dim", &c_f);
    lp_parse_json_float(jbuf, "engram_slots", &eslots_f);
    lp_parse_json_float(jbuf, "max_loops", &maxl_f);
    int max_loops_cfg = (maxl_f >= 1.0f && maxl_f <= 8.0f) ? (int)maxl_f : 4;
    LG.vocab = (int)vocab_f;
    LG.c_dim = (int)c_f;
    size_t eslots = (size_t)eslots_f;
    if (LG.c_dim <= 0 || LG.c_dim > LOOP_MAX_C || eslots == 0 || (eslots & (eslots - 1)) != 0) return 0;
    LG.eng_mask = (uint64_t)(eslots - 1);

    snprintf(LG.mode_name, sizeof LG.mode_name, "%s", (mode && *mode) ? mode : "strict");
    LG.cfg.k1_clean_max_pii = 0.12f;
    LG.cfg.k1_exit_thr      = 0.80f;
    LG.cfg.keep_thr         = 0.15f;
    LG.cfg.recat_thr        = 0.75f;
    LG.cfg.t3_p_lo          = 0.20f;
    LG.cfg.t3_p_hi          = 0.75f;
    LG.cfg.t3_cat_thr       = 0.70f;
    lp_parse_json_float(jbuf, "k1_clean_max_pii", &LG.cfg.k1_clean_max_pii);
    lp_parse_json_float(jbuf, "k1_exit_thr",      &LG.cfg.k1_exit_thr);
    lp_parse_json_float(jbuf, "keep_thr",         &LG.cfg.keep_thr);
    lp_parse_json_float(jbuf, "recat_thr",        &LG.cfg.recat_thr);
    lp_parse_json_float(jbuf, "t3_p_lo",          &LG.cfg.t3_p_lo);
    lp_parse_json_float(jbuf, "t3_p_hi",          &LG.cfg.t3_p_hi);
    lp_parse_json_float(jbuf, "t3_cat_thr",       &LG.cfg.t3_cat_thr);

    LG.t1_loops = 1;
    if (LG.is_nano) {
        if (strcmp(LG.mode_name, "ultra") == 0) {
            LG.t1_loops = 0; LG.t2_loops = 0; LG.cfg.k1_exit_thr = 0.00f;
        } else if (strcmp(LG.mode_name, "turbo") == 0) {
            LG.t1_loops = 1; LG.t2_loops = 0; LG.cfg.k1_exit_thr = 0.00f;
        } else if (strcmp(LG.mode_name, "k2") == 0) {
            LG.t1_loops = 2; LG.t2_loops = 0; LG.cfg.k1_exit_thr = 0.00f;
        } else if (strcmp(LG.mode_name, "k4") == 0) {
            LG.t1_loops = 4; LG.t2_loops = 0; LG.cfg.k1_exit_thr = 0.00f;
        } else if (strcmp(LG.mode_name, "k8") == 0) {
            LG.t1_loops = 8; LG.t2_loops = 0; LG.cfg.k1_exit_thr = 0.00f;
        } else if (strcmp(LG.mode_name, "deep") == 0) {
            LG.t1_loops = 1; LG.t2_loops = 8;
            LG.cfg.k1_clean_max_pii = 0.02f; LG.cfg.k1_exit_thr = 0.96f;
            lp_parse_json_float(jbuf, "k1_clean_max_pii_deep", &LG.cfg.k1_clean_max_pii);
            lp_parse_json_float(jbuf, "k1_pii_min_exit_deep",  &LG.cfg.k1_exit_thr);
        } else if (strcmp(LG.mode_name, "fast") == 0) {
            LG.t1_loops = 0; LG.t2_loops = 2;
            LG.cfg.k1_clean_max_pii = 0.08f; LG.cfg.k1_exit_thr = 0.72f;
            lp_parse_json_float(jbuf, "k1_clean_max_pii_fast", &LG.cfg.k1_clean_max_pii);
            lp_parse_json_float(jbuf, "k1_pii_min_exit_fast",  &LG.cfg.k1_exit_thr);
        } else {
            LG.t1_loops = 1; LG.t2_loops = 4;
            LG.cfg.k1_clean_max_pii = 0.02f; LG.cfg.k1_exit_thr = 0.95f;
            lp_parse_json_float(jbuf, "k1_clean_max_pii_strict", &LG.cfg.k1_clean_max_pii);
            lp_parse_json_float(jbuf, "k1_pii_min_exit_strict",  &LG.cfg.k1_exit_thr);
        }
        if (LG.t1_loops > max_loops_cfg) LG.t1_loops = max_loops_cfg;
        if (LG.t2_loops > max_loops_cfg) LG.t2_loops = max_loops_cfg;
    } else if (strcmp(LG.mode_name, "turbo") == 0) {
        LG.cfg.k1_exit_thr = 0.00f;
        LG.t2_loops = 0;
        lp_parse_json_float(jbuf, "k1_pii_min_exit_turbo", &LG.cfg.k1_exit_thr);
    } else if (strcmp(LG.mode_name, "fast") == 0) {
        LG.cfg.k1_exit_thr = 0.50f;
        LG.t2_loops = 2;
        lp_parse_json_float(jbuf, "k1_pii_min_exit_fast", &LG.cfg.k1_exit_thr);
    } else if (strcmp(LG.mode_name, "ultra") == 0) {
        LG.cfg.k1_exit_thr = 1.01f; /* force k=4 on all non-clean windows */
        LG.t2_loops = 4;
    } else {
        LG.cfg.k1_exit_thr = 0.80f;
        LG.t2_loops = 4;
        lp_parse_json_float(jbuf, "k1_pii_min_exit_strict", &LG.cfg.k1_exit_thr);
    }

    snprintf(LG.dir, sizeof LG.dir, "%s", model_dir);
    if (judge_url && *judge_url) snprintf(LG.judge_url, sizeof LG.judge_url, "%s", judge_url);
    snprintf(LG.judge_model, sizeof LG.judge_model, "%s",
             (judge_model && *judge_model) ? judge_model : "nemotron-3.5-decision-8b");

    char p[1200];
    LG.emb_bytes = (size_t)LG.vocab * (size_t)LG.c_dim * 2;
    LG.engram_bytes = eslots * sizeof(LoopEngramRowQ8);
    snprintf(p, sizeof p, "%s/emb.f16", model_dir);
    LG.emb = (const uint16_t *)lp_mmap_exact(p, LG.emb_bytes);
    snprintf(p, sizeof p, "%s/engram.q8", model_dir);
    LG.engram = (const LoopEngramRowQ8 *)lp_mmap_exact(p, LG.engram_bytes);
    snprintf(p, sizeof p, "%s/canon.u32", model_dir);
    LG.canon = (const uint32_t *)lp_mmap_exact(p, (size_t)LG.vocab * 4);
    snprintf(p, sizeof p, "%s/pref3.u32", model_dir);
    LG.pref3 = (const uint32_t *)lp_mmap_exact(p, (size_t)LG.vocab * 4);
    snprintf(p, sizeof p, "%s/suff3.u32", model_dir);
    LG.suff3 = (const uint32_t *)lp_mmap_exact(p, (size_t)LG.vocab * 4);
    snprintf(p, sizeof p, "%s/shape.u32", model_dir);
    LG.shape = (const uint32_t *)lp_mmap_exact(p, (size_t)LG.vocab * 4);
    if (!LG.emb || !LG.engram || !LG.canon || !LG.pref3 || !LG.suff3 || !LG.shape) return 0;

    snprintf(p, sizeof p, "%s/crf33.bin", model_dir);
    if (!lp_load_crf(p)) return 0;
    snprintf(p, sizeof p, "%s/span_refiner.bin", model_dir);
    LG.has_refiner = lp_load_refiner(p);
    if (!LG.is_nano && !LG.has_refiner) return 0;

    LG.metal_mode = metal_mode;
    if (LG.is_nano) {
#if defined(PF_METAL)
        if (LG.metal_mode > 0) {
            LG.metal_ready = pf_loop_nano_metal_init(LG.dir, LG.vocab,
                                                     LG.emb, LG.emb_bytes, LG.engram, LG.engram_bytes,
                                                     LG.canon, LG.pref3, LG.suff3, LG.shape, LG.eng_mask);
        }
#endif
        /* Optional Direct-ANE k=0 plans (ONLY for k=0 ultra single-doc or metal_mode==0 ultra!) */
        if (!LG.metal_ready && (LG.t1_loops > 0 || LG.t2_loops > 0)) {
            fprintf(stderr, "pf_loop: Metal is required for pf-Loop-2/Nano mode '%s' (k=%d/%d); use --screen-mode ultra for ANE-only k=0.\n",
                    LG.mode_name, LG.t1_loops, LG.t2_loops);
            return 0;
        }
        if ((LG.t1_loops == 0 && LG.t2_loops == 0) || !LG.metal_ready) {
            static const char *k0_pfxs[3] = {"pf_loop_v2_k0", "pf_loop_nano_k0", "pf_loop_pico_k0"};
            for (int kp = 0; kp < 3 && !LG.k1_b1.in_mem_model; kp++) {
                snprintf(p, sizeof p, "%s/%s_w256_b1.mlmodelc", model_dir, k0_pfxs[kp]);
                if (lp_load_slot(&LG.k1_b1, p, 1)) {
                    snprintf(p, sizeof p, "%s/%s_w64_b1.mlmodelc", model_dir, k0_pfxs[kp]);
                    lp_load_slot(&LG.k1_w64_b1, p, 1);
                    snprintf(p, sizeof p, "%s/%s_w128_b1.mlmodelc", model_dir, k0_pfxs[kp]);
                    lp_load_slot(&LG.k1_w128_b1, p, 1);
                    if (preload_b4) {
                        snprintf(p, sizeof p, "%s/%s_w256_b16.mlmodelc", model_dir, k0_pfxs[kp]);
                        lp_load_slot(&LG.k1_b4, p, 16);
                    }
                }
            }
        }
        if (!LG.metal_ready && !LG.k1_b1.in_mem_model) return 0;
        atexit(lp_cleanup);
        LG.ready = 1;
        return 1;
    }
    snprintf(p, sizeof p, "%s/pf_loop_k1_b1.mlmodelc", model_dir);
    if (!lp_load_slot(&LG.k1_b1, p, 1)) return 0;
    /* Optional sub-ms W=64 / W=128 single-doc ANE fast paths */
    snprintf(p, sizeof p, "%s/pf_loop_k1_w64_b1.mlmodelc", model_dir);
    lp_load_slot(&LG.k1_w64_b1, p, 1);
    snprintf(p, sizeof p, "%s/pf_loop_k1_w128_b1.mlmodelc", model_dir);
    lp_load_slot(&LG.k1_w128_b1, p, 1);

    if (LG.t2_loops > 0) {
        snprintf(p, sizeof p, "%s/pf_loop_k%d_b1.mlmodelc", model_dir, LG.t2_loops);
        if (!lp_load_slot(&LG.t2_b1, p, 1)) return 0;
    }
    if (preload_b4) {
        snprintf(p, sizeof p, "%s/pf_loop_k1_b4.mlmodelc", model_dir); lp_load_slot(&LG.k1_b4, p, 4);
        if (LG.t2_loops > 0) {
            snprintf(p, sizeof p, "%s/pf_loop_k%d_b4.mlmodelc", model_dir, LG.t2_loops); lp_load_slot(&LG.t2_b4, p, 4);
        }
#if defined(PF_METAL)
        if (LG.metal_mode > 0) {
            LG.metal_ready = pf_loop_metal_init(LG.dir, LG.c_dim, LG.vocab,
                                                LG.emb, LG.emb_bytes, LG.engram, LG.engram_bytes,
                                                LG.canon, LG.pref3, LG.suff3, LG.shape, LG.eng_mask);
        }
#endif
    }
    atexit(lp_cleanup);
    LG.ready = 1;
    return 1;
}

int pf_loop_is_ready(void) { return LG.ready; }

typedef struct {
    int32_t ids[LOOP_W];
    int32_t seg[LOOP_W];
    float   sdet[LOOP_W * PF_SDET_CH];
    uint8_t vm[LOOP_W];
} LoopWin;

typedef struct {
    size_t win_idx;
    size_t st, en;
    size_t doc_idx;
    size_t doc_off;
    int32_t next_in_win;
} LoopSeg;

/* Pack a single window into batch slot b of LoopAneBuf (supports W=64, 128, or 256!) */
static void lp_fill_one_window(const LoopAneSlot *sl, LoopAneBuf *ab, int b, const LoopWin *w) {
    int C = LG.c_dim;
    int W = sl->W;
    uint8_t *px   = ab->p_x  + (size_t)b * sl->l_x.batch_stride;
    uint8_t *pem  = ab->p_em + (size_t)b * sl->l_em.batch_stride;
    uint16_t *pvm = (uint16_t *)(ab->p_vm + (size_t)b * sl->l_vm.batch_stride);
    uint8_t *pam  = ab->p_am ? (ab->p_am + (size_t)b * sl->l_am.batch_stride) : NULL;
    size_t xp_s = sl->l_x.plane_stride;
    size_t ep_s = sl->l_em.plane_stride;
    size_t ar_s = sl->l_am.row_stride;

    if (!w) {
        for (int c = 0; c < C; c++) memset(px + (size_t)c * xp_s, 0, (size_t)W * 2);
        for (int d = 0; d < LOOP_DMEM_TOT; d++) memset(pem + (size_t)d * ep_s, 0, (size_t)W * 2);
        memset(pvm, 0, (size_t)W * 2);
        if (pam) {
            for (int r = 0; r < W; r++) {
                uint16_t *row = (uint16_t *)(pam + (size_t)r * ar_s);
                for (int j = 0; j < W; j++) row[j] = FP16_NEG1E4;
            }
        }
        return;
    }

    uint32_t cid[LOOP_W], prf[LOOP_W], suf[LOOP_W], shp[LOOP_W];
    const uint16_t *erows[LOOP_W];
    for (int t = 0; t < W; t++) {
        int32_t id = w->ids[t];
        if (w->vm[t] && id >= 0 && id < LG.vocab) {
            cid[t] = LG.canon[id]; prf[t] = LG.pref3[id];
            suf[t] = LG.suff3[id]; shp[t] = LG.shape[id];
            erows[t] = LG.emb + (size_t)id * (size_t)C;
            pvm[t] = FP16_ONE;
        } else {
            cid[t] = ENG_PAD; prf[t] = 0; suf[t] = 0; shp[t] = 0;
            erows[t] = NULL;
            pvm[t] = FP16_ZERO;
        }
    }

    /* Cache-friendly channel-outer scatter [W, C] -> [C, W] (sequential writes into IOSurface!) */
    for (int c = 0; c < C; c++) {
        uint16_t *dst = (uint16_t *)(px + (size_t)c * xp_s);
        for (int t = 0; t < W; t++) dst[t] = erows[t] ? erows[t][c] : FP16_ZERO;
    }

    /* 8-head Byte-Engram [0..63] (NEON accelerated) + s_det [64..71] -> e_mem [72, W] */
    uint16_t em_tmp[LOOP_W * LOOP_DMEM_TOT];
    memset(em_tmp, 0, (size_t)W * LOOP_DMEM_TOT * sizeof(uint16_t));
    uint64_t mask = LG.eng_mask;
    for (int t = 0; t < W; t++) {
        if (!w->vm[t]) continue;
        int32_t sg = w->seg[t];
        uint32_t c0  = cid[t];
        uint32_t cm1 = (t >= 1 && w->seg[t-1] == sg) ? cid[t-1] : ENG_BOS;
        uint32_t cm2 = (t >= 2 && w->seg[t-2] == sg) ? cid[t-2] : ENG_BOS;
        uint32_t cp1 = (t + 1 < W && w->seg[t+1] == sg) ? cid[t+1] : ENG_EOS;
        uint32_t cp2 = (t + 2 < W && w->seg[t+2] == sg) ? cid[t+2] : ENG_EOS;
        uint32_t sm1 = (t >= 1 && w->seg[t-1] == sg) ? shp[t-1] : ENG_BOS;
        uint32_t sp1 = (t + 1 < W && w->seg[t+1] == sg) ? shp[t+1] : ENG_EOS;
        uint32_t suf_m1 = (t >= 1 && w->seg[t-1] == sg) ? suf[t-1] : ENG_BOS_BYTE;
        uint32_t prf_p1 = (t + 1 < W && w->seg[t+1] == sg) ? prf[t+1] : ENG_EOS_BYTE;

        uint32_t h[8];
        h[0] = lp_mix2(LOOP_ENG_SEEDS[0], cm1, c0, mask);
        h[1] = lp_mix2(LOOP_ENG_SEEDS[1], c0, cp1, mask);
        h[2] = lp_mix3(LOOP_ENG_SEEDS[2], cm2, cm1, c0, mask);
        h[3] = lp_mix3(LOOP_ENG_SEEDS[3], cm1, c0, cp1, mask);
        h[4] = lp_mix3(LOOP_ENG_SEEDS[4], c0, cp1, cp2, mask);
        h[5] = lp_mix2(LOOP_ENG_SEEDS[5], cm1, cp1, mask);
        uint64_t hb_l = ENG_SEED_BP ^ ((uint64_t)suf_m1 * ENG_M1) ^ ((uint64_t)prf[t] * ENG_M2) ^ ((uint64_t)suf[t] * ENG_M3);
        uint64_t hb_r = 0x517CC1B727220A95ULL ^ ((uint64_t)suf[t] * ENG_M1) ^ ((uint64_t)prf_p1 * ENG_M2);
        uint64_t hb   = ((hb_l ^ hb_r) ^ ((hb_l ^ hb_r) >> 30)) * ENG_M2;
        h[6] = (uint32_t)((hb ^ (hb >> 31)) & mask);
        h[7] = lp_mix3(ENG_SEED_SH, sm1, shp[t], sp1, mask);

        uint16_t *et = em_tmp + t * LOOP_DMEM_TOT;
#if defined(__aarch64__)
        float32x4_t acc[16];
        for (int g = 0; g < 16; g++) acc[g] = vdupq_n_f32(0.0f);
        for (int k = 0; k < 8; k++) {
            const LoopEngramRowQ8 *row = &LG.engram[h[k]];
            float32x4_t vsc = vdupq_n_f32(lp_f16_to_f32(row->scale_f16) * ENG_INV_SQRT8);
            const int8_t *q = row->q;
            for (int g = 0; g < 4; g++) {
                int8x16_t v8 = vld1q_s8(q + g * 16);
                int16x8_t v16_lo = vmovl_s8(vget_low_s8(v8));
                int16x8_t v16_hi = vmovl_s8(vget_high_s8(v8));
                acc[g*4 + 0] = vmlaq_f32(acc[g*4 + 0], vsc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16_lo))));
                acc[g*4 + 1] = vmlaq_f32(acc[g*4 + 1], vsc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(v16_lo))));
                acc[g*4 + 2] = vmlaq_f32(acc[g*4 + 2], vsc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16_hi))));
                acc[g*4 + 3] = vmlaq_f32(acc[g*4 + 3], vsc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(v16_hi))));
            }
        }
        for (int g = 0; g < 16; g++) {
            float16x4_t fh = vcvt_f16_f32(acc[g]);
            vst1_u16(et + g * 4, vreinterpret_u16_f16(fh));
        }
#else
        float acc[LOOP_DMEM_ENG];
        memset(acc, 0, sizeof acc);
        for (int k = 0; k < 8; k++) {
            const LoopEngramRowQ8 *row = &LG.engram[h[k]];
            float sc = lp_f16_to_f32(row->scale_f16) * ENG_INV_SQRT8;
            for (int d = 0; d < LOOP_DMEM_ENG; d++) acc[d] += sc * (float)row->q[d];
        }
        for (int d = 0; d < LOOP_DMEM_ENG; d++) et[d] = lp_f32_to_f16(acc[d]);
#endif
        for (int d = 0; d < PF_SDET_CH; d++)
            et[LOOP_DMEM_ENG + d] = lp_f32_to_f16(w->sdet[t * PF_SDET_CH + d]);
    }
    for (int d = 0; d < LOOP_DMEM_TOT; d++) {
        uint16_t *dst = (uint16_t *)(pem + (size_t)d * ep_s);
        for (int t = 0; t < W; t++) dst[t] = em_tmp[t * LOOP_DMEM_TOT + d];
    }

    /* Segment-isolated attention mask [W, W] (omitted on 3-input k=0 Direct-ANE graphs) */
    if (pam) {
        for (int r = 0; r < W; r++) {
            uint16_t *row = (uint16_t *)(pam + (size_t)r * ar_s);
            int32_t sgr = w->seg[r];
            if (sgr == 0) {
                for (int j = 0; j < W; j++) row[j] = FP16_NEG1E4;
            } else {
                for (int j = 0; j < W; j++) row[j] = (w->seg[j] == sgr) ? FP16_ZERO : FP16_NEG1E4;
            }
        }
    }
}

static void lp_fill_batch(const LoopAneSlot *sl, int bi, const LoopWin *wins, const size_t *widxs, int n_act) {
    LoopAneBuf *ab = (LoopAneBuf *)&sl->bufs[bi];
    int B = sl->B;
    if (B == 1) {
        lp_fill_one_window(sl, ab, 0, n_act > 0 ? &wins[widxs[0]] : NULL);
        return;
    }
    dispatch_apply((size_t)B, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t b) {
        lp_fill_one_window(sl, ab, (int)b, ((int)b < n_act) ? &wins[widxs[b]] : NULL);
    });
}

/* Exact 33x33 Linear-Chain CRF Viterbi decoding -> token spans (ts, te, cat) */
typedef struct { size_t ts, te; int cat; } TokSpan;

static size_t lp_crf_viterbi_spans(const float *lp, size_t T, TokSpan **out_sps) {
    if (T == 0) { *out_sps = NULL; return 0; }
    /* Exact 33-state BIOES sparse Viterbi (3.5x fewer DP ops, 4x smaller uint8 bp, zero malloc for T<=512) */
    static const uint8_t kClosed[17] = {0, 3, 4, 7, 8, 11, 12, 15, 16, 19, 20, 23, 24, 27, 28, 31, 32};
    float dp[LOOP_NC], nxt[LOOP_NC];
    uint8_t s_bp[512 * LOOP_NC];
    uint8_t *bp = (T <= 512) ? s_bp : (uint8_t *)malloc(T * LOOP_NC);
    for (int s = 0; s < LOOP_NC; s++) dp[s] = LG.crf_start[s] + lp[s];
    for (size_t t = 1; t < T; t++) {
        const float *em = lp + t * LOOP_NC;
        uint8_t *bpt = bp + t * LOOP_NC;
        /* State 0 (O): reachable only from 17 closed states */
        {
            float best = -1e30f; int bi = 0;
            for (int ci = 0; ci < 17; ci++) {
                int p = kClosed[ci];
                float v = dp[p] + LG.crf_trans[p * LOOP_NC + 0];
                if (v > best) { best = v; bi = p; }
            }
            nxt[0] = best + em[0]; bpt[0] = (uint8_t)bi;
        }
        for (int k = 0; k < 8; k++) {
            int b = 1 + 4 * k, ii = b + 1, e = b + 2, s = b + 3;
            /* B_k and S_k: reachable only from 17 closed states */
            float best_b = -1e30f, best_s = -1e30f; int bib = 0, bis = 0;
            for (int ci = 0; ci < 17; ci++) {
                int p = kClosed[ci];
                float vb = dp[p] + LG.crf_trans[p * LOOP_NC + b];
                if (vb > best_b) { best_b = vb; bib = p; }
                float vs = dp[p] + LG.crf_trans[p * LOOP_NC + s];
                if (vs > best_s) { best_s = vs; bis = p; }
            }
            nxt[b] = best_b + em[b]; bpt[b] = (uint8_t)bib;
            nxt[s] = best_s + em[s]; bpt[s] = (uint8_t)bis;
            /* I_k and E_k: reachable ONLY from {B_k, I_k} (2-way max!) */
            float vi_b = dp[b] + LG.crf_trans[b * LOOP_NC + ii];
            float vi_i = dp[ii] + LG.crf_trans[ii * LOOP_NC + ii];
            if (vi_i > vi_b) { nxt[ii] = vi_i + em[ii]; bpt[ii] = (uint8_t)ii; }
            else             { nxt[ii] = vi_b + em[ii]; bpt[ii] = (uint8_t)b;  }
            float ve_b = dp[b] + LG.crf_trans[b * LOOP_NC + e];
            float ve_i = dp[ii] + LG.crf_trans[ii * LOOP_NC + e];
            if (ve_i > ve_b) { nxt[e] = ve_i + em[e]; bpt[e] = (uint8_t)ii; }
            else             { nxt[e] = ve_b + em[e]; bpt[e] = (uint8_t)b;  }
        }
        memcpy(dp, nxt, sizeof dp);
    }
    int cur = 0; float best = -1e30f;
    for (int ci = 0; ci < 17; ci++) {
        int s = kClosed[ci];
        float v = dp[s] + LG.crf_end[s];
        if (v > best) { best = v; cur = s; }
    }
    uint8_t s_tags[512];
    uint8_t *tags = (T <= 512) ? s_tags : (uint8_t *)malloc(T);
    tags[T - 1] = (uint8_t)cur;
    for (size_t t = T - 1; t > 0; t--) {
        cur = bp[t * LOOP_NC + cur];
        tags[t - 1] = (uint8_t)cur;
    }
    if (T > 512) free(bp);

    size_t cap = 16, n = 0;
    TokSpan *sps = (TokSpan *)malloc(cap * sizeof(TokSpan));
    for (size_t i = 0; i < T; ) {
        int v = tags[i];
        if (v == 0) { i++; continue; }
        int cat = (v - 1) / 4, st = (v - 1) % 4;
        size_t j = i + 1;
        if (st == 0) {
            while (j < T && tags[j] > 0 && ((tags[j] - 1) / 4) == cat && (((tags[j] - 1) % 4) == 1 || ((tags[j] - 1) % 4) == 2)) {
                j++;
                if (((tags[j - 1] - 1) % 4) == 2) break;
            }
        }
        if (n == cap) { cap *= 2; sps = (TokSpan *)realloc(sps, cap * sizeof(TokSpan)); }
        sps[n++] = (TokSpan){i, j, cat};
        i = j;
    }
    if (T > 512) free(tags);
    *out_sps = sps;
    return n;
}

static void lp_eval_span_refiner(const float *feat, float *p_keep_out, float p_cat_out[8]) {
    int in_d = LG.refiner.in_d;
    int hid  = LG.refiner.hid;
    float h0[256], h1[256];
    for (int j = 0; j < hid; j++) {
        const float *w = LG.refiner.w0 + (size_t)j * (size_t)in_d;
        float s = LG.refiner.b0[j];
        for (int i = 0; i < in_d; i++) s += w[i] * feat[i];
        h0[j] = lp_silu(s);
    }
    for (int j = 0; j < hid; j++) {
        const float *w = LG.refiner.w1 + (size_t)j * (size_t)hid;
        float s = LG.refiner.b1[j];
        for (int i = 0; i < hid; i++) s += w[i] * h0[i];
        h1[j] = lp_silu(s);
    }
    float zn = LG.refiner.bn[0];
    for (int i = 0; i < hid; i++) zn += LG.refiner.wn[i] * h1[i];
    zn = 30.0f * tanhf(zn / 30.0f);
    *p_keep_out = lp_sigmoid(zn);

    float zc[8], mx = -1e30f;
    for (int c = 0; c < 8; c++) {
        const float *w = LG.refiner.wc + (size_t)c * (size_t)hid;
        float s = LG.refiner.bc[c];
        for (int i = 0; i < hid; i++) s += w[i] * h1[i];
        zc[c] = 30.0f * tanhf(s / 30.0f);
        if (zc[c] > mx) mx = zc[c];
    }
    float sum = 0.0f;
    for (int c = 0; c < 8; c++) { p_cat_out[c] = expf(zc[c] - mx); sum += p_cat_out[c]; }
    for (int c = 0; c < 8; c++) p_cat_out[c] /= (sum > 1e-9f ? sum : 1.0f);
}

static void lp_tier3_adjudicate(const PfLoopDoc *doc, PfLoopSpan *unc, size_t n_unc,
                                PfLoopSpan **keep_arr, size_t *n_keep, size_t *cap_keep,
                                int timeout_ms) {
    if (!LG.judge_url[0] || n_unc == 0) return;
    double t0 = loop_now_ms();
    @autoreleasepool {
        size_t m = n_unc > 6 ? 6 : n_unc;
        size_t lo = doc->text_len, hi = 0;
        for (size_t i = 0; i < m; i++) {
            if (unc[i].start < lo) lo = unc[i].start;
            if (unc[i].end   > hi) hi = unc[i].end;
        }
        lo = (lo > 180) ? (lo - 180) : 0;
        hi = (hi + 180 < doc->text_len) ? (hi + 180) : doc->text_len;
        if (hi - lo > 650) hi = lo + 650;
        NSString *excerpt = [[NSString alloc] initWithBytes:doc->text + lo length:(hi - lo) encoding:NSUTF8StringEncoding];
        if (!excerpt) excerpt = @"";

        NSMutableArray *qs = [NSMutableArray arrayWithCapacity:m * 2];
        NSArray *choices = @[
            @{@"value": @"account_number",  @"description": @"Bank/card/IBAN/SSN/ID/account #"},
            @{@"value": @"private_address", @"description": @"Home/street/postal address"},
            @{@"value": @"private_date",    @"description": @"DOB or personal date"},
            @{@"value": @"private_email",   @"description": @"Personal email"},
            @{@"value": @"private_person",  @"description": @"Private person name/username"},
            @{@"value": @"private_phone",   @"description": @"Personal phone/fax"},
            @{@"value": @"private_url",     @"description": @"Private profile/doc URL or IP address"},
            @{@"value": @"secret",          @"description": @"Password/API key/token/JWT/PIN/CVV"},
        ];
        for (size_t i = 0; i < m; i++) {
            NSString *sub = [[NSString alloc] initWithBytes:doc->text + unc[i].start
                                                     length:(unc[i].end - unc[i].start)
                                                   encoding:NSUTF8StringEncoding];
            if (!sub) continue;
            [qs addObject:@{
                @"type": @"predicate",
                @"name": [NSString stringWithFormat:@"k_%zu", i],
                @"instructions": [NSString stringWithFormat:
                    @"Is \"%@\" real private PII or a real secret/credential to redact? "
                    @"False for public figures, brands, generic cities/dates, git SHAs, digests, UUIDs, or placeholders.", sub],
            }];
            [qs addObject:@{
                @"type": @"choice",
                @"name": [NSString stringWithFormat:@"c_%zu", i],
                @"instructions": [NSString stringWithFormat:@"Best PII/secret category for \"%@\"?", sub],
                @"choices": choices,
            }];
        }

        NSDictionary *payload = @{
            @"model": [NSString stringWithUTF8String:LG.judge_model],
            @"input": excerpt,
            @"questions": qs,
        };
        NSData *body = [NSJSONSerialization dataWithJSONObject:payload options:0 error:nil];
        NSURL *url = [NSURL URLWithString:[NSString stringWithUTF8String:LG.judge_url]];
        NSMutableURLRequest *req = [NSMutableURLRequest requestWithURL:url];
        req.HTTPMethod = @"POST";
        req.HTTPBody = body;
        [req setValue:@"application/json" forHTTPHeaderField:@"Content-Type"];
        double to_s = (timeout_ms > 0) ? (timeout_ms / 1000.0) : 5.0;
        req.timeoutInterval = to_s;

        __block NSData *respData = nil;
        __block NSInteger status = 0;
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        NSURLSessionDataTask *task = [[NSURLSession sharedSession] dataTaskWithRequest:req
            completionHandler:^(NSData *data, NSURLResponse *resp, NSError *err) {
                if (!err && [resp isKindOfClass:[NSHTTPURLResponse class]]) {
                    status = ((NSHTTPURLResponse *)resp).statusCode;
                    respData = data;
                }
                dispatch_semaphore_signal(sem);
            }];
        [task resume];
        dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(to_s * 1e9)));

        NSMutableDictionary *ansMap = [NSMutableDictionary dictionary];
        if (status == 200 && respData) {
            NSDictionary *j = [NSJSONSerialization JSONObjectWithData:respData options:0 error:nil];
            for (NSDictionary *a in j[@"answers"]) {
                if (a[@"name"]) ansMap[a[@"name"]] = a;
            }
        }

        for (size_t i = 0; i < n_unc; i++) {
            NSDictionary *ak = ansMap[[NSString stringWithFormat:@"k_%zu", i]];
            NSDictionary *ac = ansMap[[NSString stringWithFormat:@"c_%zu", i]];
            float pk = ak[@"probability"] ? [ak[@"probability"] floatValue] : unc[i].conf;
            /* Fail closed (mask) if Tier-3 judge is unreachable or times out */
            int keep = ak[@"probability"] ? (pk >= 0.50f) : 1;
            if (!keep) continue;
            int cat = unc[i].cat;
            if (ac[@"choice"]) {
                const char *cname = [ac[@"choice"] UTF8String];
                for (int k = 0; k < 8; k++) {
                    if (strcmp(cname, LOOP_CATS[k]) == 0) { cat = k; break; }
                }
            }
            if (*n_keep == *cap_keep) {
                *cap_keep = (*cap_keep) ? (*cap_keep * 2) : 16;
                *keep_arr = (PfLoopSpan *)realloc(*keep_arr, (*cap_keep) * sizeof(PfLoopSpan));
            }
            (*keep_arr)[(*n_keep)++] = (PfLoopSpan){unc[i].start, unc[i].end, cat, pk};
        }
    }
    LG.t3_spans += n_unc;
    LG.t3_ms += loop_now_ms() - t0;
}

static void lp_ensure_doc_lp(size_t d, size_t T, float **doc_lp) {
    if (doc_lp[d] || T == 0) return;
    float *lp = (float *)malloc(T * LOOP_NC * sizeof(float));
    for (size_t t = 0; t < T; t++) {
        float *row = lp + t * LOOP_NC;
        row[0] = 0.0f;
        for (int c = 1; c < LOOP_NC; c++) row[c] = -20.0f;
    }
    doc_lp[d] = lp;
}

static void lp_scatter_win(size_t widx, const uint8_t *po35, LoopSurfLayout l35,
                           const uint8_t *phr, LoopSurfLayout lhr, int want_hr, uint8_t win_depth,
                           const LoopSeg *segs, const int32_t *win_head,
                           const PfLoopDoc *docs, float **doc_lp, float **doc_hr,
                           uint8_t **doc_depth, uint8_t **doc_has_hr) {
    int C = LG.c_dim;
    for (int32_t si = win_head[widx]; si >= 0; si = segs[si].next_in_win) {
        size_t d = segs[si].doc_idx, st = segs[si].st, en = segs[si].en, off = segs[si].doc_off;
        size_t Td = docs[d].n_tok;
        lp_ensure_doc_lp(d, Td, doc_lp);
        if (!doc_depth[d] && Td > 0) doc_depth[d] = (uint8_t *)calloc(Td, 1);
        if (want_hr && phr && !doc_hr[d] && Td > 0) {
            doc_hr[d] = (float *)calloc(Td * (size_t)C, sizeof(float));
            doc_has_hr[d] = (uint8_t *)calloc(Td, 1);
        }
        size_t L = en - st;
        size_t skip = (off == 0) ? 0 : ((L / 4 < 16) ? (L / 4) : 16);
        size_t p0 = off + skip;
        size_t take = (L > skip && Td > p0) ? (((L - skip) < (Td - p0)) ? (L - skip) : (Td - p0)) : 0;
        for (size_t k = 0; k < take; k++) {
            size_t wt = st + skip + k, dt = p0 + k;
            if (doc_depth[d] && win_depth < doc_depth[d][dt]) continue;
            if (doc_depth[d]) doc_depth[d][dt] = win_depth;
            float *dlp = doc_lp[d] + dt * LOOP_NC;
            for (int c = 0; c < LOOP_NC; c++)
                dlp[c] = lp_f16_to_f32(((const uint16_t *)(po35 + (size_t)c * l35.plane_stride))[wt]);
            if (want_hr && phr && doc_hr[d]) {
                float *dhr = doc_hr[d] + dt * (size_t)C;
                for (int c = 0; c < C; c++)
                    dhr[c] = lp_f16_to_f32(((const uint16_t *)(phr + (size_t)c * lhr.plane_stride))[wt]);
                if (doc_has_hr[d]) doc_has_hr[d][dt] = 1;
            }
        }
    }
}

static void lp_scatter_win_f32(size_t widx, const float *o35, const float *hr, int want_hr, uint8_t win_depth,
                               const LoopSeg *segs, const int32_t *win_head,
                               const PfLoopDoc *docs, float **doc_lp, float **doc_hr,
                               uint8_t **doc_depth, uint8_t **doc_has_hr) {
    int C = LG.c_dim;
    for (int32_t si = win_head[widx]; si >= 0; si = segs[si].next_in_win) {
        size_t d = segs[si].doc_idx, st = segs[si].st, en = segs[si].en, off = segs[si].doc_off;
        size_t Td = docs[d].n_tok;
        lp_ensure_doc_lp(d, Td, doc_lp);
        if (!doc_depth[d] && Td > 0) doc_depth[d] = (uint8_t *)calloc(Td, 1);
        if (want_hr && hr && !doc_hr[d] && Td > 0) {
            doc_hr[d] = (float *)calloc(Td * (size_t)C, sizeof(float));
            doc_has_hr[d] = (uint8_t *)calloc(Td, 1);
        }
        size_t L = en - st;
        size_t skip = (off == 0) ? 0 : ((L / 4 < 16) ? (L / 4) : 16);
        size_t p0 = off + skip;
        size_t take = (L > skip && Td > p0) ? (((L - skip) < (Td - p0)) ? (L - skip) : (Td - p0)) : 0;
        for (size_t k = 0; k < take; k++) {
            size_t wt = st + skip + k, dt = p0 + k;
            if (doc_depth[d] && win_depth < doc_depth[d][dt]) continue;
            if (doc_depth[d]) doc_depth[d][dt] = win_depth;
            memcpy(doc_lp[d] + dt * LOOP_NC, o35 + wt * LOOP_NOUT, LOOP_NC * sizeof(float));
            if (want_hr && hr && doc_hr[d]) {
                memcpy(doc_hr[d] + dt * (size_t)C, hr + wt * (size_t)C, (size_t)C * sizeof(float));
                if (doc_has_hr[d]) doc_has_hr[d][dt] = 1;
            }
        }
    }
}

/* Execute a list of windows through a double-buffered Direct ANE slot, overlapping CPU prep(b+1) || ANE eval(b)! */
typedef void (^LoopPostAneFn)(int b_slot, size_t widx, const LoopAneSlot *sl, const LoopAneBuf *ab);
typedef void (^LoopPostF32Fn)(size_t widx, const float *o35, const float *hr);

static void lp_run_pipelined(LoopAneSlot *sl1, LoopAneSlot *slN,
                             const LoopWin *wins, const size_t *widxs, size_t nw,
                             LoopPostAneFn on_done) {
    if (nw == 0) return;
    int canN = (slN && slN->in_mem_model != nil && slN->B > 1);
    int BN = canN ? slN->B : 1;
    if (!canN || nw <= 2) {
        for (size_t i = 0; i < nw; i++) {
            lp_fill_batch(sl1, 0, wins, &widxs[i], 1);
            lp_eval_buf(sl1, 0);
            LG.win_ane++;
            on_done(0, widxs[i], sl1, &sl1->bufs[0]);
        }
        return;
    }

    size_t nbat = (nw + (size_t)BN - 1) / (size_t)BN;
    dispatch_queue_t prep_q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    /* Fill batch 0 synchronously */
    int cnt0 = (nw >= (size_t)BN) ? BN : (int)nw;
    lp_fill_batch(slN, 0, wins, widxs, cnt0);

    for (size_t bi = 0; bi < nbat; bi++) {
        int cur = (int)(bi & 1);
        int nxt = cur ^ 1;
        size_t cur_off = bi * (size_t)BN;
        int cur_cnt = (cur_off + (size_t)BN <= nw) ? BN : (int)(nw - cur_off);

        dispatch_group_t grp = dispatch_group_create();
        if (bi + 1 < nbat) {
            size_t nxt_off = (bi + 1) * (size_t)BN;
            int nxt_cnt = (nxt_off + (size_t)BN <= nw) ? BN : (int)(nw - nxt_off);
            dispatch_group_async(grp, prep_q, ^{
                lp_fill_batch(slN, nxt, wins, widxs + nxt_off, nxt_cnt);
            });
        }

        /* Run ANE on current buffer concurrently with CPU packing next buffer! */
        lp_eval_buf(slN, cur);
        LG.win_ane += (size_t)cur_cnt;
        const LoopAneBuf *ab = &slN->bufs[cur];
        for (int b = 0; b < cur_cnt; b++) on_done(b, widxs[cur_off + (size_t)b], slN, ab);

        dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
    }
}

#if defined(PF_METAL)
/* Persistent monotonically-grown Metal stage workspace (eliminates 25MB/batch mmap/page-fault syscalls!) */
static MetalStageBuf *lp_mstage_get(int cap, int want_hr) {
    MetalStageBuf *mb = &LG.mstage;
    if (cap > mb->cap) {
        int nc = cap < 64 ? 64 : cap;
        size_t N = (size_t)nc * LOOP_W;
        free(mb->ids); free(mb->seg); free(mb->vm); free(mb->status);
        free(mb->sdet); free(mb->o35); free(mb->hr);
        mb->cap    = nc;
        mb->ids    = (int32_t *)malloc(N * sizeof(int32_t));
        mb->seg    = (int32_t *)malloc(N * sizeof(int32_t));
        mb->vm     = (uint8_t *)malloc(N * sizeof(uint8_t));
        mb->status = (uint8_t *)malloc((size_t)nc * sizeof(uint8_t));
        mb->sdet   = (float *)malloc(N * PF_SDET_CH * sizeof(float));
        mb->o35    = (float *)malloc(N * LOOP_NOUT * sizeof(float));
        mb->hr     = want_hr ? (float *)malloc(N * (size_t)LG.c_dim * sizeof(float)) : NULL;
        mb->has_hr = want_hr ? 1 : 0;
    } else if (want_hr && !mb->has_hr) {
        size_t N = (size_t)mb->cap * LOOP_W;
        mb->hr     = (float *)malloc(N * (size_t)LG.c_dim * sizeof(float));
        mb->has_hr = 1;
    }
    return mb;
}

typedef void (^LoopPostF32AdaptFn)(size_t widx, uint8_t status, const float *o35, const float *hr);

static void lp_run_metal_batch(MetalStageBuf *mb, const LoopWin *wins, const size_t *widxs, int cnt,
                               int n_loops, int want_hr, pthread_mutex_t *post_mu,
                               LoopPostF32Fn on_f32) {
    if (cnt <= 0) return;
    int C = LG.c_dim;
    for (int b = 0; b < cnt; b++) {
        const LoopWin *w = &wins[widxs[b]];
        memcpy(mb->ids  + (size_t)b * LOOP_W,              w->ids,  LOOP_W * sizeof(int32_t));
        memcpy(mb->seg  + (size_t)b * LOOP_W,              w->seg,  LOOP_W * sizeof(int32_t));
        memcpy(mb->vm   + (size_t)b * LOOP_W,              w->vm,   LOOP_W * sizeof(uint8_t));
        memcpy(mb->sdet + (size_t)b * LOOP_W * PF_SDET_CH, w->sdet, LOOP_W * PF_SDET_CH * sizeof(float));
    }

    double tm0 = loop_now_ms();
    int ok = pf_loop_metal_run(mb->ids, mb->seg, mb->vm, mb->sdet, cnt, n_loops, mb->o35, want_hr ? mb->hr : NULL);
    double dtm = loop_now_ms() - tm0;

    if (post_mu) pthread_mutex_lock(post_mu);
    LG.metal_ms += dtm;
    if (ok) {
        LG.win_metal += (size_t)cnt;
        for (int b = 0; b < cnt; b++) {
            on_f32(widxs[b], mb->o35 + (size_t)b * LOOP_W * LOOP_NOUT,
                   (want_hr && mb->hr) ? (mb->hr + (size_t)b * LOOP_W * (size_t)C) : NULL);
        }
    }
    if (post_mu) pthread_mutex_unlock(post_mu);
}

static void lp_run_metal_batch_adaptive(MetalStageBuf *mb, const LoopWin *wins, const size_t *widxs, int cnt,
                                        int t2_loops, pthread_mutex_t *post_mu,
                                        LoopPostF32AdaptFn on_adapt) {
    if (cnt <= 0) return;
    int C = LG.c_dim;
    for (int b = 0; b < cnt; b++) {
        const LoopWin *w = &wins[widxs[b]];
        memcpy(mb->ids  + (size_t)b * LOOP_W,              w->ids,  LOOP_W * sizeof(int32_t));
        memcpy(mb->seg  + (size_t)b * LOOP_W,              w->seg,  LOOP_W * sizeof(int32_t));
        memcpy(mb->vm   + (size_t)b * LOOP_W,              w->vm,   LOOP_W * sizeof(uint8_t));
        memcpy(mb->sdet + (size_t)b * LOOP_W * PF_SDET_CH, w->sdet, LOOP_W * PF_SDET_CH * sizeof(float));
    }

    double tm0 = loop_now_ms();
    int ok = pf_loop_metal_run_adaptive(mb->ids, mb->seg, mb->vm, mb->sdet, cnt, t2_loops,
                                        LG.cfg.k1_clean_max_pii, LG.cfg.k1_exit_thr,
                                        mb->o35, mb->hr, mb->status);
    double dtm = loop_now_ms() - tm0;

    if (post_mu) pthread_mutex_lock(post_mu);
    LG.metal_ms += dtm;
    if (ok) {
        LG.win_metal += (size_t)cnt;
        for (int b = 0; b < cnt; b++) {
            uint8_t st = mb->status[b];
            on_adapt(widxs[b], st,
                     (st != 0) ? (mb->o35 + (size_t)b * LOOP_W * LOOP_NOUT) : NULL,
                     (st == 2 && mb->hr) ? (mb->hr + (size_t)b * LOOP_W * (size_t)C) : NULL);
        }
    }
    if (post_mu) pthread_mutex_unlock(post_mu);
}
#endif

/* Unified smart stage runner:
 *   - nw <= 3 (default): Direct ANE B=1 (uses W=64/128/256 sub-ms fast paths at ~5 W!)
 *   - nw == 4..11 (when Metal enabled): Native Metal FP16 GPU single-batch (385k-890k tok/s)
 *   - nw >= 12 (when Metal + ANE B=4 enabled): HETEROGENEOUS WORK-STEALING CO-EXECUTION
 *     running Direct ANE B=4 (~306k tok/s) || Native Metal GPU B=12..64 (~890k tok/s) concurrently!
 *   - When on_adapt != nil (Tier 1 with t2_loops >= 2): Metal executes zero-recompute adaptive
 *     continuation (k=1 -> k=t2_loops in GPU VRAM without redoing Prelude or Loop 0!). */
static void lp_run_stage(LoopAneSlot *sl1, LoopAneSlot *slN, int n_loops, int want_hr,
                         const LoopWin *wins, const size_t *widxs, size_t nw,
                         LoopPostAneFn on_ane, LoopPostF32Fn on_f32
#if defined(PF_METAL)
                         , LoopPostF32AdaptFn on_adapt
#endif
) {
    if (nw == 0) return;
#if defined(PF_METAL)
    int use_metal = (LG.metal_mode > 0 && LG.metal_ready);
    int metal_min_nw = (LG.metal_mode >= 2 || n_loops >= 4) ? 2 : 4;
    if (use_metal && (int)nw >= metal_min_nw) {
        int can_hetero = (nw >= 12 && slN && slN->in_mem_model != nil && slN->B == 4);
        int max_cap = (nw >= 64) ? 64 : (int)nw;
        int need_hr = want_hr || (on_adapt != nil);
        MetalStageBuf *mb = lp_mstage_get(max_cap, need_hr);
        if (!can_hetero) {
            for (size_t off = 0; off < nw; ) {
                int take = (nw - off >= 64) ? 64 : (int)(nw - off);
                if (on_adapt != nil) {
                    lp_run_metal_batch_adaptive(mb, wins, widxs + off, take, LG.t2_loops, NULL, on_adapt);
                } else {
                    lp_run_metal_batch(mb, wins, widxs + off, take, n_loops, want_hr, NULL, on_f32);
                }
                off += (size_t)take;
            }
            return;
        }

        /* Heterogeneous work-stealing across ANE B=4 || Metal GPU B=12..64! */
        __block size_t next_idx = 0;
        __block int ane_done = 0;
        __block pthread_mutex_t q_mu = PTHREAD_MUTEX_INITIALIZER;
        __block pthread_mutex_t post_mu = PTHREAD_MUTEX_INITIALIZER;

        dispatch_group_t grp = dispatch_group_create();
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

        /* Thread 1: Direct ANE B=4 worker (steals 4-window chunks while rem >= 12 to avoid tail!) */
        dispatch_group_async(grp, q, ^{
            int grabbed = 0;
            for (;;) {
                size_t st = 0; int cnt = 0;
                pthread_mutex_lock(&q_mu);
                size_t rem = nw - next_idx;
                if (rem < 12 && grabbed > 0) {
                    ane_done = 1;
                    pthread_mutex_unlock(&q_mu);
                    break;
                }
                if (rem >= 4) {
                    st = next_idx; cnt = 4; next_idx += 4; grabbed++;
                } else {
                    ane_done = 1;
                    pthread_mutex_unlock(&q_mu);
                    break;
                }
                pthread_mutex_unlock(&q_mu);

                lp_fill_batch(slN, 0, wins, widxs + st, cnt);
                lp_eval_buf(slN, 0);

                pthread_mutex_lock(&post_mu);
                LG.win_ane += (size_t)cnt;
                const LoopAneBuf *ab = &slN->bufs[0];
                for (int b = 0; b < cnt; b++) on_ane(b, widxs[st + (size_t)b], slN, ab);
                pthread_mutex_unlock(&post_mu);
            }
        });

        /* Thread 2 (caller): Native Metal FP16 GPU worker (steals adaptive 12..64-window chunks!) */
        for (;;) {
            size_t st = 0; int take = 0;
            pthread_mutex_lock(&q_mu);
            size_t rem = nw - next_idx;
            if (rem == 0) {
                pthread_mutex_unlock(&q_mu);
                break;
            }
            if (rem >= 80) take = 64;
            else if (rem >= 40) take = 32;
            else if (rem >= 20) take = 16;
            else if (rem >= 12 && !ane_done) take = (int)rem - 4;
            else take = (int)rem;
            st = next_idx;
            next_idx += (size_t)take;
            pthread_mutex_unlock(&q_mu);

            if (on_adapt != nil) {
                lp_run_metal_batch_adaptive(mb, wins, widxs + st, take, LG.t2_loops, &post_mu, on_adapt);
            } else {
                lp_run_metal_batch(mb, wins, widxs + st, take, n_loops, want_hr, &post_mu, on_f32);
            }
        }

        dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
        pthread_mutex_destroy(&q_mu);
        pthread_mutex_destroy(&post_mu);
        return;
    }
#else
    (void)n_loops; (void)want_hr; (void)on_f32;
#endif
    lp_run_pipelined(sl1, slN, wins, widxs, nw, on_ane);
}

typedef struct {
    size_t doc_idx;
    size_t doc_off;
    uint16_t len;      /* body token length */
    uint8_t  has_pfx;  /* 1 for Nano/Pico File-Scope 16-slot continuation prefix */
} RawSeg;

static int cmp_raw_seg_desc(const void *a, const void *b) {
    const RawSeg *ra = (const RawSeg *)a, *rb = (const RawSeg *)b;
    uint16_t la = ra->len + (ra->has_pfx ? 16 : 0);
    uint16_t lb = rb->len + (rb->has_pfx ? 16 : 0);
    if (lb != la) return (lb > la) ? 1 : -1;
    if (ra->doc_idx != rb->doc_idx) return (ra->doc_idx < rb->doc_idx) ? -1 : 1;
    return (ra->doc_off < rb->doc_off) ? -1 : ((ra->doc_off > rb->doc_off) ? 1 : 0);
}

void pf_loop_run_docs(const PfLoopDoc *docs, size_t ndoc,
                      PfLoopSpan **spans_out, size_t *nspans_out,
                      int timeout_ms) {
    double t_all = loop_now_ms();
    for (size_t d = 0; d < ndoc; d++) { spans_out[d] = NULL; nspans_out[d] = 0; }
    if (!LG.ready || ndoc == 0) return;

    double t_p0 = loop_now_ms();
    /* 1. Compute deterministic s_det[T, 8] per doc in parallel (~6 us/doc) */
    float **doc_sdet = (float **)calloc(ndoc, sizeof(float *));
    for (size_t d = 0; d < ndoc; d++) LG.total_tok += docs[d].n_tok;
    if (ndoc >= 16) {
        dispatch_apply(ndoc, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t d) {
            if (docs[d].n_tok > 0) {
                doc_sdet[d] = (float *)malloc(docs[d].n_tok * PF_SDET_CH * sizeof(float));
                pf_compute_sdet(docs[d].text, docs[d].text_len, docs[d].tok_s, docs[d].tok_e, docs[d].n_tok, doc_sdet[d]);
            }
        });
    } else {
        for (size_t d = 0; d < ndoc; d++) {
            if (docs[d].n_tok > 0) {
                doc_sdet[d] = (float *)malloc(docs[d].n_tok * PF_SDET_CH * sizeof(float));
                pf_compute_sdet(docs[d].text, docs[d].text_len, docs[d].tok_s, docs[d].tok_e, docs[d].n_tok, doc_sdet[d]);
            }
        }
    }

    /* 2. First-Fit Decreasing (FFD) bin packing into W=256 boundary-isolated windows (~93-95% fill!)
     *    For Nano/Pico (LG.is_nano), continuation windows (off > 0 of docs > 256 tok) automatically
     *    reserve 16 slots at the left edge for the 15-token File-Scope Header Prefix + 1 zero separator! */
    size_t rcap = ndoc + 16, nraw = 0;
    RawSeg *raws = (RawSeg *)malloc(rcap * sizeof(RawSeg));
    for (size_t d = 0; d < ndoc; d++) {
        size_t T = docs[d].n_tok, off = 0;
        while (off < T) {
            uint8_t use_pfx = (LG.is_nano && off > 0 && T > LOOP_W) ? 1 : 0;
            size_t cap = use_pfx ? (LOOP_W - 16) : LOOP_W;
            size_t L = (T - off < cap) ? (T - off) : cap;
            if (off > 0 && off + cap >= T) { off = (T > cap) ? (T - cap) : 0; L = T - off; }
            if (nraw == rcap) { rcap *= 2; raws = (RawSeg *)realloc(raws, rcap * sizeof(RawSeg)); }
            raws[nraw++] = (RawSeg){d, off, (uint16_t)L, use_pfx};
            if (off + L >= T) break;
            off += LG.is_nano ? 208 : LOOP_STRIDE;
        }
    }
    if (nraw > 1) qsort(raws, nraw, sizeof(RawSeg), cmp_raw_seg_desc);

    size_t wcap = (nraw > 0 ? nraw : 1) + 16, nwin = 0;
    LoopWin *wins = (LoopWin *)calloc(wcap, sizeof(LoopWin));
    uint16_t *bin_pos = (uint16_t *)calloc(wcap, sizeof(uint16_t));
    int32_t  *bin_sid = (int32_t *)calloc(wcap, sizeof(int32_t));
    int32_t  *win_head = (int32_t *)malloc(wcap * sizeof(int32_t));
    for (size_t i = 0; i < wcap; i++) win_head[i] = -1;
    LoopSeg *segs = (LoopSeg *)malloc((nraw > 0 ? nraw : 1) * sizeof(LoopSeg));
    size_t nseg = 0;
    /* Track first bin with remaining space >= LOOP_GAP + 1 to keep FFD near O(N) */
    size_t first_open = 0;
    for (size_t r = 0; r < nraw; r++) {
        size_t L = raws[r].len;
        size_t pfx_slots = raws[r].has_pfx ? 16 : 0;
        size_t tot_L = pfx_slots + L;
        size_t wi = nwin;
        for (size_t b = first_open; b < nwin; b++) {
            size_t need = (bin_pos[b] == 0) ? tot_L : (LOOP_GAP + tot_L);
            if ((size_t)bin_pos[b] + need <= LOOP_W) { wi = b; break; }
        }
        if (wi == nwin) {
            if (nwin >= wcap) {
                size_t oc = wcap; wcap *= 2;
                wins = (LoopWin *)realloc(wins, wcap * sizeof(LoopWin));
                memset(wins + oc, 0, (wcap - oc) * sizeof(LoopWin));
                bin_pos = (uint16_t *)realloc(bin_pos, wcap * sizeof(uint16_t));
                memset(bin_pos + oc, 0, (wcap - oc) * sizeof(uint16_t));
                bin_sid = (int32_t *)realloc(bin_sid, wcap * sizeof(int32_t));
                memset(bin_sid + oc, 0, (wcap - oc) * sizeof(int32_t));
                win_head = (int32_t *)realloc(win_head, wcap * sizeof(int32_t));
                for (size_t i = oc; i < wcap; i++) win_head[i] = -1;
            }
            nwin++;
        }
        size_t base_st = bin_pos[wi] ? (size_t)bin_pos[wi] + LOOP_GAP : 0;
        int32_t sid = ++bin_sid[wi];
        size_t d = raws[r].doc_idx, off = raws[r].doc_off;
        LoopWin *w = &wins[wi];
        if (pfx_slots) {
            /* 15-token File-Scope Header Prefix (vm=1, seg=sid) + 1 zero separator (slot 15) */
            for (size_t k = 0; k < 15; k++) {
                w->ids[base_st + k] = docs[d].ids[k];
                w->seg[base_st + k] = sid;
                w->vm[base_st + k]  = 1;
                memcpy(&w->sdet[(base_st + k) * PF_SDET_CH], &doc_sdet[d][k * PF_SDET_CH], PF_SDET_CH * sizeof(float));
            }
        }
        size_t st = base_st + pfx_slots;
        size_t en = st + L;
        for (size_t k = 0; k < L; k++) {
            w->ids[st + k] = docs[d].ids[off + k];
            w->seg[st + k] = sid;
            w->vm[st + k]  = 1;
            memcpy(&w->sdet[(st + k) * PF_SDET_CH], &doc_sdet[d][(off + k) * PF_SDET_CH], PF_SDET_CH * sizeof(float));
        }
        bin_pos[wi] = (uint16_t)en;
        segs[nseg] = (LoopSeg){wi, st, en, d, off, win_head[wi]};
        win_head[wi] = (int32_t)nseg++;
        while (first_open < nwin && bin_pos[first_open] + LOOP_GAP + 1 > LOOP_W) first_open++;
    }
    size_t win0_len = (nwin == 1) ? (size_t)bin_pos[0] : LOOP_W;
    free(raws); free(bin_pos); free(bin_sid);
    LG.prep_ms += loop_now_ms() - t_p0;

    if (nwin == 0) {
        for (size_t d = 0; d < ndoc; d++) free(doc_sdet[d]);
        free(doc_sdet); free(wins); free(win_head); free(segs);
        return;
    }

    if (!LG.is_nano && nwin > 2 && !LG.k1_b4.in_mem_model) {
        char p[1200];
        snprintf(p, sizeof p, "%s/pf_loop_k1_b4.mlmodelc", LG.dir); lp_load_slot(&LG.k1_b4, p, 4);
        if (LG.t2_loops > 0) {
            snprintf(p, sizeof p, "%s/pf_loop_k%d_b4.mlmodelc", LG.dir, LG.t2_loops); lp_load_slot(&LG.t2_b4, p, 4);
        }
    }
#if defined(PF_METAL)
    if (!LG.is_nano && LG.metal_mode > 0 && !LG.metal_ready && (nwin >= 4 || (LG.metal_mode >= 2 && nwin >= 2))) {
        LG.metal_ready = pf_loop_metal_init(LG.dir, LG.c_dim, LG.vocab,
                                            LG.emb, LG.emb_bytes, LG.engram, LG.engram_bytes,
                                            LG.canon, LG.pref3, LG.suff3, LG.shape, LG.eng_mask);
    }
#endif

    /* Select sub-ms W=64 / W=128 ANE slot for single short windows (0.36 ms / 0.58 ms at ~5 W!) */
    LoopAneSlot *k1_sl1 = &LG.k1_b1;
    if (nwin == 1) {
        if (win0_len <= 64 && LG.k1_w64_b1.in_mem_model)        k1_sl1 = &LG.k1_w64_b1;
        else if (win0_len <= 128 && LG.k1_w128_b1.in_mem_model) k1_sl1 = &LG.k1_w128_b1;
    }

    /* 3. Tier 1 (k=1 Reflex): sub-ms ANE for short single-docs, Hetero ANE + Metal GPU for batches! */
    size_t *all_w = (size_t *)malloc(nwin * sizeof(size_t));
    for (size_t i = 0; i < nwin; i++) all_w[i] = i;
    size_t *t2_w = (size_t *)malloc(nwin * sizeof(size_t));
    __block size_t n_t2 = 0;

    float **doc_lp = (float **)calloc(ndoc, sizeof(float *));
    float **doc_hr = (float **)calloc(ndoc, sizeof(float *));
    uint8_t **doc_depth  = (uint8_t **)calloc(ndoc, sizeof(uint8_t *));
    uint8_t **doc_has_hr = (uint8_t **)calloc(ndoc, sizeof(uint8_t *));
    uint8_t d_t1 = (uint8_t)(LG.t1_loops + 1);
    uint8_t d_t2 = (uint8_t)((LG.t2_loops > LG.t1_loops ? LG.t2_loops : LG.t1_loops) + 1);

    int use_nano_ane_k0 = (LG.is_nano && k1_sl1->in_mem_model != nil &&
                           ((LG.t1_loops == 0 && LG.t2_loops == 0 && nwin == 1) || !LG.metal_ready));
    if (use_nano_ane_k0) {
        LoopAneSlot *slN_k0 = (LG.k1_b4.in_mem_model != nil && LG.k1_b4.B > 1) ? &LG.k1_b4 : NULL;
        float clean_logit = (LG.cfg.k1_clean_max_pii > 1e-5f && LG.cfg.k1_clean_max_pii < 0.9999f)
            ? logf(LG.cfg.k1_clean_max_pii / (1.0f - LG.cfg.k1_clean_max_pii)) : -1e9f;
        lp_run_pipelined(k1_sl1, slN_k0, wins, all_w, nwin,
            ^(int b, size_t widx, const LoopAneSlot *sl, const LoopAneBuf *ab) {
                const LoopWin *w = &wins[widx];
                LoopSurfLayout l35 = sl->l_out35;
                const uint8_t *po = ab->p_out35 + (size_t)b * l35.batch_stride;
                const uint16_t *zn = (const uint16_t *)(po + 33 * l35.plane_stride);
                int W = sl->W;
                float max_z = -1e9f;
                for (int t = 0; t < W; t++) {
                    if (!w->vm[t]) continue;
                    float z = lp_f16_to_f32(zn[t]);
                    if (z > max_z) max_z = z;
                }
                if (max_z < clean_logit && LG.t2_loops == 0) {
                    LG.win_k1_clean++;
                } else {
                    LG.win_k1_pii++;
                    lp_scatter_win(widx, po, l35, NULL, (LoopSurfLayout){0}, 0, d_t1,
                                   segs, win_head, docs, doc_lp, doc_hr, doc_depth, doc_has_hr);
                }
            });
    } else
#if defined(PF_METAL)
    if (LG.is_nano && LG.metal_ready) {
        /* Hetero Direct-ANE B=16 || Metal B=64 work-stealing for ultra (k=0) on multi-window batches! */
        int use_ultra_hetero = (LG.t1_loops == 0 && LG.t2_loops == 0 && nwin >= 32 &&
                                LG.k1_b4.in_mem_model != nil && LG.k1_b4.B >= 8 &&
                                getenv("PF_NO_HETERO") == NULL);
        int bchunk = 128;
        /* Only materialize/copy 25MB/batch h_read when SpanDecisionRefiner can actually change a span or Tier-3 judge is active! */
        int refiner_active = (LG.has_refiner &&
                              (LG.cfg.keep_thr > 0.0f || LG.cfg.recat_thr <= 1.0f || LG.judge_url[0] != '\0'));
        int want_hr = (refiner_active && (LG.t2_loops >= 2 || LG.t1_loops >= 2)) ? 1 : 0;
        int C_dim = LG.c_dim;
        MetalStageBuf *mb = lp_mstage_get(bchunk, want_hr);
        if (use_ultra_hetero) {
            LoopAneSlot *slN = &LG.k1_b4;
            int BN = slN->B;
            __block size_t next_idx = 0;
            __block pthread_mutex_t q_mu = PTHREAD_MUTEX_INITIALIZER;
            __block pthread_mutex_t post_mu = PTHREAD_MUTEX_INITIALIZER;
            const float ultra_clean_logit = -6.0f; /* p_pii < 0.0025: provably exact all-O */
            dispatch_group_t grp = dispatch_group_create();
            dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

            /* Thread 1: Direct-ANE B=16 worker */
            dispatch_group_async(grp, q, ^{
                int grabbed = 0;
                for (;;) {
                    size_t st = 0; int cnt = 0;
                    pthread_mutex_lock(&q_mu);
                    size_t rem = nwin - next_idx;
                    if (rem < (size_t)(BN * 2) && grabbed > 0) {
                        pthread_mutex_unlock(&q_mu);
                        break;
                    }
                    if (rem >= (size_t)BN) {
                        st = next_idx; cnt = BN; next_idx += (size_t)BN; grabbed++;
                    } else {
                        pthread_mutex_unlock(&q_mu);
                        break;
                    }
                    pthread_mutex_unlock(&q_mu);

                    lp_fill_batch(slN, 0, wins, all_w + st, cnt);
                    lp_eval_buf(slN, 0);

                    pthread_mutex_lock(&post_mu);
                    LG.win_ane += (size_t)cnt;
                    const LoopAneBuf *ab = &slN->bufs[0];
                    LoopSurfLayout l35 = slN->l_out35;
                    for (int b = 0; b < cnt; b++) {
                        size_t widx = st + (size_t)b;
                        const LoopWin *w = &wins[widx];
                        const uint8_t *po = ab->p_out35 + (size_t)b * l35.batch_stride;
                        const uint16_t *zn = (const uint16_t *)(po + 33 * l35.plane_stride);
                        float max_z = -1e9f;
                        for (int t = 0; t < slN->W; t++) {
                            if (!w->vm[t]) continue;
                            float z = lp_f16_to_f32(zn[t]);
                            if (z > max_z) max_z = z;
                        }
                        if (max_z < ultra_clean_logit) {
                            LG.win_k1_clean++;
                        } else {
                            LG.win_k1_pii++;
                            lp_scatter_win(widx, po, l35, NULL, (LoopSurfLayout){0}, 0, d_t1,
                                           segs, win_head, docs, doc_lp, doc_hr, doc_depth, doc_has_hr);
                        }
                    }
                    pthread_mutex_unlock(&post_mu);
                }
            });

            /* Thread 2 (caller): Metal GPU B=64 worker */
            for (;;) {
                size_t st = 0; int cnt = 0;
                pthread_mutex_lock(&q_mu);
                size_t rem = nwin - next_idx;
                if (rem == 0) { pthread_mutex_unlock(&q_mu); break; }
                cnt = (rem >= (size_t)bchunk) ? bchunk : (int)rem;
                st = next_idx; next_idx += (size_t)cnt;
                pthread_mutex_unlock(&q_mu);
                for (int b = 0; b < cnt; b++) {
                    const LoopWin *w = &wins[st + (size_t)b];
                    memcpy(mb->ids + (size_t)b * LOOP_W, w->ids, LOOP_W * sizeof(int32_t));
                    memcpy(mb->seg + (size_t)b * LOOP_W, w->seg, LOOP_W * sizeof(int32_t));
                    memcpy(mb->vm  + (size_t)b * LOOP_W, w->vm,  LOOP_W * sizeof(uint8_t));
                    memcpy(mb->sdet + (size_t)b * LOOP_W * PF_SDET_CH, w->sdet, LOOP_W * PF_SDET_CH * sizeof(float));
                }
                double tm0 = loop_now_ms();
                int ok = pf_loop_nano_metal_run(mb->ids, mb->seg, mb->vm, mb->sdet, cnt, 0, mb->o35, NULL);
                LG.metal_ms += loop_now_ms() - tm0;
                if (!ok) continue;
                pthread_mutex_lock(&post_mu);
                LG.win_metal += (size_t)cnt;
                for (int b = 0; b < cnt; b++) {
                    size_t widx = st + (size_t)b;
                    const LoopWin *w = &wins[widx];
                    const float *o35b = mb->o35 + (size_t)b * LOOP_W * LOOP_NOUT;
                    float max_z = -1e9f;
                    for (int t = 0; t < LOOP_W; t++) {
                        if (!w->vm[t]) continue;
                        float z = o35b[t * LOOP_NOUT + 33];
                        if (z > max_z) max_z = z;
                    }
                    if (max_z < ultra_clean_logit) {
                        LG.win_k1_clean++;
                    } else {
                        LG.win_k1_pii++;
                        lp_scatter_win_f32(widx, o35b, NULL, 0, d_t1,
                                           segs, win_head, docs, doc_lp, doc_hr, doc_depth, doc_has_hr);
                    }
                }
                pthread_mutex_unlock(&post_mu);
            }
            dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
            pthread_mutex_destroy(&q_mu);
            pthread_mutex_destroy(&post_mu);
        } else {
        for (size_t wi0 = 0; wi0 < nwin; wi0 += (size_t)bchunk) {
            int cnt = (wi0 + (size_t)bchunk <= nwin) ? bchunk : (int)(nwin - wi0);
            for (int b = 0; b < cnt; b++) {
                const LoopWin *w = &wins[wi0 + (size_t)b];
                memcpy(mb->ids + (size_t)b * LOOP_W, w->ids, LOOP_W * sizeof(int32_t));
                memcpy(mb->seg + (size_t)b * LOOP_W, w->seg, LOOP_W * sizeof(int32_t));
                memcpy(mb->vm  + (size_t)b * LOOP_W, w->vm,  LOOP_W * sizeof(uint8_t));
                memcpy(mb->sdet + (size_t)b * LOOP_W * PF_SDET_CH, w->sdet, LOOP_W * PF_SDET_CH * sizeof(float));
            }
            double tm0 = loop_now_ms();
            if (LG.t2_loops > LG.t1_loops) {
                int ok = pf_loop_nano_metal_run_adaptive(mb->ids, mb->seg, mb->vm, mb->sdet, cnt,
                                                         LG.t1_loops, LG.t2_loops,
                                                         LG.cfg.k1_clean_max_pii, LG.cfg.k1_exit_thr,
                                                         mb->o35, want_hr ? mb->hr : NULL, mb->status);
                LG.metal_ms += loop_now_ms() - tm0;
                if (!ok) {
                    fprintf(stderr, "pf_loop: Metal adaptive batch failed (wi0=%zu cnt=%d)\n", wi0, cnt);
                    continue;
                }
                LG.win_metal += (size_t)cnt;
                for (int b = 0; b < cnt; b++) {
                    size_t widx = wi0 + (size_t)b;
                    uint8_t st = mb->status[b];
                    if (st == 0) {
                        LG.win_k1_clean++;
                    } else if (st == 1) {
                        LG.win_k1_pii++;
                        lp_scatter_win_f32(widx, mb->o35 + (size_t)b * LOOP_W * LOOP_NOUT, NULL, 0, d_t1,
                                           segs, win_head, docs, doc_lp, doc_hr, doc_depth, doc_has_hr);
                    } else {
                        LG.win_t2_run++;
                        const float *hrp = (want_hr && mb->hr) ? (mb->hr + (size_t)b * LOOP_W * (size_t)C_dim) : NULL;
                        lp_scatter_win_f32(widx, mb->o35 + (size_t)b * LOOP_W * LOOP_NOUT, hrp, want_hr, d_t2,
                                           segs, win_head, docs, doc_lp, doc_hr, doc_depth, doc_has_hr);
                    }
                }
            } else {
                int ok = pf_loop_nano_metal_run(mb->ids, mb->seg, mb->vm, mb->sdet, cnt, LG.t1_loops,
                                                mb->o35, want_hr ? mb->hr : NULL);
                LG.metal_ms += loop_now_ms() - tm0;
                if (!ok) {
                    fprintf(stderr, "pf_loop: Metal batch failed (wi0=%zu cnt=%d)\n", wi0, cnt);
                    continue;
                }
                LG.win_metal += (size_t)cnt;
                const float fixed_clean_logit = -6.0f; /* p_pii < 0.0025: provably exact all-O */
                for (int b = 0; b < cnt; b++) {
                    size_t widx = wi0 + (size_t)b;
                    const LoopWin *w = &wins[widx];
                    const float *o35b = mb->o35 + (size_t)b * LOOP_W * LOOP_NOUT;
                    float max_z = -1e9f;
                    for (int t = 0; t < LOOP_W; t++) {
                        if (!w->vm[t]) continue;
                        float z = o35b[t * LOOP_NOUT + 33];
                        if (z > max_z) max_z = z;
                    }
                    if (max_z < fixed_clean_logit) {
                        LG.win_k1_clean++;
                    } else {
                        LG.win_k1_pii++;
                        const float *hrp = (want_hr && mb->hr) ? (mb->hr + (size_t)b * LOOP_W * (size_t)C_dim) : NULL;
                        lp_scatter_win_f32(widx, o35b, hrp, want_hr, d_t1,
                                           segs, win_head, docs, doc_lp, doc_hr, doc_depth, doc_has_hr);
                    }
                }
            }
        }
        }
    } else
#endif
    {
    lp_run_stage(k1_sl1, &LG.k1_b4, 1, 0, wins, all_w, nwin,
        ^(int b, size_t widx, const LoopAneSlot *sl, const LoopAneBuf *ab) {
            const LoopWin *w = &wins[widx];
            LoopSurfLayout l35 = sl->l_out35;
            const uint8_t *po = ab->p_out35 + (size_t)b * l35.batch_stride;
            const uint16_t *zn = (const uint16_t *)(po + 33 * l35.plane_stride);
            const uint16_t *ze = (const uint16_t *)(po + 34 * l35.plane_stride);
            int W = sl->W;
            float max_p = 0.0f, min_e = 1.0f;
            for (int t = 0; t < W; t++) {
                if (!w->vm[t]) continue;
                float pp = lp_sigmoid(lp_f16_to_f32(zn[t]));
                float pe = lp_sigmoid(lp_f16_to_f32(ze[t]));
                if (pp > max_p) max_p = pp;
                if (pe < min_e) min_e = pe;
            }
            if (max_p < LG.cfg.k1_clean_max_pii && (LG.t2_loops == 0 || min_e >= fminf(0.85f, LG.cfg.k1_exit_thr))) {
                LG.win_k1_clean++;
            } else if (LG.t2_loops == 0 || min_e >= LG.cfg.k1_exit_thr) {
                LG.win_k1_pii++;
                lp_scatter_win(widx, po, l35, NULL, (LoopSurfLayout){0}, 0, d_t1,
                               segs, win_head, docs, doc_lp, doc_hr, doc_depth, doc_has_hr);
            } else {
                t2_w[n_t2++] = widx;
            }
        },
        ^(size_t widx, const float *o35, const float *hr) {
            (void)hr;
            const LoopWin *w = &wins[widx];
            float max_p = 0.0f, min_e = 1.0f;
            for (int t = 0; t < LOOP_W; t++) {
                if (!w->vm[t]) continue;
                float pp = lp_sigmoid(o35[t * LOOP_NOUT + 33]);
                float pe = lp_sigmoid(o35[t * LOOP_NOUT + 34]);
                if (pp > max_p) max_p = pp;
                if (pe < min_e) min_e = pe;
            }
            if (max_p < LG.cfg.k1_clean_max_pii && (LG.t2_loops == 0 || min_e >= fminf(0.85f, LG.cfg.k1_exit_thr))) {
                LG.win_k1_clean++;
            } else if (LG.t2_loops == 0 || min_e >= LG.cfg.k1_exit_thr) {
                LG.win_k1_pii++;
                lp_scatter_win_f32(widx, o35, NULL, 0, d_t1,
                                   segs, win_head, docs, doc_lp, doc_hr, doc_depth, doc_has_hr);
            } else {
                t2_w[n_t2++] = widx;
            }
        }
#if defined(PF_METAL)
        , (LG.t2_loops >= 2) ? ^(size_t widx, uint8_t st, const float *o35, const float *hr) {
            if (st == 0) {
                LG.win_k1_clean++;
            } else if (st == 1) {
                LG.win_k1_pii++;
                lp_scatter_win_f32(widx, o35, NULL, 0, d_t1,
                                   segs, win_head, docs, doc_lp, doc_hr, doc_depth, doc_has_hr);
            } else {
                LG.win_t2_run++;
                lp_scatter_win_f32(widx, o35, hr, 1, d_t2,
                                   segs, win_head, docs, doc_lp, doc_hr, doc_depth, doc_has_hr);
            }
        } : nil
#endif
    );

    /* 4. Tier 2 (k=2 in fast / k=4 in strict): ONLY ANE-escalated windows (Metal already finished T2!) */
    if (n_t2 > 0 && LG.t2_b1.in_mem_model) {
        lp_run_stage(&LG.t2_b1, &LG.t2_b4, LG.t2_loops, 1, wins, t2_w, n_t2,
            ^(int b, size_t widx, const LoopAneSlot *sl, const LoopAneBuf *ab) {
                LG.win_t2_run++;
                const uint8_t *po = ab->p_out35 + (size_t)b * sl->l_out35.batch_stride;
                const uint8_t *ph = ab->p_hread + (size_t)b * sl->l_hread.batch_stride;
                lp_scatter_win(widx, po, sl->l_out35, ph, sl->l_hread, 1, d_t2,
                               segs, win_head, docs, doc_lp, doc_hr, doc_depth, doc_has_hr);
            },
            ^(size_t widx, const float *o35, const float *hr) {
                LG.win_t2_run++;
                lp_scatter_win_f32(widx, o35, hr, 1, d_t2,
                                   segs, win_head, docs, doc_lp, doc_hr, doc_depth, doc_has_hr);
            }
#if defined(PF_METAL)
            , nil
#endif
        );
    }
    }

    /* 5. Exact CRF33 Viterbi + <0.01ms SpanDecisionRefiner (on k4-escalated docs) + Optional Tier-3 Judge */
    int C = LG.c_dim;
    void (^decode_doc)(size_t) = ^(size_t d) {
        if (!doc_lp[d] || docs[d].n_tok == 0) return;
        TokSpan *tsp = NULL;
        size_t ntsp = lp_crf_viterbi_spans(doc_lp[d], docs[d].n_tok, &tsp);
        if (ntsp == 0) { free(tsp); return; }

        if (!doc_hr[d] || !LG.has_refiner) {
            /* Exited directly at k=1: emit exact CRF33 spans directly! */
            PfLoopSpan *out = (PfLoopSpan *)malloc(ntsp * sizeof(PfLoopSpan));
            for (size_t i = 0; i < ntsp; i++) {
                out[i] = (PfLoopSpan){docs[d].tok_s[tsp[i].ts], docs[d].tok_e[tsp[i].te - 1], tsp[i].cat, 0.99f};
            }
            free(tsp);
            spans_out[d] = out;
            nspans_out[d] = ntsp;
            return;
        }

        /* k=4 escalated doc: run <0.01ms SpanDecisionRefiner + optional Tier-3 Conformal Judge! */
        float *feat = (float *)malloc((size_t)(3 * C + PF_SDET_CH) * sizeof(float));
        PfLoopSpan *kept = NULL; size_t n_kept = 0, cap_kept = 0;
        PfLoopSpan *unc  = NULL; size_t n_unc  = 0, cap_unc  = 0;

        for (size_t i = 0; i < ntsp; i++) {
            size_t ts = tsp[i].ts, te = tsp[i].te;
            int cat = tsp[i].cat;
            size_t bs = docs[d].tok_s[ts], be = docs[d].tok_e[te - 1];
            /* Guard against partially-zero doc_hr on mixed Tier-1/Tier-2 long documents! */
            int hr_valid = (doc_has_hr[d] != NULL);
            if (hr_valid) {
                for (size_t t = ts; t < te; t++) {
                    if (!doc_has_hr[d][t]) { hr_valid = 0; break; }
                }
            }
            if (!hr_valid) {
                if (n_kept == cap_kept) { cap_kept = cap_kept ? cap_kept * 2 : 16; kept = (PfLoopSpan *)realloc(kept, cap_kept * sizeof(PfLoopSpan)); }
                kept[n_kept++] = (PfLoopSpan){bs, be, cat, 0.99f};
                continue;
            }
            memcpy(feat,         doc_hr[d] + ts * (size_t)C,       (size_t)C * sizeof(float));
            memcpy(feat + C,     doc_hr[d] + (te - 1) * (size_t)C, (size_t)C * sizeof(float));
            float *hm = feat + 2 * C;
            memset(hm, 0, (size_t)C * sizeof(float));
            float inv = 1.0f / (float)(te - ts);
            for (size_t t = ts; t < te; t++) {
                const float *ht = doc_hr[d] + t * (size_t)C;
                for (int c = 0; c < C; c++) hm[c] += ht[c] * inv;
            }
            float *sdm = feat + 3 * C;
            memset(sdm, 0, PF_SDET_CH * sizeof(float));
            for (size_t t = ts; t < te; t++) {
                const float *st_p = doc_sdet[d] + t * PF_SDET_CH;
                for (int c = 0; c < PF_SDET_CH; c++) if (st_p[c] > sdm[c]) sdm[c] = st_p[c];
            }

            float pk = 0.0f, pc[8];
            lp_eval_span_refiner(feat, &pk, pc);
            int best_c = 0; float max_pc = pc[0];
            for (int c = 1; c < 8; c++) if (pc[c] > max_pc) { max_pc = pc[c]; best_c = c; }
            int final_c = (max_pc >= LG.cfg.recat_thr) ? best_c : cat;

            int is_unc = (LG.judge_url[0] != '\0') &&
                         ((pk >= LG.cfg.t3_p_lo && pk <= LG.cfg.t3_p_hi) ||
                          (pk >= LG.cfg.t3_p_lo && max_pc < LG.cfg.t3_cat_thr));
            if (is_unc) {
                if (n_unc == cap_unc) { cap_unc = cap_unc ? cap_unc * 2 : 8; unc = (PfLoopSpan *)realloc(unc, cap_unc * sizeof(PfLoopSpan)); }
                unc[n_unc++] = (PfLoopSpan){bs, be, final_c, pk};
            } else if (pk >= LG.cfg.keep_thr) {
                if (n_kept == cap_kept) { cap_kept = cap_kept ? cap_kept * 2 : 16; kept = (PfLoopSpan *)realloc(kept, cap_kept * sizeof(PfLoopSpan)); }
                kept[n_kept++] = (PfLoopSpan){bs, be, final_c, pk};
            }
        }
        if (n_unc > 0) lp_tier3_adjudicate(&docs[d], unc, n_unc, &kept, &n_kept, &cap_kept, timeout_ms);
        free(feat); free(unc); free(tsp);
        spans_out[d] = kept;
        nspans_out[d] = n_kept;
    };

    if (ndoc >= 16 && !LG.judge_url[0]) {
        dispatch_apply(ndoc, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), decode_doc);
    } else {
        for (size_t d = 0; d < ndoc; d++) decode_doc(d);
    }

    for (size_t d = 0; d < ndoc; d++) { free(doc_sdet[d]); free(doc_lp[d]); free(doc_hr[d]); free(doc_depth[d]); free(doc_has_hr[d]); }
    free(doc_sdet); free(doc_lp); free(doc_hr); free(doc_depth); free(doc_has_hr);
    free(wins); free(win_head); free(segs); free(all_w); free(t2_w);

    LG.total_docs += ndoc;
    LG.total_ms += loop_now_ms() - t_all;
}

void pf_loop_print_stats(void) {
    if (!LG.ready) return;
    size_t tot_w = LG.win_k1_clean + LG.win_k1_pii + LG.win_t2_run;
    double k1_pct = tot_w ? 100.0 * (double)(LG.win_k1_clean + LG.win_k1_pii) / (double)tot_w : 0.0;
    double avg_k  = tot_w ? ((double)(LG.win_k1_clean + LG.win_k1_pii) * (double)LG.t1_loops + (double)LG.win_t2_run * (double)LG.t2_loops) / (double)tot_w : 0.0;
    const char *eng = (LG.win_metal > 0 && LG.win_ane > 0) ? "ANE+Metal" : (LG.win_metal > 0 ? "Metal" : "ANE");
    fprintf(stderr,
            "pf-Loop %s (%s): %zu docs (%zu tok) | k1_exit=%.1f%% (clean=%zu pii=%zu k%d=%zu, avg_k=%.2f) | "
            "wins(ane=%zu metal=%zu) T3=%zu | total=%.1fms (ane=%.1fms metal=%.1fms prep=%.1fms t3=%.1fms load=%.1fms) | %.1fk tok/s\n",
            eng, LG.mode_name, LG.total_docs, LG.total_tok, k1_pct, LG.win_k1_clean, LG.win_k1_pii, LG.t2_loops, LG.win_t2_run, avg_k,
            LG.win_ane, LG.win_metal, LG.t3_spans, LG.total_ms, LG.ane_ms, LG.metal_ms, LG.prep_ms, LG.t3_ms, LG.load_ms,
            LG.total_ms > 0.0 ? (double)LG.total_tok / LG.total_ms : 0.0);
#ifdef PF_METAL
    if (LG.win_metal > 0) {
        if (LG.is_nano) pf_loop_nano_metal_print_stats();
        else pf_loop_metal_print_stats();
    }
#endif
}
