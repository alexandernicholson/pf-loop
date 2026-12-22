/* pf_ane.m — Direct AppleNeuralEngine.framework PII screener & v3 Engram-33 Conformal Cascade.
 *
 * Bypasses CoreML entirely: compiles & caches MIL + FP16/W8A8 weights via _ANEInMemoryModel,
 * maps IOSurfaces once, and executes via _ANEClient doEvaluateDirectWithModel:.
 *
 * Supports:
 * - v1/v2 (9-ch binary PII screener, c_dim=192/256): clean-skip + window-level +-256 slice routing.
 * - v3 (Engram + FactorEngram + Chorus + 33-class BIOES Conformal Cascade):
 *     * 6-head bidirectional multiplicative-XOR N-gram Engram lookup (INT8+FP16 mmap table, NEON gather)
 *     * Two-sided Conformal Selective Deferral:
 *         1. Confident clean window -> skip 1.5B MoE completely
 *         2. Confident PII window   -> write exact 33-class log-probs directly for CPU BIOES Viterbi (0 Metal/SME2!)
 *         3. Ambiguous window       -> defer +-256-tok slice to 1.5B Metal+SME2 teacher
 */
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <objc/message.h>
#include "pf_ane.h"
#include <dlfcn.h>
#include <math.h>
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

#define ANE_MAX_C     512
#define ANE_MAX_DMEM  128
#define ANE_W         256
#define ANE_GAP       5
#define ANE_STR       224
#define ANE_VOCAB     200064
#define ANE_NC        33
#define ANE_QOS       0x21u   /* QOS_CLASS_USER_INTERACTIVE */

#define FP16_ZERO     0x0000u
#define FP16_ONE      0x3C00u
#define FP16_NEG1E4   0xF0E2u /* -10000.0 in IEEE 754 binary16 */

/* Exact Engram constants shared bit-for-bit with train/screener_v3.py & train/screener_v4.py */
#define ENG_BOS       0u
#define ENG_EOS       1u
#define ENG_PAD       2u
#define ENG_BOS_BYTE  0x11111111u
#define ENG_EOS_BYTE  0x22222222u
#define ENG_M1        0x9E3779B97F4A7C15ULL
#define ENG_M2        0xBF58476D1CE4E5B9ULL
#define ENG_M3        0x94D049BB133111EBULL
#define ENG_SEED_BP   0xC6A4A7935BD1E995ULL
#define ENG_SEED_BR   0x517CC1B727220A95ULL
#define ENG_SEED_SH   0x9E3779B185EBCA87ULL
#define ENG_INV_SQRT6 0.4082482904638630f
#define ENG_INV_SQRT8 0.3535533905932738f

static const uint64_t ENG_SEEDS[6] = {
    0x243F6A8885A308D3ULL, /* h0: left bigram (t-1, t) */
    0x13198A2E03707344ULL, /* h1: right bigram (t, t+1) */
    0xA4093822299F31D0ULL, /* h2: left trigram (t-2, t-1, t) */
    0x082EFA98EC4E6C89ULL, /* h3: center trigram (t-1, t, t+1) */
    0x452821E638D01377ULL, /* h4: right trigram (t, t+1, t+2) */
    0xBE5466CF34E90C6CULL, /* h5: skip bigram (t-1, t+1) */
};

typedef struct __attribute__((packed)) {
    uint16_t scale_f16;
    int8_t   q[64];
} EngramRowQ8;

_Static_assert(sizeof(EngramRowQ8) == 66, "EngramRowQ8 must be 66 bytes");

static double ane_now_ms(void) {
    struct timeval tv; gettimeofday(&tv, NULL);
    return tv.tv_sec * 1e3 + tv.tv_usec * 1e-3;
}

static inline float f16_to_f32(uint16_t h) {
#if defined(__aarch64__)
    __fp16 v; memcpy(&v, &h, 2);
    return (float)v;
#else
    uint32_t s = ((uint32_t)h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t out;
    if (e == 0) out = s;
    else if (e == 31) out = s | 0x7F800000u | (m << 13);
    else out = s | ((e + 112u) << 23) | (m << 13);
    float f; memcpy(&f, &out, 4);
    return f;
#endif
}

static inline uint32_t eng_mix2(uint64_t seed, uint32_t a, uint32_t b, uint64_t mask) {
    uint64_t h = seed ^ ((uint64_t)a * ENG_M1) ^ ((uint64_t)b * ENG_M2);
    h = (h ^ (h >> 30)) * ENG_M3;
    return (uint32_t)((h ^ (h >> 31)) & mask);
}

static inline uint32_t eng_mix3(uint64_t seed, uint32_t a, uint32_t b, uint32_t c, uint64_t mask) {
    uint64_t h = seed ^ ((uint64_t)a * ENG_M1) ^ ((uint64_t)b * ENG_M2) ^ ((uint64_t)c * ENG_M3);
    h = (h ^ (h >> 30)) * ENG_M2;
    return (uint32_t)((h ^ (h >> 31)) & mask);
}

typedef struct {
    size_t width, height, channels, batches;
    size_t row_stride, plane_stride, batch_stride, bytes;
} SurfLayout;

typedef struct {
    id request;          /* _ANERequest (mapped once) */
    IOSurfaceRef s_x, s_em, s_vm, s_am, s_out;
    uint8_t *p_x, *p_em, *p_vm, *p_am, *p_out;
} AneBuf;

typedef struct {
    id in_mem_model;     /* _ANEInMemoryModel */
    id loaded_model;     /* _ANEModel */
    SurfLayout l_x, l_em, l_vm, l_am, l_out;
    AneBuf bufs[2];      /* double-buffered for B>1: CPU prep(k+1) overlaps ANE pred(k) */
    int nbuf;
    int B;
} AneDirectSlot;

static struct {
    int ready;
    int fw_ok;
    int version;         /* 1/2 (binary 9-ch) or 3 (Engram + 33-ch Conformal Cascade) */
    int c_dim;           /* 192 or 256 */
    int d_mem;           /* 0 (v1/v2) or 64 (v3) */
    int n_out;           /* 9 (v1/v2) or 33 (v3) or 34 (v3.5/v4) */
    int eng_heads;       /* 6 (v3/v3.5) or 8 (v4 byte-polynomial + shape trigram) */
    uint64_t eng_mask;   /* engram_slots - 1 */
    id client;           /* _ANEClient sharedConnection */
    char dir[1024];
    float thresh_logit;
    float direct_margin; /* v3: direct-PII conformal margin threshold (>=900 disables direct PII) */
    float fok_max_thr;   /* v3.5: Decoupled Type-2 FoK max error-logit threshold (<=-900 disables) */
    char mode_name[16];
    const uint16_t *emb;
    size_t emb_bytes;
    const uint32_t *canon;
    const uint32_t *pref3;  /* v4: byte-polynomial first-3-byte hash */
    const uint32_t *suff3;  /* v4: byte-polynomial last-3-byte hash */
    const uint32_t *shape;  /* v4: structural byte-shape class */
    size_t canon_bytes;
    const EngramRowQ8 *engram;
    size_t engram_bytes;
    AneDirectSlot b1, b16;
    /* Stats */
    size_t total_docs, clean_docs, direct_docs, deferred_docs;
    size_t total_tok, deferred_tok;
    double total_ms, prep_ms, pred_ms, load_ms;
    int calls;
} AG;

static int parse_json_float(const char *s, const char *key, float *out) {
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(s, pat);
    if (!p) return 0;
    p = strchr(p + strlen(pat), ':');
    if (!p) return 0;
    *out = (float)strtod(p + 1, NULL);
    return 1;
}

static int parse_json_sub_float(const char *s, const char *section, const char *key, float *out) {
    char spat[64];
    snprintf(spat, sizeof spat, "\"%s\"", section);
    const char *sp = strstr(s, spat);
    if (!sp) return 0;
    const char *ob = strchr(sp + strlen(spat), '{');
    if (!ob) return 0;
    const char *cb = strchr(ob, '}');
    char kpat[64];
    snprintf(kpat, sizeof kpat, "\"%s\"", key);
    const char *kp = strstr(ob, kpat);
    if (!kp || (cb && kp > cb)) return 0;
    const char *col = strchr(kp + strlen(kpat), ':');
    if (!col || (cb && col > cb)) return 0;
    *out = (float)strtod(col + 1, NULL);
    return 1;
}

static SurfLayout read_layout(NSDictionary *d) {
    SurfLayout L;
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

static IOSurfaceRef make_surface(size_t bytes) {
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

static int ane_load_framework(void) {
    if (AG.fw_ok) return 1;
    void *h = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine",
                     RTLD_NOW | RTLD_GLOBAL);
    if (!h) return 0;
    if (!NSClassFromString(@"_ANEClient") || !NSClassFromString(@"_ANEInMemoryModel") ||
        !NSClassFromString(@"_ANEInMemoryModelDescriptor") || !NSClassFromString(@"_ANERequest") ||
        !NSClassFromString(@"_ANEIOSurfaceObject")) return 0;
    AG.client = ((id(*)(id, SEL))objc_msgSend)(NSClassFromString(@"_ANEClient"), sel_registerName("sharedConnection"));
    if (!AG.client) return 0;
    AG.fw_ok = 1;
    return 1;
}

static void unload_slot(AneDirectSlot *sl) {
    if (!sl->in_mem_model) return;
    @autoreleasepool {
        NSError *err = nil;
        if (sl->loaded_model && AG.client) {
            ((BOOL(*)(id, SEL, id, id, id, id, NSError **))objc_msgSend)(
                AG.client, sel_registerName("sessionHintWithModel:hint:options:report:error:"),
                sl->loaded_model, @"ANEHintClientSessionStop", @{}, nil, &err);
            for (int k = 0; k < sl->nbuf; k++) {
                if (sl->bufs[k].request)
                    ((void(*)(id, SEL, id, id))objc_msgSend)(
                        AG.client, sel_registerName("unmapIOSurfacesWithModel:request:"),
                        sl->loaded_model, sl->bufs[k].request);
            }
        }
        ((BOOL(*)(id, SEL, unsigned int, NSError **))objc_msgSend)(
            sl->in_mem_model, sel_registerName("unloadWithQoS:error:"), ANE_QOS, &err);
        for (int k = 0; k < 2; k++) {
            sl->bufs[k].request = nil;
            if (sl->bufs[k].s_x)   { CFRelease(sl->bufs[k].s_x);   sl->bufs[k].s_x = NULL; }
            if (sl->bufs[k].s_em)  { CFRelease(sl->bufs[k].s_em);  sl->bufs[k].s_em = NULL; }
            if (sl->bufs[k].s_vm)  { CFRelease(sl->bufs[k].s_vm);  sl->bufs[k].s_vm = NULL; }
            if (sl->bufs[k].s_am)  { CFRelease(sl->bufs[k].s_am);  sl->bufs[k].s_am = NULL; }
            if (sl->bufs[k].s_out) { CFRelease(sl->bufs[k].s_out); sl->bufs[k].s_out = NULL; }
        }
        sl->nbuf = 0;
        sl->loaded_model = nil;
        sl->in_mem_model = nil;
    }
}

static void ane_cleanup(void) {
    unload_slot(&AG.b1);
    unload_slot(&AG.b16);
}

static int load_direct_slot(AneDirectSlot *sl, const char *mlmodelc_dir, int B) {
    if (sl->in_mem_model) return 1;
    if (!ane_load_framework()) return 0;
    double t0 = ane_now_ms();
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
                model, sel_registerName("loadWithQoS:options:error:"), ANE_QOS, @{}, &err);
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
                model, sel_registerName("compileWithQoS:options:error:"), ANE_QOS, @{}, &err);
            [fm removeItemAtPath:tmpDir error:nil];
            if (!comp) return 0;
            err = nil;
            loaded_ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
                model, sel_registerName("loadWithQoS:options:error:"), ANE_QOS, @{}, &err);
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
        NSUInteger want_in = (AG.d_mem > 0) ? 4 : 3;
        if (!inList || inList.count != want_in || !outList || outList.count != 1) return 0;

        sl->l_out = read_layout(outList[0]);
        if ((int)sl->l_out.channels != AG.n_out) return 0;

        int nbuf = (B > 1) ? 2 : 1;
        for (int k = 0; k < nbuf; k++) {
            AneBuf *ab = &sl->bufs[k];
            NSMutableArray *inObjs = [NSMutableArray arrayWithCapacity:want_in];
            NSMutableArray *inIdx  = [NSMutableArray arrayWithCapacity:want_in];
            for (NSUInteger i = 0; i < inList.count; i++) {
                NSDictionary *entry = inList[i];
                NSString *nm = entry[@"Name"];
                SurfLayout L = read_layout(entry);
                IOSurfaceRef s = make_surface(L.bytes);
                if (!s) return 0;
                if ([nm isEqualToString:@"x"])          { ab->s_x  = s; sl->l_x  = L; ab->p_x  = (uint8_t *)IOSurfaceGetBaseAddress(s); }
                else if ([nm isEqualToString:@"e_mem"]) { ab->s_em = s; sl->l_em = L; ab->p_em = (uint8_t *)IOSurfaceGetBaseAddress(s); }
                else if ([nm isEqualToString:@"vmask"]) { ab->s_vm = s; sl->l_vm = L; ab->p_vm = (uint8_t *)IOSurfaceGetBaseAddress(s); }
                else if ([nm isEqualToString:@"amask"]) { ab->s_am = s; sl->l_am = L; ab->p_am = (uint8_t *)IOSurfaceGetBaseAddress(s); }
                else { CFRelease(s); return 0; }
                id obj = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(cSurf, sel_registerName("objectWithIOSurface:"), s);
                [inObjs addObject:obj];
                [inIdx addObject:@(i)];
            }
            if (!ab->s_x || !ab->s_vm || !ab->s_am) return 0;
            if (AG.d_mem > 0 && (!ab->s_em || (int)sl->l_em.channels != AG.d_mem)) return 0;
            if ((int)sl->l_x.channels != AG.c_dim) return 0;

            ab->s_out = make_surface(sl->l_out.bytes);
            if (!ab->s_out) return 0;
            ab->p_out = (uint8_t *)IOSurfaceGetBaseAddress(ab->s_out);
            id outObj = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(cSurf, sel_registerName("objectWithIOSurface:"), ab->s_out);

            id req = ((id(*)(id, SEL, id, id, id, id, id, id, id, id))objc_msgSend)(
                cReq, sel_registerName("requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:sharedEvents:"),
                inObjs, inIdx, @[outObj], @[@0], nil, nil, @0, nil);
            if (!req) return 0;

            err = nil;
            BOOL mapped = ((BOOL(*)(id, SEL, id, id, BOOL, NSError **))objc_msgSend)(
                AG.client, sel_registerName("mapIOSurfacesWithModel:request:cacheInference:error:"),
                loaded, req, YES, &err);
            if (!mapped) return 0;
            ab->request = req;
        }

        ((BOOL(*)(id, SEL, id, id, id, id, NSError **))objc_msgSend)(
            AG.client, sel_registerName("sessionHintWithModel:hint:options:report:error:"),
            loaded, @"ANEHintClientSessionStart", @{}, nil, &err);

        sl->in_mem_model = model;
        sl->loaded_model = loaded;
        sl->nbuf = nbuf;
        sl->B = B;
        AG.load_ms += ane_now_ms() - t0;
        return 1;
    }
}

static void *mmap_exact(const char *path, size_t want_bytes) {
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

int ane_init(const char *model_dir, const char *mode, float custom_thresh,
             float custom_direct_margin, int preload_b16) {
    if (AG.ready) return 1;
    snprintf(AG.dir, sizeof AG.dir, "%s", model_dir);
    snprintf(AG.mode_name, sizeof AG.mode_name, "%s", (mode && *mode) ? mode : "strict");

    char jpath[1200], epath[1200], b1path[1200], b16path[1200];
    snprintf(jpath,   sizeof jpath,   "%s/pf_screener.json", model_dir);
    snprintf(epath,   sizeof epath,   "%s/pf_screener_emb.f16", model_dir);
    snprintf(b1path,  sizeof b1path,  "%s/pf_screener_b1.mlmodelc", model_dir);
    snprintf(b16path, sizeof b16path, "%s/pf_screener_b16.mlmodelc", model_dir);

    FILE *jf = fopen(jpath, "rb");
    if (!jf) return 0;
    char jbuf[4096];
    size_t jn = fread(jbuf, 1, sizeof(jbuf) - 1, jf);
    fclose(jf);
    jbuf[jn] = 0;

    float ver_f = 2.0f, c_f = 192.0f, dmem_f = 0.0f, nout_f = 9.0f, eslots_f = 1048576.0f, eheads_f = 6.0f;
    parse_json_float(jbuf, "version", &ver_f);
    parse_json_float(jbuf, "c_dim", &c_f);
    parse_json_float(jbuf, "d_mem", &dmem_f);
    parse_json_float(jbuf, "n_out", &nout_f);
    parse_json_float(jbuf, "engram_slots", &eslots_f);
    parse_json_float(jbuf, "engram_heads", &eheads_f);

    int c_dim = (int)c_f;
    if (c_dim <= 0 || c_dim > ANE_MAX_C || (c_dim & 7) != 0) return 0;
    AG.version   = (int)ver_f;
    AG.c_dim     = c_dim;
    AG.d_mem     = (int)dmem_f;
    AG.n_out     = (int)nout_f;
    AG.eng_heads = ((int)eheads_f == 8) ? 8 : 6;
    size_t eng_slots = (size_t)eslots_f;
    if (AG.d_mem > 0 && (AG.d_mem != 64 || eng_slots == 0 || (eng_slots & (eng_slots - 1)) != 0)) return 0;
    AG.eng_mask = (uint64_t)(eng_slots - 1);

    float thr = -2.0f;
    if (custom_thresh > -900.0f) {
        thr = custom_thresh;
        snprintf(AG.mode_name, sizeof AG.mode_name, "custom");
    } else if (!parse_json_sub_float(jbuf, "thresholds_logit", AG.mode_name, &thr)) {
        if (!parse_json_sub_float(jbuf, "thresholds_logit", "strict", &thr) &&
            !parse_json_float(jbuf, AG.mode_name, &thr) &&
            !parse_json_float(jbuf, "strict", &thr)) return 0;
    }
    AG.thresh_logit = thr;

    float dmrg = 999.0f;
    float fok_thr = -999.0f;
    if (AG.n_out >= ANE_NC) {
        if (custom_direct_margin > -900.0f) {
            dmrg = custom_direct_margin;
            fok_thr = -999.0f; /* explicit --direct-margin or --no-direct-pii overrides FoK */
        } else {
            const char *mkey = (mode && *mode) ? mode : "strict";
            if (!parse_json_sub_float(jbuf, "thresholds_direct_margin", mkey, &dmrg))
                parse_json_sub_float(jbuf, "thresholds_direct_margin", "strict", &dmrg);
            if (AG.n_out == 34) {
                if (!parse_json_sub_float(jbuf, "thresholds_fok_max", mkey, &fok_thr))
                    parse_json_sub_float(jbuf, "thresholds_fok_max", "strict", &fok_thr);
            }
        }
    }
    AG.direct_margin = dmrg;
    AG.fok_max_thr = fok_thr;

    size_t want_emb = (size_t)ANE_VOCAB * (size_t)AG.c_dim * 2;
    void *m_emb = mmap_exact(epath, want_emb);
    if (!m_emb) return 0;
    AG.emb = (const uint16_t *)m_emb;
    AG.emb_bytes = want_emb;

    if (AG.d_mem > 0) {
        char cpath[1200], gpath[1200];
        snprintf(cpath, sizeof cpath, "%s/pf_screener_canon.u32", model_dir);
        snprintf(gpath, sizeof gpath, "%s/pf_screener_engram.q8", model_dir);
        size_t want_can = (size_t)ANE_VOCAB * sizeof(uint32_t) * (AG.eng_heads == 8 ? 4u : 1u);
        size_t want_eng = eng_slots * sizeof(EngramRowQ8);
        void *m_can = mmap_exact(cpath, want_can);
        void *m_eng = mmap_exact(gpath, want_eng);
        if (!m_can || !m_eng) {
            if (m_can) munmap(m_can, want_can);
            if (m_eng) munmap(m_eng, want_eng);
            munmap(m_emb, want_emb);
            return 0;
        }
        AG.canon = (const uint32_t *)m_can; AG.canon_bytes = want_can;
        if (AG.eng_heads == 8) {
            AG.pref3 = AG.canon + (size_t)ANE_VOCAB;
            AG.suff3 = AG.canon + (size_t)ANE_VOCAB * 2;
            AG.shape = AG.canon + (size_t)ANE_VOCAB * 3;
        } else {
            AG.pref3 = AG.suff3 = AG.shape = NULL;
        }
        AG.engram = (const EngramRowQ8 *)m_eng; AG.engram_bytes = want_eng;
    }

    int ok_load = 0;
    if (preload_b16 == 2) {
        ok_load = load_direct_slot(&AG.b1, b1path, 1);
        (void)load_direct_slot(&AG.b16, b16path, 16);
    } else {
        ok_load = preload_b16 ? load_direct_slot(&AG.b16, b16path, 16)
                              : load_direct_slot(&AG.b1,  b1path,  1);
    }
    if (!ok_load) {
        munmap((void *)AG.emb, AG.emb_bytes);
        if (AG.canon)  munmap((void *)AG.canon,  AG.canon_bytes);
        if (AG.engram) munmap((void *)AG.engram, AG.engram_bytes);
        return 0;
    }
    atexit(ane_cleanup);
    AG.ready = 1;
    return 1;
}

typedef struct {
    int win_idx, st, en;
    size_t doc_idx, doc_off;
} AneSeg;

typedef struct {
    int32_t ids[ANE_W];
    int16_t seg[ANE_W];
    int n_valid;
} AneWin;

#if defined(__aarch64__)
static inline void tr8x8_u16(const uint16_t *r0, const uint16_t *r1,
                             const uint16_t *r2, const uint16_t *r3,
                             const uint16_t *r4, const uint16_t *r5,
                             const uint16_t *r6, const uint16_t *r7,
                             uint16_t *dst, size_t dst_stride) {
    uint16x8_t a0 = vld1q_u16(r0), a1 = vld1q_u16(r1);
    uint16x8_t a2 = vld1q_u16(r2), a3 = vld1q_u16(r3);
    uint16x8_t a4 = vld1q_u16(r4), a5 = vld1q_u16(r5);
    uint16x8_t a6 = vld1q_u16(r6), a7 = vld1q_u16(r7);

    uint16x8_t b0 = vtrn1q_u16(a0, a1), b1 = vtrn2q_u16(a0, a1);
    uint16x8_t b2 = vtrn1q_u16(a2, a3), b3 = vtrn2q_u16(a2, a3);
    uint16x8_t b4 = vtrn1q_u16(a4, a5), b5 = vtrn2q_u16(a4, a5);
    uint16x8_t b6 = vtrn1q_u16(a6, a7), b7 = vtrn2q_u16(a6, a7);

    uint32x4_t c0 = vtrn1q_u32(vreinterpretq_u32_u16(b0), vreinterpretq_u32_u16(b2));
    uint32x4_t c1 = vtrn1q_u32(vreinterpretq_u32_u16(b1), vreinterpretq_u32_u16(b3));
    uint32x4_t c2 = vtrn2q_u32(vreinterpretq_u32_u16(b0), vreinterpretq_u32_u16(b2));
    uint32x4_t c3 = vtrn2q_u32(vreinterpretq_u32_u16(b1), vreinterpretq_u32_u16(b3));
    uint32x4_t c4 = vtrn1q_u32(vreinterpretq_u32_u16(b4), vreinterpretq_u32_u16(b6));
    uint32x4_t c5 = vtrn1q_u32(vreinterpretq_u32_u16(b5), vreinterpretq_u32_u16(b7));
    uint32x4_t c6 = vtrn2q_u32(vreinterpretq_u32_u16(b4), vreinterpretq_u32_u16(b6));
    uint32x4_t c7 = vtrn2q_u32(vreinterpretq_u32_u16(b5), vreinterpretq_u32_u16(b7));

    vst1q_u16(dst + 0 * dst_stride, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(c0), vreinterpretq_u64_u32(c4))));
    vst1q_u16(dst + 1 * dst_stride, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(c1), vreinterpretq_u64_u32(c5))));
    vst1q_u16(dst + 2 * dst_stride, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(c2), vreinterpretq_u64_u32(c6))));
    vst1q_u16(dst + 3 * dst_stride, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(c3), vreinterpretq_u64_u32(c7))));
    vst1q_u16(dst + 4 * dst_stride, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(c0), vreinterpretq_u64_u32(c4))));
    vst1q_u16(dst + 5 * dst_stride, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(c1), vreinterpretq_u64_u32(c5))));
    vst1q_u16(dst + 6 * dst_stride, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(c2), vreinterpretq_u64_u32(c6))));
    vst1q_u16(dst + 7 * dst_stride, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(c3), vreinterpretq_u64_u32(c7))));
}
#endif

typedef struct {
    const AneWin *wins;
    int n_use;
    const AneDirectSlot *sl;
    const AneBuf *ab;
} PrepCtx;

static void prep_win_fn(void *vctx, size_t b) {
    const PrepCtx *ctx = (const PrepCtx *)vctx;
    const AneDirectSlot *sl = ctx->sl;
    const AneBuf *ab = ctx->ab;
    const int C = AG.c_dim;
    uint16_t *x_dst  = (uint16_t *)(ab->p_x  + b * sl->l_x.batch_stride);
    uint16_t *vm_dst = (uint16_t *)(ab->p_vm + b * sl->l_vm.batch_stride);
    uint16_t *am_dst = (uint16_t *)(ab->p_am + b * sl->l_am.batch_stride);
    size_t x_ps = sl->l_x.plane_stride / 2;
    size_t am_rs = sl->l_am.row_stride / 2;

    static const uint16_t zeros[ANE_MAX_C] = {0};

#if defined(__aarch64__)
    uint16x8_t vneg = vdupq_n_u16(FP16_NEG1E4);
    for (int r = 0; r < ANE_W; r++) {
        uint16_t *row = am_dst + (size_t)r * am_rs;
        for (int c = 0; c < ANE_W; c += 8) vst1q_u16(row + c, vneg);
        row[r] = FP16_ZERO;
    }
#else
    for (int r = 0; r < ANE_W; r++) {
        uint16_t *row = am_dst + (size_t)r * am_rs;
        for (int c = 0; c < ANE_W; c++) row[c] = FP16_NEG1E4;
        row[r] = FP16_ZERO;
    }
#endif

    if ((int)b >= ctx->n_use) {
        memset(x_dst, 0, sl->l_x.batch_stride);
        if (ab->p_em) memset(ab->p_em + b * sl->l_em.batch_stride, 0, sl->l_em.batch_stride);
        memset(vm_dst, 0, ANE_W * 2);
        return;
    }

    const AneWin *w = &ctx->wins[b];
    const uint16_t *rows[ANE_W];
    for (int t = 0; t < ANE_W; t++) {
        if (w->seg[t] >= 0) {
            vm_dst[t] = FP16_ONE;
            int32_t id = w->ids[t];
            rows[t] = (id >= 0 && id < ANE_VOCAB) ? (AG.emb + (size_t)id * (size_t)C) : zeros;
        } else {
            vm_dst[t] = FP16_ZERO;
            rows[t] = zeros;
        }
    }

    for (int t = 0; t < ANE_W; ) {
        int s = w->seg[t];
        if (s < 0) { t++; continue; }
        int t1 = t + 1;
        while (t1 < ANE_W && w->seg[t1] == s) t1++;
        size_t len = (size_t)(t1 - t);
        for (int r = t; r < t1; r++)
            memset(am_dst + (size_t)r * am_rs + t, 0, len * 2);
        t = t1;
    }

#if defined(__aarch64__)
    for (int t = 0; t < ANE_W; t += 8) {
        for (int c = 0; c < C; c += 8) {
            tr8x8_u16(rows[t + 0] + c, rows[t + 1] + c, rows[t + 2] + c, rows[t + 3] + c,
                      rows[t + 4] + c, rows[t + 5] + c, rows[t + 6] + c, rows[t + 7] + c,
                      x_dst + (size_t)c * x_ps + t, x_ps);
        }
    }
#else
    for (int t = 0; t < ANE_W; t++)
        for (int c = 0; c < C; c++)
            x_dst[(size_t)c * x_ps + t] = rows[t][c];
#endif

    /* v3/v4 Bidirectional Multi-Head Token + Byte-Polynomial Engram Lookup + NEON INT8->FP16 Gather */
    if (ab->p_em && AG.d_mem == 64 && AG.canon && AG.engram) {
        const int nh = AG.eng_heads;
        const float inv_s = (nh == 8) ? ENG_INV_SQRT8 : ENG_INV_SQRT6;
        uint32_t cid[ANE_W], p3[ANE_W], s3[ANE_W], sh[ANE_W];
        for (int t = 0; t < ANE_W; t++) {
            int32_t id = w->ids[t];
            if (w->seg[t] >= 0 && id >= 0 && id < ANE_VOCAB) {
                cid[t] = AG.canon[id];
                if (nh == 8) { p3[t] = AG.pref3[id]; s3[t] = AG.suff3[id]; sh[t] = AG.shape[id]; }
            } else {
                cid[t] = ENG_PAD;
                if (nh == 8) { p3[t] = 0; s3[t] = 0; sh[t] = ENG_PAD; }
            }
        }
        uint32_t h_all[ANE_W][8];
        const uint64_t mask = AG.eng_mask;
        for (int t = 0; t < ANE_W; t++) {
            int s = w->seg[t];
            if (s < 0) continue;
            int same_m1 = (t >= 1 && w->seg[t - 1] == s);
            int same_m2 = (t >= 2 && w->seg[t - 2] == s);
            int same_p1 = (t + 1 < ANE_W && w->seg[t + 1] == s);
            int same_p2 = (t + 2 < ANE_W && w->seg[t + 2] == s);
            uint32_t c0  = cid[t];
            uint32_t cm1 = same_m1 ? cid[t - 1] : ENG_BOS;
            uint32_t cm2 = same_m2 ? cid[t - 2] : ENG_BOS;
            uint32_t cp1 = same_p1 ? cid[t + 1] : ENG_EOS;
            uint32_t cp2 = same_p2 ? cid[t + 2] : ENG_EOS;
            h_all[t][0] = eng_mix2(ENG_SEEDS[0], cm1, c0, mask);
            h_all[t][1] = eng_mix2(ENG_SEEDS[1], c0, cp1, mask);
            h_all[t][2] = eng_mix3(ENG_SEEDS[2], cm2, cm1, c0, mask);
            h_all[t][3] = eng_mix3(ENG_SEEDS[3], cm1, c0, cp1, mask);
            h_all[t][4] = eng_mix3(ENG_SEEDS[4], c0, cp1, cp2, mask);
            h_all[t][5] = eng_mix2(ENG_SEEDS[5], cm1, cp1, mask);
            if (nh == 8) {
                uint64_t sm1 = same_m1 ? (uint64_t)s3[t - 1] : (uint64_t)ENG_BOS_BYTE;
                uint64_t pp1 = same_p1 ? (uint64_t)p3[t + 1] : (uint64_t)ENG_EOS_BYTE;
                uint64_t hb_l = ENG_SEED_BP ^ (sm1 * ENG_M1) ^ ((uint64_t)p3[t] * ENG_M2) ^ ((uint64_t)s3[t] * ENG_M3);
                uint64_t hb_r = ENG_SEED_BR ^ ((uint64_t)s3[t] * ENG_M1) ^ (pp1 * ENG_M2);
                uint64_t hb = ((hb_l ^ hb_r) ^ ((hb_l ^ hb_r) >> 30)) * ENG_M2;
                h_all[t][6] = (uint32_t)((hb ^ (hb >> 31)) & mask);
                uint32_t shm1 = same_m1 ? sh[t - 1] : ENG_BOS;
                uint32_t shp1 = same_p1 ? sh[t + 1] : ENG_EOS;
                h_all[t][7] = eng_mix3(ENG_SEED_SH, shm1, sh[t], shp1, mask);
            }
        }
        uint16_t em_rows[ANE_W][64];
        for (int t = 0; t < ANE_W; t++) {
            if (t + 3 < ANE_W && w->seg[t + 3] >= 0) {
                for (int hd = 0; hd < nh; hd++)
                    __builtin_prefetch(&AG.engram[h_all[t + 3][hd]], 0, 0);
            }
            if (w->seg[t] < 0) {
                memset(em_rows[t], 0, sizeof em_rows[t]);
                continue;
            }
            const uint32_t *h = h_all[t];

#if defined(__aarch64__)
            float32x4_t acc[16];
            for (int k = 0; k < 16; k++) acc[k] = vdupq_n_f32(0.0f);
            for (int hd = 0; hd < nh; hd++) {
                const EngramRowQ8 *er = &AG.engram[h[hd]];
                float sc = f16_to_f32(er->scale_f16) * inv_s;
                const int8_t *qp = er->q;
                for (int blk = 0; blk < 4; blk++) {
                    int8x16_t v8 = vld1q_s8(qp + blk * 16);
                    int16x8_t lo16 = vmovl_s8(vget_low_s8(v8));
                    int16x8_t hi16 = vmovl_s8(vget_high_s8(v8));
                    acc[blk * 4 + 0] = vfmaq_n_f32(acc[blk * 4 + 0], vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), sc);
                    acc[blk * 4 + 1] = vfmaq_n_f32(acc[blk * 4 + 1], vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), sc);
                    acc[blk * 4 + 2] = vfmaq_n_f32(acc[blk * 4 + 2], vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), sc);
                    acc[blk * 4 + 3] = vfmaq_n_f32(acc[blk * 4 + 3], vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), sc);
                }
            }
            for (int blk = 0; blk < 8; blk++) {
                float16x4_t lo = vcvt_f16_f32(acc[blk * 2 + 0]);
                float16x4_t hi = vcvt_f16_f32(acc[blk * 2 + 1]);
                vst1q_u16(em_rows[t] + blk * 8, vreinterpretq_u16_f16(vcombine_f16(lo, hi)));
            }
#else
            float acc[64] = {0};
            for (int hd = 0; hd < nh; hd++) {
                const EngramRowQ8 *er = &AG.engram[h[hd]];
                float sc = f16_to_f32(er->scale_f16) * inv_s;
                for (int d = 0; d < 64; d++) acc[d] += (float)er->q[d] * sc;
            }
            for (int d = 0; d < 64; d++) {
                __fp16 fh = (__fp16)acc[d];
                memcpy(&em_rows[t][d], &fh, 2);
            }
#endif
        }

        uint16_t *em_dst = (uint16_t *)(ab->p_em + b * sl->l_em.batch_stride);
        size_t em_ps = sl->l_em.plane_stride / 2;
#if defined(__aarch64__)
        for (int t = 0; t < ANE_W; t += 8) {
            for (int c = 0; c < 64; c += 8) {
                tr8x8_u16(em_rows[t + 0] + c, em_rows[t + 1] + c, em_rows[t + 2] + c, em_rows[t + 3] + c,
                          em_rows[t + 4] + c, em_rows[t + 5] + c, em_rows[t + 6] + c, em_rows[t + 7] + c,
                          em_dst + (size_t)c * em_ps + t, em_ps);
            }
        }
#else
        for (int t = 0; t < ANE_W; t++)
            for (int c = 0; c < 64; c++)
                em_dst[(size_t)c * em_ps + t] = em_rows[t][c];
#endif
    }
}

static void ane_ensure_doc_lp(float **lp_ptr, size_t T) {
    if (*lp_ptr) return;
    float *lp = malloc(T * ANE_NC * sizeof(float));
    for (size_t t = 0; t < T; t++) {
        float *p = lp + t * ANE_NC;
        p[0] = 0.0f;
        for (int c = 1; c < ANE_NC; c++) p[c] = -30.0f;
    }
    *lp_ptr = lp;
}

/* Core pack + ANE execute + two-sided Conformal Cascade helper. */
static int ane_eval_common(const AneDoc *docs, size_t ndoc,
                           float *doc_max, uint8_t *doc_has_direct, uint8_t *doc_has_defer,
                           uint8_t *tok_flags, const size_t *doc_tok_off,
                           float *doc_cat_max) {
    size_t total_tok = 0;
    for (size_t d = 0; d < ndoc; d++) total_tok += docs[d].n;
    if (total_tok == 0) return 1;

    size_t cap_w = total_tok / ANE_STR + ndoc + 4;
    size_t cap_s = total_tok / ANE_STR + ndoc + 4;
    AneWin *wins = malloc(cap_w * sizeof *wins);
    AneSeg *segs = malloc(cap_s * sizeof *segs);
    size_t nwin = 0, nseg = 0;

    AneWin cur;
    for (int i = 0; i < ANE_W; i++) { cur.ids[i] = 0; cur.seg[i] = -1; }
    cur.n_valid = 0;
    int pos = 0, s_id = 0;

    for (size_t d = 0; d < ndoc; d++) {
        size_t T = docs[d].n;
        if (T == 0) continue;
        size_t off = 0;
        while (off < T) {
            size_t end = off + ANE_W < T ? off + ANE_W : T;
            int ln = (int)(end - off);
            int need = pos == 0 ? ln : (ANE_GAP + ln);
            if (pos > 0 && pos + need > ANE_W) {
                if (nwin == cap_w) { cap_w *= 2; wins = realloc(wins, cap_w * sizeof *wins); }
                wins[nwin++] = cur;
                for (int i = 0; i < ANE_W; i++) { cur.ids[i] = 0; cur.seg[i] = -1; }
                cur.n_valid = 0; pos = 0; s_id = 0;
            }
            if (pos > 0) pos += ANE_GAP;
            int st = pos, en = pos + ln;
            memcpy(cur.ids + st, docs[d].ids + off, (size_t)ln * 4);
            for (int i = st; i < en; i++) cur.seg[i] = (int16_t)s_id;
            if (nseg == cap_s) { cap_s *= 2; segs = realloc(segs, cap_s * sizeof *segs); }
            segs[nseg++] = (AneSeg){ (int)nwin, st, en, d, off };
            pos = en; cur.n_valid = pos; s_id++;
            if (end == T) break;
            off += ANE_STR;
            if (off + ANE_W >= T && end < T) {
                size_t tail = T > ANE_W ? T - ANE_W : 0;
                if (tail > off) off = tail;
            }
        }
    }
    if (pos > 0) {
        if (nwin == cap_w) { cap_w *= 2; wins = realloc(wins, cap_w * sizeof *wins); }
        wins[nwin++] = cur;
    }

    AneDirectSlot *sl = NULL;
    char path[1200];
    if (nwin <= 6) {
        snprintf(path, sizeof path, "%s/pf_screener_b1.mlmodelc", AG.dir);
        if (load_direct_slot(&AG.b1, path, 1)) sl = &AG.b1;
    }
    if (!sl) {
        snprintf(path, sizeof path, "%s/pf_screener_b16.mlmodelc", AG.dir);
        if (load_direct_slot(&AG.b16, path, 16)) sl = &AG.b16;
        else {
            snprintf(path, sizeof path, "%s/pf_screener_b1.mlmodelc", AG.dir);
            if (load_direct_slot(&AG.b1, path, 1)) sl = &AG.b1;
        }
    }
    if (!sl) { free(wins); free(segs); return 0; }

    size_t *w_seg_st = calloc(nwin + 1, sizeof(size_t));
    for (size_t s = 0; s < nseg; s++) w_seg_st[segs[s].win_idx + 1]++;
    for (size_t w = 0; w < nwin; w++) w_seg_st[w + 1] += w_seg_st[w];

    int B = sl->B;
    NSDictionary *emptyOpts = @{};
    SEL evalSel = sel_registerName("doEvaluateDirectWithModel:options:request:qos:error:");
    const float thr = AG.thresh_logit;
    const float dmrg = AG.direct_margin;
    const float fok_thr = AG.fok_max_thr;
    const int is_v3 = (AG.n_out >= ANE_NC);
    const int has_fok = (AG.n_out == 34 && fok_thr > -900.0f);
    const size_t out_ps = sl->l_out.plane_stride / 2;
    int all_ok = 1;

    /* Double-buffered ANE pipelining: overlap CPU NEON prep(k+1) with ANE eval(k) when B>1! */
    dispatch_group_t prep_grp = (sl->nbuf == 2) ? dispatch_group_create() : nil;
    dispatch_queue_t prep_q   = (sl->nbuf == 2) ? dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0) : nil;
    PrepCtx async_ctx = {0};
    int async_pending = 0;

    for (size_t w0 = 0, bidx = 0; w0 < nwin; w0 += (size_t)B, bidx++) {
        int n_use = (int)(nwin - w0 < (size_t)B ? nwin - w0 : (size_t)B);
        int cur = (sl->nbuf == 2) ? (int)(bidx & 1) : 0;
        const AneBuf *ab = &sl->bufs[cur];

        double tp0 = ane_now_ms();
        if (async_pending) {
            dispatch_group_wait(prep_grp, DISPATCH_TIME_FOREVER);
            async_pending = 0;
        } else {
            PrepCtx pctx = { wins + w0, n_use, sl, ab };
            if (B > 1) dispatch_apply_f((size_t)B, DISPATCH_APPLY_AUTO, &pctx, prep_win_fn);
            else prep_win_fn(&pctx, 0);
        }
        double tp1 = ane_now_ms();
        AG.prep_ms += tp1 - tp0;

        /* Kick off prep(k+1) into the alternate buffer concurrently with ANE pred(k)! */
        if (sl->nbuf == 2 && w0 + (size_t)B < nwin) {
            size_t wn = w0 + (size_t)B;
            int n_nxt = (int)(nwin - wn < (size_t)B ? nwin - wn : (size_t)B);
            async_ctx = (PrepCtx){ wins + wn, n_nxt, sl, &sl->bufs[cur ^ 1] };
            async_pending = 1;
            PrepCtx *actx_p = &async_ctx;
            dispatch_group_async(prep_grp, prep_q, ^{
                dispatch_apply_f((size_t)B, DISPATCH_APPLY_AUTO, actx_p, prep_win_fn);
            });
        }

        NSError *err = nil;
        BOOL ok = ((BOOL(*)(id, SEL, id, id, id, unsigned int, NSError **))objc_msgSend)(
            AG.client, evalSel, sl->loaded_model, emptyOpts, ab->request, ANE_QOS, &err);
        double tp2 = ane_now_ms();
        AG.pred_ms += tp2 - tp1;
        AG.calls++;
        if (!ok) { all_ok = 0; break; }

        for (int bi = 0; bi < n_use; bi++) {
            size_t wi = w0 + (size_t)bi;
            const uint16_t *ch_base = (const uint16_t *)(ab->p_out + (size_t)bi * sl->l_out.batch_stride);
            for (size_t si = w_seg_st[wi]; si < w_seg_st[wi + 1]; si++) {
                const AneSeg *sg = &segs[si];
                size_t d = sg->doc_idx;
                int L = sg->en - sg->st;

                if (!is_v3) {
                    /* v1/v2 9-channel binary screener path (ch0 = any_pii logit) */
                    float mx = -1e9f;
                    if (tok_flags) {
                        uint8_t *tf = tok_flags + doc_tok_off[d] + sg->doc_off;
                        for (int t = sg->st; t < sg->en; t++) {
                            float v = f16_to_f32(ch_base[t]);
                            if (v > mx) mx = v;
                            if (v >= thr) tf[t - sg->st] = 1;
                        }
                    } else {
                        for (int t = sg->st; t < sg->en; t++) {
                            float v = f16_to_f32(ch_base[t]);
                            if (v > mx) mx = v;
                        }
                    }
                    if (doc_max && mx > doc_max[d]) doc_max[d] = mx;
                    if (mx >= thr && doc_has_defer) doc_has_defer[d] = 1;
                } else {
                    /* v3/v3.5 33-class BIOES Conformal Cascade (+ optional 34th Decoupled Type-2 FoK channel) */
                    float seg_max_any = -1e9f;
                    float seg_min_mrg = 1e9f;
                    float seg_fok_max = -1e9f;
                    float tok_any[ANE_W];
                    float tok_mrg[ANE_W];
                    float tok_fok[ANE_W];
                    int skip = (sg->doc_off == 0) ? 0 : (L / 4 < 16 ? L / 4 : 16);
                    for (int k = 0; k < L; k++) {
                        int t = sg->st + k;
                        float lg0 = f16_to_f32(ch_base[t]);
                        float top1 = lg0, top2 = -1e9f;
                        float mx_pii = -1e9f;
                        float lgp[ANE_NC];
                        lgp[0] = lg0;
                        for (int c = 1; c < ANE_NC; c++) {
                            float v = f16_to_f32(ch_base[(size_t)c * out_ps + t]);
                            lgp[c] = v;
                            if (v > mx_pii) mx_pii = v;
                            if (v > top1) { top2 = top1; top1 = v; }
                            else if (v > top2) { top2 = v; }
                        }
                        float la;
                        /* Exact mathematical bound: logsumexp(32 vals) <= mx_pii + log(32) = mx_pii + 3.46574 */
                        float ub = (mx_pii + 3.46574f) - lg0;
                        if (ub < thr && !doc_cat_max) {
                            la = ub;
                        } else if (ub < -9.0f && doc_cat_max) {
                            la = ub;
                        } else {
                            float sum_pii = 0.0f;
                            for (int c = 1; c < ANE_NC; c++) sum_pii += expf(lgp[c] - mx_pii);
                            la = (mx_pii + logf(sum_pii)) - lg0;
                            if (doc_cat_max) {
                                float den = expf(lg0 - top1);
                                float ex[ANE_NC];
                                for (int c = 1; c < ANE_NC; c++) { ex[c] = expf(lgp[c] - top1); den += ex[c]; }
                                float inv = 1.0f / den;
                                float *cm = doc_cat_max + d * 8;
                                for (int cat = 0; cat < 8; cat++) {
                                    float pc = (ex[1 + 4 * cat] + ex[2 + 4 * cat] +
                                                ex[3 + 4 * cat] + ex[4 + 4 * cat]) * inv;
                                    if (pc > cm[cat]) cm[cat] = pc;
                                }
                            }
                        }
                        float mrg = top1 - top2;
                        tok_any[k] = la;
                        tok_mrg[k] = mrg;
                        if (la > seg_max_any) seg_max_any = la;
                        if (mrg < seg_min_mrg) seg_min_mrg = mrg;
                        if (has_fok) {
                            float fk = f16_to_f32(ch_base[(size_t)33 * out_ps + t]);
                            tok_fok[k] = fk;
                            if (fk > seg_fok_max) seg_fok_max = fk;
                        }
                    }
                    if (doc_max && seg_max_any > doc_max[d]) doc_max[d] = seg_max_any;
                    if (seg_max_any < thr) continue; /* Confident clean segment! */

                    int accept_direct = (docs[d].lp_out != NULL) &&
                        (has_fok ? (seg_fok_max <= fok_thr) : (seg_min_mrg >= dmrg));
                    if (accept_direct) {
                        /* Confident Direct ANE 33-Class PII Fast-Exit! Write exact log_softmax to doc lp. */
                        ane_ensure_doc_lp(docs[d].lp_out, docs[d].n);
                        float *dlp = *docs[d].lp_out;
                        for (int k = skip; k < L; k++) {
                            size_t pos_d = sg->doc_off + (size_t)k;
                            if (pos_d >= docs[d].n) break;
                            int t = sg->st + k;
                            float lgp[ANE_NC];
                            float mx = -1e9f;
                            for (int c = 0; c < ANE_NC; c++) {
                                float v = f16_to_f32(ch_base[(size_t)c * out_ps + t]);
                                lgp[c] = v;
                                if (v > mx) mx = v;
                            }
                            float s = 0.0f;
                            for (int c = 0; c < ANE_NC; c++) s += expf(lgp[c] - mx);
                            float lse = mx + logf(s);
                            float *dst = dlp + pos_d * ANE_NC;
                            for (int c = 0; c < ANE_NC; c++) dst[c] = lgp[c] - lse;
                        }
                        if (doc_has_direct) doc_has_direct[d] = 1;
                    } else {
                        /* Ambiguous segment -> defer to 1.5B Metal+SME2 teacher */
                        if (doc_has_defer) doc_has_defer[d] = 1;
                        if (tok_flags) {
                            uint8_t *tf = tok_flags + doc_tok_off[d] + sg->doc_off;
                            for (int k = 0; k < L; k++) {
                                if (tok_any[k] >= thr || (has_fok ? (tok_fok[k] > fok_thr) : (tok_mrg[k] < dmrg)))
                                    tf[k] = 1;
                            }
                        }
                    }
                }
            }
        }
    }

    if (async_pending) dispatch_group_wait(prep_grp, DISPATCH_TIME_FOREVER);
    free(w_seg_st); free(wins); free(segs);
    return all_ok;
}

void ane_screen_docs_ex(const AneDoc *docs, size_t ndoc, uint8_t *flags_out,
                        float *scores_out, float *cat_scores_out) {
    if (cat_scores_out && ndoc > 0) memset(cat_scores_out, 0, ndoc * 8 * sizeof(float));
    if (!AG.ready || ndoc == 0) {
        for (size_t d = 0; d < ndoc; d++) {
            flags_out[d] = 1;
            if (scores_out) scores_out[d] = 10.0f;
        }
        return;
    }
    double t_start = ane_now_ms();
    size_t total_tok = 0;
    for (size_t d = 0; d < ndoc; d++) total_tok += docs[d].n;

    float *doc_max = malloc(ndoc * sizeof(float));
    uint8_t *has_dir = calloc(ndoc, 1);
    uint8_t *has_def = calloc(ndoc, 1);
    for (size_t d = 0; d < ndoc; d++) doc_max[d] = -1e9f;

    if (!ane_eval_common(docs, ndoc, doc_max, has_dir, has_def, NULL, NULL, cat_scores_out)) {
        for (size_t d = 0; d < ndoc; d++) { doc_max[d] = 10.0f; has_def[d] = 1; }
    }

    size_t n_clean = 0, n_dir = 0, n_def = 0, tok_def = 0;
    for (size_t d = 0; d < ndoc; d++) {
        if (scores_out) scores_out[d] = doc_max[d];
        if (docs[d].n == 0 || (!has_def[d] && !has_dir[d])) {
            flags_out[d] = 0;
            n_clean++;
        } else if (!has_def[d] && has_dir[d]) {
            flags_out[d] = 2; /* Direct ANE 33-class PII! */
            n_dir++;
        } else {
            /* Any ambiguous window -> defer whole doc to 1.5B teacher (free any partial ANE lp) */
            if (docs[d].lp_out && *docs[d].lp_out) { free(*docs[d].lp_out); *docs[d].lp_out = NULL; }
            flags_out[d] = 1;
            n_def++;
            tok_def += docs[d].n;
        }
    }

    AG.total_docs += ndoc;
    AG.clean_docs += n_clean;
    AG.direct_docs += n_dir;
    AG.deferred_docs += n_def;
    AG.total_tok += total_tok;
    AG.deferred_tok += tok_def;
    AG.total_ms += ane_now_ms() - t_start;
    free(doc_max); free(has_dir); free(has_def);
}

void ane_screen_docs(const AneDoc *docs, size_t ndoc, uint8_t *flags_out, float *scores_out) {
    ane_screen_docs_ex(docs, ndoc, flags_out, scores_out, NULL);
}

void ane_screen_slices(const AneDoc *docs, size_t ndoc, size_t pad_tok,
                       AneSlice **slices_out, size_t *nslices_out) {
    if (!AG.ready || ndoc == 0) {
        AneSlice *sl = calloc(ndoc ? ndoc : 1, sizeof *sl);
        size_t ns = 0;
        for (size_t d = 0; d < ndoc; d++)
            if (docs[d].n > 0) sl[ns++] = (AneSlice){ d, 0, docs[d].n };
        *slices_out = sl; *nslices_out = ns;
        return;
    }
    double t_start = ane_now_ms();
    size_t *doc_off = malloc((ndoc + 1) * sizeof(size_t));
    size_t total_tok = 0;
    for (size_t d = 0; d < ndoc; d++) { doc_off[d] = total_tok; total_tok += docs[d].n; }
    doc_off[ndoc] = total_tok;

    float *doc_max = malloc(ndoc * sizeof(float));
    uint8_t *has_dir = calloc(ndoc, 1);
    uint8_t *has_def = calloc(ndoc, 1);
    for (size_t d = 0; d < ndoc; d++) doc_max[d] = -1e9f;
    uint8_t *tok_flags = calloc(total_tok ? total_tok : 1, 1);

    int ok = ane_eval_common(docs, ndoc, doc_max, has_dir, has_def, tok_flags, doc_off, NULL);

    size_t cap = ndoc + 64, ns = 0;
    AneSlice *out = malloc(cap * sizeof *out);
    size_t n_clean = 0, n_dir = 0, n_def = 0, tok_def = 0;

    for (size_t d = 0; d < ndoc; d++) {
        size_t T = docs[d].n;
        if (T == 0) { n_clean++; continue; }
        if (!ok) {
            if (docs[d].lp_out && *docs[d].lp_out) { free(*docs[d].lp_out); *docs[d].lp_out = NULL; }
            if (ns == cap) { cap *= 2; out = realloc(out, cap * sizeof *out); }
            out[ns++] = (AneSlice){ d, 0, T };
            n_def++; tok_def += T;
            continue;
        }
        if (!has_def[d]) {
            if (has_dir[d]) n_dir++;
            else            n_clean++;
            continue; /* Handled 100% on ANE (clean skip OR direct 33-class PII)! */
        }
        n_def++;
        if (T <= 2 * pad_tok + 128) {
            /* Short/medium ambiguous doc: defer whole doc to 1.5B teacher */
            if (docs[d].lp_out && *docs[d].lp_out) { free(*docs[d].lp_out); *docs[d].lp_out = NULL; }
            if (ns == cap) { cap *= 2; out = realloc(out, cap * sizeof *out); }
            out[ns++] = (AneSlice){ d, 0, T };
            tok_def += T;
        } else {
            /* Long doc: merge +-pad_tok slices ONLY around ambiguous tokens (preserving any direct-PII windows in *lp_out!) */
            const uint8_t *tf = tok_flags + doc_off[d];
            size_t cur_st = 0, cur_en = 0;
            int open_iv = 0;
            for (size_t t = 0; t < T; t++) {
                if (!tf[t]) continue;
                size_t st = t > pad_tok ? t - pad_tok : 0;
                size_t en = t + pad_tok + 1 < T ? t + pad_tok + 1 : T;
                if (!open_iv) {
                    cur_st = st; cur_en = en; open_iv = 1;
                } else if (st <= cur_en + 64) {
                    if (en > cur_en) cur_en = en;
                } else {
                    if (ns == cap) { cap *= 2; out = realloc(out, cap * sizeof *out); }
                    out[ns++] = (AneSlice){ d, cur_st, cur_en };
                    tok_def += cur_en - cur_st;
                    cur_st = st; cur_en = en;
                }
            }
            if (open_iv) {
                if (ns == cap) { cap *= 2; out = realloc(out, cap * sizeof *out); }
                out[ns++] = (AneSlice){ d, cur_st, cur_en };
                tok_def += cur_en - cur_st;
            }
        }
    }

    AG.total_docs += ndoc;
    AG.clean_docs += n_clean;
    AG.direct_docs += n_dir;
    AG.deferred_docs += n_def;
    AG.total_tok += total_tok;
    AG.deferred_tok += tok_def;
    AG.total_ms += ane_now_ms() - t_start;

    free(doc_off); free(doc_max); free(has_dir); free(has_def); free(tok_flags);
    *slices_out = out; *nslices_out = ns;
}

void ane_print_stats(void) {
    if (!AG.ready || AG.total_tok == 0) return;
    double nd = (double)(AG.total_docs ? AG.total_docs : 1);
    double skip_doc = 100.0 * (double)AG.clean_docs / nd;
    double dir_doc  = 100.0 * (double)AG.direct_docs / nd;
    double ane_tok  = 100.0 * (double)(AG.total_tok - AG.deferred_tok) / (double)AG.total_tok;
    double tps = AG.total_ms > 0 ? AG.total_tok * 1e3 / AG.total_ms : 0.0;
    if (AG.n_out == 34 && AG.fok_max_thr > -900.0f) {
        fprintf(stderr, "ane v%d engram%d-34+fok c=%d (%s, thr=%+.3f, fok<=%+.2f): %zu/%zu clean (%.1f%%) + %zu direct-PII (%.1f%%), %.1f%% tok on ANE | "
                "ane %.1fms (prep %.1fms + pred %.1fms, %.0f tok/s) | load %.1fms\n",
                AG.version, AG.eng_heads, AG.c_dim, AG.mode_name, AG.thresh_logit, AG.fok_max_thr,
                AG.clean_docs, AG.total_docs, skip_doc, AG.direct_docs, dir_doc, ane_tok,
                AG.total_ms, AG.prep_ms, AG.pred_ms, tps, AG.load_ms);
    } else if (AG.n_out >= ANE_NC) {
        fprintf(stderr, "ane v%d engram-33 c=%d (%s, thr=%+.3f, mrg>=%.2f): %zu/%zu clean (%.1f%%) + %zu direct-PII (%.1f%%), %.1f%% tok on ANE | "
                "ane %.1fms (prep %.1fms + pred %.1fms, %.0f tok/s) | load %.1fms\n",
                AG.version, AG.c_dim, AG.mode_name, AG.thresh_logit, AG.direct_margin,
                AG.clean_docs, AG.total_docs, skip_doc, AG.direct_docs, dir_doc, ane_tok,
                AG.total_ms, AG.prep_ms, AG.pred_ms, tps, AG.load_ms);
    } else {
        fprintf(stderr, "ane direct c=%d (%s, thr=%+.3f): %zu/%zu docs skipped (%.1f%%), %.1f%% tok skipped | "
                "ane %.1fms (prep %.1fms + pred %.1fms, %.0f tok/s) | load %.1fms\n",
                AG.c_dim, AG.mode_name, AG.thresh_logit,
                AG.clean_docs, AG.total_docs, skip_doc, ane_tok,
                AG.total_ms, AG.prep_ms, AG.pred_ms, tps, AG.load_ms);
    }
}
