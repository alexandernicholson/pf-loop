#ifndef PF_METAL_H
#define PF_METAL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const void *attn_norm, *qkv_w, *qkv_b, *sinks;
    const void *attn_out_w, *attn_out_b, *mlp_norm, *gate_w, *gate_b;
    const void *w1, *b1, *w2, *b2;
} MetalLayerPtrs;

typedef struct {
    void *st_base;      /* page-aligned mmap base of model.safetensors */
    size_t st_size;     /* file size in bytes */
    const void *emb, *fnorm, *unemb;
    MetalLayerPtrs L[8];
    int ff;             /* expert intermediate width (640, or <640 after --trim) */
    int trimmed;        /* 1 if L[l].w1/b1/w2 are heap-allocated outside st_base */
} MetalWeights;

/* Initialize Metal device, compile shaders, bind weights and allocate buffers.
 * Returns 1 on success, 0 if Metal/Apple9 is unavailable (falls back to CPU). */
int metal_init(const MetalWeights *w, int cap, int max_rope, const float *rc, const float *rs);

/* Run one packed batch forward pass on Metal GPU. Writes [T][33] fp32 log-probs to lp_out. */
void metal_forward(const int32_t *ids, const int *pos, const int *sst, const int *sen,
                   int T, float skip_beta, float *lp_out);

/* Async double-buffered API (slots 0 and 1) for pipelined batch execution. */
void metal_submit(int slot, const int32_t *ids, const int *pos, const int *sst, const int *sen,
                  int T, float skip_beta);
void metal_wait(int slot, float *lp_out, int T);

/* Print GPU info / per-phase summary if requested. */
const char *metal_device_name(void);
void metal_print_stats(void);

#ifdef __cplusplus
}
#endif

#endif
