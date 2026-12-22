#ifndef PF_LOOP_NANO_METAL_H
#define PF_LOOP_NANO_METAL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Initialize native Metal FP16 Tensor-Core + Fused Flash-Gated-Attention engine for
 * pf-Loop-Nano (C=192, FF=512, nh=3) and pf-Loop-Pico (C=128, FF=384, nh=2).
 * Reads 'PFNC' flat FP16 core.f16 and reuses mmapped emb.f16, engram.q8, and vocab tables zero-copy!
 * Returns 1 on success, 0 if Metal or PFNC core.f16 is unavailable. */
int  pf_loop_nano_metal_init(const char *model_dir, int vocab,
                             const uint16_t *emb, size_t emb_bytes,
                             const void *engram, size_t engram_bytes,
                             const uint32_t *canon, const uint32_t *pref3,
                             const uint32_t *suff3, const uint32_t *shape,
                             uint64_t eng_mask);

int  pf_loop_nano_metal_is_ready(void);

/* Run B packed W=256 windows on Metal GPU for n_loops in {0..8}.
 *   ids[B*256], seg[B*256], vm[B*256], sdet[B*256*8]
 * Writes out35_out[B * 256 * 35] (FP32) and optional hr_out[B * 256 * C] (FP32, may be NULL).
 * Returns 1 on success, 0 on failure. */
int  pf_loop_nano_metal_run(const int32_t *ids, const int32_t *seg, const uint8_t *vm,
                            const float *sdet, int B, int n_loops,
                            float *out35_out, float *hr_out);

/* Single-pass zero-recompute adaptive Metal continuation:
 *   - Runs gather + Prelude + pre_gate ONCE for all B windows.
 *   - If t1_loops == 0: evaluates k=0 head, exits confident clean/PII windows immediately,
 *     compacts ONLY escalated windows in VRAM, and runs k=1..t2_loops!
 *   - If t1_loops >= 1: runs k=t1_loops, exits confident windows, escalates remaining to t2_loops!
 * status_out[b]: 0 = T1 clean exit, 1 = T1 confident PII exit, 2 = escalated to t2_loops.
 * hr_out (optional, may be NULL) receives FP32 head h_read for escalated windows. */
int  pf_loop_nano_metal_run_adaptive(const int32_t *ids, const int32_t *seg, const uint8_t *vm,
                                     const float *sdet, int B, int t1_loops, int t2_loops,
                                     float clean_max_pii, float t1_exit_thr,
                                     float *out35_out, float *hr_out, uint8_t *status_out);

void pf_loop_nano_metal_print_stats(void);

#ifdef __cplusplus
}
#endif

#endif /* PF_LOOP_NANO_METAL_H */
