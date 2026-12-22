#ifndef PF_LOOP_METAL_H
#define PF_LOOP_METAL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Initialize native Metal FP16 Tensor-Core + Fused Flash-DiffAttnV2 engine for pf-Loop.
 * Reuses already-mmapped emb.f16, engram.q8, and vocab hash tables via zero-copy Metal buffers!
 * Returns 1 on success, 0 if Metal or core.f16 is unavailable. */
int  pf_loop_metal_init(const char *model_dir, int c_dim, int vocab,
                        const uint16_t *emb, size_t emb_bytes,
                        const void *engram, size_t engram_bytes,
                        const uint32_t *canon, const uint32_t *pref3,
                        const uint32_t *suff3, const uint32_t *shape,
                        uint64_t eng_mask);

int  pf_loop_metal_is_ready(void);

/* Run B packed W=256 windows on Metal GPU for n_loops (1, 2, or 4).
 *   ids[B*256], seg[B*256], vm[B*256], sdet[B*256*8]
 * Writes:
 *   out35_out[B * 256 * 35]  (FP32, token-major: [b*256 + t][0..34])
 *   h_read_out[B * 256 * C]  (optional FP32, token-major; may be NULL when not needed)
 * Returns 1 on success, 0 on failure. */
int  pf_loop_metal_run(const int32_t *ids, const int32_t *seg, const uint8_t *vm,
                       const float *sdet, int B, int n_loops,
                       float *out35_out, float *h_read_out);

/* Single-pass zero-recompute adaptive Metal continuation (k=1 -> k=t2_loops):
 * Runs gather + Prelude + Pre-gate + kg0/kg1 + Loop 0 ONCE for all B windows, exits confident
 * clean/PII windows immediately, compacts ONLY escalated windows in GPU VRAM, and resumes
 * directly at Loop 1 (saving ~58% of Tier-2 GPU work in fast mode, ~35% in strict mode!).
 * status_out[b]: 0 = k=1 clean exit, 1 = k=1 confident PII exit, 2 = escalated to t2_loops. */
int  pf_loop_metal_run_adaptive(const int32_t *ids, const int32_t *seg, const uint8_t *vm,
                                const float *sdet, int B, int t2_loops,
                                float clean_max_pii, float k1_exit_thr,
                                float *out35_out, float *h_read_out, uint8_t *status_out);

void pf_loop_metal_print_stats(void);

#ifdef __cplusplus
}
#endif

#endif /* PF_LOOP_METAL_H */
