#ifndef PF_LOOP_H
#define PF_LOOP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    size_t start;  /* UTF-8 byte start in doc text */
    size_t end;    /* UTF-8 byte end in doc text */
    int    cat;    /* 0..7 category index */
    float  conf;   /* calibrated p_keep probability */
} PfLoopSpan;

typedef struct {
    const char     *text;
    size_t          text_len;
    const int32_t  *ids;
    const uint32_t *tok_s;   /* UTF-8 byte start per token [n_tok] */
    const uint32_t *tok_e;   /* UTF-8 byte end per token [n_tok] */
    size_t          n_tok;
} PfLoopDoc;

/* Initialize standalone pf-Loop 3-tier conformal cascade from model_dir (contains pf_loop.json).
 * mode: "fast" (default, k1->k2), "strict" (k1->k4), or "turbo" (k=1 only).
 * judge_url (optional, NULL/empty disables Tier 3): OpenAI-compatible POST /v1/decisions endpoint.
 * judge_model (optional): model name for Tier-3 adjudication (default "nemotron-3.5-decision-8b").
 * metal_mode: 0 = Direct ANE only (~5 W), 1 = Auto Hetero (sub-ms ANE + Metal GPU co-execution),
 *             2 = Metal-preferred.
 * Returns 1 if loaded cleanly, 0 if model_dir is not a pf-Loop package or ANE unavailable. */
int  pf_loop_init(const char *model_dir, const char *mode,
                  const char *judge_url, const char *judge_model,
                  int preload_b4, int metal_mode);

int  pf_loop_is_ready(void);

/* Run adaptive 3-tier pf-Loop cascade on ndoc tokenized documents:
 *   Tier 1A: k=1 ANE clean reflex (0.62 ms B=1 / 445k tok/s B=16)
 *   Tier 1B: k=1..2 ANE reflex + packed shared state [h0||h1||h2] (1.13 ms B=1 / 230k tok/s B=16)
 *   Tier 2 : k=3..4 ANE shared-state continuation (zero recompute) + exact CRF33 + <0.01ms SpanRefiner
 *   Tier 3 : Optional Decision API adjudication strictly for non-singleton conformal sets |C_2(s)|>=2
 * Allocates spans_out[d] (caller frees each non-NULL entry) and writes counts to nspans_out[d]. */
void pf_loop_run_docs(const PfLoopDoc *docs, size_t ndoc,
                      PfLoopSpan **spans_out, size_t *nspans_out,
                      int timeout_ms);

void pf_loop_print_stats(void);

#ifdef __cplusplus
}
#endif

#endif /* PF_LOOP_H */
