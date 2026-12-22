#ifndef PF_ANE_H
#define PF_ANE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const int32_t *ids;
    size_t n;
    float **lp_out;   /* optional: if non-NULL and v3 direct-PII accepts doc/window, ANE writes T*33 log-probs here */
} AneDoc;

typedef struct {
    size_t doc_idx;   /* index into docs[] */
    size_t tok_start; /* inclusive token start in docs[doc_idx] */
    size_t tok_end;   /* exclusive token end in docs[doc_idx] */
} AneSlice;

/* Initialize the Direct Apple Neural Engine fast-path PII screener / Conformal Cascade from model_dir.
 * Auto-detects v1/v2 (9-ch binary screener) or v3 (Engram + FactorEngram + 33-class Conformal Cascade).
 * mode: "strict" (default), "ultra", or "fast".
 * custom_thresh: if > -900.0f, overrides the calibrated clean-skip logit threshold.
 * custom_direct_margin: if > -900.0f, overrides the calibrated v3 direct-PII margin threshold (use >=900 to disable direct PII).
 * Returns 1 if ANE screener assets exist and loaded cleanly, 0 otherwise. */
int  ane_init(const char *model_dir, const char *mode, float custom_thresh,
              float custom_direct_margin, int preload_b16);

/* Screen ndoc tokenized documents on ANE (document-level flags).
 * flags_out[d] = 0 if clean (skip 1.5B),
 *                1 if deferred to 1.5B Metal+SME2 MoE,
 *                2 if directly redacted by v3 ANE 33-class BIOES (*docs[d].lp_out populated!).
 * scores_out (optional, may be NULL) receives max any_pii logit per doc. */
void ane_screen_docs(const AneDoc *docs, size_t ndoc, uint8_t *flags_out, float *scores_out);

/* Extended doc screening that also populates per-doc max category probabilities
 * cat_scores_out[d * 8 + cat] in [0, 1] directly from ANE (optional, may be NULL). */
void ane_screen_docs_ex(const AneDoc *docs, size_t ndoc, uint8_t *flags_out,
                        float *scores_out, float *cat_scores_out);

/* Screen ndoc tokenized documents on ANE with window-level selective routing + v3 direct-PII fast-exit:
 * - Clean docs/windows: skipped completely (0 Metal/SME2).
 * - Confident v3 PII docs/windows: *docs[d].lp_out populated directly by ANE (0 Metal/SME2!).
 * - Ambiguous docs/windows: emitted as whole-doc (short <= 640 tok) or +-pad_tok merged slices (long > 640 tok).
 * Allocates *slices_out (caller frees) and writes slice count to *nslices_out. */
void ane_screen_slices(const AneDoc *docs, size_t ndoc, size_t pad_tok,
                       AneSlice **slices_out, size_t *nslices_out);

/* Print ANE screener / cascade statistics to stderr. */
void ane_print_stats(void);

#ifdef __cplusplus
}
#endif

#endif /* PF_ANE_H */
