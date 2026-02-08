/**
 * VideoCodex - Cross-Component Linear Model (CCLM) for chroma prediction
 *
 * Predicts chroma samples from reconstructed luma using a linear model:
 *   chroma_pred[x,y] = alpha * luma_recon[x,y] + beta
 *
 * The linear model parameters (alpha, beta) are derived from boundary samples
 * using a min/max approach. Three modes are supported:
 *   - VCX_CCLM_LM:   uses both above and left boundary samples
 *   - VCX_CCLM_LM_L: uses only left boundary samples
 *   - VCX_CCLM_LM_T: uses only above boundary samples
 *
 * Alpha is stored in 6-bit fixed-point (fractional bits = 6).
 */

#include "vcx_internal.h"

/* ------------------------------------------------------------------ */
/*  Internal: find min/max luma and corresponding chroma values       */
/* ------------------------------------------------------------------ */

static void cclm_find_minmax(const uint8_t *luma, const uint8_t *chroma,
                             int count,
                             int *luma_min, int *chroma_at_min,
                             int *luma_max, int *chroma_at_max)
{
    if (count <= 0) {
        *luma_min = *luma_max = 128;
        *chroma_at_min = *chroma_at_max = 128;
        return;
    }

    int l_min = luma[0], l_max = luma[0];
    int min_idx = 0, max_idx = 0;

    for (int i = 1; i < count; i++) {
        if (luma[i] < l_min) {
            l_min = luma[i];
            min_idx = i;
        }
        if (luma[i] > l_max) {
            l_max = luma[i];
            max_idx = i;
        }
    }

    *luma_min = l_min;
    *luma_max = l_max;
    *chroma_at_min = chroma[min_idx];
    *chroma_at_max = chroma[max_idx];
}

/* ------------------------------------------------------------------ */
/*  Derive alpha/beta from combined boundary arrays                   */
/* ------------------------------------------------------------------ */

static void cclm_derive_from_samples(const uint8_t *luma_samples,
                                     const uint8_t *chroma_samples,
                                     int count,
                                     int *alpha, int *beta)
{
    if (count <= 0) {
        *alpha = 0;
        *beta  = 128;
        return;
    }

    int l_min, l_max, c_at_min, c_at_max;
    cclm_find_minmax(luma_samples, chroma_samples, count,
                     &l_min, &c_at_min, &l_max, &c_at_max);

    int diff_luma = l_max - l_min;
    if (diff_luma == 0) {
        /* Flat luma -- no linear relationship can be derived */
        *alpha = 0;
        /* Use average of chroma at min/max positions as offset */
        *beta  = (c_at_min + c_at_max + 1) >> 1;
        return;
    }

    /* alpha in 6-bit fixed-point: alpha = ((c_max - c_min) << 6) / (l_max - l_min) */
    int diff_chroma = c_at_max - c_at_min;
    *alpha = (diff_chroma * 64 + (diff_luma >> 1)) / diff_luma;

    /* beta = chroma_at_min - (alpha * luma_min + 32) >> 6 */
    *beta = c_at_min - ((*alpha * l_min + 32) >> 6);
}

/* ------------------------------------------------------------------ */
/*  vcx_cclm_derive: uses both above and left boundary samples        */
/* ------------------------------------------------------------------ */

void vcx_cclm_derive(const uint8_t *luma_above,
                      const uint8_t *luma_left,
                      const uint8_t *chroma_above,
                      const uint8_t *chroma_left,
                      int size,
                      int *alpha, int *beta)
{
    /* Combine above and left into a single sample array */
    int total = size * 2;
    uint8_t combined_luma[256];
    uint8_t combined_chroma[256];

    /* Limit to reasonable boundary size */
    int n = size;
    if (n > 128) n = 128;

    int count = 0;
    if (luma_above && chroma_above) {
        for (int i = 0; i < n; i++) {
            combined_luma[count]   = luma_above[i];
            combined_chroma[count] = chroma_above[i];
            count++;
        }
    }
    if (luma_left && chroma_left) {
        for (int i = 0; i < n; i++) {
            combined_luma[count]   = luma_left[i];
            combined_chroma[count] = chroma_left[i];
            count++;
        }
    }

    (void)total;
    cclm_derive_from_samples(combined_luma, combined_chroma, count, alpha, beta);
}

/* ------------------------------------------------------------------ */
/*  vcx_cclm_derive_mode: mode-aware parameter derivation             */
/* ------------------------------------------------------------------ */

void vcx_cclm_derive_mode(const uint8_t *luma_above,
                           const uint8_t *luma_left,
                           const uint8_t *chroma_above,
                           const uint8_t *chroma_left,
                           int size, int mode,
                           int *alpha, int *beta)
{
    int n = size;
    if (n > 128) n = 128;

    switch (mode) {
    case VCX_CCLM_LM:
        /* Use both above and left */
        vcx_cclm_derive(luma_above, luma_left, chroma_above, chroma_left,
                         size, alpha, beta);
        break;

    case VCX_CCLM_LM_L:
        /* Use only left boundary samples */
        if (luma_left && chroma_left) {
            cclm_derive_from_samples(luma_left, chroma_left, n, alpha, beta);
        } else {
            *alpha = 0;
            *beta  = 128;
        }
        break;

    case VCX_CCLM_LM_T:
        /* Use only above boundary samples */
        if (luma_above && chroma_above) {
            cclm_derive_from_samples(luma_above, chroma_above, n, alpha, beta);
        } else {
            *alpha = 0;
            *beta  = 128;
        }
        break;

    default:
        /* Unknown mode -- fall back to combined */
        vcx_cclm_derive(luma_above, luma_left, chroma_above, chroma_left,
                         size, alpha, beta);
        break;
    }
}

/* ------------------------------------------------------------------ */
/*  vcx_cclm_predict: apply the linear model to a luma block          */
/* ------------------------------------------------------------------ */

void vcx_cclm_predict(const uint8_t *luma_recon, uint8_t *chroma_pred,
                       int stride, int width, int height,
                       int alpha, int beta)
{
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int luma_val = luma_recon[y * stride + x];
            int pred = ((alpha * luma_val + 32) >> 6) + beta;

            /* Clamp to [0, 255] */
            if (pred < 0)   pred = 0;
            if (pred > 255) pred = 255;

            chroma_pred[y * stride + x] = (uint8_t)pred;
        }
    }
}
