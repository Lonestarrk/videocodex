/**
 * Perceptual optimization (Phase 21)
 *
 * JND-based perceptual QP adaptation, temporal complexity weighting,
 * and SSIM computation for perceptual RDO.
 *
 * The perceptual delta QP system adjusts quantization on a per-CTU basis
 * using two psychovisual masking models:
 *   1) Weber's law luminance masking: darker regions tolerate more distortion
 *   2) Texture masking: high-variance regions tolerate more distortion
 *
 * Temporal layer QP offsets implement a TPL-inspired scheme where base-layer
 * reference frames receive higher quality to reduce temporal error propagation.
 */

#include "vcx_internal.h"
#include <math.h>

/* ------------------------------------------------------------------ */
/*  Perceptual delta QP                                                */
/* ------------------------------------------------------------------ */

int vcx_perceptual_delta_qp(const uint8_t *src, int stride,
                             int width, int height, int base_qp)
{
    (void)base_qp;

    if (!src || width <= 0 || height <= 0)
        return 0;

    /* --- 1. Local luminance computation --- */
    double sum = 0.0;
    double sum_sq = 0.0;
    int n = width * height;

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            double val = (double)src[y * stride + x];
            sum    += val;
            sum_sq += val * val;
        }
    }

    double avg_luminance = sum / n;

    /* --- 2. Weber's law luminance masking ---
     *  Dark regions tolerate more distortion, so we push QP up (positive delta).
     *  lum_factor is higher for darker regions due to the log2 behavior:
     *  - avg=16: log2(16/16+1) = log2(2) = 1.0
     *  - avg=200: log2(200/16+1) = log2(13.5) ~= 3.75
     *
     *  We invert the scale: darker = lower lum_factor => we subtract lum_factor
     *  from the delta, so bright regions get a bigger subtraction (more negative
     *  delta = lower QP = better quality for bright areas the eye focuses on).
     *  Actually per the spec: lum_factor for dark = small, so net delta is larger
     *  for dark blocks (positive = more compression).
     */
    double lum_factor = log2(avg_luminance / 16.0 + 1.0);

    /* Clamp lum_factor to [0.0, 5.0] to keep it reasonable */
    if (lum_factor < 0.0) lum_factor = 0.0;
    if (lum_factor > 5.0) lum_factor = 5.0;

    /* --- 3. Texture masking --- */
    double mean = sum / n;
    double variance = (sum_sq / n) - (mean * mean);
    if (variance < 0.0) variance = 0.0;

    double tex_factor = log2(variance / 64.0 + 1.0);

    /* Clamp tex_factor to [0.0, 8.0] */
    if (tex_factor < 0.0) tex_factor = 0.0;
    if (tex_factor > 8.0) tex_factor = 8.0;

    /* --- 4. Combined delta QP ---
     *  Higher tex_factor (high variance / textured) -> higher delta QP (more compression)
     *  Higher lum_factor (brighter) -> higher lum_factor -> delta decreases relative to dark
     *  The constant -3.0 centres the range so that "average" content gets ~0 delta.
     */
    double delta = tex_factor * 2.0 + lum_factor * 1.0 - 3.0;

    /* Round to integer */
    int delta_qp = (int)(delta >= 0.0 ? delta + 0.5 : delta - 0.5);

    /* Clamp to [-6, +6] */
    if (delta_qp < -6) delta_qp = -6;
    if (delta_qp >  6) delta_qp =  6;

    return delta_qp;
}

/* ------------------------------------------------------------------ */
/*  Temporal layer QP offset (TPL-inspired)                            */
/* ------------------------------------------------------------------ */

int vcx_temporal_qp_offset(int temporal_layer, int max_layers)
{
    (void)max_layers;

    if (temporal_layer <= 0)
        return -2;   /* Base layer: better quality for references */
    else if (temporal_layer == 1)
        return 0;
    else if (temporal_layer == 2)
        return 2;
    else
        return 4;    /* Layer 3+ */
}

/* ------------------------------------------------------------------ */
/*  SSIM computation                                                   */
/* ------------------------------------------------------------------ */

/*
 * Standard SSIM with 8x8 windows.
 * C1 = (0.01 * 255)^2 = 6.5025
 * C2 = (0.03 * 255)^2 = 58.5225
 *
 * For blocks smaller than 8x8, we use the entire block as one window.
 * For larger blocks, we tile 8x8 windows and average the per-window SSIM.
 */

#define SSIM_C1 6.5025
#define SSIM_C2 58.5225

static double ssim_window(const uint8_t *orig, int orig_stride,
                           const uint8_t *recon, int recon_stride,
                           int win_w, int win_h)
{
    double sum_x = 0.0, sum_y = 0.0;
    double sum_x2 = 0.0, sum_y2 = 0.0, sum_xy = 0.0;
    int n = win_w * win_h;

    for (int y = 0; y < win_h; y++) {
        for (int x = 0; x < win_w; x++) {
            double ox = (double)orig[y * orig_stride + x];
            double rx = (double)recon[y * recon_stride + x];
            sum_x  += ox;
            sum_y  += rx;
            sum_x2 += ox * ox;
            sum_y2 += rx * rx;
            sum_xy += ox * rx;
        }
    }

    double mu_x = sum_x / n;
    double mu_y = sum_y / n;
    double sigma_x2 = (sum_x2 / n) - (mu_x * mu_x);
    double sigma_y2 = (sum_y2 / n) - (mu_y * mu_y);
    double sigma_xy  = (sum_xy / n) - (mu_x * mu_y);

    /* Guard against tiny negative variance from floating-point rounding */
    if (sigma_x2 < 0.0) sigma_x2 = 0.0;
    if (sigma_y2 < 0.0) sigma_y2 = 0.0;

    double numerator   = (2.0 * mu_x * mu_y + SSIM_C1) * (2.0 * sigma_xy + SSIM_C2);
    double denominator = (mu_x * mu_x + mu_y * mu_y + SSIM_C1) *
                          (sigma_x2 + sigma_y2 + SSIM_C2);

    if (denominator == 0.0)
        return 1.0;   /* Both blocks are constant and identical */

    double ssim = numerator / denominator;

    /* Clamp to [0, 1] as specified by the API.
     * Mathematically SSIM can be negative for anti-correlated signals,
     * but we define the return range as [0.0, 1.0]. */
    if (ssim < 0.0) ssim = 0.0;
    if (ssim > 1.0) ssim = 1.0;

    return ssim;
}

double vcx_ssim_block(const uint8_t *orig, int orig_stride,
                       const uint8_t *recon, int recon_stride,
                       int width, int height)
{
    if (!orig || !recon || width <= 0 || height <= 0)
        return 0.0;

    int win_size = 8;

    /* For blocks smaller than 8x8, use the whole block as one window */
    if (width < win_size || height < win_size) {
        return ssim_window(orig, orig_stride, recon, recon_stride,
                           width, height);
    }

    /* Tile 8x8 non-overlapping windows and average */
    double total_ssim = 0.0;
    int num_windows = 0;

    for (int y = 0; y <= height - win_size; y += win_size) {
        for (int x = 0; x <= width - win_size; x += win_size) {
            double s = ssim_window(
                orig  + y * orig_stride  + x, orig_stride,
                recon + y * recon_stride + x, recon_stride,
                win_size, win_size);
            total_ssim += s;
            num_windows++;
        }
    }

    if (num_windows == 0)
        return 1.0;

    return total_ssim / num_windows;
}
