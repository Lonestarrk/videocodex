#include "vcx_internal.h"

/**
 * Rate-distortion optimization (RDO)
 *
 * VideoCodex uses a Lagrangian RDO framework:
 *   J = D + lambda * R
 *
 * where D = distortion (SSE or perceptual), R = rate (bits), lambda = QP-derived.
 * Perceptual mode replaces SSE with a variance-weighted metric that accounts
 * for masking effects in the human visual system.
 */

static uint64_t compute_sse(const uint8_t *orig, int orig_stride,
                            const uint8_t *recon, int recon_stride,
                            int width, int height)
{
    uint64_t sse = 0;
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int diff = orig[y * orig_stride + x] - recon[y * recon_stride + x];
            sse += (uint64_t)(diff * diff);
        }
    }
    return sse;
}

static double compute_variance(const uint8_t *block, int stride,
                               int width, int height)
{
    double sum = 0, sum_sq = 0;
    int n = width * height;
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            double val = block[y * stride + x];
            sum    += val;
            sum_sq += val * val;
        }
    }
    double mean = sum / n;
    return (sum_sq / n) - (mean * mean);
}

double vcx_rdo_cost(const uint8_t *orig, int orig_stride,
                    const uint8_t *recon, int recon_stride,
                    int width, int height,
                    int bits, double lambda, int perceptual)
{
    uint64_t sse = compute_sse(orig, orig_stride, recon, recon_stride,
                               width, height);
    double distortion = (double)sse;

    if (perceptual) {
        /* Perceptual weighting: reduce distortion cost in high-variance
         * (textured) areas where the eye is less sensitive to errors */
        double var = compute_variance(orig, orig_stride, width, height);
        double masking = 1.0 / (1.0 + var / 256.0);
        distortion *= masking;
    }

    return distortion + lambda * bits;
}
