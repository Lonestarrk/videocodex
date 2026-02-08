/**
 * VideoCodex - Neural Wrapping for Perceptual Video Compression
 *
 * Neural wrapping learns a non-linear perceptual mapping that warps the
 * pixel space to better match human visual sensitivity. The core idea is
 * to concentrate codewords (and therefore bits) in intensity regions
 * where the human visual system (HVS) is most sensitive.
 *
 * The warping function is defined by a set of control points that are
 * interpolated to form a monotonic transfer curve. A forward LUT maps
 * original pixel values into the "perceptual domain" where encoding
 * takes place, and an inverse LUT maps back to the original domain
 * for display.
 *
 * The default curve is gamma-like: it allocates more codewords to
 * dark regions where the HVS has higher contrast sensitivity (Weber's
 * law). Content-adaptive warping (vcx_nw_adapt) analyses the source
 * histogram and adjusts control points to equalize perceptual
 * importance across the intensity range.
 *
 * Key data structures:
 *   - ctrl_input[0..N-1], ctrl_output[0..N-1]: control point pairs
 *     defining the warping spline (normalized to 0-1)
 *   - fwd_lut[256]: forward lookup table (original -> perceptual)
 *   - inv_lut[256]: inverse lookup table (perceptual -> original)
 *   - spatial_sigma: spatial frequency sensitivity parameter
 *   - contrast_gain: contrast sensitivity amplification factor
 */

#include "vcx_internal.h"
#include <math.h>

/* ------------------------------------------------------------------ */
/*  Local definitions                                                  */
/* ------------------------------------------------------------------ */

/* Structures defined in vcx_internal.h */

/* ------------------------------------------------------------------ */
/*  Helper: clamp integer to [lo, hi]                                  */
/* ------------------------------------------------------------------ */

static int nw_clip3(int lo, int hi, int val)
{
    if (val < lo) return lo;
    if (val > hi) return hi;
    return val;
}

/* ------------------------------------------------------------------ */
/*  Helper: clamp float to [lo, hi]                                    */
/* ------------------------------------------------------------------ */

static float nw_clipf(float lo, float hi, float val)
{
    if (val < lo) return lo;
    if (val > hi) return hi;
    return val;
}

/* ------------------------------------------------------------------ */
/*  Helper: evaluate piecewise-linear interpolation at a given t       */
/*                                                                     */
/*  Given sorted control points (ctrl_input[], ctrl_output[]), find    */
/*  the segment containing t and linearly interpolate.                 */
/* ------------------------------------------------------------------ */

static float nw_eval_pwl(const float *ctrl_in, const float *ctrl_out,
                          int num_pts, float t)
{
    /* Clamp to control point range */
    if (t <= ctrl_in[0])
        return ctrl_out[0];
    if (t >= ctrl_in[num_pts - 1])
        return ctrl_out[num_pts - 1];

    /* Find the segment */
    for (int i = 0; i < num_pts - 1; i++) {
        if (t >= ctrl_in[i] && t <= ctrl_in[i + 1]) {
            float span = ctrl_in[i + 1] - ctrl_in[i];
            if (span < 1e-9f)
                return ctrl_out[i];
            float alpha = (t - ctrl_in[i]) / span;
            return ctrl_out[i] + alpha * (ctrl_out[i + 1] - ctrl_out[i]);
        }
    }

    /* Fallback (should not reach here) */
    return ctrl_out[num_pts - 1];
}

/* ------------------------------------------------------------------ */
/*  vcx_nw_build_lut                                                   */
/*                                                                     */
/*  Build forward and inverse LUTs from control points using           */
/*  piecewise-linear interpolation. The forward LUT is guaranteed      */
/*  to be monotonically non-decreasing.                                */
/* ------------------------------------------------------------------ */

void vcx_nw_build_lut(vcx_neural_wrap *nw)
{
    if (!nw) return;

    /* ---- Build forward LUT ---- */
    /* Evaluate the piecewise-linear curve at each input value 0..255 */
    int prev = 0;
    for (int i = 0; i < VCX_NW_LUT_SIZE; i++) {
        float t = (float)i / 255.0f;
        float mapped = nw_eval_pwl(nw->ctrl_input, nw->ctrl_output,
                                    VCX_NW_NUM_CTRL_POINTS, t);
        int val = (int)(mapped * 255.0f + 0.5f);
        val = nw_clip3(0, 255, val);

        /* Enforce monotonicity: each entry must be >= previous */
        if (val < prev) val = prev;
        prev = val;

        nw->fwd_lut[i] = (uint8_t)val;
    }

    /* ---- Build inverse LUT ----
     * For each mapped value m, find the original value v such that
     * fwd_lut[v] == m. When multiple originals map to the same
     * target, take the average. Fill gaps by linear interpolation. */
    {
        int hit_count[256];
        int hit_sum[256];
        memset(hit_count, 0, sizeof(hit_count));
        memset(hit_sum, 0, sizeof(hit_sum));

        for (int v = 0; v < 256; v++) {
            int m = nw->fwd_lut[v];
            hit_sum[m] += v;
            hit_count[m]++;
        }

        /* Assign values for all hit entries */
        for (int m = 0; m < 256; m++) {
            if (hit_count[m] > 0) {
                nw->inv_lut[m] = (uint8_t)nw_clip3(0, 255,
                    (hit_sum[m] + (hit_count[m] >> 1)) / hit_count[m]);
            }
        }

        /* Fill gaps by interpolating between nearest hit neighbors.
         * Forward pass: propagate from left. */
        int left_m = -1;
        for (int m = 0; m < 256; m++) {
            if (hit_count[m] > 0) {
                left_m = m;
            } else if (left_m >= 0) {
                nw->inv_lut[m] = nw->inv_lut[left_m];
            }
        }

        /* Backward pass: find right neighbor and interpolate properly */
        int right_m = -1;
        for (int m = 255; m >= 0; m--) {
            if (hit_count[m] > 0) {
                right_m = m;
            } else if (right_m >= 0) {
                /* Find the actual left neighbor */
                int lm = m;
                while (lm >= 0 && hit_count[lm] == 0) lm--;
                if (lm >= 0 && right_m > lm) {
                    int lo_val = nw->inv_lut[lm];
                    int hi_val = nw->inv_lut[right_m];
                    int span = right_m - lm;
                    int interp = lo_val +
                        ((m - lm) * (hi_val - lo_val) + (span >> 1)) / span;
                    nw->inv_lut[m] = (uint8_t)nw_clip3(0, 255, interp);
                } else if (right_m >= 0) {
                    nw->inv_lut[m] = nw->inv_lut[right_m];
                }
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/*  vcx_nw_init_default                                                */
/*                                                                     */
/*  Initialize with perceptually-motivated control points that form    */
/*  a gamma-like curve. Dark regions get more codewords because the    */
/*  HVS is more sensitive to contrast changes in low-luminance areas.  */
/*                                                                     */
/*  The curve applies output = input^(1/gamma) with gamma ~= 2.2,     */
/*  sampled at 8 uniformly-spaced input control points.                */
/* ------------------------------------------------------------------ */

void vcx_nw_init_default(vcx_neural_wrap *nw)
{
    if (!nw) return;

    nw->spatial_sigma = 2.0f;
    nw->contrast_gain = 1.5f;

    /* Set up 8 control points along the input range [0, 1].
     * Output values follow a gamma-like curve: out = in^(1/gamma).
     * With gamma=2.2, this stretches the dark end (allocating more
     * codewords to low-intensity values) and compresses the bright end. */
    float gamma = 2.2f;
    float inv_gamma = 1.0f / gamma;

    for (int i = 0; i < VCX_NW_NUM_CTRL_POINTS; i++) {
        float t = (float)i / (float)(VCX_NW_NUM_CTRL_POINTS - 1);
        nw->ctrl_input[i] = t;
        nw->ctrl_output[i] = powf(t, inv_gamma);
    }

    /* Ensure exact endpoints: 0->0 and 1->1 */
    nw->ctrl_output[0] = 0.0f;
    nw->ctrl_output[VCX_NW_NUM_CTRL_POINTS - 1] = 1.0f;

    /* Build the LUTs from these control points */
    vcx_nw_build_lut(nw);
}

/* ------------------------------------------------------------------ */
/*  vcx_nw_forward                                                     */
/*                                                                     */
/*  Apply the forward warp to a block: original -> perceptual domain.  */
/*  Each pixel is simply looked up through fwd_lut.                    */
/* ------------------------------------------------------------------ */

void vcx_nw_forward(const uint8_t *src, uint8_t *dst, int stride,
                     int width, int height, const vcx_neural_wrap *nw)
{
    if (!src || !dst || !nw || width <= 0 || height <= 0)
        return;

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            dst[y * stride + x] = nw->fwd_lut[src[y * stride + x]];
        }
    }
}

/* ------------------------------------------------------------------ */
/*  vcx_nw_inverse                                                     */
/*                                                                     */
/*  Apply the inverse warp to a block: perceptual -> original domain.  */
/*  Each pixel is simply looked up through inv_lut.                    */
/* ------------------------------------------------------------------ */

void vcx_nw_inverse(const uint8_t *src, uint8_t *dst, int stride,
                     int width, int height, const vcx_neural_wrap *nw)
{
    if (!src || !dst || !nw || width <= 0 || height <= 0)
        return;

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            dst[y * stride + x] = nw->inv_lut[src[y * stride + x]];
        }
    }
}

/* ------------------------------------------------------------------ */
/*  vcx_nw_adapt                                                       */
/*                                                                     */
/*  Content-adaptive warp: analyze the source histogram and adjust     */
/*  control points to equalize perceptual importance across the        */
/*  intensity range. Regions with more samples receive proportionally  */
/*  more codewords. The adaptation is blended with the existing        */
/*  (gamma-based) curve to avoid extreme distortion.                   */
/*                                                                     */
/*  Steps:                                                             */
/*    1. Build histogram of source luminance values.                   */
/*    2. Compute CDF.                                                  */
/*    3. For each control point, compute the equalized output using    */
/*       the CDF. Blend 50/50 with the current ctrl_output to keep    */
/*       the perceptual motivation while adapting to content.          */
/*    4. Ensure monotonicity of control points.                        */
/*    5. Rebuild LUTs.                                                 */
/* ------------------------------------------------------------------ */

void vcx_nw_adapt(vcx_neural_wrap *nw, const uint8_t *src, int stride,
                   int width, int height)
{
    if (!nw || !src || width <= 0 || height <= 0)
        return;

    int total_pixels = width * height;
    if (total_pixels <= 0) return;

    /* Step 1: build histogram */
    int histogram[256];
    memset(histogram, 0, sizeof(histogram));

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            histogram[src[y * stride + x]]++;
        }
    }

    /* Step 2: build CDF */
    int cdf[257];
    cdf[0] = 0;
    for (int i = 0; i < 256; i++) {
        cdf[i + 1] = cdf[i] + histogram[i];
    }

    /* Step 3: adjust control points.
     * For each control point at input t (0-1), the equalized output is
     * CDF(t*255) / total_pixels. We blend this with the existing output
     * at 50% to preserve the perceptual gamma curve while adapting. */
    float blend = 0.5f;

    for (int i = 0; i < VCX_NW_NUM_CTRL_POINTS; i++) {
        float t = nw->ctrl_input[i];
        int idx = (int)(t * 255.0f + 0.5f);
        if (idx < 0) idx = 0;
        if (idx > 255) idx = 255;

        float eq_output = (float)cdf[idx + 1] / (float)total_pixels;
        float current = nw->ctrl_output[i];

        /* Blend equalized with current */
        nw->ctrl_output[i] = current * (1.0f - blend) + eq_output * blend;
    }

    /* Ensure exact endpoints */
    nw->ctrl_output[0] = 0.0f;
    nw->ctrl_output[VCX_NW_NUM_CTRL_POINTS - 1] = 1.0f;

    /* Step 4: enforce monotonicity of control point outputs */
    for (int i = 1; i < VCX_NW_NUM_CTRL_POINTS; i++) {
        if (nw->ctrl_output[i] < nw->ctrl_output[i - 1]) {
            nw->ctrl_output[i] = nw->ctrl_output[i - 1];
        }
    }

    /* Clamp to [0, 1] */
    for (int i = 0; i < VCX_NW_NUM_CTRL_POINTS; i++) {
        nw->ctrl_output[i] = nw_clipf(0.0f, 1.0f, nw->ctrl_output[i]);
    }

    /* Step 5: rebuild LUTs from the adjusted control points */
    vcx_nw_build_lut(nw);
}

/* ------------------------------------------------------------------ */
/*  vcx_nw_perceptual_distortion                                       */
/*                                                                     */
/*  Compute perceptual distortion in the warped domain. Both the       */
/*  original and reconstructed images are transformed into the         */
/*  perceptual (warped) space using the forward LUT, and MSE is        */
/*  computed in that domain. Because the warp concentrates codewords   */
/*  in perceptually important regions, errors in those regions are     */
/*  amplified, giving a distortion metric that better matches HVS      */
/*  sensitivity.                                                       */
/*                                                                     */
/*  The contrast_gain parameter further amplifies the result to        */
/*  increase the weight of perceptual distortion in RDO decisions.     */
/* ------------------------------------------------------------------ */

double vcx_nw_perceptual_distortion(const uint8_t *orig, const uint8_t *recon,
                                     int stride, int width, int height,
                                     const vcx_neural_wrap *nw)
{
    if (!orig || !recon || !nw || width <= 0 || height <= 0)
        return 0.0;

    double sum_sq_err = 0.0;
    int n = width * height;

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int o = nw->fwd_lut[orig[y * stride + x]];
            int r = nw->fwd_lut[recon[y * stride + x]];
            int diff = o - r;
            sum_sq_err += (double)(diff * diff);
        }
    }

    double mse = sum_sq_err / (double)n;

    /* Apply contrast gain to emphasize perceptual distortion */
    return mse * (double)nw->contrast_gain;
}
