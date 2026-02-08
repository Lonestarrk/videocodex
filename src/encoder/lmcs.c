/**
 * VideoCodex - Luma Mapping with Chroma Scaling (LMCS)
 *
 * LMCS is a VVC in-loop filter that applies an adaptive piecewise-linear
 * luma mapping and corresponding chroma residual scaling. It enables the
 * codec to work in a reshaped domain that better matches perceptual
 * importance, allocating more codewords (finer quantization) to intensity
 * regions that appear more often or carry greater perceptual weight.
 *
 * The forward mapping transforms original luma values into the reshaped
 * domain before encoding. The inverse mapping converts back to the
 * original domain for display and reference picture storage.
 *
 * Chroma residual scaling compensates for the non-linear luma mapping
 * so that the chroma-to-luma relationship is preserved. The scaling
 * factor for a chroma block is derived from the average luma of the
 * co-located luma block.
 *
 * Key data structures:
 *   - input_pivot[0..num_pieces]: boundaries of each piecewise segment
 *     in the original (input) luma domain
 *   - mapped_pivot[0..num_pieces]: corresponding boundaries in the
 *     reshaped (mapped) domain
 *   - fwd_lut[256]: forward lookup table  (original -> reshaped)
 *   - inv_lut[256]: inverse lookup table   (reshaped -> original)
 *   - chroma_scale_coeff[16]: Q8 fixed-point chroma scaling factors
 *
 * All fixed-point arithmetic uses Q8 (256 == 1.0) for chroma scaling.
 */

#include "vcx_internal.h"
#include <math.h>

/* vcx_lmcs_params is defined in vcx_internal.h */

/* ------------------------------------------------------------------ */
/*  Helper: clamp an integer to [lo, hi]                              */
/* ------------------------------------------------------------------ */

static int lmcs_clip3(int lo, int hi, int val)
{
    if (val < lo) return lo;
    if (val > hi) return hi;
    return val;
}

/* ------------------------------------------------------------------ */
/*  vcx_lmcs_init_default                                             */
/*                                                                    */
/*  Initialise with 16 equal pieces, identity mapping, and unity      */
/*  chroma scaling. This is a safe no-op configuration.               */
/* ------------------------------------------------------------------ */

void vcx_lmcs_init_default(vcx_lmcs_params *p)
{
    p->num_pieces = 16;

    /* Each piece covers 16 input values: [0..15], [16..31], ... [240..255] */
    for (int i = 0; i <= 16; i++) {
        p->input_pivot[i]  = i * 16;
        p->mapped_pivot[i] = i * 16;
    }
    /* Clamp the last pivot to 255 for the 8-bit range */
    p->input_pivot[16]  = 256;
    p->mapped_pivot[16] = 256;

    /* Identity forward and inverse LUTs */
    for (int i = 0; i < 256; i++) {
        p->fwd_lut[i] = (uint8_t)i;
        p->inv_lut[i] = (uint8_t)i;
    }

    /* Unity chroma scaling (1.0 in Q8 = 256) */
    for (int i = 0; i < 16; i++) {
        p->chroma_scale_coeff[i] = 256;
    }
}

/* ------------------------------------------------------------------ */
/*  vcx_lmcs_build_lut                                                */
/*                                                                    */
/*  Build forward and inverse LUTs from the current pivot points      */
/*  using piecewise-linear interpolation. Also compute the chroma     */
/*  scaling coefficient for each piece as the inverse of the slope.   */
/* ------------------------------------------------------------------ */

void vcx_lmcs_build_lut(vcx_lmcs_params *p)
{
    int n = p->num_pieces;
    if (n < 1) n = 1;
    if (n > 16) n = 16;

    /* ---- Build forward LUT ---- */
    for (int piece = 0; piece < n; piece++) {
        int in_start  = p->input_pivot[piece];
        int in_end    = p->input_pivot[piece + 1];
        int out_start = p->mapped_pivot[piece];
        int out_end   = p->mapped_pivot[piece + 1];

        int in_range  = in_end - in_start;
        int out_range = out_end - out_start;

        if (in_range <= 0) continue;

        for (int v = in_start; v < in_end && v < 256; v++) {
            /* Linear interpolation:
             *   mapped = out_start + (v - in_start) * out_range / in_range
             * Use rounding: add in_range/2 before division */
            int mapped = out_start +
                ((v - in_start) * out_range + (in_range >> 1)) / in_range;
            p->fwd_lut[v] = (uint8_t)lmcs_clip3(0, 255, mapped);
        }
    }

    /* ---- Build inverse LUT ----
     * Derive the inverse LUT directly from the forward LUT.
     * For each original value v, fwd_lut[v] = m. We want inv_lut[m] = v.
     *
     * Use a marker array to track which reshaped values have been assigned.
     * When multiple original values map to the same reshaped value, we
     * keep the average to minimize roundtrip error. For gaps (reshaped
     * values not hit by any original), we interpolate from neighbors. */
    {
        int hit_count[256];
        int hit_sum[256];
        memset(hit_count, 0, sizeof(hit_count));
        memset(hit_sum, 0, sizeof(hit_sum));

        for (int v = 0; v < 256; v++) {
            int m = p->fwd_lut[v];
            hit_sum[m] += v;
            hit_count[m]++;
        }

        /* Assign values for all hit entries */
        for (int m = 0; m < 256; m++) {
            if (hit_count[m] > 0) {
                p->inv_lut[m] = (uint8_t)lmcs_clip3(0, 255,
                    (hit_sum[m] + (hit_count[m] >> 1)) / hit_count[m]);
            }
        }

        /* Fill gaps by interpolating between nearest hit neighbors */
        /* Forward pass: find left neighbor for each gap */
        int left_m = -1;
        for (int m = 0; m < 256; m++) {
            if (hit_count[m] > 0) {
                left_m = m;
            } else if (left_m >= 0) {
                /* Temporarily set to left neighbor; will blend with right below */
                p->inv_lut[m] = p->inv_lut[left_m];
            }
        }

        /* Backward pass: find right neighbor and interpolate */
        int right_m = -1;
        for (int m = 255; m >= 0; m--) {
            if (hit_count[m] > 0) {
                right_m = m;
            } else if (right_m >= 0 && left_m >= 0) {
                /* Find the actual left neighbor for this position */
                int lm = m;
                while (lm >= 0 && hit_count[lm] == 0) lm--;
                if (lm >= 0 && right_m > lm) {
                    int lo_val = p->inv_lut[lm];
                    int hi_val = p->inv_lut[right_m];
                    int span = right_m - lm;
                    int interp = lo_val +
                        ((m - lm) * (hi_val - lo_val) + (span >> 1)) / span;
                    p->inv_lut[m] = (uint8_t)lmcs_clip3(0, 255, interp);
                } else if (right_m >= 0) {
                    p->inv_lut[m] = p->inv_lut[right_m];
                }
            } else if (right_m >= 0) {
                p->inv_lut[m] = p->inv_lut[right_m];
            }
        }
    }

    /* ---- Compute chroma scaling coefficients ----
     * The chroma scale for a piece is the inverse of the luma mapping slope.
     * slope = out_range / in_range
     * chroma_scale = 1/slope = in_range / out_range  (in Q8)
     *
     * When the slope is zero (flat mapping), use unity scaling. */
    for (int piece = 0; piece < n; piece++) {
        int in_range  = p->input_pivot[piece + 1] - p->input_pivot[piece];
        int out_range = p->mapped_pivot[piece + 1] - p->mapped_pivot[piece];

        if (out_range <= 0 || in_range <= 0) {
            p->chroma_scale_coeff[piece] = 256; /* 1.0 in Q8 */
        } else {
            /* chroma_scale = (in_range * 256 + out_range/2) / out_range */
            p->chroma_scale_coeff[piece] =
                (in_range * 256 + (out_range >> 1)) / out_range;
        }
    }
    /* Fill remaining slots with unity if num_pieces < 16 */
    for (int i = n; i < 16; i++) {
        p->chroma_scale_coeff[i] = 256;
    }
}

/* ------------------------------------------------------------------ */
/*  vcx_lmcs_fwd_map                                                  */
/*                                                                    */
/*  Apply the forward luma mapping to a block: original -> reshaped.  */
/* ------------------------------------------------------------------ */

void vcx_lmcs_fwd_map(const uint8_t *src, uint8_t *dst,
                       int stride, int width, int height,
                       const vcx_lmcs_params *p)
{
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            dst[y * stride + x] = p->fwd_lut[src[y * stride + x]];
        }
    }
}

/* ------------------------------------------------------------------ */
/*  vcx_lmcs_inv_map                                                  */
/*                                                                    */
/*  Apply the inverse luma mapping to a block: reshaped -> original.  */
/* ------------------------------------------------------------------ */

void vcx_lmcs_inv_map(const uint8_t *src, uint8_t *dst,
                       int stride, int width, int height,
                       const vcx_lmcs_params *p)
{
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            dst[y * stride + x] = p->inv_lut[src[y * stride + x]];
        }
    }
}

/* ------------------------------------------------------------------ */
/*  vcx_lmcs_scale_chroma                                             */
/*                                                                    */
/*  Scale chroma residual based on the average luma of the co-located */
/*  luma block. Find which piecewise segment luma_avg falls into and  */
/*  apply that segment's chroma scaling coefficient in Q8.            */
/* ------------------------------------------------------------------ */

void vcx_lmcs_scale_chroma(int16_t *chroma_res, int width, int height,
                            int luma_avg, const vcx_lmcs_params *p)
{
    int n = p->num_pieces;
    if (n < 1) n = 1;
    if (n > 16) n = 16;

    /* Find which piece luma_avg falls into */
    int piece = 0;
    for (int i = 0; i < n; i++) {
        if (luma_avg < p->input_pivot[i + 1]) {
            piece = i;
            break;
        }
        piece = i;
    }

    int scale = p->chroma_scale_coeff[piece];

    /* Apply scaling: res = (res * scale + 128) >> 8 */
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int idx = y * width + x;
            int val = chroma_res[idx];
            chroma_res[idx] = (int16_t)((val * scale + 128) >> 8);
        }
    }
}

/* ------------------------------------------------------------------ */
/*  vcx_lmcs_derive                                                   */
/*                                                                    */
/*  Derive LMCS parameters from a source frame using histogram        */
/*  equalization. The idea is to allocate more codewords (finer       */
/*  quantization granularity) to intensity regions that have more     */
/*  samples, which matches a perceptually-motivated approach.         */
/*                                                                    */
/*  Steps:                                                            */
/*    1. Compute histogram of source luma values.                     */
/*    2. Use the CDF to redistribute mapped pivots so that bins with  */
/*       more samples get proportionally more of the output range.    */
/*    3. Build the forward/inverse LUTs and chroma scaling from the   */
/*       derived pivots.                                              */
/* ------------------------------------------------------------------ */

void vcx_lmcs_derive(const uint8_t *src, int stride,
                      int width, int height,
                      vcx_lmcs_params *p)
{
    /* Default to 16 pieces */
    p->num_pieces = 16;

    /* Set up uniform input pivots (each covering 16 luma values) */
    for (int i = 0; i <= 16; i++) {
        p->input_pivot[i] = i * 16;
    }
    p->input_pivot[16] = 256;

    /* Step 1: compute histogram */
    int histogram[256];
    memset(histogram, 0, sizeof(histogram));

    int total_pixels = width * height;
    if (total_pixels <= 0) {
        vcx_lmcs_init_default(p);
        return;
    }

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            histogram[src[y * stride + x]]++;
        }
    }

    /* Step 2: compute CDF for each of the 16 bins */
    int bin_count[16];
    memset(bin_count, 0, sizeof(bin_count));

    for (int i = 0; i < 256; i++) {
        int bin = i / 16;
        if (bin > 15) bin = 15;
        bin_count[bin] += histogram[i];
    }

    /* Build CDF (cumulative counts up to and including each bin) */
    int cdf[17];
    cdf[0] = 0;
    for (int i = 0; i < 16; i++) {
        cdf[i + 1] = cdf[i] + bin_count[i];
    }

    /* Step 3: derive mapped pivots using histogram equalization.
     *
     * The ideal mapped pivot for bin boundary i is:
     *   mapped_pivot[i] = round(256 * cdf[i] / total_pixels)
     *
     * However, we blend this with the uniform mapping to avoid
     * extreme distortion. The blending factor controls how aggressive
     * the reshaping is. We use 50% equalization, 50% identity. */
    int blend = 128; /* 0.5 in Q8 -- 0 = identity, 256 = full equalization */

    p->mapped_pivot[0] = 0;
    for (int i = 1; i < 16; i++) {
        int eq_pivot = (256 * cdf[i] + (total_pixels >> 1)) / total_pixels;
        int id_pivot = p->input_pivot[i];
        /* Blend: result = (eq * blend + id * (256 - blend) + 128) >> 8 */
        int blended = (eq_pivot * blend + id_pivot * (256 - blend) + 128) >> 8;
        p->mapped_pivot[i] = lmcs_clip3(0, 256, blended);
    }
    p->mapped_pivot[16] = 256;

    /* Ensure monotonicity: each mapped pivot must be >= the previous one */
    for (int i = 1; i <= 16; i++) {
        if (p->mapped_pivot[i] < p->mapped_pivot[i - 1]) {
            p->mapped_pivot[i] = p->mapped_pivot[i - 1];
        }
    }

    /* Step 4: build LUTs and chroma scaling from the derived pivots */
    vcx_lmcs_build_lut(p);
}
