#include "vcx_internal.h"
#include <math.h>

/**
 * Adaptive Loop Filter (ALF)
 *
 * Post-reconstruction filter that applies Wiener-based filtering to reduce
 * coding artifacts.  Each 4x4 block is classified into one of 25 classes
 * (5 activity levels x 5 directionality categories) and a dedicated set of
 * 7x7 diamond-shaped filter coefficients is applied per class.
 *
 * Three main stages:
 *   1) Classification  - compute gradient activity and direction per 4x4 block
 *   2) Filter derivation - Wiener-Hopf solution from original/reconstructed pair
 *   3) Filter application - 7x7 diamond convolution with coefficient clipping
 */

/* ------------------------------------------------------------------ */
/*  Helpers                                                           */
/* ------------------------------------------------------------------ */

static int alf_clip3(int lo, int hi, int val)
{
    if (val < lo) return lo;
    if (val > hi) return hi;
    return val;
}

static int alf_abs(int x)
{
    return x < 0 ? -x : x;
}

/* ------------------------------------------------------------------ */
/*  Classification                                                    */
/* ------------------------------------------------------------------ */

/**
 * Classify every 4x4 block into one of 25 classes.
 *
 * For each 4x4 block the Laplacian activity and dominant gradient direction
 * are estimated.  Activity is quantised into 5 levels (0-4) and direction
 * into 5 categories (0-4), yielding class = activity * 5 + direction.
 *
 * class_map has one entry per 4x4 block in raster order:
 *   stride_in_blocks = (width + 3) / 4
 *   class_map[(by >> 2) * stride_in_blocks + (bx >> 2)]
 */
void vcx_alf_classify(const uint8_t *recon, int stride, int width, int height,
                      uint8_t *class_map)
{
    int bw = (width  + 3) / 4;  /* blocks per row  */
    int bh = (height + 3) / 4;  /* blocks per col  */

    for (int by = 0; by < bh; by++) {
        for (int bx = 0; bx < bw; bx++) {
            int sum_h  = 0;
            int sum_v  = 0;
            int sum_d0 = 0;  /* 135-degree diagonal */
            int sum_d1 = 0;  /*  45-degree diagonal */
            int laplacian = 0;

            int y0 = by * 4;
            int x0 = bx * 4;

            for (int y = y0; y < y0 + 4; y++) {
                for (int x = x0; x < x0 + 4; x++) {
                    /* Bounds check - use replication at frame edges */
                    int ym = (y > 0)          ? y - 1 : 0;
                    int yp = (y < height - 1) ? y + 1 : height - 1;
                    int xm = (x > 0)          ? x - 1 : 0;
                    int xp = (x < width - 1)  ? x + 1 : width - 1;

                    int c  = recon[y  * stride + x];
                    int n  = recon[ym * stride + x];
                    int s  = recon[yp * stride + x];
                    int w  = recon[y  * stride + xm];
                    int e  = recon[y  * stride + xp];
                    int nw = recon[ym * stride + xm];
                    int ne = recon[ym * stride + xp];
                    int sw = recon[yp * stride + xm];
                    int se = recon[yp * stride + xp];

                    int gh = alf_abs(w - 2 * c + e);
                    int gv = alf_abs(n - 2 * c + s);
                    int gd0 = alf_abs(nw - 2 * c + se);
                    int gd1 = alf_abs(ne - 2 * c + sw);

                    sum_h  += gh;
                    sum_v  += gv;
                    sum_d0 += gd0;
                    sum_d1 += gd1;
                    laplacian += gh + gv;
                }
            }

            /* --- Directionality (5 categories) --- */
            int hv_max  = sum_h > sum_v  ? sum_h  : sum_v;
            int hv_min  = sum_h < sum_v  ? sum_h  : sum_v;
            int d_max   = sum_d0 > sum_d1 ? sum_d0 : sum_d1;
            int d_min   = sum_d0 < sum_d1 ? sum_d0 : sum_d1;

            int direction;
            int thresh1 = 2;  /* ratio threshold for strong directionality */
            int thresh2 = 5;  /* ratio threshold for very strong directionality */

            if (hv_max > thresh2 * hv_min) {
                direction = (sum_h > sum_v) ? 1 : 2;  /* strong H or V */
            } else if (d_max > thresh2 * d_min) {
                direction = (sum_d0 > sum_d1) ? 3 : 4;  /* strong diagonal */
            } else if (hv_max > thresh1 * hv_min) {
                direction = (sum_h > sum_v) ? 1 : 2;  /* weak H or V */
            } else {
                direction = 0;  /* no dominant direction */
            }

            /* --- Activity (5 levels) --- */
            /* Normalise Laplacian to per-pixel average then quantise */
            int activity_val = (laplacian + 8) >> 4;  /* divide by 16 (4x4 block) */

            int activity;
            if      (activity_val < 2)  activity = 0;
            else if (activity_val < 5)  activity = 1;
            else if (activity_val < 15) activity = 2;
            else if (activity_val < 40) activity = 3;
            else                        activity = 4;

            class_map[by * bw + bx] = (uint8_t)(activity * 5 + direction);
        }
    }
}

/* ------------------------------------------------------------------ */
/*  7x7 Diamond filter application                                    */
/* ------------------------------------------------------------------ */

/**
 * Apply the ALF 7x7 diamond filter.
 *
 * The luma diamond shape covers offsets with Manhattan distance <= 3 from the
 * centre pixel, giving 12 unique positions (symmetric pairs) plus the centre,
 * totalling 13 coefficients per filter.
 *
 * Coefficient ordering (distance, then raster within each ring):
 *   idx  0: ( 0,-3)
 *   idx  1: (-1,-2)  idx  2: ( 0,-2)  idx  3: ( 1,-2)
 *   idx  4: (-2,-1)  idx  5: (-1,-1)  idx  6: ( 0,-1)  idx  7: ( 1,-1)  idx  8: ( 2,-1)
 *   idx  9: (-3, 0)  idx 10: (-2, 0)  idx 11: (-1, 0)
 *   idx 12: centre coefficient (implicit = 1 << 7 - sum of others)
 *
 * The filter is point-symmetric: each coefficient is applied to a pair of
 * samples equidistant from the centre.  Clipping bounds the per-tap
 * contribution to reduce noise amplification.
 */

/* Diamond tap offsets (dy, dx) for one half of each symmetric pair */
static const int alf_tap_dy[12] = {
    -3,
    -2, -2, -2,
    -1, -1, -1, -1, -1,
     0,  0,  0
};

static const int alf_tap_dx[12] = {
     0,
    -1,  0,  1,
    -2, -1,  0,  1,  2,
    -3, -2, -1
};

void vcx_alf_filter(const uint8_t *src, uint8_t *dst, int stride, int width, int height,
                    const vcx_alf_params *params, const uint8_t *class_map)
{
    int bw = (width + 3) / 4;
    /* Fixed-point precision: coefficients scaled by 1 << 7 */
    int shift  = 7;
    int offset = 1 << (shift - 1);

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            /* Look up filter index from the class map */
            int bx_idx = x / 4;
            int by_idx = y / 4;
            int cls = class_map[by_idx * bw + bx_idx];
            int filt_idx = params->class_to_filter[cls];

            const int16_t *coeff = params->coeff[filt_idx];
            const int16_t *clip  = params->clip[filt_idx];

            int centre = src[y * stride + x];
            int sum = 0;

            for (int k = 0; k < 12; k++) {
                int py0 = y + alf_tap_dy[k];
                int px0 = x + alf_tap_dx[k];
                int py1 = y - alf_tap_dy[k];
                int px1 = x - alf_tap_dx[k];

                /* Clamp to frame boundaries */
                py0 = alf_clip3(0, height - 1, py0);
                px0 = alf_clip3(0, width  - 1, px0);
                py1 = alf_clip3(0, height - 1, py1);
                px1 = alf_clip3(0, width  - 1, px1);

                int s0 = src[py0 * stride + px0];
                int s1 = src[py1 * stride + px1];

                /* Clip the difference before weighting */
                int c = clip[k];
                int d0 = alf_clip3(-c, c, s0 - centre);
                int d1 = alf_clip3(-c, c, s1 - centre);

                sum += coeff[k] * (d0 + d1);
            }

            /* Centre coefficient is implicit: 128 - sum_of_paired_coefficients
             * (already folded into the accumulator via the centre pixel) */
            int result = centre + ((sum + offset) >> shift);
            dst[y * stride + x] = (uint8_t)alf_clip3(0, 255, result);
        }
    }
}

/* ------------------------------------------------------------------ */
/*  Filter coefficient derivation (Wiener-Hopf)                       */
/* ------------------------------------------------------------------ */

/**
 * Derive optimal ALF filter coefficients from the original and reconstructed
 * pictures using the Wiener-Hopf equation:
 *
 *   R * h = p
 *
 * where R is the autocorrelation matrix of the reconstructed signal and p is
 * the cross-correlation vector between the reconstructed and original signal.
 *
 * The system is solved independently for each of the active filter classes.
 * Because a full matrix inversion is expensive, we use an iterative
 * Gauss-Seidel solver which converges quickly for the well-conditioned
 * positive-definite autocorrelation matrices typical in video coding.
 */

#define ALF_DERIVE_MAX_ITER 30
#define ALF_DERIVE_FIXED_BITS 7

void vcx_alf_derive(const uint8_t *orig, int orig_stride,
                    const uint8_t *recon, int recon_stride,
                    int width, int height,
                    const uint8_t *class_map,
                    vcx_alf_params *params)
{
    int num_taps = 12;  /* paired taps (centre is implicit) */
    int bw = (width + 3) / 4;

    /* Autocorrelation and cross-correlation accumulators per class */
    double E[VCX_ALF_NUM_CLASSES][12][12]; /* autocorrelation  */
    double y_vec[VCX_ALF_NUM_CLASSES][12]; /* cross-correlation */
    int    count[VCX_ALF_NUM_CLASSES];

    memset(E, 0, sizeof(E));
    memset(y_vec, 0, sizeof(y_vec));
    memset(count, 0, sizeof(count));

    /* One filter per class (simple mapping) */
    params->num_filters = VCX_ALF_NUM_CLASSES;
    for (int i = 0; i < VCX_ALF_NUM_CLASSES; i++)
        params->class_to_filter[i] = i;

    /* Accumulate statistics ---------------------------------------- */
    for (int py = 0; py < height; py++) {
        for (int px = 0; px < width; px++) {
            int cls = class_map[(py / 4) * bw + (px / 4)];

            int centre = recon[py * recon_stride + px];
            int orig_val = orig[py * orig_stride + px];

            double d[12];
            for (int k = 0; k < num_taps; k++) {
                int r0 = alf_clip3(0, height - 1, py + alf_tap_dy[k]);
                int c0 = alf_clip3(0, width  - 1, px + alf_tap_dx[k]);
                int r1 = alf_clip3(0, height - 1, py - alf_tap_dy[k]);
                int c1 = alf_clip3(0, width  - 1, px - alf_tap_dx[k]);

                double s0 = recon[r0 * recon_stride + c0] - centre;
                double s1 = recon[r1 * recon_stride + c1] - centre;
                d[k] = s0 + s1;
            }

            double err = orig_val - centre;

            for (int i = 0; i < num_taps; i++) {
                y_vec[cls][i] += d[i] * err;
                for (int j = i; j < num_taps; j++) {
                    E[cls][i][j] += d[i] * d[j];
                }
            }
            count[cls]++;
        }
    }

    /* Mirror the upper-triangular part */
    for (int cls = 0; cls < VCX_ALF_NUM_CLASSES; cls++) {
        for (int i = 0; i < num_taps; i++) {
            for (int j = 0; j < i; j++) {
                E[cls][i][j] = E[cls][j][i];
            }
        }
    }

    /* Solve via Gauss-Seidel iteration -------------------------------- */
    for (int cls = 0; cls < VCX_ALF_NUM_CLASSES; cls++) {
        double h[12];
        memset(h, 0, sizeof(h));

        if (count[cls] < 16) {
            /* Too few samples -- leave filter as identity (all zero taps) */
            for (int k = 0; k < VCX_ALF_NUM_COEFF_LUMA; k++) {
                params->coeff[cls][k] = 0;
                params->clip[cls][k]  = 128;
            }
            continue;
        }

        /* Add small ridge to diagonal for numerical stability */
        for (int i = 0; i < num_taps; i++)
            E[cls][i][i] += 0.1;

        for (int iter = 0; iter < ALF_DERIVE_MAX_ITER; iter++) {
            for (int i = 0; i < num_taps; i++) {
                double sum = y_vec[cls][i];
                for (int j = 0; j < num_taps; j++) {
                    if (j != i)
                        sum -= E[cls][i][j] * h[j];
                }
                h[i] = sum / E[cls][i][i];
            }
        }

        /* Quantise to fixed-point and store */
        for (int k = 0; k < num_taps; k++) {
            int q = (int)(h[k] * (1 << ALF_DERIVE_FIXED_BITS) + (h[k] >= 0 ? 0.5 : -0.5));
            params->coeff[cls][k] = (int16_t)alf_clip3(-128, 127, q);
            params->clip[cls][k]  = 128;  /* default: no clipping */
        }
        /* Centre coefficient (index 12) stored explicitly as zero -- the
         * filter application adds it implicitly via the centre pixel. */
        params->coeff[cls][12] = 0;
        params->clip[cls][12]  = 128;
    }

    params->enabled_luma   = 1;
    params->enabled_chroma = 0;
    memset(params->chroma_coeff, 0, sizeof(params->chroma_coeff));
    memset(params->chroma_clip, 0, sizeof(params->chroma_clip));
}
