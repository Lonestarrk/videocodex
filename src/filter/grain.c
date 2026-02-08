#include "vcx_internal.h"
#include <math.h>

/**
 * Film Grain Synthesis (Phase 17)
 *
 * Implements VVC-class film grain synthesis for perceptual quality enhancement.
 * Film grain is estimated from the difference between the original source and
 * a temporally-filtered version, modelled via an autoregressive (AR) process.
 *
 * At the decoder side, pseudo-random grain is generated with an xorshift32
 * PRNG, shaped by the AR filter, modulated by pixel intensity through a
 * piecewise-linear function, and added to the reconstructed frame.
 *
 * Three entry points:
 *   1) vcx_grain_init_default  - sensible default parameters
 *   2) vcx_grain_estimate      - analyse original vs filtered to derive params
 *   3) vcx_grain_synthesize    - generate and apply grain on reconstruction
 */

/* ------------------------------------------------------------------ */
/*  Helpers                                                           */
/* ------------------------------------------------------------------ */

static int grain_clip3(int lo, int hi, int val)
{
    if (val < lo) return lo;
    if (val > hi) return hi;
    return val;
}

/**
 * xorshift32 PRNG -- fast, simple, good enough for grain noise.
 * Period 2^32 - 1.
 */
static uint32_t xorshift32(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

/* ------------------------------------------------------------------ */
/*  Default initialisation                                            */
/* ------------------------------------------------------------------ */

void vcx_grain_init_default(vcx_grain_params *params)
{
    memset(params, 0, sizeof(*params));

    params->grain_strength = 8;
    params->ar_order       = 2;
    params->noise_seed     = 0xDEADBEEF;

    /* AR coefficients: mild low-pass to give spatially correlated grain.
     * Order 2 means we use 5 coefficients (for the 2D causal neighbourhood):
     *   left, above-left, above, above-right, two-left
     * Weights sum to < 1.0 for stability (stored as Q7 fixed-point). */
    params->ar_coefficients[0] =  32;   /* left          (~0.25) */
    params->ar_coefficients[1] =  16;   /* above-left    (~0.125) */
    params->ar_coefficients[2] =  32;   /* above         (~0.25) */
    params->ar_coefficients[3] =  16;   /* above-right   (~0.125) */
    params->ar_coefficients[4] =   8;   /* two-left      (~0.0625) */

    /* Default piecewise-linear intensity modulation: 4 intervals
     * covering the full [0,255] range with gradually increasing scaling.
     * Each interval: (upper_bound, scale_numer, scale_denom) */
    params->num_intensity_intervals = 4;

    /* [0, 64): scale 0.5 -- suppress grain in dark areas */
    params->intensity_intervals[0].upper_bound  = 64;
    params->intensity_intervals[0].scale_numer  = 1;
    params->intensity_intervals[0].scale_denom  = 2;

    /* [64, 128): scale 1.0 */
    params->intensity_intervals[1].upper_bound  = 128;
    params->intensity_intervals[1].scale_numer  = 1;
    params->intensity_intervals[1].scale_denom  = 1;

    /* [128, 192): scale 1.0 */
    params->intensity_intervals[2].upper_bound  = 192;
    params->intensity_intervals[2].scale_numer  = 1;
    params->intensity_intervals[2].scale_denom  = 1;

    /* [192, 256): scale 0.5 -- suppress grain in bright areas */
    params->intensity_intervals[3].upper_bound  = 256;
    params->intensity_intervals[3].scale_numer  = 1;
    params->intensity_intervals[3].scale_denom  = 2;
}

/* ------------------------------------------------------------------ */
/*  Piecewise-linear intensity scaling                                */
/* ------------------------------------------------------------------ */

/**
 * Look up the grain scaling factor for a given pixel intensity.
 * Returns a value in Q7 fixed-point (i.e. 128 == 1.0).
 */
static int grain_intensity_scale(int pixel_val, const vcx_grain_params *params)
{
    for (int i = 0; i < params->num_intensity_intervals; i++) {
        if (pixel_val < params->intensity_intervals[i].upper_bound) {
            int n = params->intensity_intervals[i].scale_numer;
            int d = params->intensity_intervals[i].scale_denom;
            if (d == 0) d = 1;  /* safety */
            return (128 * n) / d;
        }
    }
    /* If pixel_val is beyond all intervals, use last interval */
    if (params->num_intensity_intervals > 0) {
        int last = params->num_intensity_intervals - 1;
        int n = params->intensity_intervals[last].scale_numer;
        int d = params->intensity_intervals[last].scale_denom;
        if (d == 0) d = 1;
        return (128 * n) / d;
    }
    return 128;  /* 1.0 in Q7 */
}

/* ------------------------------------------------------------------ */
/*  Grain estimation (encoder-side)                                   */
/* ------------------------------------------------------------------ */

/**
 * Estimate grain parameters from the difference between the original frame
 * and a temporally-filtered (denoised) version.
 *
 * The grain signal is modelled as an AR(p) process:
 *   g(x,y) = sum_k a_k * g(x + dx_k, y + dy_k) + e(x,y)
 *
 * The AR coefficients are found via Yule-Walker: solve R*a = r, where R is
 * the autocorrelation matrix of the grain signal and r is the autocorrelation
 * vector at the causal lags.
 */

/* Causal 2D neighbourhood offsets for AR model (up to order 3) */
static const int ar_dx[] = { -1,  -1,  0,  1,  -2,  -2, -1,  0,  1,  2,  2,  -3, -2, -1,  0,  1,  2,  3,  -3, -2, -1,  0,  1,  2 };
static const int ar_dy[] = {  0,  -1, -1, -1,   0,  -1, -2, -2, -2, -1,  0,  -1, -2, -3, -3, -3, -2, -1,   0, -1, -2, -2, -2, -1 };

/* Number of taps per AR order */
static int ar_num_taps(int order)
{
    /* order 1: 4 taps (left, above-left, above, above-right)
     * order 2: + 3 more = 7 total (two-left, etc.)
     * order 3: more taps
     * We cap at 24 total */
    switch (order) {
        case 0: return 0;
        case 1: return 4;
        case 2: return 5;
        case 3: return 10;
        default: return order <= 0 ? 0 : 10;
    }
}

void vcx_grain_estimate(const uint8_t *orig, const uint8_t *filtered,
                         int stride, int width, int height,
                         vcx_grain_params *params)
{
    int order = params->ar_order;
    if (order < 1) order = 1;
    if (order > 3) order = 3;
    params->ar_order = order;

    int ntaps = ar_num_taps(order);
    if (ntaps > VCX_GRAIN_MAX_AR_COEFFS) ntaps = VCX_GRAIN_MAX_AR_COEFFS;

    /* Compute grain signal: difference between original and filtered */
    /* We'll work with a float buffer for the analysis */
    int margin = 3;  /* skip border pixels that don't have full causal context */

    /* Autocorrelation matrix R (ntaps x ntaps) and cross-correlation vector r */
    double R[VCX_GRAIN_MAX_AR_COEFFS][VCX_GRAIN_MAX_AR_COEFFS];
    double r[VCX_GRAIN_MAX_AR_COEFFS];
    memset(R, 0, sizeof(R));
    memset(r, 0, sizeof(r));

    double grain_energy = 0.0;
    int count = 0;

    for (int y = margin; y < height - margin; y++) {
        for (int x = margin; x < width - margin; x++) {
            double g = (double)orig[y * stride + x] - (double)filtered[y * stride + x];

            /* Gather AR neighbours */
            double nb[VCX_GRAIN_MAX_AR_COEFFS];
            for (int k = 0; k < ntaps; k++) {
                int nx = x + ar_dx[k];
                int ny = y + ar_dy[k];
                nb[k] = (double)orig[ny * stride + nx] - (double)filtered[ny * stride + nx];
            }

            /* Accumulate R and r */
            for (int i = 0; i < ntaps; i++) {
                r[i] += nb[i] * g;
                for (int j = i; j < ntaps; j++) {
                    R[i][j] += nb[i] * nb[j];
                }
            }

            grain_energy += g * g;
            count++;
        }
    }

    /* Mirror upper triangle to lower */
    for (int i = 0; i < ntaps; i++) {
        for (int j = 0; j < i; j++) {
            R[i][j] = R[j][i];
        }
    }

    /* Add ridge regularisation for numerical stability */
    for (int i = 0; i < ntaps; i++) {
        R[i][i] += 1.0;
    }

    /* Solve R*a = r via Gauss-Seidel iteration */
    double a[VCX_GRAIN_MAX_AR_COEFFS];
    memset(a, 0, sizeof(a));

    for (int iter = 0; iter < 50; iter++) {
        for (int i = 0; i < ntaps; i++) {
            double sum = r[i];
            for (int j = 0; j < ntaps; j++) {
                if (j != i)
                    sum -= R[i][j] * a[j];
            }
            if (R[i][i] != 0.0)
                a[i] = sum / R[i][i];
        }
    }

    /* Quantise AR coefficients to Q7 fixed-point */
    for (int k = 0; k < ntaps; k++) {
        int q = (int)(a[k] * 128.0 + (a[k] >= 0.0 ? 0.5 : -0.5));
        params->ar_coefficients[k] = (int16_t)grain_clip3(-128, 127, q);
    }
    /* Zero remaining slots */
    for (int k = ntaps; k < VCX_GRAIN_MAX_AR_COEFFS; k++) {
        params->ar_coefficients[k] = 0;
    }

    /* Estimate grain strength from RMS of grain signal */
    if (count > 0) {
        double rms = sqrt(grain_energy / count);
        params->grain_strength = (int)(rms + 0.5);
        if (params->grain_strength < 0) params->grain_strength = 0;
        if (params->grain_strength > 64) params->grain_strength = 64;
    }
}

/* ------------------------------------------------------------------ */
/*  Grain synthesis (decoder-side)                                    */
/* ------------------------------------------------------------------ */

/**
 * Generate pseudo-random film grain and add it to the reconstructed frame.
 *
 * Steps:
 *   1) Generate white noise from xorshift32 PRNG
 *   2) Apply the AR filter to introduce spatial correlation
 *   3) Scale by grain_strength and intensity-dependent modulation
 *   4) Add to reconstruction and clamp to [0, 255]
 */
void vcx_grain_synthesize(uint8_t *recon, int stride, int width, int height,
                           const vcx_grain_params *params, uint32_t seed)
{
    if (params->grain_strength == 0) return;

    int ntaps = ar_num_taps(params->ar_order);
    if (ntaps > VCX_GRAIN_MAX_AR_COEFFS) ntaps = VCX_GRAIN_MAX_AR_COEFFS;

    /* Allocate grain buffer (int16 to hold intermediate AR-filtered values) */
    int16_t *grain = (int16_t *)vcx_calloc((size_t)width * height, sizeof(int16_t));
    if (!grain) return;

    uint32_t rng_state = seed;
    if (rng_state == 0) rng_state = 1;  /* xorshift must not be zero */

    /* Step 1 & 2: Generate white noise and apply AR filter in raster order.
     * Because the AR filter uses a causal neighbourhood, we can generate
     * and filter in a single raster-order pass. */
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            /* White noise component: uniform in [-64, 63] range */
            uint32_t rv = xorshift32(&rng_state);
            int16_t noise = (int16_t)((int)(rv & 0x7F) - 64);

            /* AR contribution from causal neighbours */
            int32_t ar_sum = 0;
            for (int k = 0; k < ntaps; k++) {
                int nx = x + ar_dx[k];
                int ny = y + ar_dy[k];
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    ar_sum += (int32_t)params->ar_coefficients[k] * grain[ny * width + nx];
                }
            }
            /* AR coefficients are Q7 fixed-point, shift back */
            grain[y * width + x] = noise + (int16_t)((ar_sum + 64) >> 7);
        }
    }

    /* Step 3 & 4: Scale, modulate by intensity, add to reconstruction */
    int strength = params->grain_strength;
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int pixel = recon[y * stride + x];

            /* Intensity-dependent scaling (Q7) */
            int iscale = grain_intensity_scale(pixel, params);

            /* Final grain: (grain * strength * iscale) >> 14
             * grain is roughly [-128,127], strength [0,64], iscale [0,256]
             * We shift by 7 (iscale Q7) + 3 (strength scaling) = 10 total
             * but let's be more precise: grain * strength / 8 * iscale / 128 */
            int g = grain[y * width + x];
            int scaled = (g * strength * iscale + (1 << 13)) >> 14;

            int result = pixel + scaled;
            recon[y * stride + x] = (uint8_t)grain_clip3(0, 255, result);
        }
    }

    vcx_free(grain);
}
