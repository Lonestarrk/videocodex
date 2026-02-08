/**
 * VideoCodex - Diffusion-based Video Compression
 *
 * Implements a simplified diffusion model for ultra-low-bitrate video
 * compression. Instead of transmitting full coefficient data, only a
 * small downsampled "seed" representation is sent. The decoder uses
 * iterative denoising to reconstruct the full-resolution frame from
 * the seed, guided by a cosine noise schedule.
 *
 * Encode path:
 *   1. Downsample source to 1/4 resolution (the "seed").
 *   2. Transmit seed bytes.
 *
 * Decode path:
 *   1. Upsample seed to full resolution via bilinear interpolation.
 *   2. For each diffusion step:
 *      a. Add noise at the scheduled level.
 *      b. Denoise with a weighted 3x3 spatial filter.
 *   3. Output the refined reconstruction.
 */

#include "vcx_internal.h"
#include <math.h>

/* ------------------------------------------------------------------ */
/*  Constants and types                                               */
/* ------------------------------------------------------------------ */

/* Structures defined in vcx_internal.h */

/* ------------------------------------------------------------------ */
/*  vcx_diff_init                                                     */
/*                                                                    */
/*  Initialise diffusion parameters with a cosine noise schedule.     */
/*  The schedule starts with high noise and decreases to near-zero,   */
/*  following  noise[t] = 0.5 * (1 + cos(pi * t / (N-1))).           */
/* ------------------------------------------------------------------ */

void vcx_diff_init(vcx_diffusion_params *params)
{
    if (!params)
        return;

    params->num_steps = 10;
    params->step_size = 0.1f;
    params->seed      = 42;

    for (int i = 0; i < VCX_DIFF_MAX_STEPS; i++) {
        if (i < params->num_steps) {
            /* Cosine schedule: starts at 1.0, ends at 0.0 */
            double t = (double)i / (double)(params->num_steps - 1);
            params->noise_schedule[i] = (float)(0.5 * (1.0 + cos(3.14159265358979323846 * t)));
        } else {
            params->noise_schedule[i] = 0.0f;
        }
    }
}

/* ------------------------------------------------------------------ */
/*  Simple PRNG (xorshift32)                                          */
/* ------------------------------------------------------------------ */

static uint32_t diff_xorshift(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

/* ------------------------------------------------------------------ */
/*  diff_add_noise                                                    */
/*                                                                    */
/*  Adds Gaussian-like noise to an image using the Box-Muller-style   */
/*  approximation: sum of multiple uniform random values, scaled.     */
/*  The noise amplitude is controlled by noise_level (0..1) times     */
/*  VCX_DIFF_NOISE_SCALE. Results are clamped to [0, 255].           */
/* ------------------------------------------------------------------ */

static void diff_add_noise(uint8_t *img, int stride, int width, int height,
                           float noise_level, uint32_t *seed)
{
    if (!img || !seed || noise_level <= 0.0f)
        return;

    float amplitude = noise_level * VCX_DIFF_NOISE_SCALE;

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            /*
             * Approximate Gaussian noise by summing 4 uniform random
             * values in [-0.5, 0.5] and scaling. The result has a
             * near-Gaussian distribution with variance ~ 1/12 * 4 = 1/3.
             * We normalise so std-dev ~= amplitude.
             */
            float sum = 0.0f;
            for (int k = 0; k < 4; k++) {
                uint32_t r = diff_xorshift(seed);
                sum += ((float)(r & 0xFFFF) / 65535.0f) - 0.5f;
            }
            /* sum has mean 0, std-dev ~= sqrt(4/12) = 0.577 */
            float noise = sum * amplitude / 0.577f;

            int val = (int)img[y * stride + x] + (int)(noise + 0.5f);
            if (val < 0)   val = 0;
            if (val > 255) val = 255;
            img[y * stride + x] = (uint8_t)val;
        }
    }
}

/* ------------------------------------------------------------------ */
/*  diff_denoise_step                                                 */
/*                                                                    */
/*  One denoising step using a 3x3 weighted spatial averaging filter. */
/*  The step_size parameter controls interpolation between the input  */
/*  and the filtered result:                                          */
/*    output = (1 - step_size) * noisy + step_size * filtered         */
/*                                                                    */
/*  Boundary pixels use available neighbours (clamped indexing).      */
/* ------------------------------------------------------------------ */

static void diff_denoise_step(const uint8_t *noisy, uint8_t *output,
                              int stride, int width, int height,
                              float step_size)
{
    if (!noisy || !output)
        return;

    /* Clamp step_size to [0, 1] */
    if (step_size < 0.0f) step_size = 0.0f;
    if (step_size > 1.0f) step_size = 1.0f;

    /*
     * 3x3 weighted kernel (sum = 16):
     *   1 2 1
     *   2 4 2
     *   1 2 1
     */
    static const int kernel[3][3] = {
        { 1, 2, 1 },
        { 2, 4, 2 },
        { 1, 2, 1 }
    };

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int sum = 0;
            for (int ky = -1; ky <= 1; ky++) {
                for (int kx = -1; kx <= 1; kx++) {
                    int sy = y + ky;
                    int sx = x + kx;
                    /* Clamp to image boundaries */
                    if (sy < 0) sy = 0;
                    if (sy >= height) sy = height - 1;
                    if (sx < 0) sx = 0;
                    if (sx >= width) sx = width - 1;

                    sum += noisy[sy * stride + sx] * kernel[ky + 1][kx + 1];
                }
            }
            int filtered = (sum + 8) >> 4;  /* divide by 16, rounded */

            /* Interpolate between input and filtered */
            float orig_val = (float)noisy[y * stride + x];
            float filt_val = (float)filtered;
            float blended  = (1.0f - step_size) * orig_val + step_size * filt_val;

            int val = (int)(blended + 0.5f);
            if (val < 0)   val = 0;
            if (val > 255) val = 255;
            output[y * stride + x] = (uint8_t)val;
        }
    }
}

/* ------------------------------------------------------------------ */
/*  vcx_diff_encode                                                   */
/*                                                                    */
/*  Encodes a frame by downsampling to 1/4 resolution. The seed is    */
/*  the transmitted representation. Each seed pixel is the average     */
/*  of the corresponding 4x4 block in the source.                    */
/*                                                                    */
/*  seed_size is set to (width/4) * (height/4).                      */
/* ------------------------------------------------------------------ */

void vcx_diff_encode(const uint8_t *src, int stride, int width, int height,
                     uint8_t *seed_data, int *seed_size,
                     const vcx_diffusion_params *params)
{
    if (!src || !seed_data || !seed_size || !params)
        return;

    int seed_w = width  / 4;
    int seed_h = height / 4;
    *seed_size = seed_w * seed_h;

    if (seed_w <= 0 || seed_h <= 0) {
        *seed_size = 0;
        return;
    }

    /* Downsample: average each 4x4 block */
    for (int sy = 0; sy < seed_h; sy++) {
        for (int sx = 0; sx < seed_w; sx++) {
            int sum = 0;
            for (int dy = 0; dy < 4; dy++) {
                for (int dx = 0; dx < 4; dx++) {
                    int fy = sy * 4 + dy;
                    int fx = sx * 4 + dx;
                    if (fy < height && fx < width) {
                        sum += src[fy * stride + fx];
                    }
                }
            }
            seed_data[sy * seed_w + sx] = (uint8_t)((sum + 8) / 16);
        }
    }
}

/* ------------------------------------------------------------------ */
/*  Bilinear upsample helper                                          */
/*                                                                    */
/*  Upsamples seed_data (seed_w x seed_h) into output (width x height)*/
/*  using bilinear interpolation. Output is written with the given    */
/*  stride.                                                           */
/* ------------------------------------------------------------------ */

static void diff_upsample_bilinear(const uint8_t *seed_data, int seed_w, int seed_h,
                                   uint8_t *output, int stride, int width, int height)
{
    if (!seed_data || !output || seed_w <= 0 || seed_h <= 0)
        return;

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            /*
             * Map output pixel (x, y) back to seed coordinates.
             * Scale factor is 4 in each dimension.
             * Use center-to-center mapping: src_pos = (dst_pos + 0.5) / 4 - 0.5
             */
            float src_x = ((float)x + 0.5f) / 4.0f - 0.5f;
            float src_y = ((float)y + 0.5f) / 4.0f - 0.5f;

            /* Clamp to valid range */
            if (src_x < 0.0f) src_x = 0.0f;
            if (src_y < 0.0f) src_y = 0.0f;
            if (src_x > (float)(seed_w - 1)) src_x = (float)(seed_w - 1);
            if (src_y > (float)(seed_h - 1)) src_y = (float)(seed_h - 1);

            int x0 = (int)src_x;
            int y0 = (int)src_y;
            int x1 = x0 + 1;
            int y1 = y0 + 1;
            if (x1 >= seed_w) x1 = seed_w - 1;
            if (y1 >= seed_h) y1 = seed_h - 1;

            float fx = src_x - (float)x0;
            float fy = src_y - (float)y0;

            float p00 = (float)seed_data[y0 * seed_w + x0];
            float p10 = (float)seed_data[y0 * seed_w + x1];
            float p01 = (float)seed_data[y1 * seed_w + x0];
            float p11 = (float)seed_data[y1 * seed_w + x1];

            float val = p00 * (1.0f - fx) * (1.0f - fy)
                      + p10 * fx          * (1.0f - fy)
                      + p01 * (1.0f - fx) * fy
                      + p11 * fx          * fy;

            int ival = (int)(val + 0.5f);
            if (ival < 0)   ival = 0;
            if (ival > 255) ival = 255;
            output[y * stride + x] = (uint8_t)ival;
        }
    }
}

/* ------------------------------------------------------------------ */
/*  vcx_diff_decode                                                   */
/*                                                                    */
/*  Decodes by upsampling the seed to full resolution and then        */
/*  running iterative diffusion denoising steps. Each step:           */
/*    1. Adds noise at the scheduled level.                           */
/*    2. Denoises with the spatial filter.                            */
/*                                                                    */
/*  This simulates the reverse diffusion process, progressively       */
/*  refining the upsampled image.                                     */
/* ------------------------------------------------------------------ */

void vcx_diff_decode(const uint8_t *seed_data, int seed_w, int seed_h,
                     uint8_t *output, int stride, int width, int height,
                     const vcx_diffusion_params *params)
{
    if (!seed_data || !output || !params)
        return;
    if (seed_w <= 0 || seed_h <= 0 || width <= 0 || height <= 0)
        return;

    /* Step 1: bilinear upsample seed to full resolution */
    diff_upsample_bilinear(seed_data, seed_w, seed_h,
                           output, stride, width, height);

    /* Allocate temporary buffer for denoising ping-pong */
    uint8_t *temp = (uint8_t *)vcx_calloc((size_t)height * (size_t)stride, 1);
    if (!temp)
        return;

    /* Step 2: iterative denoising */
    uint32_t rng_state = params->seed;

    int steps = params->num_steps;
    if (steps < 1)  steps = 1;
    if (steps > VCX_DIFF_MAX_STEPS) steps = VCX_DIFF_MAX_STEPS;

    for (int s = 0; s < steps; s++) {
        float noise_level = params->noise_schedule[s];

        /* Add noise at the current schedule level */
        diff_add_noise(output, stride, width, height, noise_level, &rng_state);

        /* Denoise into temp, then copy back */
        diff_denoise_step(output, temp, stride, width, height, params->step_size);
        for (int y = 0; y < height; y++) {
            memcpy(&output[y * stride], &temp[y * stride], (size_t)width);
        }
    }

    vcx_free(temp);
}

/* ------------------------------------------------------------------ */
/*  vcx_diff_quality                                                  */
/*                                                                    */
/*  Computes PSNR between the original and the diffusion-reconstructed*/
/*  frame: PSNR = 10 * log10(255^2 / MSE). Returns 0.0 if MSE is 0. */
/* ------------------------------------------------------------------ */

double vcx_diff_quality(const uint8_t *orig, const uint8_t *recon,
                        int stride, int width, int height)
{
    if (!orig || !recon || width <= 0 || height <= 0)
        return 0.0;

    double mse = 0.0;
    int count = 0;

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            double diff = (double)orig[y * stride + x] - (double)recon[y * stride + x];
            mse += diff * diff;
            count++;
        }
    }

    if (count == 0)
        return 0.0;

    mse /= (double)count;

    if (mse < 1e-10)
        return 100.0;  /* Effectively perfect reconstruction */

    return 10.0 * log10(255.0 * 255.0 / mse);
}
