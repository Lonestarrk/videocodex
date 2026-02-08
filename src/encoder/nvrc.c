/**
 * Neural Video Representation Compression (NVRC)
 *
 * Uses implicit neural representations (coordinate-based networks) to
 * represent video frames. A small MLP takes (x,y) pixel coordinates as
 * input and outputs the corresponding pixel value, enabling extreme
 * compression by storing just the network weights.
 *
 * Architecture:
 *   Input:  (x, y) normalized to [0, 1]
 *   Positional encoding: Fourier features (sin/cos at multiple frequencies)
 *   FC1:    (4 * FOURIER_FEATURES) -> HIDDEN, ReLU
 *   FC2:    HIDDEN -> HIDDEN, ReLU
 *   FC3:    HIDDEN -> 1, sigmoid
 *   Output: pixel value in [0, 1] (multiply by 255 for uint8)
 *
 * Fitting uses gradient-free random walk optimization: randomly perturb
 * one weight at a time, keep the change if PSNR improves.
 */

#include "vcx_internal.h"
#include <math.h>

/* Structures defined in vcx_internal.h */

/* ---- PRNG (xorshift32) ---- */

static uint32_t nvrc_xorshift(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

/* Map PRNG output to float in [-0.5, 0.5] */
static float nvrc_rand_float(uint32_t *state)
{
    uint32_t r = nvrc_xorshift(state);
    return ((float)(r & 0xFFFFFF) / (float)0xFFFFFF) - 0.5f;
}

/* ---- Positional encoding ---- */

static void nvrc_positional_encode(float x, float y, const float *freq,
                                   int n_freq, float *features)
{
    int i;
    for (i = 0; i < n_freq; i++) {
        float f = freq[i];
        features[i * 4 + 0] = sinf(f * x);
        features[i * 4 + 1] = cosf(f * x);
        features[i * 4 + 2] = sinf(f * y);
        features[i * 4 + 3] = cosf(f * y);
    }
}

/* ---- Activation functions ---- */

static float nvrc_relu(float x)
{
    return x > 0.0f ? x : 0.0f;
}

static float nvrc_sigmoid(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

/* ---- Public API ---- */

/**
 * Initialize model with pseudo-random weights.
 * Frequencies: powers of 2 from 1 to 128.
 * Weights in [-0.5, 0.5] via xorshift PRNG with seed 0xNVRC.
 */
void vcx_nvrc_init(vcx_nvrc_model *model)
{
    uint32_t seed = 0x4E565243;  /* "NVRC" in ASCII */
    int i, j;

    /* Positional encoding frequencies: {1, 2, 4, 8, 16, 32, 64, 128} */
    for (i = 0; i < VCX_NVRC_FOURIER_FEATURES; i++) {
        model->freq[i] = (float)(1 << i);
    }

    /* FC1 weights and biases */
    for (i = 0; i < VCX_NVRC_HIDDEN; i++) {
        for (j = 0; j < VCX_NVRC_FOURIER_FEATURES * 4; j++) {
            model->w1[i][j] = nvrc_rand_float(&seed);
        }
        model->b1[i] = nvrc_rand_float(&seed);
    }

    /* FC2 weights and biases */
    for (i = 0; i < VCX_NVRC_HIDDEN; i++) {
        for (j = 0; j < VCX_NVRC_HIDDEN; j++) {
            model->w2[i][j] = nvrc_rand_float(&seed);
        }
        model->b2[i] = nvrc_rand_float(&seed);
    }

    /* FC3 weights and bias */
    for (i = 0; i < VCX_NVRC_HIDDEN; i++) {
        model->w3[i] = nvrc_rand_float(&seed);
    }
    model->b3 = nvrc_rand_float(&seed);
}

/**
 * Run inference: positional_encode -> FC1+ReLU -> FC2+ReLU -> FC3+sigmoid.
 * x, y should be normalized to [0, 1].
 * Returns a value in [0, 1] (multiply by 255 for a pixel value).
 */
float vcx_nvrc_infer(const vcx_nvrc_model *model, float x, float y)
{
    float features[VCX_NVRC_FOURIER_FEATURES * 4];
    float hidden1[VCX_NVRC_HIDDEN];
    float hidden2[VCX_NVRC_HIDDEN];
    float out;
    int i, j;

    /* Positional encoding */
    nvrc_positional_encode(x, y, model->freq, VCX_NVRC_FOURIER_FEATURES,
                           features);

    /* FC1 + ReLU */
    for (i = 0; i < VCX_NVRC_HIDDEN; i++) {
        float acc = model->b1[i];
        for (j = 0; j < VCX_NVRC_FOURIER_FEATURES * 4; j++) {
            acc += model->w1[i][j] * features[j];
        }
        hidden1[i] = nvrc_relu(acc);
    }

    /* FC2 + ReLU */
    for (i = 0; i < VCX_NVRC_HIDDEN; i++) {
        float acc = model->b2[i];
        for (j = 0; j < VCX_NVRC_HIDDEN; j++) {
            acc += model->w2[i][j] * hidden1[j];
        }
        hidden2[i] = nvrc_relu(acc);
    }

    /* FC3 + sigmoid */
    out = model->b3;
    for (i = 0; i < VCX_NVRC_HIDDEN; i++) {
        out += model->w3[i] * hidden2[i];
    }
    out = nvrc_sigmoid(out);

    return out;
}

/**
 * Render entire block by evaluating the model at each pixel coordinate.
 * Pixel (px, py) is mapped to normalized coordinates:
 *   x = (px + 0.5) / width
 *   y = (py + 0.5) / height
 * Output is clamped to [0, 255].
 */
void vcx_nvrc_render(const vcx_nvrc_model *model, uint8_t *dst,
                     int stride, int width, int height)
{
    int px, py;
    for (py = 0; py < height; py++) {
        float ny = ((float)py + 0.5f) / (float)height;
        for (px = 0; px < width; px++) {
            float nx = ((float)px + 0.5f) / (float)width;
            float val = vcx_nvrc_infer(model, nx, ny) * 255.0f;
            int ival = (int)(val + 0.5f);
            if (ival < 0) ival = 0;
            if (ival > 255) ival = 255;
            dst[py * stride + px] = (uint8_t)ival;
        }
    }
}

/**
 * Compute PSNR between model output and source block.
 * PSNR = 10 * log10(255^2 / MSE).
 * Returns INFINITY if MSE == 0 (perfect match).
 */
double vcx_nvrc_psnr(const vcx_nvrc_model *model, const uint8_t *src,
                     int stride, int width, int height)
{
    double mse = 0.0;
    int px, py;
    int n = width * height;

    for (py = 0; py < height; py++) {
        float ny = ((float)py + 0.5f) / (float)height;
        for (px = 0; px < width; px++) {
            float nx = ((float)px + 0.5f) / (float)width;
            float pred = vcx_nvrc_infer(model, nx, ny) * 255.0f;
            double diff = (double)src[py * stride + px] - (double)pred;
            mse += diff * diff;
        }
    }

    mse /= (double)n;

    if (mse < 1e-10) {
        return 999.0;  /* Essentially perfect -- return large finite value */
    }

    return 10.0 * log10(255.0 * 255.0 / mse);
}

/**
 * Gradient-free fitting via random walk optimization.
 *
 * On each iteration:
 *   1) Pick a random weight index
 *   2) Add a small random perturbation
 *   3) Compute PSNR
 *   4) Keep the perturbation if PSNR improved, revert otherwise
 *
 * The perturbation magnitude starts at 0.1 and stays constant.
 */
void vcx_nvrc_fit(vcx_nvrc_model *model, const uint8_t *src,
                  int stride, int width, int height, int iterations)
{
    uint32_t rng = 0xF1700000;  /* Fit seed */
    float *weights;
    int total_weights;
    int iter, idx;
    double current_psnr, new_psnr;
    float old_val, perturbation;

    /*
     * Treat all model weights as a flat array for random perturbation.
     * Layout (contiguous in vcx_nvrc_model after freq[]):
     *   w1: HIDDEN * (FOURIER_FEATURES * 4)
     *   b1: HIDDEN
     *   w2: HIDDEN * HIDDEN
     *   b2: HIDDEN
     *   w3: HIDDEN
     *   b3: 1
     */
    weights = &model->w1[0][0];
    total_weights = VCX_NVRC_HIDDEN * (VCX_NVRC_FOURIER_FEATURES * 4)  /* w1 */
                  + VCX_NVRC_HIDDEN                                     /* b1 */
                  + VCX_NVRC_HIDDEN * VCX_NVRC_HIDDEN                   /* w2 */
                  + VCX_NVRC_HIDDEN                                     /* b2 */
                  + VCX_NVRC_HIDDEN                                     /* w3 */
                  + 1;                                                  /* b3 */

    current_psnr = vcx_nvrc_psnr(model, src, stride, width, height);

    for (iter = 0; iter < iterations; iter++) {
        /* Pick random weight index */
        idx = (int)(nvrc_xorshift(&rng) % (uint32_t)total_weights);

        /* Generate perturbation in [-0.1, 0.1] */
        perturbation = nvrc_rand_float(&rng) * 0.2f;

        /* Apply perturbation */
        old_val = weights[idx];
        weights[idx] += perturbation;

        /* Evaluate new PSNR */
        new_psnr = vcx_nvrc_psnr(model, src, stride, width, height);

        if (new_psnr >= current_psnr) {
            /* Keep the change */
            current_psnr = new_psnr;
        } else {
            /* Revert */
            weights[idx] = old_val;
        }
    }
}
