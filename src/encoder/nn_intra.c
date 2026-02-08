/**
 * Neural Network-based Intra Prediction
 *
 * Inspired by NNVC (Neural Network-based Video Coding), this module
 * implements a simplified fully-connected network for intra prediction
 * of small blocks (4x4, 8x8). The network predicts block pixels from
 * boundary samples (above + left) using integer Q7 fixed-point arithmetic.
 *
 * Architecture (4x4 example):
 *   Input:  8 boundary samples (4 above + 4 left), centered at 128
 *   FC1:    8 -> 32 neurons, ReLU activation
 *   FC2:    32 -> 16 outputs (4x4 = 16 pixels)
 *   Output: add 128, clamp to [0, 255]
 *
 * For 8x8 blocks the input is 16 (8 above + 8 left), output is 64.
 * Blocks larger than 8x8 fall back to DC prediction.
 */

#include "vcx_internal.h"

/* Structures defined in vcx_internal.h */

/* ---- Simple PRNG for weight initialization ---- */

static uint32_t nn_prng_next(uint32_t *state)
{
    /* xorshift32 */
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

/* Map PRNG output to a Q7 value in [-limit, +limit] */
static int16_t nn_prng_q7(uint32_t *state, int limit_q7)
{
    uint32_t r = nn_prng_next(state);
    /* Map to [-limit, +limit]: use modulo then center */
    int range = 2 * limit_q7 + 1;
    int val = (int)(r % (uint32_t)range) - limit_q7;
    return (int16_t)val;
}

/* ---- Public API ---- */

/**
 * Initialize model weights with pseudo-random values.
 * Weights in [-8, 8] (Q7), biases in [-4, 4] (Q7).
 * Seed = 0xCAFE for reproducibility.
 */
void vcx_nn_intra_init(vcx_nn_intra_model *model)
{
    uint32_t seed = 0xCAFE;
    int i, j;

    /* FC layer 1 weights: [-8, 8] in Q7 */
    for (i = 0; i < VCX_NN_INTRA_HIDDEN; i++) {
        for (j = 0; j < VCX_NN_INTRA_MAX_INPUT; j++) {
            model->w1[i][j] = nn_prng_q7(&seed, 8);
        }
    }

    /* FC layer 1 biases: [-4, 4] in Q7 */
    for (i = 0; i < VCX_NN_INTRA_HIDDEN; i++) {
        model->b1[i] = nn_prng_q7(&seed, 4);
    }

    /* FC layer 2 weights: [-8, 8] in Q7 */
    for (i = 0; i < VCX_NN_INTRA_MAX_OUTPUT; i++) {
        for (j = 0; j < VCX_NN_INTRA_HIDDEN; j++) {
            model->w2[i][j] = nn_prng_q7(&seed, 8);
        }
    }

    /* FC layer 2 biases: [-4, 4] in Q7 */
    for (i = 0; i < VCX_NN_INTRA_MAX_OUTPUT; i++) {
        model->b2[i] = nn_prng_q7(&seed, 4);
    }
}

/**
 * NN-based intra prediction.
 *
 * Supported sizes: 4 and 8. For other sizes, falls back to DC prediction.
 *
 * Steps:
 *   1) Build input vector: above[0..size-1] ++ left[0..size-1], subtract 128
 *   2) FC1: hidden = ReLU(W1 * input + b1)  [Q7 arithmetic]
 *   3) FC2: output = W2 * hidden + b2        [Q7 arithmetic, no ReLU]
 *   4) Convert to uint8: add 128, clamp [0, 255]
 */
void vcx_nn_intra_predict(const uint8_t *above, const uint8_t *left,
                           uint8_t *dst, int stride, int size,
                           const vcx_nn_intra_model *model)
{
    int n_in, n_out;
    int16_t input[VCX_NN_INTRA_MAX_INPUT];
    int16_t hidden[VCX_NN_INTRA_HIDDEN];
    int16_t output[VCX_NN_INTRA_MAX_OUTPUT];
    int i, j;
    int32_t acc;

    /* Only support 4x4 and 8x8 */
    if (size != 4 && size != 8) {
        /* Fallback: DC prediction */
        int sum = 0;
        for (i = 0; i < size; i++)
            sum += above[i] + left[i];
        uint8_t dc = (uint8_t)((sum + size) / (2 * size));
        for (int y = 0; y < size; y++)
            memset(&dst[y * stride], dc, size);
        return;
    }

    n_in  = size * 2;    /* 4 above + 4 left = 8, or 8+8 = 16 */
    n_out = size * size;  /* 16 or 64 */

    /* Step 1: Build input vector (centered at 0) */
    for (i = 0; i < size; i++)
        input[i] = (int16_t)((int)above[i] - 128);
    for (i = 0; i < size; i++)
        input[size + i] = (int16_t)((int)left[i] - 128);

    /* Step 2: FC layer 1 with ReLU */
    for (i = 0; i < VCX_NN_INTRA_HIDDEN; i++) {
        acc = (int32_t)model->b1[i];
        for (j = 0; j < n_in; j++) {
            acc += (int32_t)model->w1[i][j] * (int32_t)input[j];
        }
        /* Q7 shift */
        acc = acc >> 7;
        /* ReLU */
        hidden[i] = (int16_t)(acc > 0 ? acc : 0);
    }

    /* Step 3: FC layer 2 (no ReLU) */
    for (i = 0; i < n_out; i++) {
        acc = (int32_t)model->b2[i];
        for (j = 0; j < VCX_NN_INTRA_HIDDEN; j++) {
            acc += (int32_t)model->w2[i][j] * (int32_t)hidden[j];
        }
        /* Q7 shift */
        output[i] = (int16_t)(acc >> 7);
    }

    /* Step 4: Convert to uint8, add 128, clamp [0, 255] */
    for (int y = 0; y < size; y++) {
        for (int x = 0; x < size; x++) {
            int val = (int)output[y * size + x] + 128;
            if (val < 0) val = 0;
            if (val > 255) val = 255;
            dst[y * stride + x] = (uint8_t)val;
        }
    }
}

/**
 * Compute SSD cost between source block and NN prediction.
 * Returns SSD as double.
 */
double vcx_nn_intra_cost(const uint8_t *src, int src_stride,
                          const uint8_t *above, const uint8_t *left,
                          int size, const vcx_nn_intra_model *model)
{
    uint8_t pred[VCX_NN_INTRA_MAX_OUTPUT];
    int x, y;
    double ssd = 0.0;

    vcx_nn_intra_predict(above, left, pred, size, size, model);

    for (y = 0; y < size; y++) {
        for (x = 0; x < size; x++) {
            int diff = (int)src[y * src_stride + x] - (int)pred[y * size + x];
            ssd += (double)(diff * diff);
        }
    }

    return ssd;
}

/**
 * Decide whether NN prediction is better than DC prediction.
 *
 * Returns 1 if NN is better (lower SSD), 0 otherwise.
 * Sets *nn_cost to the NN SSD cost.
 */
int vcx_nn_intra_decide(const uint8_t *src, int src_stride,
                         const uint8_t *above, const uint8_t *left,
                         int size, const vcx_nn_intra_model *model,
                         double *nn_cost)
{
    double cost_nn, cost_dc;
    uint8_t dc_pred[VCX_NN_INTRA_MAX_OUTPUT];
    int x, y;

    /* Compute NN cost */
    cost_nn = vcx_nn_intra_cost(src, src_stride, above, left, size, model);
    if (nn_cost)
        *nn_cost = cost_nn;

    /* Compute DC prediction */
    {
        int sum = 0;
        for (int i = 0; i < size; i++)
            sum += above[i] + left[i];
        uint8_t dc = (uint8_t)((sum + size) / (2 * size));
        for (y = 0; y < size; y++)
            for (x = 0; x < size; x++)
                dc_pred[y * size + x] = dc;
    }

    /* Compute DC SSD */
    cost_dc = 0.0;
    for (y = 0; y < size; y++) {
        for (x = 0; x < size; x++) {
            int diff = (int)src[y * src_stride + x] - (int)dc_pred[y * size + x];
            cost_dc += (double)(diff * diff);
        }
    }

    return (cost_nn < cost_dc) ? 1 : 0;
}
