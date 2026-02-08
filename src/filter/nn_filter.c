/**
 * Neural Network-based In-Loop Filter (NNVC-inspired)
 *
 * Implements a simplified integer-only CNN inference engine that can
 * replace or augment the traditional deblocking + SAO + ALF pipeline.
 *
 * Architecture: input(1ch) -> Conv3x3(8ch) -> ReLU -> Conv3x3(8ch) -> ReLU
 *               -> Conv3x3(1ch) -> residual addition
 *
 * All arithmetic uses Q7 fixed-point (weights scaled by 128).
 */

#include "vcx_internal.h"
#include <math.h>

/* Structures defined in vcx_internal.h */

/* ------------------------------------------------------------------ */
/*  Weight initialization                                              */
/* ------------------------------------------------------------------ */

/**
 * Initialize model with deterministic pseudo-random weights.
 *
 * Uses a simple xorshift PRNG to generate weights in the range [-16, 16]
 * (Q7 fixed-point).  Conv3 bias is set to 0 so the final layer output
 * acts as a learned residual.
 */
void vcx_nn_filter_init(vcx_nn_filter_model *model)
{
    uint32_t rng = 0xDEADBEEF;  /* deterministic seed */

    /* Helper macro: xorshift32 step */
#define NN_NEXT_RNG() do { \
        rng ^= rng << 13;  \
        rng ^= rng >> 17;  \
        rng ^= rng << 5;   \
    } while (0)

    /* Conv1: 1 -> 8 channels */
    for (int c = 0; c < VCX_NN_FILTER_CHANNELS; c++) {
        for (int ky = 0; ky < VCX_NN_FILTER_KERNEL; ky++) {
            for (int kx = 0; kx < VCX_NN_FILTER_KERNEL; kx++) {
                NN_NEXT_RNG();
                model->conv1.weights[c][ky][kx] = (int16_t)((int)(rng % 33) - 16);
            }
        }
        NN_NEXT_RNG();
        model->conv1.bias[c] = (int16_t)((int)(rng % 33) - 16);
    }

    /* Conv2: 8 -> 8 channels (depthwise-like) */
    for (int c = 0; c < VCX_NN_FILTER_CHANNELS; c++) {
        for (int ky = 0; ky < VCX_NN_FILTER_KERNEL; ky++) {
            for (int kx = 0; kx < VCX_NN_FILTER_KERNEL; kx++) {
                NN_NEXT_RNG();
                model->conv2.weights[c][ky][kx] = (int16_t)((int)(rng % 33) - 16);
            }
        }
        NN_NEXT_RNG();
        model->conv2.bias[c] = (int16_t)((int)(rng % 33) - 16);
    }

    /* Conv3: 8 -> 1 channel */
    for (int c = 0; c < VCX_NN_FILTER_CHANNELS; c++) {
        for (int ky = 0; ky < VCX_NN_FILTER_KERNEL; ky++) {
            for (int kx = 0; kx < VCX_NN_FILTER_KERNEL; kx++) {
                NN_NEXT_RNG();
                model->conv3.weights[c][ky][kx] = (int16_t)((int)(rng % 33) - 16);
            }
        }
    }
    /* Conv3 bias: set to 0 so output is a pure residual */
    for (int c = 0; c < VCX_NN_FILTER_CHANNELS; c++) {
        model->conv3.bias[c] = 0;
    }

#undef NN_NEXT_RNG
}

/* ------------------------------------------------------------------ */
/*  3x3 convolution (Q7 fixed-point)                                   */
/* ------------------------------------------------------------------ */

/**
 * Apply 3x3 convolution with zero-padding.
 *
 * Input layout:  in_channels  planes, each width * height, contiguous.
 * Output layout: out_channels planes, each width * height, contiguous.
 *
 * Weights layout: weights[out_ch][3][3]
 * For multi-channel input, the simplified approach uses the same weight
 * kernel for all input channels and sums contributions (standard conv
 * for in_channels == 1; caller controls multi-channel behaviour).
 *
 * Q7 fixed-point: accumulate int32, then >> 7. Clamp to int16 range.
 */
static void nn_conv3x3(const int16_t *input, int16_t *output,
                        int width, int height,
                        int in_channels, int out_channels,
                        const int16_t weights[][3][3],
                        const int16_t *bias)
{
    int plane_size = width * height;

    for (int oc = 0; oc < out_channels; oc++) {
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                /* Accumulate in Q7: bias is Q7, sample*weight is Q0*Q7 = Q7 */
                int32_t acc = (int32_t)bias[oc];

                for (int ic = 0; ic < in_channels; ic++) {
                    for (int ky = 0; ky < 3; ky++) {
                        for (int kx = 0; kx < 3; kx++) {
                            int sy = y + ky - 1;
                            int sx = x + kx - 1;

                            /* Zero-padding: out-of-bounds samples are 0 */
                            if (sy < 0 || sy >= height || sx < 0 || sx >= width)
                                continue;

                            int16_t sample = input[ic * plane_size + sy * width + sx];
                            int16_t w = weights[oc][ky][kx];
                            acc += (int32_t)sample * (int32_t)w;
                        }
                    }
                }

                /* Shift right by 7 to return from Q7 to integer domain */
                int32_t result = acc >> 7;

                /* Clamp to int16 range */
                if (result < -32768) result = -32768;
                if (result >  32767) result =  32767;

                output[oc * plane_size + y * width + x] = (int16_t)result;
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/*  ReLU activation                                                    */
/* ------------------------------------------------------------------ */

/**
 * ReLU: max(0, x) applied element-wise.
 */
static void nn_relu(int16_t *data, int count)
{
    for (int i = 0; i < count; i++) {
        if (data[i] < 0)
            data[i] = 0;
    }
}

/* ------------------------------------------------------------------ */
/*  Full NN filter pipeline                                            */
/* ------------------------------------------------------------------ */

/**
 * Apply the full NN in-loop filter.
 *
 * Pipeline:
 *   a) Convert uint8 input to int16 feature maps (subtract 128 to center)
 *   b) Conv1 (1->8ch) + ReLU
 *   c) Conv2 (depthwise: each output ch uses only same input ch) + ReLU
 *   d) Conv3 (8->1ch, sum over channels)
 *   e) Add residual to original centered input
 *   f) Clamp to [0, 255] and store in output
 */
void vcx_nn_filter_apply(const uint8_t *input, uint8_t *output,
                          int stride, int width, int height,
                          const vcx_nn_filter_model *model)
{
    int plane_size = width * height;
    int channels = VCX_NN_FILTER_CHANNELS;

    /* Allocate working buffers */
    int16_t *buf_in   = (int16_t *)vcx_calloc((size_t)plane_size, sizeof(int16_t));
    int16_t *buf_mid1 = (int16_t *)vcx_calloc((size_t)(channels * plane_size), sizeof(int16_t));
    int16_t *buf_mid2 = (int16_t *)vcx_calloc((size_t)(channels * plane_size), sizeof(int16_t));
    int16_t *buf_out  = (int16_t *)vcx_calloc((size_t)plane_size, sizeof(int16_t));

    if (!buf_in || !buf_mid1 || !buf_mid2 || !buf_out) {
        vcx_free(buf_in);
        vcx_free(buf_mid1);
        vcx_free(buf_mid2);
        vcx_free(buf_out);
        /* Fallback: copy input to output */
        for (int y = 0; y < height; y++)
            memcpy(output + y * stride, input + y * stride, (size_t)width);
        return;
    }

    /* (a) Convert uint8 to int16, subtract 128 to center around zero */
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            buf_in[y * width + x] = (int16_t)((int)input[y * stride + x] - 128);
        }
    }

    /* (b) Conv1: 1 -> 8 channels + ReLU */
    nn_conv3x3(buf_in, buf_mid1, width, height,
               1, channels,
               model->conv1.weights, model->conv1.bias);
    nn_relu(buf_mid1, channels * plane_size);

    /* (c) Conv2: depthwise 8 -> 8 channels + ReLU
     * For each channel, apply the per-channel 3x3 kernel independently. */
    for (int c = 0; c < channels; c++) {
        const int16_t (*w)[3] = model->conv2.weights[c];
        /* Wrap single-channel weight into the expected array form */
        int16_t temp_w[1][3][3];
        for (int ky = 0; ky < 3; ky++)
            for (int kx = 0; kx < 3; kx++)
                temp_w[0][ky][kx] = w[ky][kx];

        int16_t temp_bias[1];
        temp_bias[0] = model->conv2.bias[c];

        nn_conv3x3(buf_mid1 + c * plane_size,
                   buf_mid2 + c * plane_size,
                   width, height,
                   1, 1,
                   temp_w, temp_bias);
    }
    nn_relu(buf_mid2, channels * plane_size);

    /* (d) Conv3: 8 -> 1 channel (sum over all input channels)
     * For each output pixel, accumulate contributions from all 8 input channels,
     * each with its own 3x3 kernel. */
    {
        /* Zero the output buffer */
        memset(buf_out, 0, (size_t)plane_size * sizeof(int16_t));

        for (int ic = 0; ic < channels; ic++) {
            int16_t *temp_out = (int16_t *)vcx_calloc((size_t)plane_size, sizeof(int16_t));
            if (!temp_out) continue;

            int16_t temp_w[1][3][3];
            for (int ky = 0; ky < 3; ky++)
                for (int kx = 0; kx < 3; kx++)
                    temp_w[0][ky][kx] = model->conv3.weights[ic][ky][kx];

            /* Only add bias for the first input channel to avoid counting it 8 times */
            int16_t temp_bias[1];
            temp_bias[0] = (ic == 0) ? model->conv3.bias[0] : 0;

            nn_conv3x3(buf_mid2 + ic * plane_size,
                       temp_out,
                       width, height,
                       1, 1,
                       temp_w, temp_bias);

            for (int i = 0; i < plane_size; i++) {
                int32_t sum = (int32_t)buf_out[i] + (int32_t)temp_out[i];
                if (sum < -32768) sum = -32768;
                if (sum >  32767) sum =  32767;
                buf_out[i] = (int16_t)sum;
            }

            vcx_free(temp_out);
        }
    }

    /* (e) Add residual to original centered input, (f) clamp to [0, 255] */
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int idx = y * width + x;
            /* Original pixel value (not centered) + NN residual */
            int32_t val = (int32_t)input[y * stride + x] + (int32_t)buf_out[idx];
            if (val < 0)   val = 0;
            if (val > 255) val = 255;
            output[y * stride + x] = (uint8_t)val;
        }
    }

    vcx_free(buf_in);
    vcx_free(buf_mid1);
    vcx_free(buf_mid2);
    vcx_free(buf_out);
}

/* ------------------------------------------------------------------ */
/*  Quality metric (PSNR improvement)                                  */
/* ------------------------------------------------------------------ */

/**
 * Compare PSNR of filtered vs unfiltered relative to the original.
 *
 * Returns the improvement in dB: filtered_psnr - unfiltered_psnr.
 * Positive means the NN filter improved quality.
 *
 * PSNR = 10 * log10(255^2 / MSE)
 */
double vcx_nn_filter_quality(const uint8_t *orig, const uint8_t *filtered,
                              const uint8_t *unfiltered,
                              int stride, int width, int height)
{
    double mse_filtered   = 0.0;
    double mse_unfiltered = 0.0;
    int count = 0;

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int o = orig[y * stride + x];
            int f = filtered[y * stride + x];
            int u = unfiltered[y * stride + x];

            double df = (double)(f - o);
            double du = (double)(u - o);

            mse_filtered   += df * df;
            mse_unfiltered += du * du;
            count++;
        }
    }

    if (count == 0)
        return 0.0;

    mse_filtered   /= count;
    mse_unfiltered /= count;

    /* Avoid log(0): if MSE is 0, PSNR is infinite; use a large value */
    double psnr_filtered, psnr_unfiltered;
    double peak = 255.0 * 255.0;

    if (mse_filtered < 1e-10)
        psnr_filtered = 100.0;
    else
        psnr_filtered = 10.0 * log10(peak / mse_filtered);

    if (mse_unfiltered < 1e-10)
        psnr_unfiltered = 100.0;
    else
        psnr_unfiltered = 10.0 * log10(peak / mse_unfiltered);

    return psnr_filtered - psnr_unfiltered;
}
