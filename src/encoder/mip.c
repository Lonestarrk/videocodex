/**
 * VideoCodex - Matrix-Based Intra Prediction (MIP)
 *
 * MIP is a data-driven intra prediction mode that uses pre-trained matrices
 * to predict block content from boundary samples. It complements traditional
 * angular/planar/DC modes by capturing complex patterns that linear
 * extrapolation cannot model.
 *
 * Pipeline:
 *   1. Boundary reduction: average above/left samples into a small input vector
 *   2. Matrix multiplication: multiply reduced vector by pre-trained weight matrix
 *   3. Upsampling: bilinearly upsample small intermediate grid to full block size
 *
 * Three size classes with different matrix dimensions:
 *   - 4x4 blocks:   35 modes, 4 inputs  -> 16 outputs (no upsampling)
 *   - 8x8 blocks:   19 modes, 8 inputs  -> 16 outputs (upsample 4x4 -> 8x8)
 *   - 16x16+ blocks: 11 modes, 8 inputs -> 64 outputs (upsample 8x8 -> WxH)
 *
 * Weight matrices are generated deterministically from a PRNG seed for
 * reproducibility. Outputs use Q7 fixed-point with shift and clamp to [0, 255].
 */

#include "vcx_internal.h"

/* ------------------------------------------------------------------ */
/*  Constants                                                         */
/* ------------------------------------------------------------------ */

#define MIP_NUM_MODES_4x4   35
#define MIP_NUM_MODES_8x8   19
#define MIP_NUM_MODES_LARGE 11

/* Matrix dimensions per size class */
#define MIP_4x4_INPUTS      4
#define MIP_4x4_OUTPUTS     16

#define MIP_8x8_INPUTS      8
#define MIP_8x8_OUTPUTS     16

#define MIP_LARGE_INPUTS    8
#define MIP_LARGE_OUTPUTS   64

/* Fixed-point precision for matrix multiply output */
#define MIP_SHIFT           7
#define MIP_OFFSET          (1 << (MIP_SHIFT - 1))  /* 64, for rounding */

/* ------------------------------------------------------------------ */
/*  Deterministic PRNG for weight matrix generation                   */
/*                                                                    */
/*  Uses a simple xorshift32 seeded per mode/size-class to produce    */
/*  reproducible int8_t weights in [-64, 63]. The weights are small   */
/*  enough that the Q7 matrix multiply does not overflow int32.       */
/* ------------------------------------------------------------------ */

static uint32_t mip_xorshift32(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static int8_t mip_rand_weight(uint32_t *state)
{
    uint32_t r = mip_xorshift32(state);
    /* Map to [-64, 63] range -- small enough to avoid overflow in matmul */
    return (int8_t)((int)(r % 128) - 64);
}

/* ------------------------------------------------------------------ */
/*  Weight matrix generation                                          */
/*                                                                    */
/*  Matrices are generated on-the-fly from a deterministic seed.      */
/*  The seed incorporates the size class and mode index so that each  */
/*  (class, mode) pair has a unique, reproducible weight matrix.      */
/*                                                                    */
/*  Matrix layout: row-major, output_rows x input_cols.               */
/*  Also generates a bias vector (one per output).                    */
/* ------------------------------------------------------------------ */

#define MIP_SEED_BASE_4x4   0x4D495031u  /* "MIP1" */
#define MIP_SEED_BASE_8x8   0x4D495032u  /* "MIP2" */
#define MIP_SEED_BASE_LARGE 0x4D495033u  /* "MIP3" */

static void mip_generate_matrix(int8_t *weights, int8_t *bias,
                                int num_outputs, int num_inputs,
                                uint32_t seed)
{
    uint32_t state = seed;
    if (state == 0) state = 1;  /* xorshift cannot have zero state */

    for (int o = 0; o < num_outputs; o++) {
        for (int i = 0; i < num_inputs; i++) {
            weights[o * num_inputs + i] = mip_rand_weight(&state);
        }
        /* Bias in [-32, 31] range */
        bias[o] = (int8_t)((int)(mip_xorshift32(&state) % 64) - 32);
    }
}

/* ------------------------------------------------------------------ */
/*  Boundary sample reduction                                         */
/*                                                                    */
/*  Averages boundary samples (above and left) down to a small input  */
/*  vector. The reduction groups consecutive samples and averages     */
/*  each group.                                                       */
/*                                                                    */
/*  4x4 blocks: 4 inputs = 2 from above (avg pairs) + 2 from left    */
/*  8x8 blocks: 8 inputs = 4 from above (avg pairs) + 4 from left    */
/*  16x16+ blocks: 8 inputs = 4 from above + 4 from left             */
/* ------------------------------------------------------------------ */

static void mip_reduce_boundary(const uint8_t *above, const uint8_t *left,
                                int width, int height,
                                int *input, int num_above, int num_left)
{
    int idx = 0;

    /* Reduce 'above' samples into num_above averages */
    if (num_above > 0 && width > 0) {
        int group_size = width / num_above;
        if (group_size < 1) group_size = 1;

        for (int g = 0; g < num_above; g++) {
            int start = g * group_size;
            int end = start + group_size;
            if (end > width) end = width;

            int sum = 0;
            int count = 0;
            for (int i = start; i < end; i++) {
                sum += above[i];
                count++;
            }
            input[idx++] = (count > 0) ? (sum + count / 2) / count : 128;
        }
    }

    /* Reduce 'left' samples into num_left averages */
    if (num_left > 0 && height > 0) {
        int group_size = height / num_left;
        if (group_size < 1) group_size = 1;

        for (int g = 0; g < num_left; g++) {
            int start = g * group_size;
            int end = start + group_size;
            if (end > height) end = height;

            int sum = 0;
            int count = 0;
            for (int i = start; i < end; i++) {
                sum += left[i];
                count++;
            }
            input[idx++] = (count > 0) ? (sum + count / 2) / count : 128;
        }
    }
}

/* ------------------------------------------------------------------ */
/*  Matrix multiplication                                             */
/*                                                                    */
/*  Multiplies the reduced input vector by the weight matrix and adds */
/*  bias. Output is in Q7 fixed-point, then shifted and clamped to    */
/*  [0, 255].                                                         */
/*                                                                    */
/*  For each output sample:                                           */
/*    raw = sum(weight[o][i] * input[i]) + bias[o] * 128             */
/*    val = (raw + 64) >> 7                                          */
/*    output = clamp(val, 0, 255)                                    */
/* ------------------------------------------------------------------ */

static void mip_matmul(const int8_t *weights, const int8_t *bias,
                       const int *input, int num_inputs, int num_outputs,
                       uint8_t *output)
{
    for (int o = 0; o < num_outputs; o++) {
        int32_t acc = (int32_t)bias[o] * 128;  /* bias scaled to Q7 */

        for (int i = 0; i < num_inputs; i++) {
            acc += (int32_t)weights[o * num_inputs + i] * input[i];
        }

        /* Shift from Q7 to integer and round */
        int32_t val = (acc + MIP_OFFSET) >> MIP_SHIFT;

        /* Clamp to [0, 255] */
        if (val < 0)   val = 0;
        if (val > 255) val = 255;

        output[o] = (uint8_t)val;
    }
}

/* ------------------------------------------------------------------ */
/*  Bilinear upsampling                                               */
/*                                                                    */
/*  Upsamples a small intermediate grid to the target block size.     */
/*  Uses simple bilinear interpolation with integer arithmetic.       */
/*                                                                    */
/*  src_w x src_h intermediate -> dst_w x dst_h output                */
/* ------------------------------------------------------------------ */

static void mip_upsample(const uint8_t *src, int src_w, int src_h,
                          uint8_t *dst, int dst_w, int dst_h)
{
    if (src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0)
        return;

    /* Special case: no upsampling needed */
    if (src_w == dst_w && src_h == dst_h) {
        memcpy(dst, src, dst_w * dst_h);
        return;
    }

    /*
     * Bilinear upsampling using fixed-point arithmetic.
     * For each destination sample (dx, dy), compute the corresponding
     * source coordinate and interpolate between the four nearest source
     * samples.
     *
     * Source coordinate mapping:
     *   sx = dx * (src_w - 1) / (dst_w - 1)   (for dst_w > 1)
     *   sy = dy * (src_h - 1) / (dst_h - 1)   (for dst_h > 1)
     *
     * We use 8-bit fractional precision for interpolation weights.
     */
    for (int dy = 0; dy < dst_h; dy++) {
        /* Source y coordinate in Q8 fixed-point */
        int sy_q8;
        if (dst_h > 1) {
            sy_q8 = dy * ((src_h - 1) * 256) / (dst_h - 1);
        } else {
            sy_q8 = 0;
        }

        int sy0 = sy_q8 >> 8;
        int sy1 = sy0 + 1;
        int fy  = sy_q8 & 0xFF;  /* fractional part */

        if (sy0 >= src_h - 1) { sy0 = src_h - 1; sy1 = sy0; fy = 0; }

        for (int dx = 0; dx < dst_w; dx++) {
            /* Source x coordinate in Q8 fixed-point */
            int sx_q8;
            if (dst_w > 1) {
                sx_q8 = dx * ((src_w - 1) * 256) / (dst_w - 1);
            } else {
                sx_q8 = 0;
            }

            int sx0 = sx_q8 >> 8;
            int sx1 = sx0 + 1;
            int fx  = sx_q8 & 0xFF;  /* fractional part */

            if (sx0 >= src_w - 1) { sx0 = src_w - 1; sx1 = sx0; fx = 0; }

            /* Four source samples */
            int s00 = src[sy0 * src_w + sx0];
            int s10 = src[sy0 * src_w + sx1];
            int s01 = src[sy1 * src_w + sx0];
            int s11 = src[sy1 * src_w + sx1];

            /* Bilinear interpolation */
            int top    = s00 * (256 - fx) + s10 * fx;
            int bottom = s01 * (256 - fx) + s11 * fx;
            int val    = top * (256 - fy) + bottom * fy;

            /* val is in Q16, shift back */
            val = (val + (1 << 15)) >> 16;

            if (val < 0)   val = 0;
            if (val > 255) val = 255;

            dst[dy * dst_w + dx] = (uint8_t)val;
        }
    }
}

/* ------------------------------------------------------------------ */
/*  vcx_mip_num_modes                                                 */
/*                                                                    */
/*  Returns the number of MIP modes available for a given block size. */
/* ------------------------------------------------------------------ */

int vcx_mip_num_modes(int width, int height)
{
    if (width <= 0 || height <= 0)
        return 0;

    if (width <= 4 && height <= 4)
        return MIP_NUM_MODES_4x4;    /* 35 modes */
    else if (width <= 8 && height <= 8)
        return MIP_NUM_MODES_8x8;    /* 19 modes */
    else
        return MIP_NUM_MODES_LARGE;  /* 11 modes */
}

/* ------------------------------------------------------------------ */
/*  vcx_mip_predict                                                   */
/*                                                                    */
/*  Full MIP prediction pipeline:                                     */
/*    1. Reduce boundary samples to small input vector                */
/*    2. Generate weight matrix for the given mode                    */
/*    3. Matrix multiply to produce intermediate prediction           */
/*    4. Upsample intermediate to full block size                     */
/*                                                                    */
/*  Parameters:                                                       */
/*    above: width samples above the block                            */
/*    left:  height samples to the left of the block                  */
/*    pred:  output prediction buffer (stride = width)                */
/*    width, height: block dimensions                                 */
/*    mode:  MIP mode index [0, num_modes-1]                          */
/* ------------------------------------------------------------------ */

void vcx_mip_predict(const uint8_t *above, const uint8_t *left,
                      uint8_t *pred, int width, int height, int mode)
{
    if (!above || !left || !pred || width <= 0 || height <= 0)
        return;

    int num_modes = vcx_mip_num_modes(width, height);
    if (mode < 0 || mode >= num_modes)
        return;

    if (width <= 4 && height <= 4) {
        /* ------- Size class: 4x4 ------- */
        /* 4 inputs (2 above + 2 left), 16 outputs, direct output */

        int input[MIP_4x4_INPUTS];
        mip_reduce_boundary(above, left, width, height, input, 2, 2);

        int8_t weights[MIP_4x4_OUTPUTS * MIP_4x4_INPUTS];
        int8_t bias[MIP_4x4_OUTPUTS];
        uint32_t seed = MIP_SEED_BASE_4x4 ^ ((uint32_t)mode * 0x9E3779B9u);
        mip_generate_matrix(weights, bias,
                            MIP_4x4_OUTPUTS, MIP_4x4_INPUTS, seed);

        uint8_t intermediate[MIP_4x4_OUTPUTS];
        mip_matmul(weights, bias, input,
                   MIP_4x4_INPUTS, MIP_4x4_OUTPUTS, intermediate);

        /* 4x4: direct copy from 4x4 intermediate to output */
        /* Intermediate is stored in row-major 4x4 order */
        int int_w = (width  < 4) ? width  : 4;
        int int_h = (height < 4) ? height : 4;

        if (int_w == width && int_h == height) {
            /* Direct copy */
            for (int y = 0; y < height; y++) {
                for (int x = 0; x < width; x++) {
                    pred[y * width + x] = intermediate[y * int_w + x];
                }
            }
        } else {
            /* Upsample from int_w x int_h to width x height */
            mip_upsample(intermediate, int_w, int_h, pred, width, height);
        }

    } else if (width <= 8 && height <= 8) {
        /* ------- Size class: 8x8 ------- */
        /* 8 inputs (4 above + 4 left), 16 outputs (4x4 grid), upsample to WxH */

        int input[MIP_8x8_INPUTS];
        mip_reduce_boundary(above, left, width, height, input, 4, 4);

        int8_t weights[MIP_8x8_OUTPUTS * MIP_8x8_INPUTS];
        int8_t bias[MIP_8x8_OUTPUTS];
        uint32_t seed = MIP_SEED_BASE_8x8 ^ ((uint32_t)mode * 0x9E3779B9u);
        mip_generate_matrix(weights, bias,
                            MIP_8x8_OUTPUTS, MIP_8x8_INPUTS, seed);

        uint8_t intermediate[MIP_8x8_OUTPUTS];  /* 4x4 grid */
        mip_matmul(weights, bias, input,
                   MIP_8x8_INPUTS, MIP_8x8_OUTPUTS, intermediate);

        /* Upsample 4x4 intermediate to WxH */
        mip_upsample(intermediate, 4, 4, pred, width, height);

    } else {
        /* ------- Size class: 16x16 and larger ------- */
        /* 8 inputs (4 above + 4 left), 64 outputs (8x8 grid), upsample to WxH */

        int input[MIP_LARGE_INPUTS];
        mip_reduce_boundary(above, left, width, height, input, 4, 4);

        int8_t weights[MIP_LARGE_OUTPUTS * MIP_LARGE_INPUTS];
        int8_t bias[MIP_LARGE_OUTPUTS];
        uint32_t seed = MIP_SEED_BASE_LARGE ^ ((uint32_t)mode * 0x9E3779B9u);
        mip_generate_matrix(weights, bias,
                            MIP_LARGE_OUTPUTS, MIP_LARGE_INPUTS, seed);

        uint8_t intermediate[MIP_LARGE_OUTPUTS];  /* 8x8 grid */
        mip_matmul(weights, bias, input,
                   MIP_LARGE_INPUTS, MIP_LARGE_OUTPUTS, intermediate);

        /* Upsample 8x8 intermediate to WxH */
        mip_upsample(intermediate, 8, 8, pred, width, height);
    }
}
