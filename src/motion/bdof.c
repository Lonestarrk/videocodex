/**
 * Bi-Directional Optical Flow (BDOF) refinement
 *
 * BDOF refines bi-prediction by estimating per-sub-block optical flow
 * corrections from the L0 and L1 prediction signals. This reduces the
 * residual energy without transmitting additional motion information.
 *
 * Algorithm (per 4x4 sub-block):
 *   1. Compute horizontal/vertical gradients from both L0 and L1 predictions
 *   2. Build a 2x2 auto-correlation matrix from the gradients
 *   3. Solve for velocity corrections (vx, vy)
 *   4. Apply corrections to the averaged prediction
 */

#include "vcx_internal.h"

/* Sub-block size for BDOF processing */
#define BDOF_SUBBLOCK 4

/* Gradient clamp range to avoid overflow in 16-bit intermediate math */
#define BDOF_GRAD_CLAMP 127

static inline int bdof_clamp(int val, int lo, int hi)
{
    if (val < lo) return lo;
    if (val > hi) return hi;
    return val;
}

/**
 * Compute gradient at a single pixel using Sobel-like finite differences.
 * gx = pred[x+1] - pred[x-1]
 * gy = pred[y+1] - pred[y-1]
 *
 * Boundary pixels use one-sided differences (clamped to block edge).
 */
static void compute_gradients(const uint8_t *pred, int stride,
                              int bx, int by, int blk_w, int blk_h,
                              int full_w, int full_h,
                              int16_t *gx_out, int16_t *gy_out)
{
    for (int y = 0; y < blk_h; y++) {
        for (int x = 0; x < blk_w; x++) {
            int px = bx + x;
            int py = by + y;

            /* Horizontal gradient */
            int x_left  = (px > 0)            ? px - 1 : px;
            int x_right = (px < full_w - 1)   ? px + 1 : px;
            int gx = (int)pred[py * stride + x_right] - (int)pred[py * stride + x_left];

            /* Vertical gradient */
            int y_above = (py > 0)             ? py - 1 : py;
            int y_below = (py < full_h - 1)    ? py + 1 : py;
            int gy = (int)pred[y_below * stride + px] - (int)pred[y_above * stride + px];

            gx = bdof_clamp(gx, -BDOF_GRAD_CLAMP, BDOF_GRAD_CLAMP);
            gy = bdof_clamp(gy, -BDOF_GRAD_CLAMP, BDOF_GRAD_CLAMP);

            gx_out[y * blk_w + x] = (int16_t)gx;
            gy_out[y * blk_w + x] = (int16_t)gy;
        }
    }
}

/**
 * Process one 4x4 (or smaller at edges) sub-block for BDOF refinement.
 */
static void bdof_process_subblock(const uint8_t *pred_l0, const uint8_t *pred_l1,
                                  uint8_t *output, int stride,
                                  int bx, int by, int blk_w, int blk_h,
                                  int full_w, int full_h)
{
    int16_t gx_l0[BDOF_SUBBLOCK * BDOF_SUBBLOCK];
    int16_t gy_l0[BDOF_SUBBLOCK * BDOF_SUBBLOCK];
    int16_t gx_l1[BDOF_SUBBLOCK * BDOF_SUBBLOCK];
    int16_t gy_l1[BDOF_SUBBLOCK * BDOF_SUBBLOCK];

    compute_gradients(pred_l0, stride, bx, by, blk_w, blk_h, full_w, full_h,
                      gx_l0, gy_l0);
    compute_gradients(pred_l1, stride, bx, by, blk_w, blk_h, full_w, full_h,
                      gx_l1, gy_l1);

    /*
     * Build auto-correlation sums for the 2x2 system:
     *
     *   s1 = sum(gx_avg * gx_avg)   -- where gx_avg = (gx_l0 - gx_l1) / 2
     *   s2 = sum(gx_avg * gy_avg)
     *   s3 = sum(gy_avg * gy_avg)
     *   s5 = sum(gx_avg * diff)     -- where diff = pred_l0 - pred_l1
     *   s6 = sum(gy_avg * diff)
     *
     * Solve:
     *   [ s1 s2 ] [vx]   [ s5 ]
     *   [ s2 s3 ] [vy] = [ s6 ]
     */
    int32_t s1 = 0, s2 = 0, s3 = 0, s5 = 0, s6 = 0;

    for (int y = 0; y < blk_h; y++) {
        for (int x = 0; x < blk_w; x++) {
            int idx = y * blk_w + x;
            int px = bx + x;
            int py = by + y;

            /* Average gradients from L0 and L1 */
            int gx_avg = (gx_l0[idx] - gx_l1[idx]) >> 1;
            int gy_avg = (gy_l0[idx] - gy_l1[idx]) >> 1;

            /* Prediction difference */
            int diff = (int)pred_l0[py * stride + px] - (int)pred_l1[py * stride + px];

            s1 += gx_avg * gx_avg;
            s2 += gx_avg * gy_avg;
            s3 += gy_avg * gy_avg;
            s5 += gx_avg * diff;
            s6 += gy_avg * diff;
        }
    }

    /*
     * Solve 2x2 system with regularization to avoid division by zero.
     * det = s1 * s3 - s2 * s2
     * vx  = (s3 * s5 - s2 * s6) / det
     * vy  = (s1 * s6 - s2 * s5) / det
     *
     * We use fixed-point: multiply numerator and divide by det.
     * If det is too small, set vx = vy = 0 (no correction).
     */
    int32_t det = s1 * s3 - s2 * s2;
    int vx = 0, vy = 0;

    if (det > 16) {  /* Threshold to avoid noise amplification */
        int32_t vx_num = s3 * s5 - s2 * s6;
        int32_t vy_num = s1 * s6 - s2 * s5;

        /* Fixed-point division with rounding */
        vx = (int)((vx_num + (det >> 1)) / det);
        vy = (int)((vy_num + (det >> 1)) / det);

        /* Clamp velocity to avoid large corrections */
        vx = bdof_clamp(vx, -16, 16);
        vy = bdof_clamp(vy, -16, 16);
    }

    /* Apply correction to output */
    for (int y = 0; y < blk_h; y++) {
        for (int x = 0; x < blk_w; x++) {
            int idx = y * blk_w + x;
            int px = bx + x;
            int py = by + y;

            /* Combined gradient for the correction term */
            int gx_combined = (gx_l0[idx] + gx_l1[idx]) >> 1;
            int gy_combined = (gy_l0[idx] + gy_l1[idx]) >> 1;

            int p0 = (int)pred_l0[py * stride + px];
            int p1 = (int)pred_l1[py * stride + px];

            int val = (p0 + p1 + vx * gx_combined + vy * gy_combined + 1) >> 1;
            output[py * stride + px] = (uint8_t)bdof_clamp(val, 0, 255);
        }
    }
}

void vcx_bdof_refine(const uint8_t *pred_l0, const uint8_t *pred_l1,
                     uint8_t *output, int stride, int width, int height)
{
    /* Process in 4x4 sub-blocks */
    for (int by = 0; by < height; by += BDOF_SUBBLOCK) {
        int blk_h = (by + BDOF_SUBBLOCK <= height) ? BDOF_SUBBLOCK : (height - by);
        for (int bx = 0; bx < width; bx += BDOF_SUBBLOCK) {
            int blk_w = (bx + BDOF_SUBBLOCK <= width) ? BDOF_SUBBLOCK : (width - bx);
            bdof_process_subblock(pred_l0, pred_l1, output, stride,
                                 bx, by, blk_w, blk_h, width, height);
        }
    }
}
