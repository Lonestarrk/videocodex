/**
 * VideoCodex - Bi-prediction with CU-level Weights (BCW)
 *
 * BCW extends bi-prediction by allowing unequal weights for L0 and L1
 * predictions. VVC defines 5 weight pairs in 1/8 scale (summing to 8):
 *   {-2,10}, {3,5}, {4,4}, {5,3}, {10,-2}
 *
 * The equal-weight case (4,4) corresponds to standard bi-prediction.
 * The other pairs emphasize one reference over the other, which helps
 * when one reference is significantly better than the other.
 *
 * BCW is only allowed for blocks with width >= 8 and height >= 8.
 */

#include "vcx_internal.h"

/* ------------------------------------------------------------------ */
/*  Weight table                                                      */
/* ------------------------------------------------------------------ */

#define VCX_BCW_NUM_WEIGHTS 5

static const int bcw_weight_table[VCX_BCW_NUM_WEIGHTS][2] = {
    { -2, 10 },
    {  3,  5 },
    {  4,  4 },
    {  5,  3 },
    { 10, -2 },
};

/* ------------------------------------------------------------------ */
/*  vcx_bcw_allowed                                                   */
/*                                                                    */
/*  BCW is allowed only when the block is at least 8x8.              */
/* ------------------------------------------------------------------ */

int vcx_bcw_allowed(int width, int height)
{
    return (width >= 8 && height >= 8);
}

/* ------------------------------------------------------------------ */
/*  vcx_bcw_get_weights                                               */
/*                                                                    */
/*  Returns the L0 and L1 weights for a given BCW index (0..4).      */
/*  If the index is out of range, defaults to equal weights (4,4).   */
/* ------------------------------------------------------------------ */

void vcx_bcw_get_weights(int bcw_idx, int *w0, int *w1)
{
    if (bcw_idx < 0 || bcw_idx >= VCX_BCW_NUM_WEIGHTS) {
        bcw_idx = 2; /* default to equal weights */
    }
    if (w0) *w0 = bcw_weight_table[bcw_idx][0];
    if (w1) *w1 = bcw_weight_table[bcw_idx][1];
}

/* ------------------------------------------------------------------ */
/*  vcx_bcw_blend                                                     */
/*                                                                    */
/*  Weighted blend of two prediction buffers:                         */
/*    output[i] = clip((w0 * l0[i] + w1 * l1[i] + 4) >> 3, 0, 255)  */
/*                                                                    */
/*  The stride parameter applies to pred_l0, pred_l1, and output.    */
/* ------------------------------------------------------------------ */

void vcx_bcw_blend(const uint8_t *pred_l0, const uint8_t *pred_l1,
                   uint8_t *output, int stride,
                   int width, int height, int bcw_idx)
{
    int w0, w1;
    int y, x;

    if (!pred_l0 || !pred_l1 || !output)
        return;

    vcx_bcw_get_weights(bcw_idx, &w0, &w1);

    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            int p0 = pred_l0[y * stride + x];
            int p1 = pred_l1[y * stride + x];
            int val = (w0 * p0 + w1 * p1 + 4) >> 3;

            if (val < 0)   val = 0;
            if (val > 255) val = 255;

            output[y * stride + x] = (uint8_t)val;
        }
    }
}

/* ------------------------------------------------------------------ */
/*  vcx_bcw_choose                                                    */
/*                                                                    */
/*  Tries all 5 BCW weight indices, blends pred_l0 and pred_l1 for   */
/*  each, and returns the index that produces the lowest SAD against  */
/*  the source block. This is the encoder-side BCW index selection.   */
/* ------------------------------------------------------------------ */

int vcx_bcw_choose(const uint8_t *src, int src_stride,
                   const uint8_t *pred_l0, const uint8_t *pred_l1,
                   int stride, int width, int height)
{
    int best_idx = 2; /* default: equal weights */
    int best_sad = 0x7FFFFFFF;
    int idx;

    if (!src || !pred_l0 || !pred_l1)
        return best_idx;

    for (idx = 0; idx < VCX_BCW_NUM_WEIGHTS; idx++) {
        int w0 = bcw_weight_table[idx][0];
        int w1 = bcw_weight_table[idx][1];
        int sad = 0;
        int y, x;

        for (y = 0; y < height; y++) {
            for (x = 0; x < width; x++) {
                int p0 = pred_l0[y * stride + x];
                int p1 = pred_l1[y * stride + x];
                int blended = (w0 * p0 + w1 * p1 + 4) >> 3;

                if (blended < 0)   blended = 0;
                if (blended > 255) blended = 255;

                int diff = (int)src[y * src_stride + x] - blended;
                if (diff < 0) diff = -diff;
                sad += diff;
            }
        }

        if (sad < best_sad) {
            best_sad = sad;
            best_idx = idx;
        }
    }

    return best_idx;
}

/* ------------------------------------------------------------------ */
/*  vcx_bcw_predict                                                   */
/*                                                                    */
/*  Full BCW prediction pipeline:                                     */
/*    1. Motion-compensate L0 from ref_l0 using mv_l0                */
/*    2. Motion-compensate L1 from ref_l1 using mv_l1                */
/*    3. Blend L0 and L1 predictions using the given bcw_idx         */
/* ------------------------------------------------------------------ */

void vcx_bcw_predict(const uint8_t *ref_l0, int ref_l0_stride,
                     const uint8_t *ref_l1, int ref_l1_stride,
                     uint8_t *output, int stride,
                     int width, int height,
                     vcx_mv mv_l0, vcx_mv mv_l1,
                     int ref_width, int ref_height, int bcw_idx)
{
    uint8_t *tmp_l0;
    uint8_t *tmp_l1;

    if (!ref_l0 || !ref_l1 || !output)
        return;

    tmp_l0 = (uint8_t *)vcx_calloc(width * height, sizeof(uint8_t));
    tmp_l1 = (uint8_t *)vcx_calloc(width * height, sizeof(uint8_t));
    if (!tmp_l0 || !tmp_l1) {
        vcx_free(tmp_l0);
        vcx_free(tmp_l1);
        return;
    }

    /* Step 1: motion-compensate L0 */
    vcx_inter_compensate(ref_l0, ref_l0_stride,
                         tmp_l0, width,
                         width, height,
                         mv_l0, ref_width, ref_height);

    /* Step 2: motion-compensate L1 */
    vcx_inter_compensate(ref_l1, ref_l1_stride,
                         tmp_l1, width,
                         width, height,
                         mv_l1, ref_width, ref_height);

    /* Step 3: weighted blend */
    vcx_bcw_blend(tmp_l0, tmp_l1, output, stride,
                  width, height, bcw_idx);

    vcx_free(tmp_l0);
    vcx_free(tmp_l1);
}
