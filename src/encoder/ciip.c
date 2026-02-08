/**
 * VideoCodex - Combined Inter-Intra Prediction (CIIP)
 *
 * CIIP blends an inter prediction with an intra prediction (Planar mode)
 * using position-dependent weights. The weights give more importance to
 * intra near the block edges (where intra reference samples are available)
 * and more to inter in the block interior.
 *
 * Weight formula:
 *   intra_weight[y][x] = clamp(0, 4, ((3 - min(x,3)) + (3 - min(y,3))) / 2)
 *
 * Blending:
 *   output = (w * intra + (4 - w) * inter + 2) >> 2
 *
 * CIIP is allowed for blocks >= 8x8 with area >= 64, single-ref only.
 */

#include "vcx_internal.h"

/* ------------------------------------------------------------------ */
/*  Helper: clamp an integer to [lo, hi]                              */
/* ------------------------------------------------------------------ */

static int ciip_clamp(int val, int lo, int hi)
{
    if (val < lo) return lo;
    if (val > hi) return hi;
    return val;
}

/* ------------------------------------------------------------------ */
/*  vcx_ciip_allowed                                                  */
/*                                                                    */
/*  Returns 1 if CIIP is allowed for the given block dimensions and   */
/*  prediction mode. CIIP requires width >= 8, height >= 8,           */
/*  area >= 64, and single-reference (no bi-prediction).              */
/* ------------------------------------------------------------------ */

int vcx_ciip_allowed(int width, int height, int is_bi_pred)
{
    if (width < 8 || height < 8)
        return 0;
    if (width * height < 64)
        return 0;
    if (is_bi_pred)
        return 0;
    return 1;
}

/* ------------------------------------------------------------------ */
/*  vcx_ciip_weight                                                   */
/*                                                                    */
/*  Generates a position-dependent weight map for CIIP blending.      */
/*  Values are in [0, 4] where 0 = full inter and 4 = full intra.    */
/*                                                                    */
/*  The weight is higher near the top and left edges (where intra     */
/*  reference samples are) and lower in the interior.                 */
/*                                                                    */
/*  Formula: w[y][x] = clamp(0, 4, ((3-min(x,3)) + (3-min(y,3)))/2) */
/* ------------------------------------------------------------------ */

void vcx_ciip_weight(int width, int height, uint8_t *weight_map)
{
    if (!weight_map || width <= 0 || height <= 0)
        return;

    for (int y = 0; y < height; y++) {
        int wy = 3 - (y < 3 ? y : 3);  /* 3-min(y,3): 3,2,1,0,0,0,... */
        for (int x = 0; x < width; x++) {
            int wx = 3 - (x < 3 ? x : 3);  /* 3-min(x,3): 3,2,1,0,0,0,... */
            int w = (wx + wy) / 2;
            weight_map[y * width + x] = (uint8_t)ciip_clamp(w, 0, 4);
        }
    }
}

/* ------------------------------------------------------------------ */
/*  vcx_ciip_blend                                                    */
/*                                                                    */
/*  Blends inter and intra prediction using position-dependent        */
/*  weights:                                                          */
/*    output[i] = (w * intra + (4 - w) * inter + 2) >> 2             */
/*                                                                    */
/*  weight_map values are in [0, 4]. The weight_map is stored in      */
/*  raster order (width elements per row, height rows).               */
/* ------------------------------------------------------------------ */

void vcx_ciip_blend(const uint8_t *inter_pred, const uint8_t *intra_pred,
                    uint8_t *output, int stride,
                    int width, int height,
                    const uint8_t *weight_map)
{
    if (!inter_pred || !intra_pred || !output || !weight_map)
        return;

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int w     = weight_map[y * width + x];
            int intra = intra_pred[y * stride + x];
            int inter = inter_pred[y * stride + x];

            int val = (w * intra + (4 - w) * inter + 2) >> 2;

            /* Clamp to [0, 255] */
            if (val < 0)   val = 0;
            if (val > 255) val = 255;

            output[y * stride + x] = (uint8_t)val;
        }
    }
}

/* ------------------------------------------------------------------ */
/*  vcx_ciip_predict                                                  */
/*                                                                    */
/*  Full CIIP pipeline:                                               */
/*    1. Generate inter prediction via motion compensation             */
/*    2. Generate intra prediction using Planar mode                  */
/*    3. Compute position-dependent weight map                        */
/*    4. Blend inter and intra predictions                            */
/* ------------------------------------------------------------------ */

void vcx_ciip_predict(const uint8_t *ref, int ref_stride,
                      const uint8_t *above, const uint8_t *left,
                      uint8_t *output, int stride,
                      int width, int height,
                      vcx_mv mv, int ref_width, int ref_height)
{
    if (!ref || !above || !left || !output)
        return;
    if (width <= 0 || height <= 0)
        return;

    /* Only square blocks for intra (Planar uses size, not width/height) */
    int size = (width < height) ? width : height;

    /* Allocate temporary buffers */
    uint8_t *inter_buf  = (uint8_t *)vcx_calloc(height, stride);
    uint8_t *intra_buf  = (uint8_t *)vcx_calloc(height, stride);
    uint8_t *weight_map = (uint8_t *)vcx_malloc(width * height);

    if (!inter_buf || !intra_buf || !weight_map) {
        vcx_free(inter_buf);
        vcx_free(intra_buf);
        vcx_free(weight_map);
        return;
    }

    /* Step 1: Inter prediction (motion compensation) */
    vcx_inter_compensate(ref, ref_stride, inter_buf, stride,
                         width, height, mv, ref_width, ref_height);

    /* Step 2: Intra prediction (Planar mode) */
    vcx_intra_predict(above, left, intra_buf, stride, size, VCX_INTRA_PLANAR);

    /* Step 3: Compute weight map */
    vcx_ciip_weight(width, height, weight_map);

    /* Step 4: Blend */
    vcx_ciip_blend(inter_buf, intra_buf, output, stride,
                   width, height, weight_map);

    vcx_free(inter_buf);
    vcx_free(intra_buf);
    vcx_free(weight_map);
}

/* ------------------------------------------------------------------ */
/*  vcx_ciip_rd_cost                                                  */
/*                                                                    */
/*  Computes the sum of squared differences (SSD) between the source  */
/*  block and the CIIP prediction. This is used for RD cost           */
/*  comparison during mode decision.                                  */
/* ------------------------------------------------------------------ */

double vcx_ciip_rd_cost(const uint8_t *src, int src_stride,
                        const uint8_t *ref, int ref_stride,
                        const uint8_t *above, const uint8_t *left,
                        int width, int height,
                        vcx_mv mv, int ref_width, int ref_height)
{
    if (!src || !ref || !above || !left)
        return 1e18;
    if (width <= 0 || height <= 0)
        return 1e18;

    /* Generate the CIIP prediction into a temporary buffer */
    int pred_stride = width;
    uint8_t *pred = (uint8_t *)vcx_calloc(height, pred_stride);
    if (!pred)
        return 1e18;

    vcx_ciip_predict(ref, ref_stride, above, left,
                     pred, pred_stride, width, height,
                     mv, ref_width, ref_height);

    /* Compute SSD */
    double ssd = 0.0;
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int diff = (int)src[y * src_stride + x] - (int)pred[y * pred_stride + x];
            ssd += (double)(diff * diff);
        }
    }

    vcx_free(pred);
    return ssd;
}
