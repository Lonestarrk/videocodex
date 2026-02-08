/**
 * VideoCodex - Intra Sub-Partitions (ISP)
 *
 * ISP splits an intra block into 2 or 4 sub-partitions along the
 * horizontal or vertical direction. Each sub-partition is predicted,
 * transformed, and reconstructed before the next sub-partition is
 * predicted. This allows later sub-partitions to use the reconstructed
 * pixels from earlier sub-partitions as reference, improving prediction
 * quality for blocks with directional content.
 *
 * ISP is only allowed for angular intra modes (mode >= 2) and blocks
 * where min(width, height) >= 4 and both dimensions <= 64.
 */

#include "vcx_internal.h"

/* ISP mode constants are defined in vcx_internal.h */

/* ------------------------------------------------------------------ */
/*  vcx_isp_allowed                                                    */
/*                                                                     */
/*  Returns 1 if ISP is allowed for the given block dimensions and     */
/*  intra mode. ISP requires angular modes (mode >= 2), a minimum      */
/*  dimension of 4 on both sides, and a maximum dimension of 64.       */
/* ------------------------------------------------------------------ */

int vcx_isp_allowed(int width, int height, int intra_mode)
{
    /* ISP is only available for angular prediction modes */
    if (intra_mode < VCX_INTRA_ANGULAR_BASE)
        return 0;

    /* Both dimensions must be at least 4 */
    int min_dim = (width < height) ? width : height;
    if (min_dim < 4)
        return 0;

    /* Neither dimension may exceed 64 */
    if (width > 64 || height > 64)
        return 0;

    return 1;
}

/* ------------------------------------------------------------------ */
/*  vcx_isp_num_parts                                                  */
/*                                                                     */
/*  Returns the number of sub-partitions for the given ISP mode and    */
/*  block size. ISP_NONE always yields 1. For ISP_HORZ, 4 partitions  */
/*  if height >= 8, otherwise 2. For ISP_VERT, 4 partitions if        */
/*  width >= 8, otherwise 2.                                           */
/* ------------------------------------------------------------------ */

int vcx_isp_num_parts(int isp_mode, int width, int height)
{
    if (isp_mode == VCX_ISP_NONE)
        return 1;

    if (isp_mode == VCX_ISP_HORZ)
        return (height >= 8) ? 4 : 2;

    if (isp_mode == VCX_ISP_VERT)
        return (width >= 8) ? 4 : 2;

    return 1;
}

/* ------------------------------------------------------------------ */
/*  vcx_isp_get_subpart                                                */
/*                                                                     */
/*  Computes the position and size of the sub-partition at index       */
/*  part_idx (0-based) given the ISP mode, total number of partitions, */
/*  and the full block dimensions.                                     */
/*                                                                     */
/*  ISP_HORZ: partitions are stacked vertically (same width, split     */
/*  height). ISP_VERT: partitions are side by side (same height, split */
/*  width). ISP_NONE: the single partition is the whole block.         */
/* ------------------------------------------------------------------ */

void vcx_isp_get_subpart(int isp_mode, int part_idx, int num_parts,
                          int width, int height,
                          int *sub_x, int *sub_y,
                          int *sub_w, int *sub_h)
{
    if (isp_mode == VCX_ISP_NONE || num_parts <= 1) {
        *sub_x = 0;
        *sub_y = 0;
        *sub_w = width;
        *sub_h = height;
        return;
    }

    if (isp_mode == VCX_ISP_HORZ) {
        /* Split along the vertical axis: each sub-partition has full
         * width and height / num_parts. */
        int part_h = height / num_parts;
        *sub_x = 0;
        *sub_y = part_idx * part_h;
        *sub_w = width;
        *sub_h = part_h;
    } else {
        /* VCX_ISP_VERT: split along the horizontal axis */
        int part_w = width / num_parts;
        *sub_x = part_idx * part_w;
        *sub_y = 0;
        *sub_w = part_w;
        *sub_h = height;
    }
}

/* ------------------------------------------------------------------ */
/*  vcx_isp_encode_block                                               */
/*                                                                     */
/*  Encodes a block using ISP. For each sub-partition in order:        */
/*    1. Gather reference samples from already-reconstructed pixels    */
/*    2. Predict using the specified intra mode                        */
/*    3. Compute residual (src - prediction)                           */
/*    4. Rough quantization: round each residual to nearest multiple   */
/*       of 16 (divide by 16, then multiply by 16)                    */
/*    5. Reconstruct: prediction + quantized residual, clamped [0,255] */
/*                                                                     */
/*  The reconstructed pixels feed into prediction of subsequent        */
/*  sub-partitions, which is the key benefit of ISP.                   */
/* ------------------------------------------------------------------ */

void vcx_isp_encode_block(const uint8_t *src, int src_stride,
                           uint8_t *recon, int recon_stride,
                           int width, int height,
                           int intra_mode, int isp_mode)
{
    int num_parts = vcx_isp_num_parts(isp_mode, width, height);

    /* Reference buffers for intra prediction.
     * Size + 1 to include the corner sample required by planar mode. */
    uint8_t above[65];
    uint8_t left[65];

    for (int p = 0; p < num_parts; p++) {
        int sx, sy, sw, sh;
        vcx_isp_get_subpart(isp_mode, p, num_parts, width, height,
                            &sx, &sy, &sw, &sh);

        /* Use the smaller of sw and sh as prediction size, since
         * vcx_intra_predict works on square blocks of that size.
         * We predict a square of size min(sw, sh) and tile/crop. */
        int pred_size = (sw < sh) ? sw : sh;

        /* Build reference samples from the reconstruction buffer.
         * For the first sub-partition, use a flat value of 128.
         * For subsequent sub-partitions, pull from the already-
         * reconstructed neighbours in the recon buffer. */
        if (p == 0) {
            memset(above, 128, pred_size + 1);
            memset(left,  128, pred_size + 1);
        } else {
            /* Above: row just above the sub-partition in recon */
            if (sy > 0) {
                for (int i = 0; i <= pred_size; i++) {
                    int col = sx + i;
                    if (col < width)
                        above[i] = recon[(sy - 1) * recon_stride + col];
                    else
                        above[i] = recon[(sy - 1) * recon_stride + width - 1];
                }
            } else {
                memset(above, 128, pred_size + 1);
            }

            /* Left: column just left of the sub-partition in recon */
            if (sx > 0) {
                for (int i = 0; i <= pred_size; i++) {
                    int row = sy + i;
                    if (row < height)
                        left[i] = recon[row * recon_stride + sx - 1];
                    else
                        left[i] = recon[(height - 1) * recon_stride + sx - 1];
                }
            } else {
                memset(left, 128, pred_size + 1);
            }
        }

        /* Prediction buffer for one sub-partition */
        uint8_t pred[64 * 64];
        vcx_intra_predict(above, left, pred, sw, pred_size, intra_mode);

        /* For each row in the sub-partition: compute residual, rough
         * quantize, reconstruct. */
        for (int y = 0; y < sh; y++) {
            for (int x = 0; x < sw; x++) {
                int src_val = src[(sy + y) * src_stride + (sx + x)];

                /* Prediction: use the predicted value. For rows beyond
                 * pred_size, replicate the last predicted row. */
                int py = (y < pred_size) ? y : (pred_size - 1);
                int pred_val = pred[py * sw + x];

                /* Residual */
                int residual = src_val - pred_val;

                /* Rough quantization: divide by 16, then multiply by 16.
                 * Use rounding toward zero. */
                int qresidual;
                if (residual >= 0)
                    qresidual = (residual / 16) * 16;
                else
                    qresidual = -(((-residual) / 16) * 16);

                /* Reconstruct with clamping to [0, 255] */
                int rval = pred_val + qresidual;
                if (rval < 0) rval = 0;
                if (rval > 255) rval = 255;

                recon[(sy + y) * recon_stride + (sx + x)] = (uint8_t)rval;
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/*  vcx_isp_rd_cost                                                    */
/*                                                                     */
/*  Computes the rate-distortion cost of encoding a block with the     */
/*  specified ISP mode. The cost is the sum of squared differences     */
/*  (SSD) between the original source and the ISP-reconstructed block. */
/* ------------------------------------------------------------------ */

double vcx_isp_rd_cost(const uint8_t *src, int src_stride,
                        int width, int height,
                        int intra_mode, int isp_mode)
{
    /* Allocate reconstruction buffer on the stack for sizes up to 64x64 */
    uint8_t recon[64 * 64];
    memset(recon, 0, sizeof(recon));

    /* Encode the block with ISP into the recon buffer */
    vcx_isp_encode_block(src, src_stride, recon, width,
                          width, height, intra_mode, isp_mode);

    /* Compute SSD between source and reconstruction */
    double ssd = 0.0;
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int diff = (int)src[y * src_stride + x] - (int)recon[y * width + x];
            ssd += (double)(diff * diff);
        }
    }

    return ssd;
}
