/**
 * VideoCodex - Block reconstruction
 *
 * Reconstructs a block by adding the (dequantized) residual to the prediction,
 * clamped to the valid pixel range.
 */

#include "vcx_internal.h"

void vcx_reconstruct_block(const uint8_t *pred, int pred_stride,
                           const int16_t *residual, int res_stride,
                           uint8_t *recon, int recon_stride,
                           int width, int height, int bit_depth)
{
    int max_val = (1 << bit_depth) - 1;
    int y, x;

    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            int val = pred[y * pred_stride + x] + residual[y * res_stride + x];
            if (val < 0)       val = 0;
            if (val > max_val) val = max_val;
            recon[y * recon_stride + x] = (uint8_t)val;
        }
    }
}
