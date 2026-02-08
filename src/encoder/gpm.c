/**
 * VideoCodex - Geometric Partition Mode (GPM)
 *
 * GPM splits a coding block into two non-rectangular regions using a
 * straight line defined by an angle and offset. Each region is predicted
 * independently, and the two predictions are blended along the boundary
 * using a smooth weight mask.
 *
 * 64 partition combinations are supported: 8 angles x 8 offsets.
 * Angles: 0, 45, 90, 135, 180, 225, 270, 315 degrees.
 * Offsets: 8 positions from center, controlling how far the split line
 * is displaced from the block center.
 *
 * The blending mask uses 7-bit precision: weights in [0, 64], where
 *   output = (pred0 * w + pred1 * (64 - w) + 32) >> 6
 */

#include "vcx_internal.h"

/* ------------------------------------------------------------------ */
/*  Fixed-point trigonometric lookup tables                           */
/*                                                                    */
/*  cos and sin for the 8 angles in 10-bit fixed-point (1024 = 1.0). */
/*  Angles: 0, 45, 90, 135, 180, 225, 270, 315 degrees.             */
/* ------------------------------------------------------------------ */

/* cos values in Q10:  cos(0)=1024, cos(45)=724, cos(90)=0, ... */
static const int32_t gpm_cos_table[VCX_GPM_NUM_ANGLES] = {
     1024,   724,     0,  -724,
    -1024,  -724,     0,   724
};

/* sin values in Q10:  sin(0)=0, sin(45)=724, sin(90)=1024, ... */
static const int32_t gpm_sin_table[VCX_GPM_NUM_ANGLES] = {
        0,   724,  1024,   724,
        0,  -724, -1024,  -724
};

/* ------------------------------------------------------------------ */
/*  Offset displacement table                                        */
/*                                                                    */
/*  8 offsets expressed in Q4 (units of 1/16 pixel). Offset index 0  */
/*  places the line at the far edge, index 4 is centered, and index  */
/*  7 is at the opposite far edge.                                   */
/* ------------------------------------------------------------------ */

static const int32_t gpm_offset_table[VCX_GPM_NUM_OFFSETS] = {
    -6, -4, -2, -1, 1, 2, 4, 6
};

/* ------------------------------------------------------------------ */
/*  vcx_gpm_compute_mask                                             */
/*                                                                    */
/*  Generates a blending mask for a given angle and offset. The mask  */
/*  weight at each sample position (x, y) is computed from the        */
/*  signed distance of that sample to the partition line. The signed  */
/*  distance is mapped through a sigmoid-like ramp to produce smooth  */
/*  blending weights in [0, 64].                                     */
/* ------------------------------------------------------------------ */

void vcx_gpm_compute_mask(int angle_idx, int offset_idx,
                           uint8_t *mask, int width, int height)
{
    if (!mask || width <= 0 || height <= 0)
        return;

    /* Clamp indices to valid range */
    if (angle_idx < 0) angle_idx = 0;
    if (angle_idx >= VCX_GPM_NUM_ANGLES) angle_idx = VCX_GPM_NUM_ANGLES - 1;
    if (offset_idx < 0) offset_idx = 0;
    if (offset_idx >= VCX_GPM_NUM_OFFSETS) offset_idx = VCX_GPM_NUM_OFFSETS - 1;

    int32_t cos_a = gpm_cos_table[angle_idx];
    int32_t sin_a = gpm_sin_table[angle_idx];

    /* Center of the block in Q4 fixed-point */
    int32_t cx_q4 = (width  - 1) * 8;   /* (width-1)/2  in Q4 = *16/2 = *8 */
    int32_t cy_q4 = (height - 1) * 8;

    /* Offset displacement in Q4 (scaled by block size for consistent behavior) */
    int32_t block_scale = (width < height) ? width : height;
    int32_t disp_q4 = gpm_offset_table[offset_idx] * block_scale;

    /*
     * Ramp width controls the blending transition zone.
     * A larger ramp_inv means a sharper transition.
     * We scale the ramp with block size so that the transition
     * is proportionally similar across different block sizes.
     */
    int32_t ramp_width_q4 = block_scale * 4;  /* transition over ~quarter block */
    if (ramp_width_q4 < 16) ramp_width_q4 = 16;  /* minimum 1 pixel */

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            /* Sample position in Q4, relative to block center */
            int32_t px_q4 = x * 16 - cx_q4;
            int32_t py_q4 = y * 16 - cy_q4;

            /*
             * Signed distance from sample to partition line:
             *   d = cos(a) * px + sin(a) * py - displacement
             * In fixed-point (Q10 * Q4 = Q14):
             */
            int32_t dist_q14 = cos_a * px_q4 + sin_a * py_q4 - disp_q4 * 1024;

            /*
             * Map signed distance to weight [0, 64] via a linear ramp.
             * The ramp extends from -ramp_width/2 to +ramp_width/2.
             * Convert ramp_width_q4 to Q14 for consistent comparison.
             */
            int32_t ramp_half_q14 = ramp_width_q4 * 1024;

            int w;
            if (dist_q14 <= -ramp_half_q14) {
                w = 0;
            } else if (dist_q14 >= ramp_half_q14) {
                w = 64;
            } else {
                /* Linear interpolation within the ramp */
                /* w = 32 + (dist * 32) / ramp_half */
                w = 32 + (int)((int64_t)dist_q14 * 32 / ramp_half_q14);
            }

            /* Clamp to [0, 64] for safety */
            if (w < 0)  w = 0;
            if (w > 64) w = 64;

            mask[y * width + x] = (uint8_t)w;
        }
    }
}

/* ------------------------------------------------------------------ */
/*  vcx_gpm_predict                                                  */
/*                                                                    */
/*  Blends two prediction blocks using the GPM mask:                 */
/*    output[i] = (pred0[i] * w + pred1[i] * (64 - w) + 32) >> 6    */
/*                                                                    */
/*  The stride parameter applies equally to pred0, pred1, and output */
/*  (they share the same memory layout).                             */
/* ------------------------------------------------------------------ */

void vcx_gpm_predict(const uint8_t *pred0, const uint8_t *pred1,
                      uint8_t *output, const uint8_t *mask,
                      int stride, int width, int height)
{
    if (!pred0 || !pred1 || !output || !mask)
        return;

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int w  = mask[y * width + x];
            int p0 = pred0[y * stride + x];
            int p1 = pred1[y * stride + x];

            int val = (p0 * w + p1 * (64 - w) + 32) >> 6;

            /* Clamp to [0, 255] */
            if (val < 0)   val = 0;
            if (val > 255) val = 255;

            output[y * stride + x] = (uint8_t)val;
        }
    }
}
