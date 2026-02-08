/**
 * VideoCodex - Affine Motion Compensation (Phase 11)
 *
 * Implements 4-parameter and 6-parameter affine motion models that enable
 * sub-block-level motion compensation for blocks with complex motion such
 * as rotation, zoom, and shearing.
 *
 * The block is divided into 4x4 sub-blocks. Each sub-block gets its own
 * motion vector derived from 2 or 3 control points via the affine model.
 * Control point MVs are in quarter-pel precision.
 *
 * 4-parameter model (2 control points: top-left CP0, top-right CP1):
 *   mv_x(x,y) = ((cp1_x - cp0_x) * x - (cp1_y - cp0_y) * y) / W + cp0_x
 *   mv_y(x,y) = ((cp1_y - cp0_y) * x + (cp1_x - cp0_x) * y) / W + cp0_y
 *
 * 6-parameter model (3 control points: CP0, CP1, CP2):
 *   mv_x(x,y) = ((cp1_x - cp0_x) * x + (cp2_x - cp0_x) * y) / W + cp0_x
 *   mv_y(x,y) = ((cp1_y - cp0_y) * x + (cp2_y - cp0_y) * y) / H + cp0_y
 */

#include "vcx_internal.h"

/* ------------------------------------------------------------------ */
/*  Helper: clip an integer to [lo, hi]                               */
/* ------------------------------------------------------------------ */

static int affine_clip3(int lo, int hi, int val)
{
    if (val < lo) return lo;
    if (val > hi) return hi;
    return val;
}

/* ------------------------------------------------------------------ */
/*  Derive per-sub-block MV from affine control points                */
/* ------------------------------------------------------------------ */

vcx_mv vcx_affine_derive_mv(const vcx_affine_mv *amv, int sub_x, int sub_y,
                              int block_width, int block_height)
{
    vcx_mv mv;
    int cp0_x = amv->cp[0].x;
    int cp0_y = amv->cp[0].y;
    int cp1_x = amv->cp[1].x;
    int cp1_y = amv->cp[1].y;

    /*
     * sub_x, sub_y are the pixel offset of the 4x4 sub-block centre
     * relative to the top-left of the block. We use the centre of
     * the sub-block for better accuracy: (sub_x + 2, sub_y + 2).
     */
    int cx = sub_x + 2;
    int cy = sub_y + 2;

    if (amv->num_cp == 2) {
        /* 4-parameter affine */
        int dx = cp1_x - cp0_x;
        int dy = cp1_y - cp0_y;

        mv.x = (int16_t)((dx * cx - dy * cy + (block_width >> 1)) / block_width + cp0_x);
        mv.y = (int16_t)((dy * cx + dx * cy + (block_width >> 1)) / block_width + cp0_y);
    } else {
        /* 6-parameter affine */
        int cp2_x = amv->cp[2].x;
        int cp2_y = amv->cp[2].y;

        int dx10 = cp1_x - cp0_x;
        int dy10 = cp1_y - cp0_y;
        int dx20 = cp2_x - cp0_x;
        int dy20 = cp2_y - cp0_y;

        mv.x = (int16_t)((dx10 * cx + dx20 * cy + (block_width >> 1)) / block_width + cp0_x);
        mv.y = (int16_t)((dy10 * cx + dy20 * cy + (block_height >> 1)) / block_height + cp0_y);
    }

    return mv;
}

/* ------------------------------------------------------------------ */
/*  Affine motion compensation                                        */
/* ------------------------------------------------------------------ */

void vcx_affine_compensate(const uint8_t *ref, int ref_stride,
                            uint8_t *dst, int dst_stride,
                            int width, int height,
                            const vcx_affine_mv *amv,
                            int ref_width, int ref_height)
{
    int sb_x, sb_y;

    for (sb_y = 0; sb_y < height; sb_y += VCX_AFFINE_SUBBLOCK_SIZE) {
        for (sb_x = 0; sb_x < width; sb_x += VCX_AFFINE_SUBBLOCK_SIZE) {
            int sb_w = (sb_x + VCX_AFFINE_SUBBLOCK_SIZE <= width)
                        ? VCX_AFFINE_SUBBLOCK_SIZE : (width - sb_x);
            int sb_h = (sb_y + VCX_AFFINE_SUBBLOCK_SIZE <= height)
                        ? VCX_AFFINE_SUBBLOCK_SIZE : (height - sb_y);

            /* Derive MV for this sub-block */
            vcx_mv sub_mv = vcx_affine_derive_mv(amv, sb_x, sb_y,
                                                   width, height);

            /* Clip MV to keep reference samples inside the frame.
             * MV is in quarter-pel; convert to full-pel for clipping. */
            int mvx_fp = sub_mv.x / 4;
            int mvy_fp = sub_mv.y / 4;

            /* Ensure the referenced block fits inside the reference frame */
            int max_mvx = ref_width  - sb_x - sb_w;
            int max_mvy = ref_height - sb_y - sb_h;
            int min_mvx = -sb_x;
            int min_mvy = -sb_y;

            mvx_fp = affine_clip3(min_mvx, max_mvx, mvx_fp);
            mvy_fp = affine_clip3(min_mvy, max_mvy, mvy_fp);

            /* Reconstruct clipped quarter-pel MV */
            sub_mv.x = (int16_t)(mvx_fp * 4);
            sub_mv.y = (int16_t)(mvy_fp * 4);

            /* Perform motion compensation for this sub-block using the
             * existing inter compensation function. The ref and dst
             * pointers are offset to the sub-block position. */
            vcx_inter_compensate(ref + sb_y * ref_stride + sb_x,
                                  ref_stride,
                                  dst + sb_y * dst_stride + sb_x,
                                  dst_stride,
                                  sb_w, sb_h,
                                  sub_mv,
                                  ref_width - sb_x,
                                  ref_height - sb_y);
        }
    }
}

/* ------------------------------------------------------------------ */
/*  Affine merge candidate derivation (simplified)                    */
/* ------------------------------------------------------------------ */

int vcx_affine_merge_candidates(const vcx_affine_mv *neighbors, int num_neighbors,
                                vcx_affine_mv *candidates, int max_candidates)
{
    int count = 0;
    int i, j;

    if (!neighbors || num_neighbors <= 0 || !candidates || max_candidates <= 0)
        return 0;

    for (i = 0; i < num_neighbors && count < max_candidates; i++) {
        /* Skip invalid candidates (all-zero with 0 control points) */
        if (neighbors[i].num_cp < 2)
            continue;

        /* Check for duplicates */
        int duplicate = 0;
        for (j = 0; j < count; j++) {
            if (candidates[j].cp[0].x == neighbors[i].cp[0].x &&
                candidates[j].cp[0].y == neighbors[i].cp[0].y &&
                candidates[j].cp[1].x == neighbors[i].cp[1].x &&
                candidates[j].cp[1].y == neighbors[i].cp[1].y &&
                candidates[j].num_cp  == neighbors[i].num_cp) {
                if (neighbors[i].num_cp == 2 ||
                    (candidates[j].cp[2].x == neighbors[i].cp[2].x &&
                     candidates[j].cp[2].y == neighbors[i].cp[2].y)) {
                    duplicate = 1;
                    break;
                }
            }
        }

        if (!duplicate) {
            candidates[count] = neighbors[i];
            count++;
        }
    }

    return count;
}
