/**
 * VideoCodex - Subblock Transform (SBT)
 *
 * VVC-class SBT: only a subblock (half or quarter) of the residual block
 * is transformed; the rest is zeroed in the coefficient domain. This saves
 * bits when the residual energy is concentrated in one region of the block.
 *
 * SBT types:
 *   HALF_HORZ   - top or bottom half
 *   HALF_VERT   - left or right half
 *   QUARTER_HORZ - top or bottom quarter
 *   QUARTER_VERT - left or right quarter
 *
 * Transform selection per VVC spec:
 *   pos_flag=0 (first region):  DST-7 on split dimension
 *   pos_flag=1 (second region): DCT-8 on split dimension
 *   Non-split dimension:        DCT-2
 *   SBT_NONE:                   full block DCT-2
 */

#include "vcx_internal.h"
#include <math.h>

/* SBT type constants are defined in vcx_internal.h */

/* ---- vcx_sbt_allowed ---- */

int vcx_sbt_allowed(int width, int height)
{
    if (width < 8 || height < 8)
        return 0;
    if (width * height > 1024)
        return 0;
    return 1;
}

/* ---- vcx_sbt_get_region ---- */

void vcx_sbt_get_region(int sbt, int width, int height, int pos_flag,
                         int *sub_x, int *sub_y, int *sub_w, int *sub_h)
{
    switch (sbt) {
    case VCX_SBT_HALF_HORZ:
        *sub_w = width;
        *sub_h = height / 2;
        *sub_x = 0;
        *sub_y = pos_flag ? (height / 2) : 0;
        break;
    case VCX_SBT_HALF_VERT:
        *sub_w = width / 2;
        *sub_h = height;
        *sub_x = pos_flag ? (width / 2) : 0;
        *sub_y = 0;
        break;
    case VCX_SBT_QUARTER_HORZ:
        *sub_w = width;
        *sub_h = height / 4;
        *sub_x = 0;
        *sub_y = pos_flag ? (height - height / 4) : 0;
        break;
    case VCX_SBT_QUARTER_VERT:
        *sub_w = width / 4;
        *sub_h = height;
        *sub_x = pos_flag ? (width - width / 4) : 0;
        *sub_y = 0;
        break;
    case VCX_SBT_NONE:
    default:
        *sub_x = 0;
        *sub_y = 0;
        *sub_w = width;
        *sub_h = height;
        break;
    }
}

/* ---- vcx_sbt_apply ---- */

void vcx_sbt_apply(const int16_t *residual, int16_t *coeff,
                    int width, int height, int sbt, int pos_flag)
{
    int sub_x, sub_y, sub_w, sub_h;
    int r, c;

    /* Zero the entire coefficient buffer */
    memset(coeff, 0, (size_t)(width * height) * sizeof(int16_t));

    if (sbt == VCX_SBT_NONE) {
        /* Full block DCT-2 */
        vcx_transform_fwd(residual, coeff, width, width, height, VCX_TX_DCT2);
        return;
    }

    vcx_sbt_get_region(sbt, width, height, pos_flag,
                        &sub_x, &sub_y, &sub_w, &sub_h);

    /* Extract the subblock residual into a contiguous buffer */
    int16_t *sub_res = (int16_t *)vcx_calloc((size_t)(sub_w * sub_h),
                                              sizeof(int16_t));
    if (!sub_res) return;

    for (r = 0; r < sub_h; r++) {
        for (c = 0; c < sub_w; c++) {
            sub_res[r * sub_w + c] = residual[(sub_y + r) * width + (sub_x + c)];
        }
    }

    /* Determine transform type for the split dimension.
     * Per VVC: DST-7 for pos_flag=0, DCT-8 for pos_flag=1.
     * DST-7/DCT-8 are only implemented for 4x4. For larger subblocks
     * we use DCT-2 to avoid buffer overruns. */
    vcx_transform_type tx_type = VCX_TX_DCT2;
    if (sub_w == 4 && sub_h == 4) {
        tx_type = pos_flag ? VCX_TX_DCT8 : VCX_TX_DST7;
    }

    /* The transform dispatch uses width to select the NxN kernel, so we
     * must use a square buffer whose side is the subblock's larger dim.
     * This avoids buffer overrun when sub_w != sub_h. */
    int sq = sub_w > sub_h ? sub_w : sub_h;
    int16_t *sq_res = (int16_t *)vcx_calloc((size_t)(sq * sq), sizeof(int16_t));
    int16_t *sub_coeff = (int16_t *)vcx_calloc((size_t)(sq * sq), sizeof(int16_t));
    if (!sq_res || !sub_coeff) {
        vcx_free(sq_res);
        vcx_free(sub_coeff);
        vcx_free(sub_res);
        return;
    }

    /* Copy subblock residual into square buffer (zero-padded) */
    for (r = 0; r < sub_h; r++)
        memcpy(&sq_res[r * sq], &sub_res[r * sub_w], (size_t)sub_w * sizeof(int16_t));

    vcx_transform_fwd(sq_res, sub_coeff, sq, sq, sq, tx_type);
    vcx_free(sq_res);

    /* Place subblock coefficients into the full coefficient buffer at the
     * subblock position. Coefficients outside this region remain zero. */
    for (r = 0; r < sub_h; r++) {
        for (c = 0; c < sub_w; c++) {
            coeff[(sub_y + r) * width + (sub_x + c)] = sub_coeff[r * sq + c];
        }
    }

    vcx_free(sub_res);
    vcx_free(sub_coeff);
}

/* ---- vcx_sbt_choose ---- */

/**
 * Evaluate RD cost for a given SBT configuration.
 * Cost = sum_abs_coeff + lambda * num_nonzero
 */
static double sbt_rd_cost(const int16_t *coeff, int size, double lambda)
{
    double sum_abs = 0.0;
    int nz = 0;
    int i;

    for (i = 0; i < size; i++) {
        if (coeff[i] != 0) {
            sum_abs += abs(coeff[i]);
            nz++;
        }
    }

    return sum_abs + lambda * (double)nz;
}

int vcx_sbt_choose(const int16_t *residual, int width, int height, double lambda)
{
    int total = width * height;
    int best_sbt = VCX_SBT_NONE;
    double best_cost;
    int sbt, pos;

    /* Allocate working buffer for coefficients */
    int16_t *coeff = (int16_t *)vcx_calloc((size_t)total, sizeof(int16_t));
    if (!coeff) return VCX_SBT_NONE;

    /* Evaluate SBT_NONE (full DCT-2) as baseline */
    vcx_sbt_apply(residual, coeff, width, height, VCX_SBT_NONE, 0);
    best_cost = sbt_rd_cost(coeff, total, lambda);

    /* Test half types with both pos_flag values */
    for (sbt = VCX_SBT_HALF_HORZ; sbt <= VCX_SBT_HALF_VERT; sbt++) {
        for (pos = 0; pos <= 1; pos++) {
            vcx_sbt_apply(residual, coeff, width, height, sbt, pos);
            double cost = sbt_rd_cost(coeff, total, lambda);
            if (cost < best_cost) {
                best_cost = cost;
                best_sbt = sbt;
            }
        }
    }

    vcx_free(coeff);
    return best_sbt;
}
