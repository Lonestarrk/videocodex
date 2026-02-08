/**
 * VideoCodex - Template-based Intra Mode Derivation (TIMD)
 *
 * TIMD is an ECM/H.267-class tool where the decoder derives the intra
 * prediction mode from reconstructed template (L-shaped neighbor) pixels
 * using SATD (Sum of Absolute Transformed Differences) matching.
 *
 * The encoder can use TIMD to avoid signaling the intra mode explicitly
 * when the decoder can derive the same mode from the reconstructed context.
 *
 * Algorithm:
 *   1. Extract an L-shaped template (1 row above + 1 column left) from
 *      the reconstructed frame surrounding the current block.
 *   2. For each candidate intra mode, predict the template region and
 *      compute SATD against the actual reconstructed template.
 *   3. The mode with the lowest SATD is selected (coarse search).
 *   4. An optional refinement step tests +/-2 around the coarse winner
 *      for angular modes to find the final best mode.
 */

#include "vcx_internal.h"
#include <math.h>

/* ------------------------------------------------------------------ */
/*  4x4 SATD via Hadamard transform                                   */
/* ------------------------------------------------------------------ */

int vcx_timd_satd_4x4(const uint8_t *src, const uint8_t *pred, int stride)
{
    int16_t diff[4][4];
    int16_t m[4][4], t[4][4];
    int satd = 0;

    /* Compute difference matrix */
    for (int y = 0; y < 4; y++) {
        for (int x = 0; x < 4; x++) {
            diff[y][x] = (int16_t)(src[y * stride + x] - pred[y * stride + x]);
        }
    }

    /* Horizontal Hadamard transform */
    for (int y = 0; y < 4; y++) {
        int16_t a0 = diff[y][0] + diff[y][1];
        int16_t a1 = diff[y][2] + diff[y][3];
        int16_t a2 = diff[y][0] - diff[y][1];
        int16_t a3 = diff[y][2] - diff[y][3];

        m[y][0] = a0 + a1;
        m[y][1] = a2 + a3;
        m[y][2] = a0 - a1;
        m[y][3] = a2 - a3;
    }

    /* Vertical Hadamard transform */
    for (int x = 0; x < 4; x++) {
        int16_t a0 = m[0][x] + m[1][x];
        int16_t a1 = m[2][x] + m[3][x];
        int16_t a2 = m[0][x] - m[1][x];
        int16_t a3 = m[2][x] - m[3][x];

        t[0][x] = a0 + a1;
        t[1][x] = a2 + a3;
        t[2][x] = a0 - a1;
        t[3][x] = a2 - a3;
    }

    /* Sum of absolute values */
    for (int y = 0; y < 4; y++) {
        for (int x = 0; x < 4; x++) {
            satd += abs(t[y][x]);
        }
    }

    return (satd + 1) >> 1;
}

/* ------------------------------------------------------------------ */
/*  Internal: compute SATD on L-shaped template for a candidate mode  */
/* ------------------------------------------------------------------ */

/**
 * Compute the template SATD cost for a given intra mode.
 *
 * The template is the 1-pixel-wide L-shaped border immediately above
 * and to the left of the block. We build reference arrays (above_ref,
 * left_ref) from the row/column just outside the template, predict the
 * template pixels, and compare against the actual reconstructed template.
 *
 * Template layout (block at position x,y with width w, height h):
 *
 *     col: x-1  x  x+1 ... x+w-1
 *   row y-1: [C] [A0] [A1] ... [Aw-1]     <- above template row
 *   row y:   [L0] [block ...]
 *   row y+1: [L1]
 *   ...
 *   row y+h-1:[Lh-1]
 *
 * The above template row has w pixels: recon[y-1][x .. x+w-1]
 * The left  template col has h pixels: recon[y .. y+h-1][x-1]
 *
 * To predict these, we need reference samples one further out:
 *   - For the above row: the row at y-2 (above_ref) and col at x-1 (left_ref)
 *   - For the left col:  the row at y-1 (above_ref) and col at x-2 (left_ref)
 *
 * For simplicity, we use a unified approach:
 *   - Predict a 4x4 block using the template border refs
 *   - Compare only the template pixels (top row + left col) in that prediction
 */
static int timd_template_cost(const uint8_t *recon, int stride,
                               int bx, int by, int bw, int bh,
                               int frame_width, int frame_height,
                               int mode)
{
    /*
     * Build above and left reference arrays for the template block.
     *
     * For the above template row (at y-1, from x to x+w-1):
     *   above_ref[i] = recon[y-2][x+i] for i in [0..w-1], plus above_ref[w] = corner
     *   left_ref[i]  = recon[y-1+i][x-1] but we only need index 0 for the top row
     *
     * We simplify: predict the template using a small block prediction.
     * The "above" reference for the template is the row at y-2.
     * The "left" reference for the template is the column at x-2 (or x-1 for some).
     *
     * Since we only have a 1-pixel template, we predict using the references
     * just outside the template and compare against the template pixels.
     */

    int cost = 0;
    int size = (bw < bh) ? bw : bh;
    if (size < 4) size = 4;  /* minimum prediction size */
    if (size > 64) size = 64;

    /* Use the smallest supported size for template prediction */
    int pred_size = 4;

    /* Build reference samples for above template row */
    uint8_t above_ref[2 * 64 + 1];
    uint8_t left_ref[2 * 64 + 1];

    /* Fill above reference from row y-2 (one above the template row) */
    if (by >= 2) {
        for (int i = 0; i < pred_size + 1; i++) {
            int cx = bx + i;
            if (cx < frame_width)
                above_ref[i] = recon[(by - 2) * stride + cx];
            else
                above_ref[i] = recon[(by - 2) * stride + frame_width - 1];
        }
    } else {
        memset(above_ref, 128, pred_size + 1);
    }

    /* Fill left reference from column x-1, starting at row y-1 */
    if (bx >= 1 && by >= 1) {
        for (int i = 0; i < pred_size + 1; i++) {
            int cy = by - 1 + i;
            if (cy < frame_height)
                left_ref[i] = recon[cy * stride + (bx - 1)];
            else
                left_ref[i] = recon[(frame_height - 1) * stride + (bx - 1)];
        }
    } else {
        memset(left_ref, 128, pred_size + 1);
    }

    /* Predict a small block */
    uint8_t pred_buf[64 * 64];
    vcx_intra_predict(above_ref, left_ref, pred_buf, pred_size, pred_size, mode);

    /* Compare above template: predicted top row vs actual recon[y-1][x..x+w-1] */
    int num_above = (bw < pred_size) ? bw : pred_size;
    for (int i = 0; i < num_above; i++) {
        int actual = recon[(by - 1) * stride + bx + i];
        int predicted = pred_buf[i];  /* row 0 of prediction */
        int d = actual - predicted;
        cost += (d < 0) ? -d : d;
    }

    /* Compare left template: predicted left col vs actual recon[y..y+h-1][x-1] */
    int num_left = (bh < pred_size) ? bh : pred_size;
    for (int i = 0; i < num_left; i++) {
        int actual = recon[(by + i) * stride + (bx - 1)];
        int predicted = pred_buf[(i + 1) * pred_size];  /* col 0, rows 1..pred_size-1 */
        if (i + 1 < pred_size) {
            int d = actual - predicted;
            cost += (d < 0) ? -d : d;
        }
    }

    return cost;
}

/* ------------------------------------------------------------------ */
/*  Derive intra mode from reconstructed template (coarse search)     */
/* ------------------------------------------------------------------ */

int vcx_timd_derive_mode(const uint8_t *recon, int stride,
                          int x, int y, int width, int height,
                          int frame_width, int frame_height)
{
    /* Boundary fallback: if no above or left neighbors, return DC */
    if (x == 0 || y == 0) {
        return VCX_INTRA_DC;
    }

    int best_mode = VCX_INTRA_DC;
    int best_cost = INT32_MAX;

    /* Test Planar (mode 0) */
    {
        int cost = timd_template_cost(recon, stride, x, y, width, height,
                                       frame_width, frame_height,
                                       VCX_INTRA_PLANAR);
        if (cost < best_cost) {
            best_cost = cost;
            best_mode = VCX_INTRA_PLANAR;
        }
    }

    /* Test DC (mode 1) */
    {
        int cost = timd_template_cost(recon, stride, x, y, width, height,
                                       frame_width, frame_height,
                                       VCX_INTRA_DC);
        if (cost < best_cost) {
            best_cost = cost;
            best_mode = VCX_INTRA_DC;
        }
    }

    /* Test every 4th angular mode for coarse search */
    for (int m = VCX_INTRA_ANGULAR_BASE; m < VCX_INTRA_ANGULAR_BASE + VCX_INTRA_NUM_ANGULAR; m += 4) {
        int cost = timd_template_cost(recon, stride, x, y, width, height,
                                       frame_width, frame_height, m);
        if (cost < best_cost) {
            best_cost = cost;
            best_mode = m;
        }
    }

    return best_mode;
}

/* ------------------------------------------------------------------ */
/*  Refine mode: test coarse_mode +/- 2 for angular modes             */
/* ------------------------------------------------------------------ */

int vcx_timd_refine_mode(const uint8_t *recon, int stride,
                          int x, int y, int width, int height,
                          int frame_width, int frame_height,
                          int coarse_mode)
{
    /* Non-angular modes are returned as-is */
    if (coarse_mode < VCX_INTRA_ANGULAR_BASE) {
        return coarse_mode;
    }

    /* Boundary fallback */
    if (x == 0 || y == 0) {
        return coarse_mode;
    }

    int best_mode = coarse_mode;
    int best_cost = timd_template_cost(recon, stride, x, y, width, height,
                                        frame_width, frame_height, coarse_mode);

    /* Test coarse_mode - 2 .. coarse_mode + 2 */
    for (int delta = -2; delta <= 2; delta++) {
        if (delta == 0) continue;  /* already tested */

        int candidate = coarse_mode + delta;

        /* Clamp to valid angular range */
        if (candidate < VCX_INTRA_ANGULAR_BASE) continue;
        if (candidate >= VCX_INTRA_ANGULAR_BASE + VCX_INTRA_NUM_ANGULAR) continue;

        int cost = timd_template_cost(recon, stride, x, y, width, height,
                                       frame_width, frame_height, candidate);
        if (cost < best_cost) {
            best_cost = cost;
            best_mode = candidate;
        }
    }

    return best_mode;
}
