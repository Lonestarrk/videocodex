/**
 * Decoder-side Motion Vector Refinement (DMVR)
 *
 * DMVR refines the initial L0/L1 motion vectors by performing bilateral
 * matching: search a small window around the initial MVs and pick the
 * offset that minimizes the SAD between the L0 and L1 predictions.
 *
 * Steps:
 *   1. Integer-pel search in [-2,+2] quarter-pel window (= [-2,+2] full pel
 *      mapped to quarter-pel internally; we search at integer offsets and
 *      report the result in quarter-pel units).
 *   2. Parabolic sub-pel refinement along x and y independently using the
 *      three SAD values at (best-1, best, best+1).
 *   3. Return the refined MV as the initial L0 MV plus the best offset.
 */

#include "vcx_internal.h"

/* Search window half-size in integer pixels */
#define DMVR_SEARCH_RANGE 2

/* Quarter-pel precision factor */
#define DMVR_QPEL 4

static uint32_t dmvr_sad(const uint8_t *ref_l0, int stride_l0,
                         const uint8_t *ref_l1, int stride_l1,
                         int width, int height,
                         int dx0, int dy0, int dx1, int dy1)
{
    uint32_t sad = 0;
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int r0y = y + dy0;
            int r0x = x + dx0;
            int r1y = y + dy1;
            int r1x = x + dx1;

            /* Clamp to valid range within the reference buffers.
             * The caller must provide buffers large enough for the search range. */
            if (r0y < 0) r0y = 0;
            if (r0x < 0) r0x = 0;
            if (r1y < 0) r1y = 0;
            if (r1x < 0) r1x = 0;

            int p0 = (int)ref_l0[r0y * stride_l0 + r0x];
            int p1 = (int)ref_l1[r1y * stride_l1 + r1x];
            int diff = p0 - p1;
            sad += (uint32_t)(diff < 0 ? -diff : diff);
        }
    }
    return sad;
}

/**
 * Parabolic sub-pel refinement.
 *
 * Given three SAD values at positions (pos-1, pos, pos+1), fit a parabola
 * and find its minimum. Returns the fractional offset in quarter-pel units.
 *
 * The parabola through (-1, sad_m), (0, sad_c), (1, sad_p):
 *   offset = (sad_m - sad_p) / (2 * (sad_m - 2*sad_c + sad_p))
 *
 * We convert this to a quarter-pel integer offset by multiplying by DMVR_QPEL
 * and rounding.
 */
static int parabolic_refine(uint32_t sad_minus, uint32_t sad_center, uint32_t sad_plus)
{
    int32_t num = (int32_t)sad_minus - (int32_t)sad_plus;
    int32_t den = (int32_t)sad_minus - 2 * (int32_t)sad_center + (int32_t)sad_plus;

    if (den <= 0) {
        return 0;
    }

    /* Compute fractional offset scaled to quarter-pel:
     * frac = num / (2 * den)  =>  qpel = round(frac * DMVR_QPEL) = round(num * DMVR_QPEL / (2 * den))
     */
    int32_t qpel_num = num * DMVR_QPEL;
    int32_t qpel_den = 2 * den;

    int result;
    if (qpel_num >= 0) {
        result = (int)((qpel_num + (qpel_den >> 1)) / qpel_den);
    } else {
        result = -(int)((-qpel_num + (qpel_den >> 1)) / qpel_den);
    }

    /* Clamp sub-pel offset to [-2, +2] quarter-pel */
    if (result < -2) result = -2;
    if (result >  2) result =  2;

    return result;
}

vcx_mv vcx_dmvr_refine(const uint8_t *ref_l0, int stride_l0,
                        const uint8_t *ref_l1, int stride_l1,
                        vcx_mv mv_l0, vcx_mv mv_l1,
                        int width, int height)
{
    /* mv_l1 is used implicitly: the ref_l1 pointer is already offset by mv_l1,
     * and the bilateral search applies symmetric offsets (+d for L0, -d for L1). */
    (void)mv_l1;

    /*
     * Bilateral matching search.
     *
     * For each candidate offset (dx, dy):
     *   - L0 is accessed at (mv_l0 + offset), L1 at (mv_l1 - offset)
     *   - This maintains the bilateral symmetry
     *
     * We search at integer pixel offsets (within +/- DMVR_SEARCH_RANGE).
     * The ref_l0/ref_l1 pointers already point to the prediction block origin
     * after applying the initial MVs, so offset (0,0) corresponds to the
     * initial MV pair.
     */

    int best_dx = 0, best_dy = 0;
    uint32_t best_sad = UINT32_MAX;

    /* Store SAD values for parabolic refinement */
    uint32_t sad_grid[(2 * DMVR_SEARCH_RANGE + 1)][(2 * DMVR_SEARCH_RANGE + 1)];

    for (int dy = -DMVR_SEARCH_RANGE; dy <= DMVR_SEARCH_RANGE; dy++) {
        for (int dx = -DMVR_SEARCH_RANGE; dx <= DMVR_SEARCH_RANGE; dx++) {
            /* Bilateral: L0 moves by +offset, L1 moves by -offset */
            uint32_t sad = dmvr_sad(ref_l0, stride_l0, ref_l1, stride_l1,
                                    width, height, dx, dy, -dx, -dy);

            sad_grid[dy + DMVR_SEARCH_RANGE][dx + DMVR_SEARCH_RANGE] = sad;

            if (sad < best_sad) {
                best_sad = sad;
                best_dx = dx;
                best_dy = dy;
            }
        }
    }

    /* Parabolic sub-pel refinement along x */
    int sub_dx = 0;
    if (best_dx > -DMVR_SEARCH_RANGE && best_dx < DMVR_SEARCH_RANGE) {
        int gy = best_dy + DMVR_SEARCH_RANGE;
        uint32_t sad_m = sad_grid[gy][best_dx - 1 + DMVR_SEARCH_RANGE];
        uint32_t sad_c = sad_grid[gy][best_dx + DMVR_SEARCH_RANGE];
        uint32_t sad_p = sad_grid[gy][best_dx + 1 + DMVR_SEARCH_RANGE];
        sub_dx = parabolic_refine(sad_m, sad_c, sad_p);
    }

    /* Parabolic sub-pel refinement along y */
    int sub_dy = 0;
    if (best_dy > -DMVR_SEARCH_RANGE && best_dy < DMVR_SEARCH_RANGE) {
        int gx = best_dx + DMVR_SEARCH_RANGE;
        uint32_t sad_m = sad_grid[best_dy - 1 + DMVR_SEARCH_RANGE][gx];
        uint32_t sad_c = sad_grid[best_dy + DMVR_SEARCH_RANGE][gx];
        uint32_t sad_p = sad_grid[best_dy + 1 + DMVR_SEARCH_RANGE][gx];
        sub_dy = parabolic_refine(sad_m, sad_c, sad_p);
    }

    /* Combine: initial L0 MV + integer-pel offset (in qpel) + sub-pel offset */
    vcx_mv refined;
    refined.x = mv_l0.x + (int16_t)(best_dx * DMVR_QPEL + sub_dx);
    refined.y = mv_l0.y + (int16_t)(best_dy * DMVR_QPEL + sub_dy);

    return refined;
}
