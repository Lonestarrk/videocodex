/**
 * VideoCodex - Inter prediction (motion compensation)
 *
 * Copies a block from a reference frame at the location indicated by the
 * motion vector. Uses full-pel for now; quarter-pel interpolation is added
 * in a later phase.
 */

#include "vcx_internal.h"

static int clip3(int lo, int hi, int val)
{
    if (val < lo) return lo;
    if (val > hi) return hi;
    return val;
}

void vcx_inter_compensate(const uint8_t *ref, int ref_stride,
                          uint8_t *dst, int dst_stride,
                          int width, int height,
                          vcx_mv mv, int ref_width, int ref_height)
{
    /* Convert quarter-pel MV to full-pel (round towards zero) */
    int mvx = mv.x / 4;
    int mvy = mv.y / 4;
    int y, x;

    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            int rx = clip3(0, ref_width - 1, x + mvx);
            int ry = clip3(0, ref_height - 1, y + mvy);
            dst[y * dst_stride + x] = ref[ry * ref_stride + rx];
        }
    }
}
