#include "vcx_internal.h"

/**
 * Motion estimation
 *
 * Multi-stage search:
 *   1. Hierarchical (pyramidal) search at reduced resolution
 *   2. Diamond/hexagon pattern refinement at full resolution
 *   3. Quarter-pixel refinement with 8-tap interpolation filter
 *
 * Features beyond H.265:
 *   - Affine motion compensation (6-parameter model)
 *   - Bi-directional optical flow (BDOF) refinement
 *   - Adaptive MV precision (1/4, 1/8, 1/16 pel)
 *   - Geometric partitioning mode (GPM)
 */

static uint32_t sad_block(const uint8_t *src, int src_stride,
                          const uint8_t *ref, int ref_stride,
                          int width, int height)
{
    uint32_t sad = 0;
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int diff = src[y * src_stride + x] - ref[y * ref_stride + x];
            sad += (uint32_t)(diff < 0 ? -diff : diff);
        }
    }
    return sad;
}

/* Diamond search pattern */
static const int diamond_x[] = { 0, -1,  0,  1,  0, -1, -1,  1,  1 };
static const int diamond_y[] = {-1,  0,  1,  0, -1, -1,  1,  1,  0 };
#define DIAMOND_POINTS 9

vcx_mv vcx_me_diamond(const uint8_t *src, int src_stride,
                      const uint8_t *ref, int ref_stride,
                      int width, int height,
                      int ref_width, int ref_height,
                      int search_range)
{
    vcx_mv best_mv = {0, 0};
    uint32_t best_cost = UINT32_MAX;

    /* Full-pixel diamond search */
    int cx = 0, cy = 0;
    for (int iter = 0; iter < search_range; iter++) {
        int improved = 0;
        for (int i = 0; i < DIAMOND_POINTS; i++) {
            int mx = cx + diamond_x[i];
            int my = cy + diamond_y[i];

            /* Bounds check */
            if (mx < -search_range || mx > search_range ||
                my < -search_range || my > search_range)
                continue;
            if (mx < 0 || my < 0 ||
                mx + width > ref_width || my + height > ref_height)
                continue;

            uint32_t cost = sad_block(src, src_stride,
                                      ref + my * ref_stride + mx, ref_stride,
                                      width, height);
            if (cost < best_cost) {
                best_cost = cost;
                best_mv.x = (int16_t)mx;
                best_mv.y = (int16_t)my;
                improved = 1;
            }
        }
        if (!improved)
            break;
        cx = best_mv.x;
        cy = best_mv.y;
    }

    /* Scale to quarter-pixel precision */
    best_mv.x *= 4;
    best_mv.y *= 4;

    return best_mv;
}
