#include "vcx_internal.h"

/**
 * Sample Adaptive Offset (SAO)
 *
 * Post-deblocking filter that classifies pixels into categories
 * and applies per-category offsets to reduce ringing and banding.
 *
 * Two modes:
 *   - Edge offset (EO): classifies by edge direction
 *   - Band offset (BO): classifies by pixel intensity band
 */

typedef enum {
    SAO_EO_0DEG,    /* Horizontal edge */
    SAO_EO_90DEG,   /* Vertical edge */
    SAO_EO_135DEG,  /* 135-degree diagonal */
    SAO_EO_45DEG,   /* 45-degree diagonal */
} sao_eo_class;

static int sign3(int x)
{
    return (x > 0) - (x < 0);
}

void vcx_sao_edge_offset(uint8_t *recon, int stride,
                         int width, int height,
                         const int offsets[4], sao_eo_class eo_class)
{
    /* Direction offsets for each EO class */
    static const int dx[] = { 1, 0, 1, 1 };
    static const int dy[] = { 0, 1, 1,-1 };

    int ex = dx[eo_class];
    int ey = dy[eo_class];

    for (int y = 1; y < height - 1; y++) {
        for (int x = 1; x < width - 1; x++) {
            int c  = recon[y * stride + x];
            int a  = recon[(y - ey) * stride + (x - ex)];
            int b  = recon[(y + ey) * stride + (x + ex)];

            int edge_idx = 2 + sign3(c - a) + sign3(c - b);
            /* edge_idx: 0=valley, 1=half-valley, 2=flat, 3=half-peak, 4=peak */

            if (edge_idx != 2 && edge_idx >= 0 && edge_idx < 4) {
                int idx = (edge_idx > 2) ? edge_idx - 1 : edge_idx;
                int val = c + offsets[idx];
                recon[y * stride + x] = (uint8_t)(val < 0 ? 0 : val > 255 ? 255 : val);
            }
        }
    }
}

void vcx_sao_band_offset(uint8_t *recon, int stride,
                         int width, int height,
                         const int offsets[4], int band_pos)
{
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int val = recon[y * stride + x];
            int band = val >> 3;  /* 32 bands */
            int idx = band - band_pos;
            if (idx >= 0 && idx < 4) {
                int new_val = val + offsets[idx];
                recon[y * stride + x] = (uint8_t)(new_val < 0 ? 0 : new_val > 255 ? 255 : new_val);
            }
        }
    }
}
