/**
 * VideoCodex - Forward and Inverse Transforms
 *
 * Uses HEVC/VVC-standard shift factors for transform normalization:
 *   Forward:  shift1 = log2(N) + bitDepth - 9   (horizontal pass)
 *             shift2 = log2(N) + 6               (vertical pass)
 *   Inverse:  shift1 = 7                         (vertical pass)
 *             shift2 = 12 - (bitDepth - 8)       (horizontal pass)
 *
 * All transforms assume 8-bit input (bitDepth = 8).
 */

#include "vcx_internal.h"

/* ---- Kernel matrices ---- */

static const int16_t dct2_4[4][4] = {
    { 64,  64,  64,  64},
    { 83,  36, -36, -83},
    { 64, -64, -64,  64},
    { 36, -83,  83, -36},
};

static const int16_t dst7_4[4][4] = {
    { 29, 55, 74, 84},
    { 74, 74,  0,-74},
    { 84,-29,-74, 55},
    { 55,-84, 74,-29},
};

static const int16_t dct8_4[4][4] = {
    { 84, 74, 55, 29},
    { 74,  0,-74,-74},
    { 55,-74,-29, 84},
    { 29,-74, 84,-55},
};

static const int16_t dct2_8[8][8] = {
    { 64,  64,  64,  64,  64,  64,  64,  64},
    { 89,  75,  50,  18, -18, -50, -75, -89},
    { 83,  36, -36, -83, -83, -36,  36,  83},
    { 75, -18, -89, -50,  50,  89,  18, -75},
    { 64, -64, -64,  64,  64, -64, -64,  64},
    { 50, -89,  18,  75, -75, -18,  89, -50},
    { 36, -83,  83, -36, -36,  83, -83,  36},
    { 18, -50,  75, -89,  89, -75,  50, -18},
};

static const int16_t dct2_16[16][16] = {
    { 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64},
    { 90, 87, 80, 70, 57, 43, 25,  9, -9,-25,-43,-57,-70,-80,-87,-90},
    { 89, 75, 50, 18,-18,-50,-75,-89,-89,-75,-50,-18, 18, 50, 75, 89},
    { 87, 57,  9,-43,-80,-90,-70,-25, 25, 70, 90, 80, 43, -9,-57,-87},
    { 83, 36,-36,-83,-83,-36, 36, 83, 83, 36,-36,-83,-83,-36, 36, 83},
    { 80,  9,-70,-87,-25, 57, 90, 43,-43,-90,-57, 25, 87, 70, -9,-80},
    { 75,-18,-89,-50, 50, 89, 18,-75,-75, 18, 89, 50,-50,-89,-18, 75},
    { 70,-43,-87,  9, 90, 25,-80,-57, 57, 80,-25,-90, -9, 87, 43,-70},
    { 64,-64,-64, 64, 64,-64,-64, 64, 64,-64,-64, 64, 64,-64,-64, 64},
    { 57,-80,-25, 90, -9,-87, 43, 70,-70,-43, 87,  9,-90, 25, 80,-57},
    { 50,-89, 18, 75,-75,-18, 89,-50,-50, 89,-18,-75, 75, 18,-89, 50},
    { 43,-90, 57, 25,-87, 70,  9,-80, 80, -9,-70, 87,-25,-57, 90,-43},
    { 36,-83, 83,-36,-36, 83,-83, 36, 36,-83, 83,-36,-36, 83,-83, 36},
    { 25,-70, 90,-80, 43,  9,-57, 87,-87, 57, -9,-43, 80,-90, 70,-25},
    { 18,-50, 75,-89, 89,-75, 50,-18,-18, 50,-75, 89,-89, 75,-50, 18},
    {  9,-25, 43,-57, 70,-80, 87,-90, 90,-87, 80,-70, 57,-43, 25, -9},
};

static const int16_t dct2_32[32][32] = {
    { 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64},
    { 90, 90, 88, 85, 82, 78, 73, 67, 61, 54, 46, 38, 31, 22, 13,  4, -4,-13,-22,-31,-38,-46,-54,-61,-67,-73,-78,-82,-85,-88,-90,-90},
    { 90, 87, 80, 70, 57, 43, 25,  9, -9,-25,-43,-57,-70,-80,-87,-90,-90,-87,-80,-70,-57,-43,-25, -9,  9, 25, 43, 57, 70, 80, 87, 90},
    { 90, 82, 67, 46, 22, -4,-31,-54,-73,-85,-90,-88,-78,-61,-38,-13, 13, 38, 61, 78, 88, 90, 85, 73, 54, 31,  4,-22,-46,-67,-82,-90},
    { 89, 75, 50, 18,-18,-50,-75,-89,-89,-75,-50,-18, 18, 50, 75, 89, 89, 75, 50, 18,-18,-50,-75,-89,-89,-75,-50,-18, 18, 50, 75, 89},
    { 88, 67, 31,-13,-54,-82,-90,-78,-46, -4, 38, 73, 90, 85, 61, 22,-22,-61,-85,-90,-73,-38,  4, 46, 78, 90, 82, 54, 13,-31,-67,-88},
    { 87, 57,  9,-43,-80,-90,-70,-25, 25, 70, 90, 80, 43, -9,-57,-87,-87,-57, -9, 43, 80, 90, 70, 25,-25,-70,-90,-80,-43,  9, 57, 87},
    { 85, 46,-13,-67,-90,-73,-22, 38, 82, 88, 54, -4,-61,-90,-78,-31, 31, 78, 90, 61,  4,-54,-88,-82,-38, 22, 73, 90, 67, 13,-46,-85},
    { 83, 36,-36,-83,-83,-36, 36, 83, 83, 36,-36,-83,-83,-36, 36, 83, 83, 36,-36,-83,-83,-36, 36, 83, 83, 36,-36,-83,-83,-36, 36, 83},
    { 82, 22,-54,-90,-61, 13, 78, 85, 31,-46,-90,-67,  4, 73, 88, 38,-38,-88,-73, -4, 67, 90, 46,-31,-85,-78,-13, 61, 90, 54,-22,-82},
    { 80,  9,-70,-87,-25, 57, 90, 43,-43,-90,-57, 25, 87, 70, -9,-80,-80, -9, 70, 87, 25,-57,-90,-43, 43, 90, 57,-25,-87,-70,  9, 80},
    { 78, -4,-82,-73, 13, 85, 67,-22,-88,-61, 31, 90, 54,-38,-90,-46, 46, 90, 38,-54,-90,-31, 61, 88, 22,-67,-85,-13, 73, 82,  4,-78},
    { 75,-18,-89,-50, 50, 89, 18,-75,-75, 18, 89, 50,-50,-89,-18, 75, 75,-18,-89,-50, 50, 89, 18,-75,-75, 18, 89, 50,-50,-89,-18, 75},
    { 73,-31,-90,-22, 78, 67,-38,-90,-13, 82, 61,-46,-88, -4, 85, 54,-54,-85,  4, 88, 46,-61,-82, 13, 90, 38,-67,-78, 22, 90, 31,-73},
    { 70,-43,-87,  9, 90, 25,-80,-57, 57, 80,-25,-90, -9, 87, 43,-70,-70, 43, 87, -9,-90,-25, 80, 57,-57,-80, 25, 90,  9,-87,-43, 70},
    { 67,-54,-78, 38, 85,-22,-90,  4, 90, 13,-88,-31, 82, 46,-73,-61, 61, 73,-46,-82, 31, 88,-13,-90, -4, 90, 22,-85,-38, 78, 54,-67},
    { 64,-64,-64, 64, 64,-64,-64, 64, 64,-64,-64, 64, 64,-64,-64, 64, 64,-64,-64, 64, 64,-64,-64, 64, 64,-64,-64, 64, 64,-64,-64, 64},
    { 61,-73,-46, 82, 31,-88,-13, 90, -4,-90, 22, 85,-38,-78, 54, 67,-67,-54, 78, 38,-85,-22, 90,  4,-90, 13, 88,-31,-82, 46, 73,-61},
    { 57,-80,-25, 90, -9,-87, 43, 70,-70,-43, 87,  9,-90, 25, 80,-57,-57, 80, 25,-90,  9, 87,-43,-70, 70, 43,-87, -9, 90,-25,-80, 57},
    { 54,-85, -4, 88,-46,-61, 82, 13,-90, 38, 67,-78,-22, 90,-31,-73, 73, 31,-90, 22, 78,-67,-38, 90,-13,-82, 61, 46,-88,  4, 85,-54},
    { 50,-89, 18, 75,-75,-18, 89,-50,-50, 89,-18,-75, 75, 18,-89, 50, 50,-89, 18, 75,-75,-18, 89,-50,-50, 89,-18,-75, 75, 18,-89, 50},
    { 46,-90, 38, 54,-90, 31, 61,-88, 22, 67,-85, 13, 73,-82,  4, 78,-78, -4, 82,-73,-13, 85,-67,-22, 88,-61,-31, 90,-54,-38, 90,-46},
    { 43,-90, 57, 25,-87, 70,  9,-80, 80, -9,-70, 87,-25,-57, 90,-43,-43, 90,-57,-25, 87,-70, -9, 80,-80,  9, 70,-87, 25, 57,-90, 43},
    { 38,-88, 73, -4,-67, 90,-46,-31, 85,-78, 13, 61,-90, 54, 22,-82, 82,-22,-54, 90,-61,-13, 78,-85, 31, 46,-90, 67,  4,-73, 88,-38},
    { 36,-83, 83,-36,-36, 83,-83, 36, 36,-83, 83,-36,-36, 83,-83, 36, 36,-83, 83,-36,-36, 83,-83, 36, 36,-83, 83,-36,-36, 83,-83, 36},
    { 31,-78, 90,-61,  4, 54,-88, 82,-38,-22, 73,-90, 67,-13,-46, 85,-85, 46, 13,-67, 90,-73, 22, 38,-82, 88,-54, -4, 61,-90, 78,-31},
    { 25,-70, 90,-80, 43,  9,-57, 87,-87, 57, -9,-43, 80,-90, 70,-25,-25, 70,-90, 80,-43, -9, 57,-87, 87,-57,  9, 43,-80, 90,-70, 25},
    { 22,-61, 85,-90, 73,-38, -4, 46,-78, 90,-82, 54,-13,-31, 67,-88, 88,-67, 31, 13,-54, 82,-90, 78,-46,  4, 38,-73, 90,-85, 61,-22},
    { 18,-50, 75,-89, 89,-75, 50,-18,-18, 50,-75, 89,-89, 75,-50, 18, 18,-50, 75,-89, 89,-75, 50,-18,-18, 50,-75, 89,-89, 75,-50, 18},
    { 13,-38, 61,-78, 88,-90, 85,-73, 54,-31,  4, 22,-46, 67,-82, 90,-90, 82,-67, 46,-22, -4, 31,-54, 73,-85, 90,-88, 78,-61, 38,-13},
    {  9,-25, 43,-57, 70,-80, 87,-90, 90,-87, 80,-70, 57,-43, 25, -9, -9, 25,-43, 57,-70, 80,-87, 90,-90, 87,-80, 70,-57, 43,-25,  9},
    {  4,-13, 22,-31, 38,-46, 54,-61, 67,-73, 78,-82, 85,-88, 90,-90, 90,-90, 88,-85, 82,-78, 73,-67, 61,-54, 46,-38, 31,-22, 13, -4},
};

/* ---- Generic NxN forward/inverse using HEVC shifts ---- */

/**
 * Generic forward transform: mat * src (horizontal), then mat * tmp (vertical).
 * Uses HEVC shift scheme: shift1 = log2N + bitDepth - 9, shift2 = log2N + 6.
 * bitDepth is assumed to be 8.
 */
static void fwd_NxN(const int16_t *kernel, int N, int log2N,
                    const int16_t *src, int16_t *dst, int src_stride)
{
    int32_t *tmp = (int32_t *)vcx_calloc((size_t)(N * N), sizeof(int32_t));
    if (!tmp) return;

    int shift1 = log2N + 8 - 9;  /* log2N - 1 for 8-bit */
    int shift2 = log2N + 6;
    int rnd1 = (shift1 > 0) ? (1 << (shift1 - 1)) : 0;
    int rnd2 = 1 << (shift2 - 1);
    int i, j, k;

    /* Horizontal pass */
    for (i = 0; i < N; i++) {
        for (j = 0; j < N; j++) {
            int sum = 0;
            for (k = 0; k < N; k++)
                sum += kernel[j * N + k] * src[i * src_stride + k];
            if (shift1 > 0)
                tmp[i * N + j] = (sum + rnd1) >> shift1;
            else
                tmp[i * N + j] = sum;
        }
    }

    /* Vertical pass */
    for (i = 0; i < N; i++) {
        for (j = 0; j < N; j++) {
            int64_t sum = 0;
            for (k = 0; k < N; k++)
                sum += (int64_t)kernel[j * N + k] * tmp[k * N + i];
            dst[j * N + i] = (int16_t)((sum + rnd2) >> shift2);
        }
    }

    vcx_free(tmp);
}

/**
 * Generic inverse transform: mat^T * src (vertical), then mat^T * tmp (horizontal).
 * Uses HEVC shift scheme: shift1 = 7, shift2 = 12 for 8-bit.
 */
static void inv_NxN(const int16_t *kernel, int N,
                    const int16_t *src, int16_t *dst, int dst_stride)
{
    int32_t *tmp = (int32_t *)vcx_calloc((size_t)(N * N), sizeof(int32_t));
    if (!tmp) return;

    const int shift1 = 7, rnd1 = 1 << (shift1 - 1);
    const int shift2 = 12, rnd2 = 1 << (shift2 - 1);
    int i, j, k;

    /* Vertical pass (transpose: kernel^T) */
    for (i = 0; i < N; i++) {
        for (j = 0; j < N; j++) {
            int64_t sum = 0;
            for (k = 0; k < N; k++)
                sum += (int64_t)kernel[k * N + j] * src[k * N + i];
            tmp[j * N + i] = (int32_t)((sum + rnd1) >> shift1);
        }
    }

    /* Horizontal pass (transpose: kernel^T) */
    for (i = 0; i < N; i++) {
        for (j = 0; j < N; j++) {
            int64_t sum = 0;
            for (k = 0; k < N; k++)
                sum += (int64_t)kernel[k * N + j] * tmp[i * N + k];
            dst[i * dst_stride + j] = (int16_t)((sum + rnd2) >> shift2);
        }
    }

    vcx_free(tmp);
}

/* ---- Public API: size-specific wrappers ---- */

void vcx_dct2_4x4_fwd(const int16_t *src, int16_t *dst, int src_stride)
{
    fwd_NxN(&dct2_4[0][0], 4, 2, src, dst, src_stride);
}

void vcx_dct2_4x4_inv(const int16_t *src, int16_t *dst, int dst_stride)
{
    inv_NxN(&dct2_4[0][0], 4, src, dst, dst_stride);
}

void vcx_dst7_4x4_fwd(const int16_t *src, int16_t *dst, int src_stride)
{
    fwd_NxN(&dst7_4[0][0], 4, 2, src, dst, src_stride);
}

void vcx_dst7_4x4_inv(const int16_t *src, int16_t *dst, int dst_stride)
{
    inv_NxN(&dst7_4[0][0], 4, src, dst, dst_stride);
}

void vcx_dct8_4x4_fwd(const int16_t *src, int16_t *dst, int src_stride)
{
    fwd_NxN(&dct8_4[0][0], 4, 2, src, dst, src_stride);
}

void vcx_dct8_4x4_inv(const int16_t *src, int16_t *dst, int dst_stride)
{
    inv_NxN(&dct8_4[0][0], 4, src, dst, dst_stride);
}

void vcx_dct2_8x8_fwd(const int16_t *src, int16_t *dst, int src_stride)
{
    fwd_NxN(&dct2_8[0][0], 8, 3, src, dst, src_stride);
}

void vcx_dct2_8x8_inv(const int16_t *src, int16_t *dst, int dst_stride)
{
    inv_NxN(&dct2_8[0][0], 8, src, dst, dst_stride);
}

void vcx_dct2_16x16_fwd(const int16_t *src, int16_t *dst, int src_stride)
{
    fwd_NxN(&dct2_16[0][0], 16, 4, src, dst, src_stride);
}

void vcx_dct2_16x16_inv(const int16_t *src, int16_t *dst, int dst_stride)
{
    inv_NxN(&dct2_16[0][0], 16, src, dst, dst_stride);
}

void vcx_dct2_32x32_fwd(const int16_t *src, int16_t *dst, int src_stride)
{
    fwd_NxN(&dct2_32[0][0], 32, 5, src, dst, src_stride);
}

void vcx_dct2_32x32_inv(const int16_t *src, int16_t *dst, int dst_stride)
{
    inv_NxN(&dct2_32[0][0], 32, src, dst, dst_stride);
}

/* ---- Generic transform dispatch ---- */

void vcx_transform_fwd(const int16_t *src, int16_t *dst, int src_stride,
                       int width, int height, vcx_transform_type type)
{
    (void)height;

    switch (type) {
    case VCX_TX_DST7:
        if (width == 4) { vcx_dst7_4x4_fwd(src, dst, src_stride); return; }
        break;
    case VCX_TX_DCT8:
        if (width == 4) { vcx_dct8_4x4_fwd(src, dst, src_stride); return; }
        break;
    case VCX_TX_DCT2:
    default:
        break;
    }

    switch (width) {
    case 4:  vcx_dct2_4x4_fwd(src, dst, src_stride);   break;
    case 8:  vcx_dct2_8x8_fwd(src, dst, src_stride);   break;
    case 16: vcx_dct2_16x16_fwd(src, dst, src_stride);  break;
    case 32: vcx_dct2_32x32_fwd(src, dst, src_stride);  break;
    default:
        if (width >= 32)      vcx_dct2_32x32_fwd(src, dst, src_stride);
        else if (width >= 16) vcx_dct2_16x16_fwd(src, dst, src_stride);
        else if (width >= 8)  vcx_dct2_8x8_fwd(src, dst, src_stride);
        else                  vcx_dct2_4x4_fwd(src, dst, src_stride);
        break;
    }
}

void vcx_transform_inv(const int16_t *src, int16_t *dst, int dst_stride,
                       int width, int height, vcx_transform_type type)
{
    (void)height;

    switch (type) {
    case VCX_TX_DST7:
        if (width == 4) { vcx_dst7_4x4_inv(src, dst, dst_stride); return; }
        break;
    case VCX_TX_DCT8:
        if (width == 4) { vcx_dct8_4x4_inv(src, dst, dst_stride); return; }
        break;
    case VCX_TX_DCT2:
    default:
        break;
    }

    switch (width) {
    case 4:  vcx_dct2_4x4_inv(src, dst, dst_stride);   break;
    case 8:  vcx_dct2_8x8_inv(src, dst, dst_stride);   break;
    case 16: vcx_dct2_16x16_inv(src, dst, dst_stride);  break;
    case 32: vcx_dct2_32x32_inv(src, dst, dst_stride);  break;
    default:
        if (width >= 32)      vcx_dct2_32x32_inv(src, dst, dst_stride);
        else if (width >= 16) vcx_dct2_16x16_inv(src, dst, dst_stride);
        else if (width >= 8)  vcx_dct2_8x8_inv(src, dst, dst_stride);
        else                  vcx_dct2_4x4_inv(src, dst, dst_stride);
        break;
    }
}
