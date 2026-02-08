/**
 * VideoCodex - CIIP (Combined Inter-Intra Prediction) tests
 *
 * Tests the CIIP module: allowance checks, weight map generation,
 * blending, full prediction pipeline, and RD cost computation.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vcx_internal.h"

/* CIIP function declarations (from ciip.c) */
int  vcx_ciip_allowed(int width, int height, int is_bi_pred);
void vcx_ciip_weight(int width, int height, uint8_t *weight_map);
void vcx_ciip_blend(const uint8_t *inter_pred, const uint8_t *intra_pred,
                    uint8_t *output, int stride,
                    int width, int height,
                    const uint8_t *weight_map);
void vcx_ciip_predict(const uint8_t *ref, int ref_stride,
                      const uint8_t *above, const uint8_t *left,
                      uint8_t *output, int stride,
                      int width, int height,
                      vcx_mv mv, int ref_width, int ref_height);
double vcx_ciip_rd_cost(const uint8_t *src, int src_stride,
                        const uint8_t *ref, int ref_stride,
                        const uint8_t *above, const uint8_t *left,
                        int width, int height,
                        vcx_mv mv, int ref_width, int ref_height);

static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        printf("FAIL: %s\n", msg); \
        g_fail = 1; \
        return; \
    } \
} while (0)

/* --------------------------------------------------------------- */
/*  Test 1: vcx_ciip_allowed                                       */
/*  8x8 allowed, 4x4 not, bi-pred not                              */
/* --------------------------------------------------------------- */

static void test_ciip_allowed(void)
{
    printf("Test: CIIP allowed checks... ");

    /* 8x8, single-ref => allowed */
    CHECK(vcx_ciip_allowed(8, 8, 0) == 1,
          "8x8 single-ref should be allowed");

    /* 16x16, single-ref => allowed */
    CHECK(vcx_ciip_allowed(16, 16, 0) == 1,
          "16x16 single-ref should be allowed");

    /* 4x4, single-ref => not allowed (too small) */
    CHECK(vcx_ciip_allowed(4, 4, 0) == 0,
          "4x4 should NOT be allowed");

    /* 4x8 => not allowed (width < 8) */
    CHECK(vcx_ciip_allowed(4, 8, 0) == 0,
          "4x8 should NOT be allowed (width < 8)");

    /* 8x4 => not allowed (height < 8) */
    CHECK(vcx_ciip_allowed(8, 4, 0) == 0,
          "8x4 should NOT be allowed (height < 8)");

    /* 8x8, bi-pred => not allowed */
    CHECK(vcx_ciip_allowed(8, 8, 1) == 0,
          "8x8 bi-pred should NOT be allowed");

    /* 32x32, bi-pred => not allowed */
    CHECK(vcx_ciip_allowed(32, 32, 1) == 0,
          "32x32 bi-pred should NOT be allowed");

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 2: weight map corners have high intra weight               */
/* --------------------------------------------------------------- */

static void test_weight_map_corners(void)
{
    printf("Test: CIIP weight map corners have high intra weight... ");

    int size = 16;
    uint8_t *wmap = (uint8_t *)malloc(size * size);
    CHECK(wmap != NULL, "malloc failed");

    vcx_ciip_weight(size, size, wmap);

    /* Top-left corner (0,0): wx=3, wy=3, w=(3+3)/2=3 */
    CHECK(wmap[0 * size + 0] >= 2,
          "top-left corner should have high intra weight");

    /* Top-right corner (0, size-1): wx=0, wy=3, w=(0+3)/2=1 */
    /* Should be moderate */
    CHECK(wmap[0 * size + (size - 1)] <= wmap[0 * size + 0],
          "top-right should have <= weight than top-left");

    /* Bottom-left corner (size-1, 0): wx=3, wy=0, w=(3+0)/2=1 */
    CHECK(wmap[(size - 1) * size + 0] <= wmap[0 * size + 0],
          "bottom-left should have <= weight than top-left");

    /* Corner (0,0) should have the maximum weight value */
    int max_w = 0;
    for (int i = 0; i < size * size; i++) {
        if (wmap[i] > max_w) max_w = wmap[i];
    }
    CHECK(wmap[0] == max_w,
          "top-left corner should have maximum weight");

    free(wmap);
    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 3: weight map center should have low intra weight          */
/* --------------------------------------------------------------- */

static void test_weight_map_center(void)
{
    printf("Test: CIIP weight map center has low intra weight... ");

    int size = 16;
    uint8_t *wmap = (uint8_t *)malloc(size * size);
    CHECK(wmap != NULL, "malloc failed");

    vcx_ciip_weight(size, size, wmap);

    /* Center pixel (8, 8): both x >= 3 and y >= 3, so wx=0, wy=0, w=0 */
    int cx = size / 2;
    int cy = size / 2;
    CHECK(wmap[cy * size + cx] == 0,
          "center should have zero intra weight (full inter)");

    /* Also check a pixel well inside (4, 4): wx=0, wy=0, w=0 */
    CHECK(wmap[4 * size + 4] == 0,
          "interior pixel (4,4) should have zero intra weight");

    free(wmap);
    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 4: blend with uniform weight=2 => average of inter/intra  */
/* --------------------------------------------------------------- */

static void test_blend_equal(void)
{
    printf("Test: CIIP blend with weight=2 gives average... ");

    int width  = 8;
    int height = 8;
    int stride = width;

    uint8_t inter_pred[64], intra_pred[64], output[64], wmap[64];

    memset(inter_pred, 100, sizeof(inter_pred));
    memset(intra_pred, 200, sizeof(intra_pred));
    memset(wmap, 2, sizeof(wmap));  /* weight = 2 everywhere */
    memset(output, 0, sizeof(output));

    vcx_ciip_blend(inter_pred, intra_pred, output, stride,
                   width, height, wmap);

    /* With w=2: out = (2*200 + 2*100 + 2) >> 2 = (400 + 200 + 2) >> 2 = 150 */
    for (int i = 0; i < width * height; i++) {
        CHECK(output[i] == 150,
              "blend with w=2 should give (intra+inter)/2 = 150");
    }

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 5: full prediction produces non-zero output                */
/* --------------------------------------------------------------- */

static void test_predict_produces_output(void)
{
    printf("Test: CIIP predict fills output buffer... ");

    int size = 8;
    int ref_size = 32;

    /* Create a reference frame with a gradient pattern */
    uint8_t *ref = (uint8_t *)calloc(ref_size * ref_size, 1);
    CHECK(ref != NULL, "malloc failed");
    for (int y = 0; y < ref_size; y++)
        for (int x = 0; x < ref_size; x++)
            ref[y * ref_size + x] = (uint8_t)((x + y) % 256);

    /* Intra reference samples (above and left need size+1 entries for Planar) */
    uint8_t above[64], left[64];
    memset(above, 128, sizeof(above));
    memset(left, 128, sizeof(left));

    /* Output buffer filled with sentinel value */
    uint8_t output[64];
    memset(output, 0xAA, sizeof(output));

    vcx_mv mv = { 0, 0 };
    vcx_ciip_predict(ref, ref_size, above, left,
                     output, size, size, size,
                     mv, ref_size, ref_size);

    /* Check that at least some output pixels changed from sentinel */
    int changed = 0;
    for (int i = 0; i < size * size; i++) {
        if (output[i] != 0xAA)
            changed++;
    }
    CHECK(changed > 0,
          "CIIP predict should fill the output buffer");

    free(ref);
    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 6: RD cost is non-negative                                 */
/* --------------------------------------------------------------- */

static void test_rd_cost_nonneg(void)
{
    printf("Test: CIIP RD cost is non-negative... ");

    int size = 8;
    int ref_size = 32;

    /* Source block */
    uint8_t src[64];
    for (int i = 0; i < 64; i++)
        src[i] = (uint8_t)(i * 3 + 10);

    /* Reference frame */
    uint8_t *ref = (uint8_t *)calloc(ref_size * ref_size, 1);
    CHECK(ref != NULL, "malloc failed");
    for (int y = 0; y < ref_size; y++)
        for (int x = 0; x < ref_size; x++)
            ref[y * ref_size + x] = (uint8_t)((x * 2 + y) % 256);

    /* Intra references */
    uint8_t above[64], left[64];
    memset(above, 128, sizeof(above));
    memset(left, 128, sizeof(left));

    vcx_mv mv = { 0, 0 };
    double cost = vcx_ciip_rd_cost(src, size, ref, ref_size,
                                   above, left, size, size,
                                   mv, ref_size, ref_size);

    CHECK(cost >= 0.0,
          "RD cost must be non-negative");

    /* Also verify perfect match gives zero cost */
    /* Generate CIIP prediction, then use it as source */
    uint8_t pred[64];
    memset(pred, 0, sizeof(pred));
    vcx_ciip_predict(ref, ref_size, above, left,
                     pred, size, size, size,
                     mv, ref_size, ref_size);

    double zero_cost = vcx_ciip_rd_cost(pred, size, ref, ref_size,
                                        above, left, size, size,
                                        mv, ref_size, ref_size);
    CHECK(zero_cost >= 0.0,
          "RD cost for perfect match must be >= 0");
    CHECK(zero_cost < 1.0,
          "RD cost for perfect match should be ~0");

    free(ref);
    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Main                                                           */
/* --------------------------------------------------------------- */

int main(void)
{
    test_ciip_allowed();
    test_weight_map_corners();
    test_weight_map_center();
    test_blend_equal();
    test_predict_produces_output();
    test_rd_cost_nonneg();

    if (g_fail) {
        printf("\nSome CIIP tests FAILED.\n");
        return 1;
    }

    printf("\nAll CIIP tests passed.\n");
    return 0;
}
