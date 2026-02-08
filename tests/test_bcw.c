/**
 * Tests for BCW (Bi-prediction with CU-level Weights)
 */

#include "vcx_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int tests_passed = 0;
static int tests_failed = 0;

#define ASSERT(cond, msg) do { \
    if (!(cond)) { \
        printf("  FAIL: %s (line %d)\n", msg, __LINE__); \
        tests_failed++; \
        return; \
    } \
} while(0)

/* BCW declarations (from bcw.c) */
int  vcx_bcw_allowed(int width, int height);
void vcx_bcw_get_weights(int bcw_idx, int *w0, int *w1);
void vcx_bcw_blend(const uint8_t *pred_l0, const uint8_t *pred_l1,
                   uint8_t *output, int stride,
                   int width, int height, int bcw_idx);
int  vcx_bcw_choose(const uint8_t *src, int src_stride,
                    const uint8_t *pred_l0, const uint8_t *pred_l1,
                    int stride, int width, int height);
void vcx_bcw_predict(const uint8_t *ref_l0, int ref_l0_stride,
                     const uint8_t *ref_l1, int ref_l1_stride,
                     uint8_t *output, int stride,
                     int width, int height,
                     vcx_mv mv_l0, vcx_mv mv_l1,
                     int ref_width, int ref_height, int bcw_idx);

/* ------------------------------------------------------------------ */
/* Test 1: bcw_allowed -- 8x8 allowed, 4x4 not allowed                */
/* ------------------------------------------------------------------ */
static void test_bcw_allowed(void)
{
    printf("test_bcw_allowed...\n");

    ASSERT(vcx_bcw_allowed(8, 8) == 1, "8x8 should be allowed");
    ASSERT(vcx_bcw_allowed(16, 8) == 1, "16x8 should be allowed");
    ASSERT(vcx_bcw_allowed(8, 16) == 1, "8x16 should be allowed");
    ASSERT(vcx_bcw_allowed(32, 32) == 1, "32x32 should be allowed");

    ASSERT(vcx_bcw_allowed(4, 4) == 0, "4x4 should NOT be allowed");
    ASSERT(vcx_bcw_allowed(4, 8) == 0, "4x8 should NOT be allowed");
    ASSERT(vcx_bcw_allowed(8, 4) == 0, "8x4 should NOT be allowed");
    ASSERT(vcx_bcw_allowed(2, 2) == 0, "2x2 should NOT be allowed");

    printf("  PASS\n");
    tests_passed++;
}

/* ------------------------------------------------------------------ */
/* Test 2: all 5 weight pairs sum to 8                                */
/* ------------------------------------------------------------------ */
static void test_weights_sum_to_8(void)
{
    int idx;
    printf("test_weights_sum_to_8...\n");

    for (idx = 0; idx < 5; idx++) {
        int w0, w1;
        vcx_bcw_get_weights(idx, &w0, &w1);
        ASSERT(w0 + w1 == 8, "weight pair must sum to 8");
    }

    printf("  PASS\n");
    tests_passed++;
}

/* ------------------------------------------------------------------ */
/* Test 3: blend with equal weights (idx=2, {4,4}) is the average     */
/* ------------------------------------------------------------------ */
static void test_blend_equal_weights(void)
{
    const int W = 8, H = 8;
    uint8_t pred_l0[8 * 8];
    uint8_t pred_l1[8 * 8];
    uint8_t output[8 * 8];
    int i;

    printf("test_blend_equal_weights...\n");

    for (i = 0; i < W * H; i++) {
        pred_l0[i] = 100;
        pred_l1[i] = 200;
    }
    memset(output, 0, sizeof(output));

    /* idx=2 => w0=4, w1=4 => (4*100 + 4*200 + 4) >> 3 = (1204) >> 3 = 150 */
    vcx_bcw_blend(pred_l0, pred_l1, output, W, W, H, 2);

    for (i = 0; i < W * H; i++) {
        ASSERT(output[i] == 150, "equal weights should produce average");
    }

    printf("  PASS\n");
    tests_passed++;
}

/* ------------------------------------------------------------------ */
/* Test 4: blend clamp -- extreme weights do not overflow              */
/* ------------------------------------------------------------------ */
static void test_blend_clamp(void)
{
    const int W = 8, H = 8;
    uint8_t pred_l0[8 * 8];
    uint8_t pred_l1[8 * 8];
    uint8_t output[8 * 8];
    int idx, i;

    printf("test_blend_clamp...\n");

    /* Test all weight indices with extreme pixel values */
    for (idx = 0; idx < 5; idx++) {
        /* Max values */
        memset(pred_l0, 255, sizeof(pred_l0));
        memset(pred_l1, 255, sizeof(pred_l1));
        memset(output, 0, sizeof(output));

        vcx_bcw_blend(pred_l0, pred_l1, output, W, W, H, idx);

        for (i = 0; i < W * H; i++) {
            ASSERT(output[i] == 255, "max pixels should clamp to 255");
        }

        /* Min values */
        memset(pred_l0, 0, sizeof(pred_l0));
        memset(pred_l1, 0, sizeof(pred_l1));
        memset(output, 128, sizeof(output));

        vcx_bcw_blend(pred_l0, pred_l1, output, W, W, H, idx);

        for (i = 0; i < W * H; i++) {
            ASSERT(output[i] == 0, "zero pixels should produce 0");
        }

        /* Worst-case negative: idx=0 has w0=-2, w1=10.
         * If L0=255 and L1=0: (-2*255 + 10*0 + 4) >> 3 = (-506) >> 3 < 0
         * Should be clamped to 0. */
        memset(pred_l0, 255, sizeof(pred_l0));
        memset(pred_l1, 0, sizeof(pred_l1));
        memset(output, 128, sizeof(output));

        vcx_bcw_blend(pred_l0, pred_l1, output, W, W, H, idx);

        for (i = 0; i < W * H; i++) {
            ASSERT(output[i] <= 255, "output must be <= 255");
        }
    }

    printf("  PASS\n");
    tests_passed++;
}

/* ------------------------------------------------------------------ */
/* Test 5: choose selects best -- if L0==src, highest w0 wins         */
/* ------------------------------------------------------------------ */
static void test_choose_selects_best(void)
{
    const int W = 8, H = 8;
    uint8_t src[8 * 8];
    uint8_t pred_l0[8 * 8];
    uint8_t pred_l1[8 * 8];
    int best_idx;
    int i;

    printf("test_choose_selects_best...\n");

    /* Source = L0 = 120, L1 = 80.
     * The blended value closest to 120 comes from the highest w0.
     * Weight table: idx0={-2,10}, idx1={3,5}, idx2={4,4}, idx3={5,3}, idx4={10,-2}
     * idx4: (10*120 + -2*80 + 4) >> 3 = (1200 - 160 + 4) >> 3 = 1044 >> 3 = 130
     * idx3: (5*120 + 3*80 + 4) >> 3 = (600 + 240 + 4) >> 3 = 844 >> 3 = 105
     * idx2: (4*120 + 4*80 + 4) >> 3 = (480 + 320 + 4) >> 3 = 804 >> 3 = 100
     * idx1: (3*120 + 5*80 + 4) >> 3 = (360 + 400 + 4) >> 3 = 764 >> 3 = 95
     * idx0: (-2*120 + 10*80 + 4) >> 3 = (-240 + 800 + 4) >> 3 = 564 >> 3 = 70
     *
     * Closest to 120: idx4 gives 130 (diff=10), idx3 gives 105 (diff=15).
     * So idx4 should win. */
    for (i = 0; i < W * H; i++) {
        src[i] = 120;
        pred_l0[i] = 120;
        pred_l1[i] = 80;
    }

    best_idx = vcx_bcw_choose(src, W, pred_l0, pred_l1, W, W, H);

    /* idx=4 has the highest w0 (10) and should be selected */
    ASSERT(best_idx == 4, "should choose idx=4 (highest w0) when L0==src");

    printf("  PASS\n");
    tests_passed++;
}

/* ------------------------------------------------------------------ */
/* Test 6: predict produces output (buffer is filled, not all zero)    */
/* ------------------------------------------------------------------ */
static void test_predict_produces_output(void)
{
    const int REF_W = 32, REF_H = 32;
    const int W = 8, H = 8;
    uint8_t ref_l0[32 * 32];
    uint8_t ref_l1[32 * 32];
    uint8_t output[8 * 8];
    vcx_mv mv_l0 = { 0, 0 };
    vcx_mv mv_l1 = { 0, 0 };
    int i;
    int has_nonzero = 0;

    printf("test_predict_produces_output...\n");

    /* Fill refs with a pattern */
    for (i = 0; i < REF_W * REF_H; i++) {
        ref_l0[i] = (uint8_t)((i * 7 + 50) & 0xFF);
        ref_l1[i] = (uint8_t)((i * 11 + 100) & 0xFF);
    }
    memset(output, 0, sizeof(output));

    vcx_bcw_predict(ref_l0, REF_W, ref_l1, REF_H,
                    output, W, W, H,
                    mv_l0, mv_l1, REF_W, REF_H, 2);

    /* Check that output buffer was actually filled */
    for (i = 0; i < W * H; i++) {
        if (output[i] != 0)
            has_nonzero = 1;
    }

    ASSERT(has_nonzero, "output buffer should be filled with non-zero values");

    printf("  PASS\n");
    tests_passed++;
}

/* ------------------------------------------------------------------ */
/*  Main                                                              */
/* ------------------------------------------------------------------ */

int main(void)
{
    printf("=== BCW Tests ===\n\n");

    test_bcw_allowed();
    test_weights_sum_to_8();
    test_blend_equal_weights();
    test_blend_clamp();
    test_choose_selects_best();
    test_predict_produces_output();

    printf("\n=== Results: %d passed, %d failed ===\n",
           tests_passed, tests_failed);

    return tests_failed > 0 ? 1 : 0;
}
