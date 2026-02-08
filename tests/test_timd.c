/**
 * VideoCodex - TIMD (Template-based Intra Mode Derivation) tests
 *
 * Tests the TIMD module which derives intra prediction modes from
 * reconstructed template neighbors using SATD matching.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vcx_internal.h"

/* Forward declarations for TIMD functions */
int vcx_timd_satd_4x4(const uint8_t *src, const uint8_t *pred, int stride);
int vcx_timd_derive_mode(const uint8_t *recon, int stride,
                          int x, int y, int width, int height,
                          int frame_width, int frame_height);
int vcx_timd_refine_mode(const uint8_t *recon, int stride,
                          int x, int y, int width, int height,
                          int frame_width, int frame_height,
                          int coarse_mode);

static int pass_count = 0;
static int fail_count = 0;

#define TEST_CHECK(cond, name) do { \
    if (cond) { \
        printf("  %s: PASS\n", name); \
        pass_count++; \
    } else { \
        printf("  %s: FAIL\n", name); \
        fail_count++; \
    } \
} while (0)

/* --------------------------------------------------------------- */
/*  Test 1: DC fallback at x==0 or y==0                             */
/* --------------------------------------------------------------- */

static void test_derive_boundary(void)
{
    printf("test_derive_boundary\n");

    /* Create a small reconstructed frame (16x16) */
    int fw = 16, fh = 16;
    int stride = fw;
    uint8_t *recon = (uint8_t *)calloc(fw * fh, 1);

    /* Fill with some pattern */
    for (int i = 0; i < fw * fh; i++)
        recon[i] = (uint8_t)(128);

    /* Block at x=0: should return DC */
    int mode_x0 = vcx_timd_derive_mode(recon, stride, 0, 4, 4, 4, fw, fh);
    TEST_CHECK(mode_x0 == VCX_INTRA_DC, "x==0 returns DC");

    /* Block at y=0: should return DC */
    int mode_y0 = vcx_timd_derive_mode(recon, stride, 4, 0, 4, 4, fw, fh);
    TEST_CHECK(mode_y0 == VCX_INTRA_DC, "y==0 returns DC");

    /* Block at x=0, y=0: should return DC */
    int mode_00 = vcx_timd_derive_mode(recon, stride, 0, 0, 4, 4, fw, fh);
    TEST_CHECK(mode_00 == VCX_INTRA_DC, "x==0,y==0 returns DC");

    free(recon);
}

/* --------------------------------------------------------------- */
/*  Test 2: constant region yields DC or Planar                     */
/* --------------------------------------------------------------- */

static void test_derive_flat_block(void)
{
    printf("test_derive_flat_block\n");

    /* Create a uniform reconstructed frame */
    int fw = 32, fh = 32;
    int stride = fw;
    uint8_t *recon = (uint8_t *)malloc(fw * fh);
    memset(recon, 100, fw * fh);

    /* Block at (8,8) with size 4x4 in a flat region */
    int mode = vcx_timd_derive_mode(recon, stride, 8, 8, 4, 4, fw, fh);

    /* For a perfectly flat region, DC or Planar should win since
     * they both produce flat output matching the flat template. */
    int is_dc_or_planar = (mode == VCX_INTRA_DC || mode == VCX_INTRA_PLANAR);
    TEST_CHECK(is_dc_or_planar, "flat region -> DC or Planar");

    /* Also test with a different constant value */
    memset(recon, 200, fw * fh);
    mode = vcx_timd_derive_mode(recon, stride, 4, 4, 8, 8, fw, fh);
    is_dc_or_planar = (mode == VCX_INTRA_DC || mode == VCX_INTRA_PLANAR);
    TEST_CHECK(is_dc_or_planar, "flat region (val=200) -> DC or Planar");

    free(recon);
}

/* --------------------------------------------------------------- */
/*  Test 3: identical blocks produce SATD == 0                       */
/* --------------------------------------------------------------- */

static void test_satd_zero(void)
{
    printf("test_satd_zero\n");

    /* Two identical 4x4 blocks */
    uint8_t block[4 * 4];
    for (int i = 0; i < 16; i++)
        block[i] = (uint8_t)(50 + i * 3);

    int satd = vcx_timd_satd_4x4(block, block, 4);
    TEST_CHECK(satd == 0, "identical blocks -> SATD==0");

    /* Also test with all-zero blocks */
    uint8_t zeros[16];
    memset(zeros, 0, sizeof(zeros));
    satd = vcx_timd_satd_4x4(zeros, zeros, 4);
    TEST_CHECK(satd == 0, "all-zero blocks -> SATD==0");

    /* All 255 */
    uint8_t full[16];
    memset(full, 255, sizeof(full));
    satd = vcx_timd_satd_4x4(full, full, 4);
    TEST_CHECK(satd == 0, "all-255 blocks -> SATD==0");
}

/* --------------------------------------------------------------- */
/*  Test 4: different blocks produce SATD > 0                        */
/* --------------------------------------------------------------- */

static void test_satd_nonzero(void)
{
    printf("test_satd_nonzero\n");

    uint8_t src[16], pred[16];

    /* Block A: constant 100 */
    memset(src, 100, sizeof(src));
    /* Block B: constant 200 */
    memset(pred, 200, sizeof(pred));

    int satd = vcx_timd_satd_4x4(src, pred, 4);
    TEST_CHECK(satd > 0, "different constant blocks -> SATD>0");

    /* Test with gradient vs flat */
    for (int i = 0; i < 16; i++) {
        src[i] = (uint8_t)(i * 16);
        pred[i] = 128;
    }
    satd = vcx_timd_satd_4x4(src, pred, 4);
    TEST_CHECK(satd > 0, "gradient vs flat -> SATD>0");

    /* Test with opposite blocks */
    for (int i = 0; i < 16; i++) {
        src[i] = (uint8_t)i;
        pred[i] = (uint8_t)(255 - i);
    }
    satd = vcx_timd_satd_4x4(src, pred, 4);
    TEST_CHECK(satd > 0, "opposite blocks -> SATD>0");
}

/* --------------------------------------------------------------- */
/*  Test 5: refine with Planar passes through unchanged              */
/* --------------------------------------------------------------- */

static void test_refine_planar_passthrough(void)
{
    printf("test_refine_planar_passthrough\n");

    int fw = 32, fh = 32;
    int stride = fw;
    uint8_t *recon = (uint8_t *)malloc(fw * fh);
    memset(recon, 128, fw * fh);

    /* Planar (mode 0) is non-angular, should be returned unchanged */
    int refined = vcx_timd_refine_mode(recon, stride, 8, 8, 4, 4, fw, fh,
                                        VCX_INTRA_PLANAR);
    TEST_CHECK(refined == VCX_INTRA_PLANAR, "Planar refines to Planar");

    /* DC (mode 1) is also non-angular, should be returned unchanged */
    refined = vcx_timd_refine_mode(recon, stride, 8, 8, 4, 4, fw, fh,
                                    VCX_INTRA_DC);
    TEST_CHECK(refined == VCX_INTRA_DC, "DC refines to DC");

    free(recon);
}

/* --------------------------------------------------------------- */
/*  Test 6: angular refinement stays within +/- 2 of input           */
/* --------------------------------------------------------------- */

static void test_refine_angular(void)
{
    printf("test_refine_angular\n");

    int fw = 32, fh = 32;
    int stride = fw;
    uint8_t *recon = (uint8_t *)malloc(fw * fh);

    /* Fill with a gradient pattern to give angular modes something to work with */
    for (int y = 0; y < fh; y++)
        for (int x = 0; x < fw; x++)
            recon[y * stride + x] = (uint8_t)((x * 4 + y * 2) % 256);

    /* Test several angular modes */
    int test_modes[] = { 10, 20, 30, 50, 70, 90 };
    int num_tests = 6;
    int all_within_range = 1;

    for (int t = 0; t < num_tests; t++) {
        int coarse = test_modes[t];
        int refined = vcx_timd_refine_mode(recon, stride, 8, 8, 4, 4,
                                            fw, fh, coarse);

        int delta = refined - coarse;
        if (delta < -2 || delta > 2) {
            all_within_range = 0;
            printf("    mode %d refined to %d (delta=%d)\n", coarse, refined, delta);
        }
    }
    TEST_CHECK(all_within_range, "angular refinement within +/-2");

    /* Edge case: angular mode at lower boundary (mode 2) */
    {
        int refined = vcx_timd_refine_mode(recon, stride, 8, 8, 4, 4,
                                            fw, fh, VCX_INTRA_ANGULAR_BASE);
        int delta = refined - VCX_INTRA_ANGULAR_BASE;
        int ok = (delta >= -2 && delta <= 2) &&
                 (refined >= VCX_INTRA_ANGULAR_BASE);
        TEST_CHECK(ok, "refinement at angular lower bound");
    }

    /* Edge case: angular mode at upper boundary */
    {
        int last_angular = VCX_INTRA_ANGULAR_BASE + VCX_INTRA_NUM_ANGULAR - 1;
        int refined = vcx_timd_refine_mode(recon, stride, 8, 8, 4, 4,
                                            fw, fh, last_angular);
        int delta = refined - last_angular;
        int ok = (delta >= -2 && delta <= 2) &&
                 (refined < VCX_INTRA_ANGULAR_BASE + VCX_INTRA_NUM_ANGULAR);
        TEST_CHECK(ok, "refinement at angular upper bound");
    }

    free(recon);
}

/* --------------------------------------------------------------- */
/*  Main                                                           */
/* --------------------------------------------------------------- */

int main(void)
{
    printf("=== TIMD Tests ===\n\n");

    test_derive_boundary();
    test_derive_flat_block();
    test_satd_zero();
    test_satd_nonzero();
    test_refine_planar_passthrough();
    test_refine_angular();

    printf("\n=== Results: %d passed, %d failed ===\n", pass_count, fail_count);

    return (fail_count > 0) ? 1 : 0;
}
