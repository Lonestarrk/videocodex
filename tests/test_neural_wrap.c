/**
 * Tests for Neural Wrapping (perceptual video compression)
 *
 * Verifies that the neural wrap module produces valid, monotonic LUTs,
 * that forward/inverse round-trips preserve pixel values (within +/-1),
 * that the forward mapping is a non-identity transform, that content
 * adaptation preserves LUT validity, and that the perceptual distortion
 * metric behaves correctly.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <math.h>
#include "vcx_internal.h"

/* All Neural Wrap types and functions declared in vcx_internal.h */

/* ------------------------------------------------------------------ */
/*  Test 1: default LUTs are monotonic                                 */
/* ------------------------------------------------------------------ */

static void test_default_lut(void)
{
    printf("Test: default LUTs are monotonic... ");

    vcx_neural_wrap nw;
    vcx_nw_init_default(&nw);

    /* Forward LUT must be monotonically non-decreasing */
    for (int i = 1; i < VCX_NW_LUT_SIZE; i++) {
        assert(nw.fwd_lut[i] >= nw.fwd_lut[i - 1]);
    }

    /* Inverse LUT must also be monotonically non-decreasing */
    for (int i = 1; i < VCX_NW_LUT_SIZE; i++) {
        assert(nw.inv_lut[i] >= nw.inv_lut[i - 1]);
    }

    /* Endpoints should map to endpoints */
    assert(nw.fwd_lut[0] == 0);
    assert(nw.fwd_lut[255] == 255);
    assert(nw.inv_lut[0] == 0);
    assert(nw.inv_lut[255] == 255);

    /* Verify parameters were set */
    assert(nw.spatial_sigma > 1.9f && nw.spatial_sigma < 2.1f);
    assert(nw.contrast_gain > 1.4f && nw.contrast_gain < 1.6f);

    printf("PASS\n");
}

/* ------------------------------------------------------------------ */
/*  Test 2: forward then inverse round-trip is within +/-1             */
/* ------------------------------------------------------------------ */

static void test_fwd_inv_roundtrip(void)
{
    printf("Test: forward+inverse round-trip within +/-1... ");

    vcx_neural_wrap nw;
    vcx_nw_init_default(&nw);

    int width = 16, height = 16, stride = 16;
    uint8_t src[16 * 16];
    uint8_t warped[16 * 16];
    uint8_t recovered[16 * 16];

    /* Fill with a ramp covering the full range */
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            src[y * stride + x] = (uint8_t)((y * width + x) & 0xFF);
        }
    }

    vcx_nw_forward(src, warped, stride, width, height, &nw);
    vcx_nw_inverse(warped, recovered, stride, width, height, &nw);

    /* Each recovered pixel should be within +/-1 of the original */
    int max_err = 0;
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int diff = (int)recovered[y * stride + x] - (int)src[y * stride + x];
            if (diff < 0) diff = -diff;
            if (diff > max_err) max_err = diff;
            assert(diff <= 1);
        }
    }

    /* Also test all 256 individual values */
    for (int v = 0; v < 256; v++) {
        int m = nw.fwd_lut[v];
        int r = nw.inv_lut[m];
        int diff = (r > v) ? (r - v) : (v - r);
        assert(diff <= 1);
    }

    printf("PASS (max_err=%d)\n", max_err);
}

/* ------------------------------------------------------------------ */
/*  Test 3: forward warp applies a non-identity mapping                */
/* ------------------------------------------------------------------ */

static void test_forward_applies(void)
{
    printf("Test: forward warp is non-identity... ");

    vcx_neural_wrap nw;
    vcx_nw_init_default(&nw);

    int width = 16, height = 16, stride = 16;
    uint8_t src[16 * 16];
    uint8_t warped[16 * 16];

    /* Fill with a ramp */
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            src[y * stride + x] = (uint8_t)((y * width + x) & 0xFF);
        }
    }

    vcx_nw_forward(src, warped, stride, width, height, &nw);

    /* At least some pixels should change (gamma curve != identity) */
    int num_changed = 0;
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            if (warped[y * stride + x] != src[y * stride + x]) {
                num_changed++;
            }
        }
    }

    /* The gamma-like curve should change most non-trivial values.
     * We expect a substantial number of pixels to differ. */
    assert(num_changed > 0);

    /* Also verify that mid-range values are shifted upward by the gamma
     * curve (dark expansion): fwd_lut[128] > 128 because input^(1/2.2)
     * for input 0.502 gives ~0.727. */
    assert(nw.fwd_lut[128] > 128);

    printf("PASS (changed=%d/%d)\n", num_changed, width * height);
}

/* ------------------------------------------------------------------ */
/*  Test 4: adapted LUTs are still monotonic                           */
/* ------------------------------------------------------------------ */

static void test_adapt_produces_valid(void)
{
    printf("Test: adapted LUTs are still monotonic... ");

    vcx_neural_wrap nw;
    vcx_nw_init_default(&nw);

    int width = 32, height = 32, stride = 32;
    uint8_t src[32 * 32];

    /* Create a bimodal source: half dark, half bright */
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            if (y < height / 2)
                src[y * stride + x] = 30 + (uint8_t)(x % 20);
            else
                src[y * stride + x] = 200 + (uint8_t)(x % 30);
        }
    }

    vcx_nw_adapt(&nw, src, stride, width, height);

    /* Forward LUT must remain monotonically non-decreasing */
    for (int i = 1; i < VCX_NW_LUT_SIZE; i++) {
        assert(nw.fwd_lut[i] >= nw.fwd_lut[i - 1]);
    }

    /* Inverse LUT must remain monotonically non-decreasing */
    for (int i = 1; i < VCX_NW_LUT_SIZE; i++) {
        assert(nw.inv_lut[i] >= nw.inv_lut[i - 1]);
    }

    /* Endpoints should still be preserved */
    assert(nw.fwd_lut[0] == 0);
    assert(nw.fwd_lut[255] == 255);

    /* Also test with uniform content */
    memset(src, 128, sizeof(src));
    vcx_nw_adapt(&nw, src, stride, width, height);

    for (int i = 1; i < VCX_NW_LUT_SIZE; i++) {
        assert(nw.fwd_lut[i] >= nw.fwd_lut[i - 1]);
    }
    for (int i = 1; i < VCX_NW_LUT_SIZE; i++) {
        assert(nw.inv_lut[i] >= nw.inv_lut[i - 1]);
    }

    /* Test with gradient content */
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            src[y * stride + x] = (uint8_t)((y * width + x) % 256);
        }
    }
    vcx_nw_adapt(&nw, src, stride, width, height);

    for (int i = 1; i < VCX_NW_LUT_SIZE; i++) {
        assert(nw.fwd_lut[i] >= nw.fwd_lut[i - 1]);
    }
    for (int i = 1; i < VCX_NW_LUT_SIZE; i++) {
        assert(nw.inv_lut[i] >= nw.inv_lut[i - 1]);
    }

    printf("PASS\n");
}

/* ------------------------------------------------------------------ */
/*  Test 5: perceptual distortion is non-negative                      */
/* ------------------------------------------------------------------ */

static void test_perceptual_dist_nonneg(void)
{
    printf("Test: perceptual distortion is non-negative... ");

    vcx_neural_wrap nw;
    vcx_nw_init_default(&nw);

    int width = 16, height = 16, stride = 16;
    uint8_t a[16 * 16];
    uint8_t b[16 * 16];

    /* Test various image pairs */

    /* Identical images */
    memset(a, 128, sizeof(a));
    memset(b, 128, sizeof(b));
    double dist = vcx_nw_perceptual_distortion(a, b, stride, width, height, &nw);
    assert(dist >= 0.0);

    /* All-black vs all-white */
    memset(a, 0, sizeof(a));
    memset(b, 255, sizeof(b));
    dist = vcx_nw_perceptual_distortion(a, b, stride, width, height, &nw);
    assert(dist >= 0.0);
    assert(dist > 0.0);  /* Must be positive for different images */

    /* Gradient vs constant */
    for (int i = 0; i < 16 * 16; i++) {
        a[i] = (uint8_t)(i & 0xFF);
        b[i] = 128;
    }
    dist = vcx_nw_perceptual_distortion(a, b, stride, width, height, &nw);
    assert(dist >= 0.0);

    /* Random-ish pattern vs another */
    for (int i = 0; i < 16 * 16; i++) {
        a[i] = (uint8_t)((i * 73 + 17) & 0xFF);
        b[i] = (uint8_t)((i * 51 + 93) & 0xFF);
    }
    dist = vcx_nw_perceptual_distortion(a, b, stride, width, height, &nw);
    assert(dist >= 0.0);

    printf("PASS\n");
}

/* ------------------------------------------------------------------ */
/*  Test 6: identical images produce distortion near zero              */
/* ------------------------------------------------------------------ */

static void test_identical_zero_dist(void)
{
    printf("Test: identical images -> distortion near zero... ");

    vcx_neural_wrap nw;
    vcx_nw_init_default(&nw);

    int width = 16, height = 16, stride = 16;
    uint8_t img[16 * 16];

    /* Constant block */
    memset(img, 128, sizeof(img));
    double dist = vcx_nw_perceptual_distortion(img, img, stride, width, height, &nw);
    assert(dist >= 0.0);
    assert(dist < 0.001);

    /* Gradient block */
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            img[y * stride + x] = (uint8_t)(x * 16 + y);
        }
    }
    dist = vcx_nw_perceptual_distortion(img, img, stride, width, height, &nw);
    assert(dist >= 0.0);
    assert(dist < 0.001);

    /* All-zeros */
    memset(img, 0, sizeof(img));
    dist = vcx_nw_perceptual_distortion(img, img, stride, width, height, &nw);
    assert(dist >= 0.0);
    assert(dist < 0.001);

    /* All-255 */
    memset(img, 255, sizeof(img));
    dist = vcx_nw_perceptual_distortion(img, img, stride, width, height, &nw);
    assert(dist >= 0.0);
    assert(dist < 0.001);

    /* Random-ish pattern (same image for both orig and recon) */
    for (int i = 0; i < 16 * 16; i++) {
        img[i] = (uint8_t)((i * 37 + 59) & 0xFF);
    }
    dist = vcx_nw_perceptual_distortion(img, img, stride, width, height, &nw);
    assert(dist >= 0.0);
    assert(dist < 0.001);

    printf("PASS\n");
}

/* ------------------------------------------------------------------ */
/*  Main                                                               */
/* ------------------------------------------------------------------ */

int main(void)
{
    test_default_lut();
    test_fwd_inv_roundtrip();
    test_forward_applies();
    test_adapt_produces_valid();
    test_perceptual_dist_nonneg();
    test_identical_zero_dist();

    printf("\nAll neural wrap tests passed.\n");
    return 0;
}
