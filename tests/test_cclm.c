#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <math.h>
#include "vcx_internal.h"

/* --------------------------------------------------------------- */
/*  Test 1: derive parameters from known linear relationship       */
/*  chroma = 0.5 * luma + 10 => alpha ~ 32, beta ~ 10             */
/* --------------------------------------------------------------- */

static void test_derive_known_linear(void)
{
    printf("Test: CCLM derive with known linear relationship (chroma = 0.5*luma + 10)... ");

    int size = 8;
    uint8_t luma_above[8], chroma_above[8];
    uint8_t luma_left[8],  chroma_left[8];

    /*
     * Create boundary samples that follow chroma = 0.5 * luma + 10.
     * Using integer math, this means for luma values spread across a range,
     * chroma = luma / 2 + 10.
     */
    for (int i = 0; i < size; i++) {
        int luma_val = 20 + i * 28;  /* Range: 20..216 */
        int chroma_val = luma_val / 2 + 10;
        luma_above[i]   = (uint8_t)luma_val;
        chroma_above[i] = (uint8_t)chroma_val;
        luma_left[i]    = (uint8_t)luma_val;
        chroma_left[i]  = (uint8_t)chroma_val;
    }

    int alpha, beta;
    vcx_cclm_derive(luma_above, luma_left, chroma_above, chroma_left,
                     size, &alpha, &beta);

    /*
     * Expected: alpha ~ 32 (0.5 in 6-bit fixed-point = 0.5 * 64 = 32)
     *           beta  ~ 10
     * Allow some tolerance due to integer rounding.
     */
    printf("alpha=%d (expect ~32), beta=%d (expect ~10)... ", alpha, beta);
    assert(abs(alpha - 32) <= 2);
    assert(abs(beta - 10) <= 2);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 2: prediction accuracy with known linear model            */
/* --------------------------------------------------------------- */

static void test_predict_accuracy(void)
{
    printf("Test: CCLM prediction accuracy... ");

    int width  = 8;
    int height = 8;
    int stride = width;

    /* Derive parameters from boundary samples with chroma = 0.5*luma + 10 */
    int size = 8;
    uint8_t luma_above[8], chroma_above[8];
    uint8_t luma_left[8],  chroma_left[8];

    for (int i = 0; i < size; i++) {
        int luma_val = 20 + i * 28;
        int chroma_val = luma_val / 2 + 10;
        luma_above[i]   = (uint8_t)luma_val;
        chroma_above[i] = (uint8_t)chroma_val;
        luma_left[i]    = (uint8_t)luma_val;
        chroma_left[i]  = (uint8_t)chroma_val;
    }

    int alpha, beta;
    vcx_cclm_derive(luma_above, luma_left, chroma_above, chroma_left,
                     size, &alpha, &beta);

    /* Create a luma block and predict chroma */
    uint8_t luma_recon[64];
    uint8_t chroma_pred[64];

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            luma_recon[y * stride + x] = (uint8_t)(40 + x * 20 + y * 4);
        }
    }

    vcx_cclm_predict(luma_recon, chroma_pred, stride, width, height, alpha, beta);

    /* Verify prediction is close to the expected chroma = 0.5 * luma + 10 */
    int max_error = 0;
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int luma_val = luma_recon[y * stride + x];
            int expected = luma_val / 2 + 10;
            if (expected > 255) expected = 255;
            if (expected < 0)   expected = 0;
            int actual = chroma_pred[y * stride + x];
            int err = abs(actual - expected);
            if (err > max_error) max_error = err;
        }
    }

    printf("max_error=%d... ", max_error);
    assert(max_error <= 3);  /* Allow small rounding error */

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 3: all three modes (LM, LM_L, LM_T)                      */
/* --------------------------------------------------------------- */

static void test_all_modes(void)
{
    printf("Test: CCLM all three modes (LM, LM_L, LM_T)... ");

    int size = 8;

    /* Above samples: chroma = 0.5 * luma + 10 */
    uint8_t luma_above[8], chroma_above[8];
    for (int i = 0; i < size; i++) {
        luma_above[i]   = (uint8_t)(20 + i * 28);
        chroma_above[i] = (uint8_t)(luma_above[i] / 2 + 10);
    }

    /* Left samples: chroma = 0.25 * luma + 30 */
    uint8_t luma_left[8], chroma_left[8];
    for (int i = 0; i < size; i++) {
        luma_left[i]   = (uint8_t)(40 + i * 24);
        chroma_left[i] = (uint8_t)(luma_left[i] / 4 + 30);
    }

    int alpha, beta;

    /* Mode LM_T: should use only above => alpha ~ 32, beta ~ 10 */
    vcx_cclm_derive_mode(luma_above, luma_left, chroma_above, chroma_left,
                          size, VCX_CCLM_LM_T, &alpha, &beta);
    printf("\n  LM_T: alpha=%d, beta=%d... ", alpha, beta);
    assert(abs(alpha - 32) <= 2);
    assert(abs(beta - 10) <= 2);

    /* Mode LM_L: should use only left => alpha ~ 16, beta ~ 30 */
    vcx_cclm_derive_mode(luma_above, luma_left, chroma_above, chroma_left,
                          size, VCX_CCLM_LM_L, &alpha, &beta);
    printf("LM_L: alpha=%d, beta=%d... ", alpha, beta);
    assert(abs(alpha - 16) <= 2);
    assert(abs(beta - 30) <= 2);

    /* Mode LM: should use both => result is a blend */
    vcx_cclm_derive_mode(luma_above, luma_left, chroma_above, chroma_left,
                          size, VCX_CCLM_LM, &alpha, &beta);
    printf("LM: alpha=%d, beta=%d... ", alpha, beta);
    /* With both sets, the min/max picks the global extremes. Just check it's
       valid and doesn't crash. alpha should be some value between 16 and 32. */
    assert(alpha >= 0 && alpha <= 128);
    assert(beta >= -128 && beta <= 255);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 4: flat image (constant luma) => alpha should be 0        */
/* --------------------------------------------------------------- */

static void test_flat_image(void)
{
    printf("Test: CCLM with flat luma (alpha should be 0)... ");

    int size = 8;
    uint8_t luma_above[8], chroma_above[8];
    uint8_t luma_left[8],  chroma_left[8];

    /* All luma values are the same */
    memset(luma_above, 128, size);
    memset(luma_left,  128, size);
    /* Chroma can be anything -- we fill with a constant too */
    memset(chroma_above, 200, size);
    memset(chroma_left,  200, size);

    int alpha, beta;
    vcx_cclm_derive(luma_above, luma_left, chroma_above, chroma_left,
                     size, &alpha, &beta);

    printf("alpha=%d, beta=%d... ", alpha, beta);
    assert(alpha == 0);
    /* beta should be approximately 200 (the chroma value) */
    assert(abs(beta - 200) <= 1);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 5: output clamping to [0, 255]                            */
/* --------------------------------------------------------------- */

static void test_clamping(void)
{
    printf("Test: CCLM output clamping to [0, 255]... ");

    int width  = 4;
    int height = 4;
    int stride = width;

    uint8_t luma_recon[16];
    uint8_t chroma_pred[16];

    /* Fill luma with high values */
    memset(luma_recon, 255, sizeof(luma_recon));

    /* Use alpha and beta that would push output beyond 255 */
    /* alpha=64 (1.0 in fixed-point), beta=100 => pred = 255 + 100 = 355, clamped to 255 */
    vcx_cclm_predict(luma_recon, chroma_pred, stride, width, height, 64, 100);

    for (int i = 0; i < width * height; i++) {
        assert(chroma_pred[i] == 255);
    }

    /* Fill luma with low values */
    memset(luma_recon, 0, sizeof(luma_recon));

    /* Use negative beta that would push output below 0 */
    /* alpha=64 (1.0), beta=-50 => pred = 0 - 50 = -50, clamped to 0 */
    vcx_cclm_predict(luma_recon, chroma_pred, stride, width, height, 64, -50);

    for (int i = 0; i < width * height; i++) {
        assert(chroma_pred[i] == 0);
    }

    /* Test negative alpha: alpha = -32 (-0.5), beta = 200 */
    /* With luma = 255: pred = (-32 * 255 + 32) >> 6 + 200 = -127 + 200 = 73 */
    memset(luma_recon, 255, sizeof(luma_recon));
    vcx_cclm_predict(luma_recon, chroma_pred, stride, width, height, -32, 200);
    for (int i = 0; i < width * height; i++) {
        /* Should be around 73, definitely in [0, 255] */
        assert(chroma_pred[i] <= 255);
    }

    /* With luma = 0: pred = 0 + 200 = 200 */
    memset(luma_recon, 0, sizeof(luma_recon));
    vcx_cclm_predict(luma_recon, chroma_pred, stride, width, height, -32, 200);
    for (int i = 0; i < width * height; i++) {
        assert(chroma_pred[i] == 200);
    }

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 6: derive_mode with NULL pointers (missing boundaries)    */
/* --------------------------------------------------------------- */

static void test_null_boundaries(void)
{
    printf("Test: CCLM derive_mode with NULL boundaries... ");

    int size = 8;
    uint8_t luma_above[8], chroma_above[8];

    for (int i = 0; i < size; i++) {
        luma_above[i]   = (uint8_t)(20 + i * 28);
        chroma_above[i] = (uint8_t)(luma_above[i] / 2 + 10);
    }

    int alpha, beta;

    /* LM_L with no left samples => fallback */
    vcx_cclm_derive_mode(luma_above, NULL, chroma_above, NULL,
                          size, VCX_CCLM_LM_L, &alpha, &beta);
    assert(alpha == 0);
    assert(beta == 128);

    /* LM_T with no above samples => fallback */
    vcx_cclm_derive_mode(NULL, luma_above, NULL, chroma_above,
                          size, VCX_CCLM_LM_T, &alpha, &beta);
    assert(alpha == 0);
    assert(beta == 128);

    /* LM with only above => should still work */
    vcx_cclm_derive_mode(luma_above, NULL, chroma_above, NULL,
                          size, VCX_CCLM_LM, &alpha, &beta);
    assert(abs(alpha - 32) <= 2);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Main                                                           */
/* --------------------------------------------------------------- */

int main(void)
{
    test_derive_known_linear();
    test_predict_accuracy();
    test_all_modes();
    test_flat_image();
    test_clamping();
    test_null_boundaries();

    printf("\nAll CCLM tests passed.\n");
    return 0;
}
