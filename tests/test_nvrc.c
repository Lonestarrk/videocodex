#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>
#include "vcx_internal.h"

/* All NVRC types and functions declared in vcx_internal.h */

/* --------------------------------------------------------------- */
/*  Test 1: init produces non-zero weights                          */
/* --------------------------------------------------------------- */

static void test_init_nonzero(void)
{
    printf("Test: init produces non-zero weights... ");

    vcx_nvrc_model model;
    memset(&model, 0, sizeof(model));

    vcx_nvrc_init(&model);

    /* Check frequencies are set to powers of 2 */
    for (int i = 0; i < VCX_NVRC_FOURIER_FEATURES; i++) {
        assert(model.freq[i] == (float)(1 << i));
    }

    /* Check that at least some w1 weights are non-zero */
    int nonzero_w1 = 0;
    for (int i = 0; i < VCX_NVRC_HIDDEN; i++)
        for (int j = 0; j < VCX_NVRC_FOURIER_FEATURES * 4; j++)
            if (model.w1[i][j] != 0.0f) nonzero_w1++;

    assert(nonzero_w1 > VCX_NVRC_HIDDEN * VCX_NVRC_FOURIER_FEATURES * 4 / 2);

    /* Check that at least some w2 weights are non-zero */
    int nonzero_w2 = 0;
    for (int i = 0; i < VCX_NVRC_HIDDEN; i++)
        for (int j = 0; j < VCX_NVRC_HIDDEN; j++)
            if (model.w2[i][j] != 0.0f) nonzero_w2++;

    assert(nonzero_w2 > VCX_NVRC_HIDDEN * VCX_NVRC_HIDDEN / 2);

    /* Check w3 has non-zero entries */
    int nonzero_w3 = 0;
    for (int i = 0; i < VCX_NVRC_HIDDEN; i++)
        if (model.w3[i] != 0.0f) nonzero_w3++;

    assert(nonzero_w3 > 0);

    /* Verify all weights are in [-0.5, 0.5] */
    for (int i = 0; i < VCX_NVRC_HIDDEN; i++) {
        for (int j = 0; j < VCX_NVRC_FOURIER_FEATURES * 4; j++) {
            assert(model.w1[i][j] >= -0.5f && model.w1[i][j] <= 0.5f);
        }
        assert(model.b1[i] >= -0.5f && model.b1[i] <= 0.5f);
    }

    for (int i = 0; i < VCX_NVRC_HIDDEN; i++) {
        for (int j = 0; j < VCX_NVRC_HIDDEN; j++) {
            assert(model.w2[i][j] >= -0.5f && model.w2[i][j] <= 0.5f);
        }
        assert(model.b2[i] >= -0.5f && model.b2[i] <= 0.5f);
    }

    for (int i = 0; i < VCX_NVRC_HIDDEN; i++) {
        assert(model.w3[i] >= -0.5f && model.w3[i] <= 0.5f);
    }
    assert(model.b3 >= -0.5f && model.b3 <= 0.5f);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 2: infer output in [0, 1]                                  */
/* --------------------------------------------------------------- */

static void test_infer_range(void)
{
    printf("Test: infer output in [0, 1]... ");

    vcx_nvrc_model model;
    vcx_nvrc_init(&model);

    /* Test a grid of coordinates */
    float coords[] = { 0.0f, 0.1f, 0.25f, 0.5f, 0.75f, 0.9f, 1.0f };
    int n = 7;

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            float val = vcx_nvrc_infer(&model, coords[i], coords[j]);
            assert(val >= 0.0f && val <= 1.0f);
        }
    }

    /* Test edge cases */
    float edge_val;
    edge_val = vcx_nvrc_infer(&model, 0.0f, 0.0f);
    assert(edge_val >= 0.0f && edge_val <= 1.0f);

    edge_val = vcx_nvrc_infer(&model, 1.0f, 1.0f);
    assert(edge_val >= 0.0f && edge_val <= 1.0f);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 3: render produces valid pixels in [0, 255]                */
/* --------------------------------------------------------------- */

static void test_render_valid(void)
{
    printf("Test: render produces valid pixels... ");

    vcx_nvrc_model model;
    vcx_nvrc_init(&model);

    int width = 8, height = 8;
    uint8_t dst[8 * 8];

    memset(dst, 0xAA, sizeof(dst));
    vcx_nvrc_render(&model, dst, width, width, height);

    for (int i = 0; i < width * height; i++) {
        assert(dst[i] <= 255);  /* Always true for uint8_t, but checks no crash */
    }

    /* Test non-square block */
    uint8_t dst2[4 * 16];
    memset(dst2, 0xBB, sizeof(dst2));
    vcx_nvrc_render(&model, dst2, 4, 4, 16);

    /* Test with stride > width */
    uint8_t dst3[16 * 8];
    memset(dst3, 0xCC, sizeof(dst3));
    vcx_nvrc_render(&model, dst3, 16, 8, 8);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 4: render is deterministic                                 */
/* --------------------------------------------------------------- */

static void test_render_deterministic(void)
{
    printf("Test: render is deterministic... ");

    vcx_nvrc_model model;
    vcx_nvrc_init(&model);

    int width = 8, height = 8;
    uint8_t dst1[8 * 8], dst2[8 * 8];

    memset(dst1, 0, sizeof(dst1));
    memset(dst2, 0xFF, sizeof(dst2));

    vcx_nvrc_render(&model, dst1, width, width, height);
    vcx_nvrc_render(&model, dst2, width, width, height);

    for (int i = 0; i < width * height; i++) {
        assert(dst1[i] == dst2[i]);
    }

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 5: PSNR returns finite value                               */
/* --------------------------------------------------------------- */

static void test_psnr_finite(void)
{
    printf("Test: PSNR returns finite value... ");

    vcx_nvrc_model model;
    vcx_nvrc_init(&model);

    int width = 8, height = 8;
    uint8_t src[8 * 8];

    /* Fill with a gradient pattern */
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
            src[y * width + x] = (uint8_t)((x + y * 10) % 256);

    double psnr = vcx_nvrc_psnr(&model, src, width, width, height);

    /* PSNR should be finite and positive (or at least non-negative) */
    assert(psnr > 0.0);
    assert(psnr < 1000.0);  /* Sanity check: not unreasonably large */

    /* Test with flat source */
    memset(src, 128, sizeof(src));
    psnr = vcx_nvrc_psnr(&model, src, width, width, height);
    assert(psnr > 0.0);
    assert(psnr < 1000.0);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 6: fitting improves or maintains PSNR                      */
/* --------------------------------------------------------------- */

static void test_fit_improves(void)
{
    printf("Test: fitting improves or maintains PSNR... ");

    vcx_nvrc_model model;
    vcx_nvrc_init(&model);

    int width = 4, height = 4;
    uint8_t src[4 * 4];

    /* Simple gradient block */
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
            src[y * width + x] = (uint8_t)(x * 64 + y * 16);

    double psnr_before = vcx_nvrc_psnr(&model, src, width, width, height);

    /* Run fitting with some iterations */
    vcx_nvrc_fit(&model, src, width, width, height, 500);

    double psnr_after = vcx_nvrc_psnr(&model, src, width, width, height);

    /* PSNR should not decrease (random walk only keeps improvements) */
    assert(psnr_after >= psnr_before - 0.001);

    printf("PASS (before=%.2f dB, after=%.2f dB)\n", psnr_before, psnr_after);
}

/* --------------------------------------------------------------- */
/*  Main                                                           */
/* --------------------------------------------------------------- */

int main(void)
{
    test_init_nonzero();
    test_infer_range();
    test_render_valid();
    test_render_deterministic();
    test_psnr_finite();
    test_fit_improves();

    printf("\nAll NVRC tests passed.\n");
    return 0;
}
