#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include "vcx_internal.h"

/* --------------------------------------------------------------- */
/*  Test 1: mask weights are in [0, 64] for all angle/offset combos */
/* --------------------------------------------------------------- */

static void test_mask_range(void)
{
    printf("Test: GPM mask weights in [0, 64] range... ");

    int sizes[] = { 4, 8, 16 };
    int num_sizes = 3;

    for (int s = 0; s < num_sizes; s++) {
        int size = sizes[s];
        uint8_t *mask = (uint8_t *)malloc(size * size);
        assert(mask);

        for (int a = 0; a < VCX_GPM_NUM_ANGLES; a++) {
            for (int o = 0; o < VCX_GPM_NUM_OFFSETS; o++) {
                vcx_gpm_compute_mask(a, o, mask, size, size);

                for (int i = 0; i < size * size; i++) {
                    assert(mask[i] <= 64);
                }
            }
        }

        free(mask);
    }

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 2: mask symmetry -- angle 0 and angle 180 are complementary */
/*                                                                   */
/*  For the same offset index, angle 180 should produce the mirror   */
/*  of angle 0: mask_180[y][x] = 64 - mask_0[y][x] approximately.   */
/* --------------------------------------------------------------- */

static void test_mask_symmetry(void)
{
    printf("Test: GPM mask symmetry (angle 0 vs 180 are complementary)... ");

    int size = 8;
    uint8_t *mask0   = (uint8_t *)malloc(size * size);
    uint8_t *mask180 = (uint8_t *)malloc(size * size);
    assert(mask0 && mask180);

    /* angle_idx 0 => 0 degrees, angle_idx 4 => 180 degrees */
    for (int o = 0; o < VCX_GPM_NUM_OFFSETS; o++) {
        vcx_gpm_compute_mask(0, o, mask0, size, size);
        vcx_gpm_compute_mask(4, o, mask180, size, size);

        for (int i = 0; i < size * size; i++) {
            int sum = (int)mask0[i] + (int)mask180[i];
            /* The sum should be close to 64 (complementary weights) */
            assert(abs(sum - 64) <= 1);
        }
    }

    free(mask0);
    free(mask180);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 3: blending with uniform mask=0 (all pred1)                */
/* --------------------------------------------------------------- */

static void test_blend_mask_zero(void)
{
    printf("Test: GPM blend with mask=0 (output == pred1)... ");

    int width  = 8;
    int height = 8;
    int stride = width;

    uint8_t pred0[64], pred1[64], output[64], mask[64];

    /* Fill pred0 with 100, pred1 with 200, mask with 0 */
    memset(pred0, 100, sizeof(pred0));
    memset(pred1, 200, sizeof(pred1));
    memset(mask,    0, sizeof(mask));
    memset(output,  0, sizeof(output));

    vcx_gpm_predict(pred0, pred1, output, mask, stride, width, height);

    /* With w=0: out = (100*0 + 200*64 + 32) >> 6 = 200 */
    for (int i = 0; i < width * height; i++) {
        assert(output[i] == 200);
    }

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 4: blending with uniform mask=64 (all pred0)               */
/* --------------------------------------------------------------- */

static void test_blend_mask_64(void)
{
    printf("Test: GPM blend with mask=64 (output == pred0)... ");

    int width  = 8;
    int height = 8;
    int stride = width;

    uint8_t pred0[64], pred1[64], output[64], mask[64];

    memset(pred0, 150, sizeof(pred0));
    memset(pred1,  50, sizeof(pred1));
    memset(mask,   64, sizeof(mask));
    memset(output,  0, sizeof(output));

    vcx_gpm_predict(pred0, pred1, output, mask, stride, width, height);

    /* With w=64: out = (150*64 + 50*0 + 32) >> 6 = 150 */
    for (int i = 0; i < width * height; i++) {
        assert(output[i] == 150);
    }

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 5: blending with uniform mask=32 (equal blend)             */
/* --------------------------------------------------------------- */

static void test_blend_mask_32(void)
{
    printf("Test: GPM blend with mask=32 (equal blend)... ");

    int width  = 4;
    int height = 4;
    int stride = width;

    uint8_t pred0[16], pred1[16], output[16], mask[16];

    memset(pred0, 100, sizeof(pred0));
    memset(pred1, 200, sizeof(pred1));
    memset(mask,   32, sizeof(mask));
    memset(output,  0, sizeof(output));

    vcx_gpm_predict(pred0, pred1, output, mask, stride, width, height);

    /* With w=32: out = (100*32 + 200*32 + 32) >> 6 = (3200 + 6400 + 32) >> 6 = 150 */
    for (int i = 0; i < width * height; i++) {
        assert(output[i] == 150);
    }

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 6: blending output clamping to [0, 255]                    */
/* --------------------------------------------------------------- */

static void test_blend_clamping(void)
{
    printf("Test: GPM blend output is clamped to [0, 255]... ");

    int width  = 4;
    int height = 4;
    int stride = width;

    uint8_t pred0[16], pred1[16], output[16], mask[16];

    /* Test with maximum pixel values */
    memset(pred0, 255, sizeof(pred0));
    memset(pred1, 255, sizeof(pred1));
    memset(mask,   64, sizeof(mask));
    memset(output,  0, sizeof(output));

    vcx_gpm_predict(pred0, pred1, output, mask, stride, width, height);

    for (int i = 0; i < width * height; i++) {
        assert(output[i] == 255);
    }

    /* Test with zero pixel values */
    memset(pred0, 0, sizeof(pred0));
    memset(pred1, 0, sizeof(pred1));
    memset(mask, 32, sizeof(mask));
    memset(output, 128, sizeof(output));

    vcx_gpm_predict(pred0, pred1, output, mask, stride, width, height);

    for (int i = 0; i < width * height; i++) {
        assert(output[i] == 0);
    }

    /* Test all possible mask weights with extreme pixel values */
    for (int w = 0; w <= 64; w++) {
        memset(pred0, 255, sizeof(pred0));
        memset(pred1, 255, sizeof(pred1));
        mask[0] = (uint8_t)w;

        vcx_gpm_predict(pred0, pred1, output, mask, 1, 1, 1);
        assert(output[0] <= 255);

        memset(pred0, 0, sizeof(pred0));
        memset(pred1, 0, sizeof(pred1));

        vcx_gpm_predict(pred0, pred1, output, mask, 1, 1, 1);
        assert(output[0] == 0);
    }

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 7: different block sizes (4x4, 8x8, 16x16)                */
/* --------------------------------------------------------------- */

static void test_block_sizes(void)
{
    printf("Test: GPM with different block sizes (4x4, 8x8, 16x16)... ");

    int sizes[] = { 4, 8, 16 };
    int num_sizes = 3;

    for (int s = 0; s < num_sizes; s++) {
        int size = sizes[s];
        int n = size * size;

        uint8_t *pred0  = (uint8_t *)malloc(n);
        uint8_t *pred1  = (uint8_t *)malloc(n);
        uint8_t *output = (uint8_t *)malloc(n);
        uint8_t *mask   = (uint8_t *)malloc(n);
        assert(pred0 && pred1 && output && mask);

        /* Fill with distinct patterns */
        for (int i = 0; i < n; i++) {
            pred0[i] = (uint8_t)(i % 256);
            pred1[i] = (uint8_t)((255 - i) % 256);
        }

        /* Compute a mask and blend */
        vcx_gpm_compute_mask(1, 4, mask, size, size);  /* 45 degrees, middle offset */
        vcx_gpm_predict(pred0, pred1, output, mask, size, size, size);

        /* Verify output is within [0, 255] and that the blend is consistent */
        for (int i = 0; i < n; i++) {
            int w  = mask[i];
            int p0 = pred0[i];
            int p1 = pred1[i];
            int expected = (p0 * w + p1 * (64 - w) + 32) >> 6;
            if (expected < 0)   expected = 0;
            if (expected > 255) expected = 255;
            assert(output[i] == (uint8_t)expected);
        }

        free(pred0);
        free(pred1);
        free(output);
        free(mask);
    }

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 8: mask has spatial variation (not all same weight)         */
/* --------------------------------------------------------------- */

static void test_mask_spatial_variation(void)
{
    printf("Test: GPM mask has spatial variation (not uniform)... ");

    int size = 16;
    uint8_t *mask = (uint8_t *)malloc(size * size);
    assert(mask);

    /* For a non-degenerate angle (e.g., 45 degrees) with a centered offset,
     * the mask should have both low and high weights */
    vcx_gpm_compute_mask(1, 4, mask, size, size);

    int has_low  = 0;
    int has_high = 0;
    for (int i = 0; i < size * size; i++) {
        if (mask[i] <= 16) has_low = 1;
        if (mask[i] >= 48) has_high = 1;
    }

    assert(has_low && has_high);

    free(mask);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 9: angle 90 and angle 270 are complementary                */
/* --------------------------------------------------------------- */

static void test_mask_symmetry_90_270(void)
{
    printf("Test: GPM mask symmetry (angle 90 vs 270 are complementary)... ");

    int size = 8;
    uint8_t *mask90  = (uint8_t *)malloc(size * size);
    uint8_t *mask270 = (uint8_t *)malloc(size * size);
    assert(mask90 && mask270);

    /* angle_idx 2 => 90 degrees, angle_idx 6 => 270 degrees */
    for (int o = 0; o < VCX_GPM_NUM_OFFSETS; o++) {
        vcx_gpm_compute_mask(2, o, mask90, size, size);
        vcx_gpm_compute_mask(6, o, mask270, size, size);

        for (int i = 0; i < size * size; i++) {
            int sum = (int)mask90[i] + (int)mask270[i];
            assert(abs(sum - 64) <= 1);
        }
    }

    free(mask90);
    free(mask270);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Main                                                           */
/* --------------------------------------------------------------- */

int main(void)
{
    test_mask_range();
    test_mask_symmetry();
    test_blend_mask_zero();
    test_blend_mask_64();
    test_blend_mask_32();
    test_blend_clamping();
    test_block_sizes();
    test_mask_spatial_variation();
    test_mask_symmetry_90_270();

    printf("\nAll GPM tests passed.\n");
    return 0;
}
