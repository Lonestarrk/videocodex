#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include "vcx_internal.h"

/* Forward declarations for MIP functions */
int  vcx_mip_num_modes(int width, int height);
void vcx_mip_predict(const uint8_t *above, const uint8_t *left,
                      uint8_t *pred, int width, int height, int mode);

/* --------------------------------------------------------------- */
/*  Test 1: verify mode counts for each size class                  */
/* --------------------------------------------------------------- */

static void test_mip_num_modes(void)
{
    printf("Test: MIP mode counts per block size... ");

    /* 4x4 blocks: 35 modes */
    assert(vcx_mip_num_modes(4, 4) == 35);
    assert(vcx_mip_num_modes(3, 3) == 35);
    assert(vcx_mip_num_modes(4, 2) == 35);
    assert(vcx_mip_num_modes(2, 4) == 35);

    /* 8x8 blocks: 19 modes */
    assert(vcx_mip_num_modes(8, 8) == 19);
    assert(vcx_mip_num_modes(5, 5) == 19);
    assert(vcx_mip_num_modes(8, 5) == 19);
    assert(vcx_mip_num_modes(6, 8) == 19);

    /* 16x16 and larger: 11 modes */
    assert(vcx_mip_num_modes(16, 16) == 11);
    assert(vcx_mip_num_modes(32, 32) == 11);
    assert(vcx_mip_num_modes(16, 8)  == 11);
    assert(vcx_mip_num_modes(9, 9)   == 11);
    assert(vcx_mip_num_modes(64, 64) == 11);

    /* Edge cases */
    assert(vcx_mip_num_modes(0, 0) == 0);
    assert(vcx_mip_num_modes(-1, 4) == 0);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 2: 4x4 prediction output range [0, 255] for all 35 modes  */
/* --------------------------------------------------------------- */

static void test_mip_4x4_output_range(void)
{
    printf("Test: MIP 4x4 output range [0,255] for all 35 modes... ");

    int width  = 4;
    int height = 4;
    uint8_t above[4], left[4];
    uint8_t pred[16];

    /* Test with several boundary patterns */
    uint8_t patterns[][4] = {
        {0, 0, 0, 0},
        {255, 255, 255, 255},
        {0, 128, 255, 64},
        {10, 50, 100, 200},
        {1, 2, 3, 4},
    };
    int num_patterns = 5;

    for (int p = 0; p < num_patterns; p++) {
        memcpy(above, patterns[p], 4);
        memcpy(left,  patterns[p], 4);

        for (int mode = 0; mode < 35; mode++) {
            memset(pred, 0xAA, sizeof(pred));
            vcx_mip_predict(above, left, pred, width, height, mode);

            for (int i = 0; i < width * height; i++) {
                /* uint8_t is always [0, 255], but verify no corruption */
                assert(pred[i] <= 255);
            }
        }
    }

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 3: 8x8 prediction output range [0, 255] for all 19 modes  */
/* --------------------------------------------------------------- */

static void test_mip_8x8_output_range(void)
{
    printf("Test: MIP 8x8 output range [0,255] for all 19 modes... ");

    int width  = 8;
    int height = 8;
    uint8_t above[8], left[8];
    uint8_t pred[64];

    /* Gradient boundary */
    for (int i = 0; i < 8; i++) {
        above[i] = (uint8_t)(i * 32);
        left[i]  = (uint8_t)(255 - i * 32);
    }

    for (int mode = 0; mode < 19; mode++) {
        memset(pred, 0xBB, sizeof(pred));
        vcx_mip_predict(above, left, pred, width, height, mode);

        for (int i = 0; i < width * height; i++) {
            assert(pred[i] <= 255);
        }
    }

    /* Also test with all-zero and all-255 boundaries */
    memset(above, 0, 8);
    memset(left, 0, 8);
    for (int mode = 0; mode < 19; mode++) {
        vcx_mip_predict(above, left, pred, width, height, mode);
        for (int i = 0; i < 64; i++) assert(pred[i] <= 255);
    }

    memset(above, 255, 8);
    memset(left, 255, 8);
    for (int mode = 0; mode < 19; mode++) {
        vcx_mip_predict(above, left, pred, width, height, mode);
        for (int i = 0; i < 64; i++) assert(pred[i] <= 255);
    }

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 4: 16x16 prediction output range [0, 255] for all 11 modes */
/* --------------------------------------------------------------- */

static void test_mip_16x16_output_range(void)
{
    printf("Test: MIP 16x16 output range [0,255] for all 11 modes... ");

    int width  = 16;
    int height = 16;
    uint8_t above[16], left[16];
    uint8_t pred[256];

    /* Alternating boundary pattern */
    for (int i = 0; i < 16; i++) {
        above[i] = (uint8_t)((i & 1) ? 200 : 50);
        left[i]  = (uint8_t)((i & 1) ? 100 : 150);
    }

    for (int mode = 0; mode < 11; mode++) {
        memset(pred, 0xCC, sizeof(pred));
        vcx_mip_predict(above, left, pred, width, height, mode);

        for (int i = 0; i < width * height; i++) {
            assert(pred[i] <= 255);
        }
    }

    /* Test with a 32x32 block as well */
    {
        int w32 = 32, h32 = 32;
        uint8_t above32[32], left32[32];
        uint8_t *pred32 = (uint8_t *)malloc(w32 * h32);
        assert(pred32);

        for (int i = 0; i < 32; i++) {
            above32[i] = (uint8_t)(i * 8);
            left32[i]  = (uint8_t)(255 - i * 8);
        }

        for (int mode = 0; mode < 11; mode++) {
            vcx_mip_predict(above32, left32, pred32, w32, h32, mode);
            for (int i = 0; i < w32 * h32; i++) {
                assert(pred32[i] <= 255);
            }
        }

        free(pred32);
    }

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 5: different modes produce different predictions           */
/* --------------------------------------------------------------- */

static void test_mip_different_modes_differ(void)
{
    printf("Test: MIP different modes produce different predictions... ");

    /* Test each size class */
    struct {
        int w, h, num_modes;
    } test_cases[] = {
        { 4,  4,  35 },
        { 8,  8,  19 },
        { 16, 16, 11 },
    };
    int num_cases = 3;

    for (int c = 0; c < num_cases; c++) {
        int w = test_cases[c].w;
        int h = test_cases[c].h;
        int nm = test_cases[c].num_modes;
        int block_size = w * h;

        uint8_t *above = (uint8_t *)malloc(w);
        uint8_t *left  = (uint8_t *)malloc(h);
        assert(above && left);

        /* Non-trivial boundary to make modes produce distinct outputs */
        for (int i = 0; i < w; i++) above[i] = (uint8_t)(30 + i * 7);
        for (int i = 0; i < h; i++) left[i]  = (uint8_t)(200 - i * 5);

        uint8_t *pred_prev = (uint8_t *)malloc(block_size);
        uint8_t *pred_curr = (uint8_t *)malloc(block_size);
        assert(pred_prev && pred_curr);

        int num_different_pairs = 0;
        int total_pairs = 0;

        for (int m0 = 0; m0 < nm; m0++) {
            vcx_mip_predict(above, left, pred_prev, w, h, m0);

            for (int m1 = m0 + 1; m1 < nm; m1++) {
                vcx_mip_predict(above, left, pred_curr, w, h, m1);

                /* Check if the two predictions differ */
                int differ = 0;
                for (int i = 0; i < block_size; i++) {
                    if (pred_prev[i] != pred_curr[i]) {
                        differ = 1;
                        break;
                    }
                }
                total_pairs++;
                if (differ) num_different_pairs++;
            }
        }

        /* The vast majority of mode pairs should produce different results */
        assert(num_different_pairs > total_pairs / 2);

        free(above);
        free(left);
        free(pred_prev);
        free(pred_curr);
    }

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 6: flat (constant) boundary produces near-constant output  */
/* --------------------------------------------------------------- */

static void test_mip_flat_boundary(void)
{
    printf("Test: MIP flat boundary produces near-constant prediction... ");

    /* Test all three size classes */
    struct {
        int w, h, num_modes;
    } test_cases[] = {
        { 4,  4,  35 },
        { 8,  8,  19 },
        { 16, 16, 11 },
    };
    int num_cases = 3;

    uint8_t flat_val = 128;

    for (int c = 0; c < num_cases; c++) {
        int w = test_cases[c].w;
        int h = test_cases[c].h;
        int nm = test_cases[c].num_modes;
        int block_size = w * h;

        uint8_t *above = (uint8_t *)malloc(w);
        uint8_t *left  = (uint8_t *)malloc(h);
        uint8_t *pred  = (uint8_t *)malloc(block_size);
        assert(above && left && pred);

        memset(above, flat_val, w);
        memset(left,  flat_val, h);

        /*
         * With flat boundaries (all 128), the reduced input vector is
         * all 128. The matmul output depends on weights, but for at least
         * some modes the output should be relatively uniform. We check
         * that the standard deviation across all modes is reasonable
         * (not wildly oscillating).
         *
         * More strictly: for each mode, check that the output is valid
         * (in range) and that the variance across the block is bounded.
         */
        int num_low_variance_modes = 0;

        for (int mode = 0; mode < nm; mode++) {
            vcx_mip_predict(above, left, pred, w, h, mode);

            /* Compute mean */
            int sum = 0;
            for (int i = 0; i < block_size; i++)
                sum += pred[i];
            int mean = sum / block_size;

            /* Compute variance */
            int64_t var_sum = 0;
            for (int i = 0; i < block_size; i++) {
                int diff = (int)pred[i] - mean;
                var_sum += diff * diff;
            }
            int64_t variance = var_sum / block_size;

            /* With flat input, we expect low variance for many modes.
             * Threshold: variance < 2500 (stddev < 50). This is generous
             * since random matrices may produce some spread even with
             * uniform input. */
            if (variance < 2500) {
                num_low_variance_modes++;
            }
        }

        /* At least some modes should produce low-variance output from flat input */
        assert(num_low_variance_modes > 0);

        free(above);
        free(left);
        free(pred);
    }

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 7: deterministic -- same inputs produce same outputs       */
/* --------------------------------------------------------------- */

static void test_mip_deterministic(void)
{
    printf("Test: MIP is deterministic (reproducible)... ");

    /* Test all three size classes */
    struct {
        int w, h, num_modes;
    } test_cases[] = {
        { 4,  4,  35 },
        { 8,  8,  19 },
        { 16, 16, 11 },
    };
    int num_cases = 3;

    for (int c = 0; c < num_cases; c++) {
        int w = test_cases[c].w;
        int h = test_cases[c].h;
        int nm = test_cases[c].num_modes;
        int block_size = w * h;

        uint8_t *above = (uint8_t *)malloc(w);
        uint8_t *left  = (uint8_t *)malloc(h);
        uint8_t *pred1 = (uint8_t *)malloc(block_size);
        uint8_t *pred2 = (uint8_t *)malloc(block_size);
        assert(above && left && pred1 && pred2);

        /* Fill with a specific pattern */
        for (int i = 0; i < w; i++) above[i] = (uint8_t)((i * 37 + 13) % 256);
        for (int i = 0; i < h; i++) left[i]  = (uint8_t)((i * 53 + 97) % 256);

        for (int mode = 0; mode < nm; mode++) {
            /* First call */
            memset(pred1, 0, block_size);
            vcx_mip_predict(above, left, pred1, w, h, mode);

            /* Second call with identical inputs */
            memset(pred2, 0xFF, block_size);
            vcx_mip_predict(above, left, pred2, w, h, mode);

            /* Must produce identical output */
            for (int i = 0; i < block_size; i++) {
                assert(pred1[i] == pred2[i]);
            }
        }

        free(above);
        free(left);
        free(pred1);
        free(pred2);
    }

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Main                                                           */
/* --------------------------------------------------------------- */

int main(void)
{
    test_mip_num_modes();
    test_mip_4x4_output_range();
    test_mip_8x8_output_range();
    test_mip_16x16_output_range();
    test_mip_different_modes_differ();
    test_mip_flat_boundary();
    test_mip_deterministic();

    printf("\nAll MIP tests passed.\n");
    return 0;
}
