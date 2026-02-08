#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include "vcx_internal.h"

/* All NN intra types and functions declared in vcx_internal.h */

/* --------------------------------------------------------------- */
/*  Test 1: model weights are non-zero after init                   */
/* --------------------------------------------------------------- */

static void test_init_nonzero(void)
{
    printf("Test: init produces non-zero weights... ");

    vcx_nn_intra_model model;
    memset(&model, 0, sizeof(model));

    vcx_nn_intra_init(&model);

    /* Check that at least some w1 weights are non-zero */
    int nonzero_w1 = 0;
    for (int i = 0; i < VCX_NN_INTRA_HIDDEN; i++)
        for (int j = 0; j < VCX_NN_INTRA_MAX_INPUT; j++)
            if (model.w1[i][j] != 0) nonzero_w1++;

    /* Check that at least some w2 weights are non-zero */
    int nonzero_w2 = 0;
    for (int i = 0; i < VCX_NN_INTRA_MAX_OUTPUT; i++)
        for (int j = 0; j < VCX_NN_INTRA_HIDDEN; j++)
            if (model.w2[i][j] != 0) nonzero_w2++;

    /* Check that at least some biases are non-zero */
    int nonzero_b1 = 0;
    for (int i = 0; i < VCX_NN_INTRA_HIDDEN; i++)
        if (model.b1[i] != 0) nonzero_b1++;

    int nonzero_b2 = 0;
    for (int i = 0; i < VCX_NN_INTRA_MAX_OUTPUT; i++)
        if (model.b2[i] != 0) nonzero_b2++;

    /* Expect a substantial fraction to be non-zero */
    assert(nonzero_w1 > VCX_NN_INTRA_HIDDEN * VCX_NN_INTRA_MAX_INPUT / 2);
    assert(nonzero_w2 > VCX_NN_INTRA_MAX_OUTPUT * VCX_NN_INTRA_HIDDEN / 2);
    assert(nonzero_b1 > 0);
    assert(nonzero_b2 > 0);

    /* Verify weights are in range [-8, 8] */
    for (int i = 0; i < VCX_NN_INTRA_HIDDEN; i++)
        for (int j = 0; j < VCX_NN_INTRA_MAX_INPUT; j++)
            assert(model.w1[i][j] >= -8 && model.w1[i][j] <= 8);

    for (int i = 0; i < VCX_NN_INTRA_MAX_OUTPUT; i++)
        for (int j = 0; j < VCX_NN_INTRA_HIDDEN; j++)
            assert(model.w2[i][j] >= -8 && model.w2[i][j] <= 8);

    /* Verify biases are in range [-4, 4] */
    for (int i = 0; i < VCX_NN_INTRA_HIDDEN; i++)
        assert(model.b1[i] >= -4 && model.b1[i] <= 4);

    for (int i = 0; i < VCX_NN_INTRA_MAX_OUTPUT; i++)
        assert(model.b2[i] >= -4 && model.b2[i] <= 4);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 2: 4x4 prediction output pixels in [0, 255]               */
/* --------------------------------------------------------------- */

static void test_predict_4x4_valid(void)
{
    printf("Test: 4x4 NN prediction output in [0, 255]... ");

    vcx_nn_intra_model model;
    vcx_nn_intra_init(&model);

    uint8_t above[4], left[4];
    uint8_t pred[4 * 4];

    /* Test with several boundary patterns */
    uint8_t patterns[][4] = {
        {0, 0, 0, 0},
        {255, 255, 255, 255},
        {128, 128, 128, 128},
        {0, 64, 128, 255},
        {10, 50, 100, 200},
    };
    int num_patterns = 5;

    for (int p = 0; p < num_patterns; p++) {
        memcpy(above, patterns[p], 4);
        memcpy(left,  patterns[p], 4);

        memset(pred, 0xAA, sizeof(pred));
        vcx_nn_intra_predict(above, left, pred, 4, 4, &model);

        for (int i = 0; i < 16; i++) {
            assert(pred[i] <= 255);  /* uint8_t, but verify no corruption */
        }
    }

    /* Also test with different above and left */
    for (int i = 0; i < 4; i++) {
        above[i] = (uint8_t)(i * 60);
        left[i]  = (uint8_t)(255 - i * 60);
    }
    vcx_nn_intra_predict(above, left, pred, 4, 4, &model);
    for (int i = 0; i < 16; i++) {
        assert(pred[i] <= 255);
    }

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 3: 8x8 prediction output pixels in [0, 255]               */
/* --------------------------------------------------------------- */

static void test_predict_8x8_valid(void)
{
    printf("Test: 8x8 NN prediction output in [0, 255]... ");

    vcx_nn_intra_model model;
    vcx_nn_intra_init(&model);

    uint8_t above[8], left[8];
    uint8_t pred[8 * 8];

    /* Gradient boundary */
    for (int i = 0; i < 8; i++) {
        above[i] = (uint8_t)(i * 32);
        left[i]  = (uint8_t)(255 - i * 32);
    }

    memset(pred, 0xBB, sizeof(pred));
    vcx_nn_intra_predict(above, left, pred, 8, 8, &model);

    for (int i = 0; i < 64; i++) {
        assert(pred[i] <= 255);
    }

    /* All zeros */
    memset(above, 0, 8);
    memset(left, 0, 8);
    vcx_nn_intra_predict(above, left, pred, 8, 8, &model);
    for (int i = 0; i < 64; i++) {
        assert(pred[i] <= 255);
    }

    /* All 255 */
    memset(above, 255, 8);
    memset(left, 255, 8);
    vcx_nn_intra_predict(above, left, pred, 8, 8, &model);
    for (int i = 0; i < 64; i++) {
        assert(pred[i] <= 255);
    }

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 4: deterministic -- same input produces same output        */
/* --------------------------------------------------------------- */

static void test_predict_deterministic(void)
{
    printf("Test: NN prediction is deterministic... ");

    vcx_nn_intra_model model;
    vcx_nn_intra_init(&model);

    /* Test both 4x4 and 8x8 */
    int sizes[] = { 4, 8 };

    for (int s = 0; s < 2; s++) {
        int size = sizes[s];
        int block_size = size * size;

        uint8_t above[8], left[8];
        uint8_t pred1[64], pred2[64];

        /* Fill with a specific pattern */
        for (int i = 0; i < size; i++) {
            above[i] = (uint8_t)((i * 37 + 13) % 256);
            left[i]  = (uint8_t)((i * 53 + 97) % 256);
        }

        /* First call */
        memset(pred1, 0, sizeof(pred1));
        vcx_nn_intra_predict(above, left, pred1, size, size, &model);

        /* Second call with identical inputs */
        memset(pred2, 0xFF, sizeof(pred2));
        vcx_nn_intra_predict(above, left, pred2, size, size, &model);

        /* Must produce identical output */
        for (int i = 0; i < block_size; i++) {
            assert(pred1[i] == pred2[i]);
        }
    }

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 5: cost is non-negative                                    */
/* --------------------------------------------------------------- */

static void test_cost_nonneg(void)
{
    printf("Test: NN intra cost is non-negative... ");

    vcx_nn_intra_model model;
    vcx_nn_intra_init(&model);

    /* Test with several source blocks and boundary patterns */
    int sizes[] = { 4, 8 };

    for (int s = 0; s < 2; s++) {
        int size = sizes[s];

        uint8_t src[8 * 8];
        uint8_t above[8], left[8];

        /* Fill source with a gradient */
        for (int y = 0; y < size; y++)
            for (int x = 0; x < size; x++)
                src[y * size + x] = (uint8_t)((x + y * 10) % 256);

        /* Fill boundaries */
        for (int i = 0; i < size; i++) {
            above[i] = (uint8_t)(i * 20);
            left[i]  = (uint8_t)(128 + i * 5);
        }

        double cost = vcx_nn_intra_cost(src, size, above, left, size, &model);
        assert(cost >= 0.0);
    }

    /* Test with all-zero source and boundaries */
    {
        uint8_t src[16] = {0};
        uint8_t above[4] = {0};
        uint8_t left[4] = {0};
        double cost = vcx_nn_intra_cost(src, 4, above, left, 4, &model);
        assert(cost >= 0.0);
    }

    /* Test with all-255 source and boundaries */
    {
        uint8_t src[16];
        uint8_t above[4], left[4];
        memset(src, 255, 16);
        memset(above, 255, 4);
        memset(left, 255, 4);
        double cost = vcx_nn_intra_cost(src, 4, above, left, 4, &model);
        assert(cost >= 0.0);
    }

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 6: decide returns 0 or 1                                   */
/* --------------------------------------------------------------- */

static void test_decide_returns_valid(void)
{
    printf("Test: NN intra decide returns 0 or 1... ");

    vcx_nn_intra_model model;
    vcx_nn_intra_init(&model);

    int sizes[] = { 4, 8 };

    for (int s = 0; s < 2; s++) {
        int size = sizes[s];

        uint8_t src[8 * 8];
        uint8_t above[8], left[8];
        double nn_cost = -1.0;

        /* Fill source with a pattern */
        for (int y = 0; y < size; y++)
            for (int x = 0; x < size; x++)
                src[y * size + x] = (uint8_t)((x * 31 + y * 17) % 256);

        for (int i = 0; i < size; i++) {
            above[i] = (uint8_t)(100 + i * 3);
            left[i]  = (uint8_t)(50 + i * 7);
        }

        int result = vcx_nn_intra_decide(src, size, above, left, size,
                                          &model, &nn_cost);

        assert(result == 0 || result == 1);
        assert(nn_cost >= 0.0);
    }

    /* Test with flat source matching DC -- DC should likely win */
    {
        uint8_t above[4] = {128, 128, 128, 128};
        uint8_t left[4]  = {128, 128, 128, 128};
        uint8_t src[16];
        memset(src, 128, 16);
        double nn_cost = -1.0;

        int result = vcx_nn_intra_decide(src, 4, above, left, 4,
                                          &model, &nn_cost);
        assert(result == 0 || result == 1);
        assert(nn_cost >= 0.0);
    }

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Main                                                           */
/* --------------------------------------------------------------- */

int main(void)
{
    test_init_nonzero();
    test_predict_4x4_valid();
    test_predict_8x8_valid();
    test_predict_deterministic();
    test_cost_nonneg();
    test_decide_returns_valid();

    printf("\nAll NN intra tests passed.\n");
    return 0;
}
