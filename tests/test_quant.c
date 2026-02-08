/**
 * VideoCodex quantization tests
 */

#include "videocodex/vcx_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int tests_passed = 0;
static int tests_failed = 0;

#define TEST_ASSERT(cond, msg) do { \
    if (!(cond)) { \
        printf("  FAIL: %s (line %d)\n", msg, __LINE__); \
        tests_failed++; \
        return; \
    } \
} while (0)

#define TEST_RUN(fn) do { \
    printf("Running %s...\n", #fn); \
    fn(); \
    if (tests_failed == 0) { \
        tests_passed++; \
        printf("  PASS\n"); \
    } \
} while (0)

/* Test 1: Zero block quantization - all zeros in produces all zeros out */
static void test_zero_block(void)
{
    int16_t coeff[16];
    int16_t qcoeff[16];
    int16_t dqcoeff[16];
    int i;

    memset(coeff, 0, sizeof(coeff));
    memset(qcoeff, 0x7F, sizeof(qcoeff));   /* fill with non-zero to verify overwrite */
    memset(dqcoeff, 0x7F, sizeof(dqcoeff));

    vcx_quant_fwd(coeff, qcoeff, dqcoeff, 4, 4, 22, 8);

    for (i = 0; i < 16; i++) {
        TEST_ASSERT(qcoeff[i] == 0, "qcoeff should be zero for zero input");
        TEST_ASSERT(dqcoeff[i] == 0, "dqcoeff should be zero for zero input");
    }
}

/* Test 2: DC coefficient quantization - large DC value survives quantization */
static void test_dc_survives(void)
{
    int16_t coeff[16];
    int16_t qcoeff[16];
    int16_t dqcoeff[16];

    memset(coeff, 0, sizeof(coeff));
    coeff[0] = 2000;  /* Large DC value */

    vcx_quant_fwd(coeff, qcoeff, dqcoeff, 4, 4, 22, 8);

    TEST_ASSERT(qcoeff[0] != 0, "large DC coefficient should survive quantization");
    TEST_ASSERT(qcoeff[0] > 0, "positive input should produce positive quantized value");
    TEST_ASSERT(dqcoeff[0] != 0, "dequantized DC should also be non-zero");
    TEST_ASSERT(dqcoeff[0] > 0, "dequantized DC should be positive");
}

/* Test 3: Higher QP reduces more coefficients to zero */
static void test_higher_qp_more_zeros(void)
{
    int16_t coeff[64];
    int16_t qcoeff_low[64];
    int16_t dqcoeff_low[64];
    int16_t qcoeff_high[64];
    int16_t dqcoeff_high[64];
    int nonzero_low = 0;
    int nonzero_high = 0;
    int i;

    /* Create a block with a spread of coefficient magnitudes */
    for (i = 0; i < 64; i++) {
        coeff[i] = (int16_t)(500 - i * 10);  /* values from 500 down to -130 */
    }

    /* Quantize at low QP (less aggressive) */
    vcx_quant_fwd(coeff, qcoeff_low, dqcoeff_low, 8, 8, 10, 8);

    /* Quantize at high QP (more aggressive) */
    vcx_quant_fwd(coeff, qcoeff_high, dqcoeff_high, 8, 8, 40, 8);

    for (i = 0; i < 64; i++) {
        if (qcoeff_low[i] != 0) nonzero_low++;
        if (qcoeff_high[i] != 0) nonzero_high++;
    }

    TEST_ASSERT(nonzero_low > nonzero_high,
                "lower QP should preserve more non-zero coefficients than higher QP");
}

int main(void)
{
    printf("=== VideoCodex Quantization Tests ===\n\n");

    TEST_RUN(test_zero_block);
    TEST_RUN(test_dc_survives);
    TEST_RUN(test_higher_qp_more_zeros);

    printf("\n=== Results: %d passed, %d failed ===\n",
           tests_passed, tests_failed);

    return tests_failed > 0 ? 1 : 0;
}
