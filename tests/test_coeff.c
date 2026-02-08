/**
 * VideoCodex transform coefficient coding tests
 *
 * Tests encode/decode round-trip consistency for the VVC-style
 * structured coefficient coding (coeff_coding.c).
 *
 * 1. 4x4 block with known coefficients
 * 2. 8x8 block round-trip
 * 3. All-zero block
 * 4. Block with only DC coefficient
 * 5. Block with large coefficient values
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
    int _before = tests_failed; \
    printf("Running %s...\n", #fn); \
    fn(); \
    if (tests_failed == _before) { \
        tests_passed++; \
        printf("  PASS\n"); \
    } \
} while (0)

/* Buffer size for CABAC bitstream */
#define BUF_SIZE 8192

/* Helper: initialize context states to a neutral value.
 * State byte encoding: bit 0 = MPS value, bits 1..7 = probability index.
 * A value of 1 means MPS=1, prob_index=0 (equi-probable starting point).
 * Using a small even value like 64 gives ~50% probability with MPS=0. */
static void init_ctx_states(uint8_t *states, int count)
{
    int i;
    for (i = 0; i < count; i++)
        states[i] = 64;  /* Moderate probability, MPS=0 */
}

/* ================================================================
 * Test 1: 4x4 block with known coefficients - round-trip
 * ================================================================ */
static void test_coeff_4x4_roundtrip(void)
{
    int16_t orig[16] = {
         32, -12,   5,   0,
        -16,   8,  -3,   0,
          7,  -4,   2,   0,
          0,   0,   0,   0
    };
    int16_t decoded[16];
    uint8_t bitstream[BUF_SIZE];
    uint8_t enc_ctx[VCX_COEFF_NUM_CTX];
    uint8_t dec_ctx[VCX_COEFF_NUM_CTX];
    vcx_cabac_ctx enc, dec;
    int i;

    /* Encode */
    init_ctx_states(enc_ctx, VCX_COEFF_NUM_CTX);
    vcx_cabac_init(&enc, bitstream, BUF_SIZE);
    vcx_coeff_encode(&enc, orig, 4, 4, enc_ctx);
    vcx_cabac_finish(&enc);

    TEST_ASSERT(enc.buf_pos > 0, "encoder should produce output bytes");

    /* Decode */
    init_ctx_states(dec_ctx, VCX_COEFF_NUM_CTX);
    memset(decoded, 0, sizeof(decoded));
    vcx_cabac_decode_init(&dec, bitstream, enc.buf_pos);
    vcx_coeff_decode(&dec, decoded, 4, 4, dec_ctx);

    /* Verify round-trip */
    for (i = 0; i < 16; i++) {
        if (orig[i] != decoded[i]) {
            printf("    Mismatch at position %d: orig=%d, decoded=%d\n",
                   i, orig[i], decoded[i]);
        }
        TEST_ASSERT(orig[i] == decoded[i],
                    "4x4 round-trip: decoded must match original");
    }
}

/* ================================================================
 * Test 2: 8x8 block round-trip
 * ================================================================ */
static void test_coeff_8x8_roundtrip(void)
{
    int16_t orig[64];
    int16_t decoded[64];
    uint8_t bitstream[BUF_SIZE];
    uint8_t enc_ctx[VCX_COEFF_NUM_CTX];
    uint8_t dec_ctx[VCX_COEFF_NUM_CTX];
    vcx_cabac_ctx enc, dec;
    int i;

    /* Fill with a typical DCT-like coefficient pattern:
     * Large values near DC, decaying toward high frequencies */
    for (i = 0; i < 64; i++) {
        int row = i / 8;
        int col = i % 8;
        int magnitude = 100 / (1 + row + col);
        orig[i] = (int16_t)(((row + col) % 2 == 0) ? magnitude : -magnitude);
    }
    /* Zero out high-frequency corner */
    for (i = 48; i < 64; i++) {
        int row = i / 8;
        int col = i % 8;
        if (row + col > 10)
            orig[i] = 0;
    }

    /* Encode */
    init_ctx_states(enc_ctx, VCX_COEFF_NUM_CTX);
    vcx_cabac_init(&enc, bitstream, BUF_SIZE);
    vcx_coeff_encode(&enc, orig, 8, 8, enc_ctx);
    vcx_cabac_finish(&enc);

    TEST_ASSERT(enc.buf_pos > 0, "8x8 encoder should produce output bytes");

    /* Decode */
    init_ctx_states(dec_ctx, VCX_COEFF_NUM_CTX);
    memset(decoded, 0, sizeof(decoded));
    vcx_cabac_decode_init(&dec, bitstream, enc.buf_pos);
    vcx_coeff_decode(&dec, decoded, 8, 8, dec_ctx);

    /* Verify round-trip */
    for (i = 0; i < 64; i++) {
        if (orig[i] != decoded[i]) {
            printf("    Mismatch at [%d,%d]: orig=%d, decoded=%d\n",
                   i / 8, i % 8, orig[i], decoded[i]);
        }
        TEST_ASSERT(orig[i] == decoded[i],
                    "8x8 round-trip: decoded must match original");
    }
}

/* ================================================================
 * Test 3: All-zero block
 * ================================================================ */
static void test_coeff_all_zero(void)
{
    int16_t orig[16];
    int16_t decoded[16];
    uint8_t bitstream[BUF_SIZE];
    uint8_t enc_ctx[VCX_COEFF_NUM_CTX];
    uint8_t dec_ctx[VCX_COEFF_NUM_CTX];
    vcx_cabac_ctx enc, dec;
    int i;

    memset(orig, 0, sizeof(orig));

    /* Encode */
    init_ctx_states(enc_ctx, VCX_COEFF_NUM_CTX);
    vcx_cabac_init(&enc, bitstream, BUF_SIZE);
    vcx_coeff_encode(&enc, orig, 4, 4, enc_ctx);
    vcx_cabac_finish(&enc);

    /* Decode */
    init_ctx_states(dec_ctx, VCX_COEFF_NUM_CTX);
    memset(decoded, 0x7F, sizeof(decoded)); /* fill with garbage */
    vcx_cabac_decode_init(&dec, bitstream, enc.buf_pos);
    vcx_coeff_decode(&dec, decoded, 4, 4, dec_ctx);

    /* All decoded values should be zero */
    for (i = 0; i < 16; i++) {
        TEST_ASSERT(decoded[i] == 0,
                    "all-zero block: decoded coefficients must all be zero");
    }
}

/* ================================================================
 * Test 4: Block with only DC coefficient
 * ================================================================ */
static void test_coeff_dc_only(void)
{
    int16_t orig[16];
    int16_t decoded[16];
    uint8_t bitstream[BUF_SIZE];
    uint8_t enc_ctx[VCX_COEFF_NUM_CTX];
    uint8_t dec_ctx[VCX_COEFF_NUM_CTX];
    vcx_cabac_ctx enc, dec;
    int i;

    memset(orig, 0, sizeof(orig));
    orig[0] = 42;  /* Only DC is non-zero */

    /* Encode */
    init_ctx_states(enc_ctx, VCX_COEFF_NUM_CTX);
    vcx_cabac_init(&enc, bitstream, BUF_SIZE);
    vcx_coeff_encode(&enc, orig, 4, 4, enc_ctx);
    vcx_cabac_finish(&enc);

    /* Decode */
    init_ctx_states(dec_ctx, VCX_COEFF_NUM_CTX);
    memset(decoded, 0, sizeof(decoded));
    vcx_cabac_decode_init(&dec, bitstream, enc.buf_pos);
    vcx_coeff_decode(&dec, decoded, 4, 4, dec_ctx);

    /* Verify */
    TEST_ASSERT(decoded[0] == 42, "DC-only: DC coefficient must be 42");
    for (i = 1; i < 16; i++) {
        TEST_ASSERT(decoded[i] == 0,
                    "DC-only: non-DC coefficients must be zero");
    }
}

/* ================================================================
 * Test 5: Block with large coefficient values
 * ================================================================ */
static void test_coeff_large_values(void)
{
    int16_t orig[16];
    int16_t decoded[16];
    uint8_t bitstream[BUF_SIZE];
    uint8_t enc_ctx[VCX_COEFF_NUM_CTX];
    uint8_t dec_ctx[VCX_COEFF_NUM_CTX];
    vcx_cabac_ctx enc, dec;
    int i;

    /* Use large values that exercise the Golomb-Rice remainder coding */
    orig[0]  =  2000;
    orig[1]  = -1500;
    orig[2]  =  1000;
    orig[3]  =  -800;
    orig[4]  =   500;
    orig[5]  =  -300;
    orig[6]  =   200;
    orig[7]  =  -100;
    orig[8]  =    80;
    orig[9]  =   -60;
    orig[10] =    40;
    orig[11] =   -20;
    orig[12] =    10;
    orig[13] =    -5;
    orig[14] =     2;
    orig[15] =    -1;

    /* Encode */
    init_ctx_states(enc_ctx, VCX_COEFF_NUM_CTX);
    vcx_cabac_init(&enc, bitstream, BUF_SIZE);
    vcx_coeff_encode(&enc, orig, 4, 4, enc_ctx);
    vcx_cabac_finish(&enc);

    TEST_ASSERT(enc.buf_pos > 0, "large-values encoder should produce output bytes");

    /* Decode */
    init_ctx_states(dec_ctx, VCX_COEFF_NUM_CTX);
    memset(decoded, 0, sizeof(decoded));
    vcx_cabac_decode_init(&dec, bitstream, enc.buf_pos);
    vcx_coeff_decode(&dec, decoded, 4, 4, dec_ctx);

    /* Verify round-trip */
    for (i = 0; i < 16; i++) {
        if (orig[i] != decoded[i]) {
            printf("    Mismatch at position %d: orig=%d, decoded=%d\n",
                   i, orig[i], decoded[i]);
        }
        TEST_ASSERT(orig[i] == decoded[i],
                    "large-values round-trip: decoded must match original");
    }
}

/* ================================================================
 * Test 6: DC-only with negative value
 * ================================================================ */
static void test_coeff_dc_negative(void)
{
    int16_t orig[16];
    int16_t decoded[16];
    uint8_t bitstream[BUF_SIZE];
    uint8_t enc_ctx[VCX_COEFF_NUM_CTX];
    uint8_t dec_ctx[VCX_COEFF_NUM_CTX];
    vcx_cabac_ctx enc, dec;

    memset(orig, 0, sizeof(orig));
    orig[0] = -17;

    init_ctx_states(enc_ctx, VCX_COEFF_NUM_CTX);
    vcx_cabac_init(&enc, bitstream, BUF_SIZE);
    vcx_coeff_encode(&enc, orig, 4, 4, enc_ctx);
    vcx_cabac_finish(&enc);

    init_ctx_states(dec_ctx, VCX_COEFF_NUM_CTX);
    memset(decoded, 0, sizeof(decoded));
    vcx_cabac_decode_init(&dec, bitstream, enc.buf_pos);
    vcx_coeff_decode(&dec, decoded, 4, 4, dec_ctx);

    TEST_ASSERT(decoded[0] == -17, "DC-only negative: DC must be -17");
}

/* ================================================================
 * Test 7: 8x8 all-zero block
 * ================================================================ */
static void test_coeff_8x8_all_zero(void)
{
    int16_t orig[64];
    int16_t decoded[64];
    uint8_t bitstream[BUF_SIZE];
    uint8_t enc_ctx[VCX_COEFF_NUM_CTX];
    uint8_t dec_ctx[VCX_COEFF_NUM_CTX];
    vcx_cabac_ctx enc, dec;
    int i;

    memset(orig, 0, sizeof(orig));

    init_ctx_states(enc_ctx, VCX_COEFF_NUM_CTX);
    vcx_cabac_init(&enc, bitstream, BUF_SIZE);
    vcx_coeff_encode(&enc, orig, 8, 8, enc_ctx);
    vcx_cabac_finish(&enc);

    init_ctx_states(dec_ctx, VCX_COEFF_NUM_CTX);
    memset(decoded, 0x7F, sizeof(decoded));
    vcx_cabac_decode_init(&dec, bitstream, enc.buf_pos);
    vcx_coeff_decode(&dec, decoded, 8, 8, dec_ctx);

    for (i = 0; i < 64; i++) {
        TEST_ASSERT(decoded[i] == 0,
                    "8x8 all-zero: decoded must be zero everywhere");
    }
}

int main(void)
{
    printf("=== VideoCodex Transform Coefficient Coding Tests ===\n\n");

    TEST_RUN(test_coeff_4x4_roundtrip);
    TEST_RUN(test_coeff_8x8_roundtrip);
    TEST_RUN(test_coeff_all_zero);
    TEST_RUN(test_coeff_dc_only);
    TEST_RUN(test_coeff_large_values);
    TEST_RUN(test_coeff_dc_negative);
    TEST_RUN(test_coeff_8x8_all_zero);

    printf("\n=== Results: %d passed, %d failed ===\n",
           tests_passed, tests_failed);

    return tests_failed > 0 ? 1 : 0;
}
