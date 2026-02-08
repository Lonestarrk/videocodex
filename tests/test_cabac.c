/**
 * VideoCodex CABAC encoder/decoder and multi-hypothesis tests
 *
 * Tests:
 * 1. Context-coded encode/decode round-trip
 * 2. Bypass encode/decode round-trip
 * 3. Multi-hypothesis state adaptation convergence
 * 4. Edge case: all-zero bin sequence
 * 5. Edge case: all-one bin sequence
 * 6. Mixed context and bypass bins round-trip
 * 7. Multi-hypothesis blending returns valid range
 * 8. Longer random-pattern round-trip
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

/* ================================================================
 * Test 1: Context-coded encode/decode round-trip
 *
 * Encode a known sequence of bins with context-coded mode, then
 * decode and verify every bin matches the original.
 * ================================================================ */
static void test_cabac_context_roundtrip(void)
{
    uint8_t bitstream[256];
    uint8_t enc_state, dec_state;
    vcx_cabac_ctx enc, dec;
    int bins[] = {0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0};
    int num_bins = (int)(sizeof(bins) / sizeof(bins[0]));
    int i;

    /* Encode */
    memset(bitstream, 0, sizeof(bitstream));
    enc_state = 64; /* Initial state: roughly 50/50 */
    vcx_cabac_init(&enc, bitstream, sizeof(bitstream));

    for (i = 0; i < num_bins; i++) {
        vcx_cabac_encode_bin(&enc, bins[i], &enc_state);
    }
    vcx_cabac_finish(&enc);

    /* Decode */
    dec_state = 64;
    vcx_cabac_decode_init(&dec, bitstream, enc.buf_pos);

    for (i = 0; i < num_bins; i++) {
        int decoded = vcx_cabac_decode_bin(&dec, &dec_state);
        if (decoded != bins[i]) {
            printf("  Mismatch at bin %d: expected %d, got %d\n", i, bins[i], decoded);
        }
        TEST_ASSERT(decoded == bins[i],
                    "decoded bin must match encoded bin (context mode)");
    }
}

/* ================================================================
 * Test 2: Bypass encode/decode round-trip
 *
 * Encode a sequence of bins using bypass mode (equiprobable),
 * decode and verify they match.
 * ================================================================ */
static void test_cabac_bypass_roundtrip(void)
{
    uint8_t bitstream[256];
    vcx_cabac_ctx enc, dec;
    int bins[] = {1, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0};
    int num_bins = (int)(sizeof(bins) / sizeof(bins[0]));
    int i;

    /* Encode */
    memset(bitstream, 0, sizeof(bitstream));
    vcx_cabac_init(&enc, bitstream, sizeof(bitstream));

    for (i = 0; i < num_bins; i++) {
        vcx_cabac_encode_bypass(&enc, bins[i]);
    }
    vcx_cabac_finish(&enc);

    /* Decode */
    vcx_cabac_decode_init(&dec, bitstream, enc.buf_pos);

    for (i = 0; i < num_bins; i++) {
        int decoded = vcx_cabac_decode_bypass(&dec);
        if (decoded != bins[i]) {
            printf("  Mismatch at bin %d: expected %d, got %d\n", i, bins[i], decoded);
        }
        TEST_ASSERT(decoded == bins[i],
                    "decoded bin must match encoded bin (bypass mode)");
    }
}

/* ================================================================
 * Test 3: Multi-hypothesis state adaptation convergence
 *
 * Feed all-1 bins and verify that both fast and slow estimators
 * converge toward probability 1.0. The fast estimator should
 * converge more quickly than the slow estimator.
 * ================================================================ */
static void test_mh_adaptation_convergence(void)
{
    vcx_cabac_mh_state st;
    uint16_t prob_after_16, prob_after_256;
    int i;

    vcx_cabac_mh_init(&st);
    TEST_ASSERT(st.prob_fast == 16384, "fast prob should init to 50%");
    TEST_ASSERT(st.prob_slow == 16384, "slow prob should init to 50%");

    /* Feed 16 ones: fast should adapt significantly */
    for (i = 0; i < 16; i++) {
        vcx_cabac_mh_update(&st, 1);
    }
    prob_after_16 = vcx_cabac_mh_get_prob(&st);
    TEST_ASSERT(st.prob_fast > 24000,
                "fast estimator should be well above 50% after 16 ones");
    TEST_ASSERT(st.prob_slow < st.prob_fast,
                "slow estimator should lag behind fast estimator");

    /* Continue feeding ones up to 256 total */
    for (i = 16; i < 256; i++) {
        vcx_cabac_mh_update(&st, 1);
    }
    prob_after_256 = vcx_cabac_mh_get_prob(&st);
    TEST_ASSERT(prob_after_256 > prob_after_16,
                "probability should increase with more ones");
    TEST_ASSERT(st.prob_slow > 24000,
                "slow estimator should converge after 256 ones");
    TEST_ASSERT(st.prob_fast > st.prob_slow,
                "fast estimator should still be closer to 1.0");
}

/* ================================================================
 * Test 4: Edge case - all-zero bin sequence
 *
 * Encode and decode a sequence of all zeros. This tests that the
 * CABAC coder handles the degenerate MPS-only case correctly.
 * ================================================================ */
static void test_cabac_all_zeros(void)
{
    uint8_t bitstream[256];
    uint8_t enc_state, dec_state;
    vcx_cabac_ctx enc, dec;
    int num_bins = 32;
    int i;

    memset(bitstream, 0, sizeof(bitstream));
    enc_state = 64;
    vcx_cabac_init(&enc, bitstream, sizeof(bitstream));

    for (i = 0; i < num_bins; i++) {
        vcx_cabac_encode_bin(&enc, 0, &enc_state);
    }
    vcx_cabac_finish(&enc);

    dec_state = 64;
    vcx_cabac_decode_init(&dec, bitstream, enc.buf_pos);

    for (i = 0; i < num_bins; i++) {
        int decoded = vcx_cabac_decode_bin(&dec, &dec_state);
        TEST_ASSERT(decoded == 0,
                    "all-zero sequence: decoded bin must be 0");
    }
}

/* ================================================================
 * Test 5: Edge case - all-one bin sequence
 *
 * Encode and decode a sequence of all ones.
 * ================================================================ */
static void test_cabac_all_ones(void)
{
    uint8_t bitstream[256];
    uint8_t enc_state, dec_state;
    vcx_cabac_ctx enc, dec;
    int num_bins = 32;
    int i;

    memset(bitstream, 0, sizeof(bitstream));
    enc_state = 64;
    vcx_cabac_init(&enc, bitstream, sizeof(bitstream));

    for (i = 0; i < num_bins; i++) {
        vcx_cabac_encode_bin(&enc, 1, &enc_state);
    }
    vcx_cabac_finish(&enc);

    dec_state = 64;
    vcx_cabac_decode_init(&dec, bitstream, enc.buf_pos);

    for (i = 0; i < num_bins; i++) {
        int decoded = vcx_cabac_decode_bin(&dec, &dec_state);
        TEST_ASSERT(decoded == 1,
                    "all-one sequence: decoded bin must be 1");
    }
}

/* ================================================================
 * Test 6: Mixed context and bypass bins round-trip
 *
 * Interleave context-coded and bypass bins, then verify the
 * decoder recovers the exact sequence.
 * ================================================================ */
static void test_cabac_mixed_context_bypass(void)
{
    uint8_t bitstream[256];
    uint8_t enc_state, dec_state;
    vcx_cabac_ctx enc, dec;
    int i;

    /* Pattern: context, bypass, context, bypass, ... */
    int ctx_bins[]    = {1, 0, 1, 1, 0, 0, 1, 0};
    int bypass_bins[] = {0, 1, 1, 0, 1, 0, 0, 1};
    int num_pairs = 8;

    memset(bitstream, 0, sizeof(bitstream));
    enc_state = 64;
    vcx_cabac_init(&enc, bitstream, sizeof(bitstream));

    for (i = 0; i < num_pairs; i++) {
        vcx_cabac_encode_bin(&enc, ctx_bins[i], &enc_state);
        vcx_cabac_encode_bypass(&enc, bypass_bins[i]);
    }
    vcx_cabac_finish(&enc);

    dec_state = 64;
    vcx_cabac_decode_init(&dec, bitstream, enc.buf_pos);

    for (i = 0; i < num_pairs; i++) {
        int dctx = vcx_cabac_decode_bin(&dec, &dec_state);
        int dbyp = vcx_cabac_decode_bypass(&dec);
        TEST_ASSERT(dctx == ctx_bins[i],
                    "mixed: context bin mismatch");
        TEST_ASSERT(dbyp == bypass_bins[i],
                    "mixed: bypass bin mismatch");
    }
}

/* ================================================================
 * Test 7: Multi-hypothesis blending returns valid range
 *
 * Verify that vcx_cabac_mh_get_prob always returns a value in
 * [0, 0x7FFF] regardless of input history.
 * ================================================================ */
static void test_mh_blend_valid_range(void)
{
    vcx_cabac_mh_state st;
    uint16_t prob;
    int i;

    /* After init */
    vcx_cabac_mh_init(&st);
    prob = vcx_cabac_mh_get_prob(&st);
    TEST_ASSERT(prob == 16384, "initial blended prob should be 50%");

    /* After many zeros, probability should be low but non-negative */
    for (i = 0; i < 500; i++) {
        vcx_cabac_mh_update(&st, 0);
    }
    prob = vcx_cabac_mh_get_prob(&st);
    TEST_ASSERT(prob <= 0x7FFF, "blended prob must not exceed 0x7FFF");
    TEST_ASSERT(prob < 2000,
                "after 500 zeros, blended prob should be very low");

    /* Reset and feed many ones */
    vcx_cabac_mh_init(&st);
    for (i = 0; i < 500; i++) {
        vcx_cabac_mh_update(&st, 1);
    }
    prob = vcx_cabac_mh_get_prob(&st);
    TEST_ASSERT(prob <= 0x7FFF, "blended prob must not exceed 0x7FFF");
    TEST_ASSERT(prob > 30000,
                "after 500 ones, blended prob should be very high");
}

/* ================================================================
 * Test 8: Longer random-pattern round-trip
 *
 * Use a pseudo-random (deterministic) bin sequence of 200 bins
 * with context coding and verify exact round-trip.
 * ================================================================ */
static void test_cabac_long_sequence_roundtrip(void)
{
    uint8_t bitstream[512];
    uint8_t enc_state, dec_state;
    vcx_cabac_ctx enc, dec;
    int bins[200];
    int num_bins = 200;
    int i;
    unsigned int seed = 12345;

    /* Generate deterministic pseudo-random sequence */
    for (i = 0; i < num_bins; i++) {
        seed = seed * 1103515245 + 12345;
        bins[i] = (int)((seed >> 16) & 1);
    }

    memset(bitstream, 0, sizeof(bitstream));
    enc_state = 64;
    vcx_cabac_init(&enc, bitstream, sizeof(bitstream));

    for (i = 0; i < num_bins; i++) {
        vcx_cabac_encode_bin(&enc, bins[i], &enc_state);
    }
    vcx_cabac_finish(&enc);

    printf("    Encoded %d bins into %d bytes\n", num_bins, (int)enc.buf_pos);

    dec_state = 64;
    vcx_cabac_decode_init(&dec, bitstream, enc.buf_pos);

    for (i = 0; i < num_bins; i++) {
        int decoded = vcx_cabac_decode_bin(&dec, &dec_state);
        if (decoded != bins[i]) {
            printf("  Mismatch at bin %d: expected %d, got %d\n",
                   i, bins[i], decoded);
            TEST_ASSERT(0, "long sequence round-trip mismatch");
        }
    }
}

int main(void)
{
    printf("=== VideoCodex CABAC Tests ===\n\n");

    TEST_RUN(test_cabac_context_roundtrip);
    TEST_RUN(test_cabac_bypass_roundtrip);
    TEST_RUN(test_mh_adaptation_convergence);
    TEST_RUN(test_cabac_all_zeros);
    TEST_RUN(test_cabac_all_ones);
    TEST_RUN(test_cabac_mixed_context_bypass);
    TEST_RUN(test_mh_blend_valid_range);
    TEST_RUN(test_cabac_long_sequence_roundtrip);

    printf("\n=== Results: %d passed, %d failed ===\n",
           tests_passed, tests_failed);

    return tests_failed > 0 ? 1 : 0;
}
