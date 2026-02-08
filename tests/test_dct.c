#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "videocodex/vcx_internal.h"

static int g_pass = 0;
static int g_fail = 0;

static void check(int cond, const char *msg)
{
    if (cond) {
        g_pass++;
    } else {
        g_fail++;
        printf("  FAIL: %s\n", msg);
    }
}

/* Helper: check round-trip within tolerance for NxN block */
static int roundtrip_check_NxN(const int16_t *orig, const int16_t *recon,
                                int n, int tolerance)
{
    int i;
    int max_err = 0;
    for (i = 0; i < n * n; i++) {
        int err = recon[i] - orig[i];
        if (err < 0) err = -err;
        if (err > max_err) max_err = err;
    }
    return max_err <= tolerance;
}

/* ---- DST-VII 4x4 round-trip ---- */
static void test_dst7_4x4_roundtrip(void)
{
    int16_t src[16] = {
        10, 20, 30, 40,
        50, 60, 70, 80,
        15, 25, 35, 45,
        55, 65, 75, 85
    };
    int16_t coeff[16];
    int16_t recon[16];

    printf("Test: DST-VII 4x4 round-trip... ");

    memset(coeff, 0, sizeof(coeff));
    memset(recon, 0, sizeof(recon));

    vcx_dst7_4x4_fwd(src, coeff, 4);
    vcx_dst7_4x4_inv(coeff, recon, 4);

    if (roundtrip_check_NxN(src, recon, 4, 2)) {
        printf("PASS\n");
    } else {
        int i;
        printf("FAIL\n");
        printf("  src:   ");
        for (i = 0; i < 16; i++) printf("%4d ", src[i]);
        printf("\n  recon: ");
        for (i = 0; i < 16; i++) printf("%4d ", recon[i]);
        printf("\n");
    }
    check(roundtrip_check_NxN(src, recon, 4, 2), "DST-VII 4x4 round-trip within +-2");
}

/* ---- DCT-VIII 4x4 round-trip ---- */
static void test_dct8_4x4_roundtrip(void)
{
    int16_t src[16] = {
        12, 22, 32, 42,
        52, 62, 72, 82,
        17, 27, 37, 47,
        57, 67, 77, 87
    };
    int16_t coeff[16];
    int16_t recon[16];

    printf("Test: DCT-VIII 4x4 round-trip... ");

    memset(coeff, 0, sizeof(coeff));
    memset(recon, 0, sizeof(recon));

    vcx_dct8_4x4_fwd(src, coeff, 4);
    vcx_dct8_4x4_inv(coeff, recon, 4);

    if (roundtrip_check_NxN(src, recon, 4, 2)) {
        printf("PASS\n");
    } else {
        int i;
        printf("FAIL\n");
        printf("  src:   ");
        for (i = 0; i < 16; i++) printf("%4d ", src[i]);
        printf("\n  recon: ");
        for (i = 0; i < 16; i++) printf("%4d ", recon[i]);
        printf("\n");
    }
    check(roundtrip_check_NxN(src, recon, 4, 2), "DCT-VIII 4x4 round-trip within +-2");
}

/* ---- DCT-II 16x16 round-trip ---- */
static void test_dct2_16x16_roundtrip(void)
{
    int16_t src[16 * 16];
    int16_t coeff[16 * 16];
    int16_t recon[16 * 16];
    int i;

    printf("Test: DCT-II 16x16 round-trip... ");

    /* Fill with a gradient pattern */
    for (i = 0; i < 16 * 16; i++)
        src[i] = (int16_t)((i * 7 + 3) % 200 - 100);

    memset(coeff, 0, sizeof(coeff));
    memset(recon, 0, sizeof(recon));

    vcx_dct2_16x16_fwd(src, coeff, 16);
    vcx_dct2_16x16_inv(coeff, recon, 16);

    if (roundtrip_check_NxN(src, recon, 16, 3)) {
        printf("PASS\n");
    } else {
        printf("FAIL\n");
        printf("  (showing first 16 values)\n");
        printf("  src:   ");
        for (i = 0; i < 16; i++) printf("%4d ", src[i]);
        printf("\n  recon: ");
        for (i = 0; i < 16; i++) printf("%4d ", recon[i]);
        printf("\n");
    }
    check(roundtrip_check_NxN(src, recon, 16, 3), "DCT-II 16x16 round-trip within +-3");
}

/* ---- DCT-II 32x32 round-trip ---- */
static void test_dct2_32x32_roundtrip(void)
{
    int16_t *src   = (int16_t *)malloc(32 * 32 * sizeof(int16_t));
    int16_t *coeff = (int16_t *)malloc(32 * 32 * sizeof(int16_t));
    int16_t *recon = (int16_t *)malloc(32 * 32 * sizeof(int16_t));
    int i;
    int ok;

    printf("Test: DCT-II 32x32 round-trip... ");

    /* Fill with a gradient pattern */
    for (i = 0; i < 32 * 32; i++)
        src[i] = (int16_t)((i * 11 + 5) % 200 - 100);

    memset(coeff, 0, 32 * 32 * sizeof(int16_t));
    memset(recon, 0, 32 * 32 * sizeof(int16_t));

    vcx_dct2_32x32_fwd(src, coeff, 32);
    vcx_dct2_32x32_inv(coeff, recon, 32);

    ok = roundtrip_check_NxN(src, recon, 32, 3);
    if (ok) {
        printf("PASS\n");
    } else {
        printf("FAIL\n");
        printf("  (showing first 16 values)\n");
        printf("  src:   ");
        for (i = 0; i < 16; i++) printf("%4d ", src[i]);
        printf("\n  recon: ");
        for (i = 0; i < 16; i++) printf("%4d ", recon[i]);
        printf("\n");
    }
    check(ok, "DCT-II 32x32 round-trip within +-3");

    free(src);
    free(coeff);
    free(recon);
}

/* ---- Generic dispatch tests ---- */
static void test_dispatch_dct2_4x4(void)
{
    int16_t src[16] = {
        10, 20, 30, 40,
        50, 60, 70, 80,
        15, 25, 35, 45,
        55, 65, 75, 85
    };
    int16_t coeff_direct[16];
    int16_t coeff_dispatch[16];

    printf("Test: dispatch DCT-II 4x4 matches direct call... ");

    memset(coeff_direct, 0, sizeof(coeff_direct));
    memset(coeff_dispatch, 0, sizeof(coeff_dispatch));

    vcx_dct2_4x4_fwd(src, coeff_direct, 4);
    vcx_transform_fwd(src, coeff_dispatch, 4, 4, 4, VCX_TX_DCT2);

    check(memcmp(coeff_direct, coeff_dispatch, sizeof(coeff_direct)) == 0,
          "dispatch DCT-II 4x4 fwd matches direct");

    if (memcmp(coeff_direct, coeff_dispatch, sizeof(coeff_direct)) == 0)
        printf("PASS\n");
    else
        printf("FAIL\n");
}

static void test_dispatch_dst7_4x4(void)
{
    int16_t src[16] = {
        10, 20, 30, 40,
        50, 60, 70, 80,
        15, 25, 35, 45,
        55, 65, 75, 85
    };
    int16_t coeff_direct[16];
    int16_t coeff_dispatch[16];

    printf("Test: dispatch DST-VII 4x4 matches direct call... ");

    memset(coeff_direct, 0, sizeof(coeff_direct));
    memset(coeff_dispatch, 0, sizeof(coeff_dispatch));

    vcx_dst7_4x4_fwd(src, coeff_direct, 4);
    vcx_transform_fwd(src, coeff_dispatch, 4, 4, 4, VCX_TX_DST7);

    check(memcmp(coeff_direct, coeff_dispatch, sizeof(coeff_direct)) == 0,
          "dispatch DST-VII 4x4 fwd matches direct");

    if (memcmp(coeff_direct, coeff_dispatch, sizeof(coeff_direct)) == 0)
        printf("PASS\n");
    else
        printf("FAIL\n");
}

static void test_dispatch_dct8_4x4(void)
{
    int16_t src[16] = {
        10, 20, 30, 40,
        50, 60, 70, 80,
        15, 25, 35, 45,
        55, 65, 75, 85
    };
    int16_t coeff_direct[16];
    int16_t coeff_dispatch[16];

    printf("Test: dispatch DCT-VIII 4x4 matches direct call... ");

    memset(coeff_direct, 0, sizeof(coeff_direct));
    memset(coeff_dispatch, 0, sizeof(coeff_dispatch));

    vcx_dct8_4x4_fwd(src, coeff_direct, 4);
    vcx_transform_fwd(src, coeff_dispatch, 4, 4, 4, VCX_TX_DCT8);

    check(memcmp(coeff_direct, coeff_dispatch, sizeof(coeff_direct)) == 0,
          "dispatch DCT-VIII 4x4 fwd matches direct");

    if (memcmp(coeff_direct, coeff_dispatch, sizeof(coeff_direct)) == 0)
        printf("PASS\n");
    else
        printf("FAIL\n");
}

static void test_dispatch_fallback(void)
{
    int16_t src[16] = {
        10, 20, 30, 40,
        50, 60, 70, 80,
        15, 25, 35, 45,
        55, 65, 75, 85
    };
    int16_t coeff[16];
    int16_t recon[16];

    printf("Test: dispatch DST-VII round-trip via generic... ");

    memset(coeff, 0, sizeof(coeff));
    memset(recon, 0, sizeof(recon));

    vcx_transform_fwd(src, coeff, 4, 4, 4, VCX_TX_DST7);
    vcx_transform_inv(coeff, recon, 4, 4, 4, VCX_TX_DST7);

    check(roundtrip_check_NxN(src, recon, 4, 2),
          "dispatch DST-VII 4x4 round-trip via generic dispatch");

    if (roundtrip_check_NxN(src, recon, 4, 2))
        printf("PASS\n");
    else
        printf("FAIL\n");
}

static void test_dispatch_inv_roundtrip(void)
{
    int16_t src[16 * 16];
    int16_t coeff[16 * 16];
    int16_t recon[16 * 16];
    int i;

    printf("Test: dispatch 16x16 DCT-II inverse round-trip... ");

    for (i = 0; i < 16 * 16; i++)
        src[i] = (int16_t)((i * 7 + 3) % 200 - 100);

    memset(coeff, 0, sizeof(coeff));
    memset(recon, 0, sizeof(recon));

    vcx_transform_fwd(src, coeff, 16, 16, 16, VCX_TX_DCT2);
    vcx_transform_inv(coeff, recon, 16, 16, 16, VCX_TX_DCT2);

    if (roundtrip_check_NxN(src, recon, 16, 3)) {
        printf("PASS\n");
    } else {
        printf("FAIL\n");
    }
    check(roundtrip_check_NxN(src, recon, 16, 3),
          "dispatch 16x16 DCT-II round-trip within +-3");
}

int main(void)
{
    printf("=== VideoCodex Transform Tests ===\n\n");

    /* DST-VII tests */
    test_dst7_4x4_roundtrip();

    /* DCT-VIII tests */
    test_dct8_4x4_roundtrip();

    /* DCT-II 16x16 tests */
    test_dct2_16x16_roundtrip();

    /* DCT-II 32x32 tests */
    test_dct2_32x32_roundtrip();

    /* Generic dispatch tests */
    test_dispatch_dct2_4x4();
    test_dispatch_dst7_4x4();
    test_dispatch_dct8_4x4();
    test_dispatch_fallback();
    test_dispatch_inv_roundtrip();

    printf("\n=== Results: %d passed, %d failed ===\n", g_pass, g_fail);

    if (g_fail > 0) {
        printf("SOME TESTS FAILED!\n");
        return 1;
    }
    printf("All transform tests passed.\n");
    return 0;
}
