/**
 * VideoCodex - Intra Sub-Partitions (ISP) tests
 *
 * Tests:
 *  1. test_isp_allowed    - 8x8 angular OK, DC not OK, 2x2 not OK
 *  2. test_num_parts      - verify partition counts for each ISP mode
 *  3. test_subpart_horz   - verify horizontal sub-partition positions
 *  4. test_subpart_vert   - verify vertical sub-partition positions
 *  5. test_encode_produces_recon - recon buffer gets filled
 *  6. test_rd_cost_nonneg - RD cost is >= 0
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vcx_internal.h"

/* All ISP types and functions are declared in vcx_internal.h */

/* ---- Test harness ---- */

static int tests_run = 0;
static int tests_passed = 0;

#define TEST(name) do { \
    tests_run++; \
    printf("  [TEST] %s ... ", name); \
} while(0)

#define PASS() do { \
    tests_passed++; \
    printf("PASSED\n"); \
} while(0)

#define FAIL(msg) do { \
    printf("FAILED: %s\n", msg); \
} while(0)

/* ------------------------------------------------------------------ */
/*  Test 1: ISP allowed checks                                        */
/* ------------------------------------------------------------------ */

static void test_isp_allowed(void)
{
    TEST("isp_allowed: 8x8 angular OK, DC not OK, 2x2 not OK");

    /* 8x8 with angular mode (mode 10) should be allowed */
    if (!vcx_isp_allowed(8, 8, 10)) {
        FAIL("8x8 angular mode 10 should be allowed");
        return;
    }

    /* 8x8 with DC mode (mode 1) should NOT be allowed */
    if (vcx_isp_allowed(8, 8, VCX_INTRA_DC)) {
        FAIL("8x8 DC mode should not be allowed");
        return;
    }

    /* 8x8 with planar mode (mode 0) should NOT be allowed */
    if (vcx_isp_allowed(8, 8, VCX_INTRA_PLANAR)) {
        FAIL("8x8 planar mode should not be allowed");
        return;
    }

    /* 2x2 with angular mode should NOT be allowed (too small) */
    if (vcx_isp_allowed(2, 2, 10)) {
        FAIL("2x2 should not be allowed");
        return;
    }

    /* 4x4 with angular mode should be allowed */
    if (!vcx_isp_allowed(4, 4, 10)) {
        FAIL("4x4 angular should be allowed");
        return;
    }

    /* 128x128 should NOT be allowed (exceeds 64) */
    if (vcx_isp_allowed(128, 128, 10)) {
        FAIL("128x128 should not be allowed");
        return;
    }

    /* 64x64 should be allowed */
    if (!vcx_isp_allowed(64, 64, 10)) {
        FAIL("64x64 angular should be allowed");
        return;
    }

    /* 4x2 should NOT be allowed (min dim = 2 < 4) */
    if (vcx_isp_allowed(4, 2, 10)) {
        FAIL("4x2 should not be allowed (min dim < 4)");
        return;
    }

    PASS();
}

/* ------------------------------------------------------------------ */
/*  Test 2: Number of partitions                                       */
/* ------------------------------------------------------------------ */

static void test_num_parts(void)
{
    TEST("num_parts: verify counts for each ISP mode");

    /* ISP_NONE always gives 1 */
    if (vcx_isp_num_parts(VCX_ISP_NONE, 8, 8) != 1) {
        FAIL("ISP_NONE should give 1 partition");
        return;
    }

    /* ISP_HORZ, height=8 -> 4 parts */
    if (vcx_isp_num_parts(VCX_ISP_HORZ, 8, 8) != 4) {
        FAIL("ISP_HORZ 8x8 should give 4 parts");
        return;
    }

    /* ISP_HORZ, height=4 -> 2 parts */
    if (vcx_isp_num_parts(VCX_ISP_HORZ, 8, 4) != 2) {
        FAIL("ISP_HORZ 8x4 should give 2 parts");
        return;
    }

    /* ISP_VERT, width=8 -> 4 parts */
    if (vcx_isp_num_parts(VCX_ISP_VERT, 8, 8) != 4) {
        FAIL("ISP_VERT 8x8 should give 4 parts");
        return;
    }

    /* ISP_VERT, width=4 -> 2 parts */
    if (vcx_isp_num_parts(VCX_ISP_VERT, 4, 8) != 2) {
        FAIL("ISP_VERT 4x8 should give 2 parts");
        return;
    }

    /* ISP_HORZ, height=16 -> 4 parts */
    if (vcx_isp_num_parts(VCX_ISP_HORZ, 8, 16) != 4) {
        FAIL("ISP_HORZ 8x16 should give 4 parts");
        return;
    }

    /* ISP_VERT, width=16 -> 4 parts */
    if (vcx_isp_num_parts(VCX_ISP_VERT, 16, 8) != 4) {
        FAIL("ISP_VERT 16x8 should give 4 parts");
        return;
    }

    PASS();
}

/* ------------------------------------------------------------------ */
/*  Test 3: Horizontal sub-partition positions                         */
/* ------------------------------------------------------------------ */

static void test_subpart_horz(void)
{
    TEST("subpart_horz: verify positions for 8x8 block, 4 parts");

    int width = 8, height = 8;
    int num_parts = vcx_isp_num_parts(VCX_ISP_HORZ, width, height);

    if (num_parts != 4) {
        FAIL("expected 4 horizontal partitions for 8x8");
        return;
    }

    /* Each partition should be 8x2, stacked vertically */
    for (int p = 0; p < num_parts; p++) {
        int sx, sy, sw, sh;
        vcx_isp_get_subpart(VCX_ISP_HORZ, p, num_parts, width, height,
                            &sx, &sy, &sw, &sh);

        if (sx != 0) {
            FAIL("horizontal partition should have sub_x == 0");
            return;
        }
        if (sy != p * 2) {
            FAIL("horizontal partition sub_y mismatch");
            return;
        }
        if (sw != 8) {
            FAIL("horizontal partition should have full width");
            return;
        }
        if (sh != 2) {
            FAIL("horizontal partition height should be 2");
            return;
        }
    }

    /* Also test 8x4 -> 2 partitions, each 8x2 */
    num_parts = vcx_isp_num_parts(VCX_ISP_HORZ, 8, 4);
    if (num_parts != 2) {
        FAIL("expected 2 horizontal partitions for 8x4");
        return;
    }

    for (int p = 0; p < num_parts; p++) {
        int sx, sy, sw, sh;
        vcx_isp_get_subpart(VCX_ISP_HORZ, p, num_parts, 8, 4,
                            &sx, &sy, &sw, &sh);
        if (sx != 0 || sy != p * 2 || sw != 8 || sh != 2) {
            FAIL("8x4 horizontal partition geometry mismatch");
            return;
        }
    }

    PASS();
}

/* ------------------------------------------------------------------ */
/*  Test 4: Vertical sub-partition positions                           */
/* ------------------------------------------------------------------ */

static void test_subpart_vert(void)
{
    TEST("subpart_vert: verify positions for 8x8 block, 4 parts");

    int width = 8, height = 8;
    int num_parts = vcx_isp_num_parts(VCX_ISP_VERT, width, height);

    if (num_parts != 4) {
        FAIL("expected 4 vertical partitions for 8x8");
        return;
    }

    /* Each partition should be 2x8, side by side */
    for (int p = 0; p < num_parts; p++) {
        int sx, sy, sw, sh;
        vcx_isp_get_subpart(VCX_ISP_VERT, p, num_parts, width, height,
                            &sx, &sy, &sw, &sh);

        if (sy != 0) {
            FAIL("vertical partition should have sub_y == 0");
            return;
        }
        if (sx != p * 2) {
            FAIL("vertical partition sub_x mismatch");
            return;
        }
        if (sh != 8) {
            FAIL("vertical partition should have full height");
            return;
        }
        if (sw != 2) {
            FAIL("vertical partition width should be 2");
            return;
        }
    }

    /* Also test 4x8 -> 2 partitions, each 2x8 */
    num_parts = vcx_isp_num_parts(VCX_ISP_VERT, 4, 8);
    if (num_parts != 2) {
        FAIL("expected 2 vertical partitions for 4x8");
        return;
    }

    for (int p = 0; p < num_parts; p++) {
        int sx, sy, sw, sh;
        vcx_isp_get_subpart(VCX_ISP_VERT, p, num_parts, 4, 8,
                            &sx, &sy, &sw, &sh);
        if (sy != 0 || sx != p * 2 || sw != 2 || sh != 8) {
            FAIL("4x8 vertical partition geometry mismatch");
            return;
        }
    }

    PASS();
}

/* ------------------------------------------------------------------ */
/*  Test 5: Encode produces non-zero reconstruction                    */
/* ------------------------------------------------------------------ */

static void test_encode_produces_recon(void)
{
    TEST("encode_produces_recon: recon buffer gets filled");

    int width = 8, height = 8;
    int stride = width;

    /* Create a source block with a gradient pattern */
    uint8_t src[64];
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            src[y * stride + x] = (uint8_t)(y * 16 + x * 16);
        }
    }

    /* Test ISP_HORZ encoding */
    uint8_t recon_h[64];
    memset(recon_h, 0, sizeof(recon_h));

    vcx_isp_encode_block(src, stride, recon_h, stride,
                          width, height, VCX_INTRA_ANGULAR_BASE + 10,
                          VCX_ISP_HORZ);

    /* Verify recon has been filled (not all zeros) */
    int has_nonzero = 0;
    for (int i = 0; i < width * height; i++) {
        if (recon_h[i] != 0) { has_nonzero = 1; break; }
    }
    if (!has_nonzero) {
        FAIL("ISP_HORZ recon is all zeros");
        return;
    }

    /* Test ISP_VERT encoding */
    uint8_t recon_v[64];
    memset(recon_v, 0, sizeof(recon_v));

    vcx_isp_encode_block(src, stride, recon_v, stride,
                          width, height, VCX_INTRA_ANGULAR_BASE + 10,
                          VCX_ISP_VERT);

    has_nonzero = 0;
    for (int i = 0; i < width * height; i++) {
        if (recon_v[i] != 0) { has_nonzero = 1; break; }
    }
    if (!has_nonzero) {
        FAIL("ISP_VERT recon is all zeros");
        return;
    }

    /* Test ISP_NONE encoding */
    uint8_t recon_n[64];
    memset(recon_n, 0, sizeof(recon_n));

    vcx_isp_encode_block(src, stride, recon_n, stride,
                          width, height, VCX_INTRA_ANGULAR_BASE + 10,
                          VCX_ISP_NONE);

    has_nonzero = 0;
    for (int i = 0; i < width * height; i++) {
        if (recon_n[i] != 0) { has_nonzero = 1; break; }
    }
    if (!has_nonzero) {
        FAIL("ISP_NONE recon is all zeros");
        return;
    }

    PASS();
}

/* ------------------------------------------------------------------ */
/*  Test 6: RD cost is non-negative                                    */
/* ------------------------------------------------------------------ */

static void test_rd_cost_nonneg(void)
{
    TEST("rd_cost_nonneg: SSD cost >= 0 for all ISP modes");

    int width = 8, height = 8;
    int stride = width;

    /* Create a source block with varied content */
    uint8_t src[64];
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            src[y * stride + x] = (uint8_t)((x * 31 + y * 17) % 256);
        }
    }

    int intra_mode = VCX_INTRA_ANGULAR_BASE + 5;

    /* Test ISP_NONE */
    double cost_none = vcx_isp_rd_cost(src, stride, width, height,
                                        intra_mode, VCX_ISP_NONE);
    if (cost_none < 0.0) {
        FAIL("ISP_NONE cost is negative");
        return;
    }

    /* Test ISP_HORZ */
    double cost_horz = vcx_isp_rd_cost(src, stride, width, height,
                                        intra_mode, VCX_ISP_HORZ);
    if (cost_horz < 0.0) {
        FAIL("ISP_HORZ cost is negative");
        return;
    }

    /* Test ISP_VERT */
    double cost_vert = vcx_isp_rd_cost(src, stride, width, height,
                                        intra_mode, VCX_ISP_VERT);
    if (cost_vert < 0.0) {
        FAIL("ISP_VERT cost is negative");
        return;
    }

    /* Sanity: a perfectly flat block should have cost == 0 for ISP_NONE
     * (prediction is DC-like, residual quantizes to 0) -- but we use
     * angular mode here, so just verify cost is finite and non-negative.
     * We already checked >= 0 above, so this is just a bonus check. */
    uint8_t flat[64];
    memset(flat, 128, sizeof(flat));

    double cost_flat = vcx_isp_rd_cost(flat, stride, width, height,
                                        intra_mode, VCX_ISP_NONE);
    if (cost_flat < 0.0) {
        FAIL("flat block cost is negative");
        return;
    }

    PASS();
}

/* ------------------------------------------------------------------ */
/*  Main                                                               */
/* ------------------------------------------------------------------ */

int main(void)
{
    printf("VideoCodex ISP Tests\n");
    printf("====================\n");

    test_isp_allowed();
    test_num_parts();
    test_subpart_horz();
    test_subpart_vert();
    test_encode_produces_recon();
    test_rd_cost_nonneg();

    printf("\nResults: %d/%d tests passed\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
