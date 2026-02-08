/**
 * VideoCodex - Subblock Transform (SBT) tests
 *
 * Tests:
 *  1. test_sbt_allowed      - size constraints (8x8 yes, 4x4 no, 64x64 no)
 *  2. test_region_half_horz  - correct subblock region for HALF_HORZ
 *  3. test_region_half_vert  - correct subblock region for HALF_VERT
 *  4. test_apply_none        - non-zero coefficients for non-zero input
 *  5. test_apply_half_zeros  - half of coefficient area is zero
 *  6. test_choose_zero       - zero residual returns SBT_NONE
 */

#include "vcx_internal.h"
#include <stdio.h>
#include <string.h>

/* All SBT types and functions are declared in vcx_internal.h */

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

/* ---- Test 1: SBT allowed size constraints ---- */
static void test_sbt_allowed(void)
{
    TEST("sbt_allowed size constraints");

    /* 8x8 should be allowed (64 <= 1024, both dims >= 8) */
    if (!vcx_sbt_allowed(8, 8)) {
        FAIL("8x8 should be allowed");
        return;
    }

    /* 4x4 should NOT be allowed (dims < 8) */
    if (vcx_sbt_allowed(4, 4)) {
        FAIL("4x4 should NOT be allowed");
        return;
    }

    /* 64x64 should NOT be allowed (4096 > 1024) */
    if (vcx_sbt_allowed(64, 64)) {
        FAIL("64x64 should NOT be allowed (area > 1024)");
        return;
    }

    /* Edge cases */
    if (!vcx_sbt_allowed(32, 32)) {
        FAIL("32x32 should be allowed (1024 <= 1024)");
        return;
    }

    if (vcx_sbt_allowed(4, 8)) {
        FAIL("4x8 should NOT be allowed (width < 8)");
        return;
    }

    if (vcx_sbt_allowed(8, 4)) {
        FAIL("8x4 should NOT be allowed (height < 8)");
        return;
    }

    PASS();
}

/* ---- Test 2: Region computation for HALF_HORZ ---- */
static void test_region_half_horz(void)
{
    TEST("region HALF_HORZ");

    int sub_x, sub_y, sub_w, sub_h;

    /* pos_flag=0: top half of 16x16 */
    vcx_sbt_get_region(VCX_SBT_HALF_HORZ, 16, 16, 0,
                        &sub_x, &sub_y, &sub_w, &sub_h);
    if (sub_x != 0 || sub_y != 0 || sub_w != 16 || sub_h != 8) {
        printf("got (%d,%d,%d,%d) expected (0,0,16,8) ", sub_x, sub_y, sub_w, sub_h);
        FAIL("wrong region for HALF_HORZ pos_flag=0");
        return;
    }

    /* pos_flag=1: bottom half of 16x16 */
    vcx_sbt_get_region(VCX_SBT_HALF_HORZ, 16, 16, 1,
                        &sub_x, &sub_y, &sub_w, &sub_h);
    if (sub_x != 0 || sub_y != 8 || sub_w != 16 || sub_h != 8) {
        printf("got (%d,%d,%d,%d) expected (0,8,16,8) ", sub_x, sub_y, sub_w, sub_h);
        FAIL("wrong region for HALF_HORZ pos_flag=1");
        return;
    }

    PASS();
}

/* ---- Test 3: Region computation for HALF_VERT ---- */
static void test_region_half_vert(void)
{
    TEST("region HALF_VERT");

    int sub_x, sub_y, sub_w, sub_h;

    /* pos_flag=0: left half of 16x8 */
    vcx_sbt_get_region(VCX_SBT_HALF_VERT, 16, 8, 0,
                        &sub_x, &sub_y, &sub_w, &sub_h);
    if (sub_x != 0 || sub_y != 0 || sub_w != 8 || sub_h != 8) {
        printf("got (%d,%d,%d,%d) expected (0,0,8,8) ", sub_x, sub_y, sub_w, sub_h);
        FAIL("wrong region for HALF_VERT pos_flag=0");
        return;
    }

    /* pos_flag=1: right half of 16x8 */
    vcx_sbt_get_region(VCX_SBT_HALF_VERT, 16, 8, 1,
                        &sub_x, &sub_y, &sub_w, &sub_h);
    if (sub_x != 8 || sub_y != 0 || sub_w != 8 || sub_h != 8) {
        printf("got (%d,%d,%d,%d) expected (8,0,8,8) ", sub_x, sub_y, sub_w, sub_h);
        FAIL("wrong region for HALF_VERT pos_flag=1");
        return;
    }

    PASS();
}

/* ---- Test 4: SBT_NONE produces non-zero coefficients ---- */
static void test_apply_none(void)
{
    TEST("apply SBT_NONE produces non-zero coefficients");

    int16_t residual[64]; /* 8x8 */
    int16_t coeff[64];
    int i;

    /* Fill residual with non-zero values */
    for (i = 0; i < 64; i++) {
        residual[i] = (int16_t)((i + 1) * 10);
    }

    memset(coeff, 0, sizeof(coeff));
    vcx_sbt_apply(residual, coeff, 8, 8, VCX_SBT_NONE, 0);

    /* Check that at least some coefficients are non-zero */
    int has_nonzero = 0;
    for (i = 0; i < 64; i++) {
        if (coeff[i] != 0) {
            has_nonzero = 1;
            break;
        }
    }

    if (!has_nonzero) {
        FAIL("all coefficients zero from non-zero residual");
        return;
    }

    PASS();
}

/* ---- Test 5: Half SBT zeros out the non-subblock region ---- */
static void test_apply_half_zeros(void)
{
    TEST("apply HALF_HORZ zeros out non-subblock region");

    int16_t residual[64]; /* 8x8 */
    int16_t coeff[64];
    int r, c;

    /* Fill residual with non-zero values */
    for (int i = 0; i < 64; i++) {
        residual[i] = (int16_t)((i + 1) * 5);
    }

    /* HALF_HORZ pos_flag=0 -> transform top half (rows 0-3), bottom half zero */
    memset(coeff, 0, sizeof(coeff));
    vcx_sbt_apply(residual, coeff, 8, 8, VCX_SBT_HALF_HORZ, 0);

    /* The bottom half (rows 4-7) of the coefficient buffer should be all zero */
    int bottom_all_zero = 1;
    for (r = 4; r < 8; r++) {
        for (c = 0; c < 8; c++) {
            if (coeff[r * 8 + c] != 0) {
                bottom_all_zero = 0;
                break;
            }
        }
        if (!bottom_all_zero) break;
    }

    if (!bottom_all_zero) {
        FAIL("bottom half should be all zeros for HALF_HORZ pos_flag=0");
        return;
    }

    /* The top half should have at least some non-zero coefficients */
    int top_has_nonzero = 0;
    for (r = 0; r < 4; r++) {
        for (c = 0; c < 8; c++) {
            if (coeff[r * 8 + c] != 0) {
                top_has_nonzero = 1;
                break;
            }
        }
        if (top_has_nonzero) break;
    }

    if (!top_has_nonzero) {
        FAIL("top half should have non-zero coefficients");
        return;
    }

    PASS();
}

/* ---- Test 6: Zero residual returns SBT_NONE ---- */
static void test_choose_zero(void)
{
    TEST("choose with zero residual returns SBT_NONE");

    int16_t residual[64]; /* 8x8 */
    memset(residual, 0, sizeof(residual));

    int chosen = vcx_sbt_choose(residual, 8, 8, 1.0);

    if (chosen != VCX_SBT_NONE) {
        printf("got %d expected %d ", chosen, VCX_SBT_NONE);
        FAIL("zero residual should choose SBT_NONE");
        return;
    }

    PASS();
}

int main(void)
{
    printf("VideoCodex SBT Tests\n");
    printf("====================\n");

    test_sbt_allowed();
    test_region_half_horz();
    test_region_half_vert();
    test_apply_none();
    test_apply_half_zeros();
    test_choose_zero();

    printf("\nResults: %d/%d tests passed\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
