#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include "vcx_internal.h"

/* --------------------------------------------------------------- */
/*  Test 1: BS derivation - same mode/MV gives BS=0                */
/* --------------------------------------------------------------- */

static void test_bs_same_mode_same_mv(void)
{
    printf("Test: BS derivation same mode/MV gives BS=0... ");

    vcx_mv mv_p = { 4, 8 };
    vcx_mv mv_q = { 4, 8 };

    int bs = vcx_deblock_derive_bs(1, 1, mv_p, mv_q, 0);
    assert(bs == 0);

    /* Also test with zero MVs */
    vcx_mv zero_p = { 0, 0 };
    vcx_mv zero_q = { 0, 0 };
    bs = vcx_deblock_derive_bs(0, 0, zero_p, zero_q, 0);
    assert(bs == 0);

    /* Same mode, small MV difference (less than 1 full pel = 4 qpel) */
    vcx_mv mv_a = { 10, 20 };
    vcx_mv mv_b = { 12, 22 };
    bs = vcx_deblock_derive_bs(5, 5, mv_a, mv_b, 0);
    assert(bs == 0);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 2: BS derivation - different mode gives BS=1              */
/* --------------------------------------------------------------- */

static void test_bs_different_mode(void)
{
    printf("Test: BS derivation different mode gives BS=1... ");

    vcx_mv mv = { 0, 0 };

    int bs = vcx_deblock_derive_bs(0, 1, mv, mv, 0);
    assert(bs == 1);

    bs = vcx_deblock_derive_bs(VCX_INTRA_PLANAR, VCX_INTRA_DC, mv, mv, 0);
    assert(bs == 1);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 3: BS derivation - large MV difference gives BS=1         */
/* --------------------------------------------------------------- */

static void test_bs_large_mv_diff(void)
{
    printf("Test: BS derivation large MV diff gives BS=1... ");

    vcx_mv mv_p = { 0, 0 };
    vcx_mv mv_q = { 4, 0 };  /* 1 full pixel difference in x */

    int bs = vcx_deblock_derive_bs(1, 1, mv_p, mv_q, 0);
    assert(bs == 1);

    /* Large y difference */
    vcx_mv mv_q2 = { 0, 8 };
    bs = vcx_deblock_derive_bs(1, 1, mv_p, mv_q2, 0);
    assert(bs == 1);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 4: BS derivation - has_coeff gives BS=2                   */
/* --------------------------------------------------------------- */

static void test_bs_has_coeff(void)
{
    printf("Test: BS derivation has_coeff gives BS=2... ");

    vcx_mv mv = { 0, 0 };

    /* Even with same mode and same MV, coefficients force BS=2 */
    int bs = vcx_deblock_derive_bs(0, 0, mv, mv, 1);
    assert(bs == 2);

    /* Also with different modes, coeff still dominates */
    bs = vcx_deblock_derive_bs(0, 1, mv, mv, 1);
    assert(bs == 2);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 5: Threshold lookup - different QPs give different values */
/* --------------------------------------------------------------- */

static void test_threshold_lookup(void)
{
    printf("Test: Threshold lookup QP 22 vs QP 37... ");

    int beta22 = vcx_deblock_beta(22);
    int tc22   = vcx_deblock_tc(22);
    int beta37 = vcx_deblock_beta(37);
    int tc37   = vcx_deblock_tc(37);

    /* Higher QP should give larger thresholds (more filtering) */
    assert(beta37 > beta22);
    assert(tc37 > tc22);

    /* Values should be reasonable (positive for these QPs) */
    assert(beta22 > 0);
    assert(tc22 > 0);
    assert(beta37 > 0);
    assert(tc37 > 0);

    /* Beta should be larger than tc for same QP */
    assert(beta22 > tc22);
    assert(beta37 > tc37);

    printf("PASS (beta22=%d tc22=%d beta37=%d tc37=%d)\n",
           beta22, tc22, beta37, tc37);
}

/* --------------------------------------------------------------- */
/*  Test 6: Threshold lookup - clamping at boundaries              */
/* --------------------------------------------------------------- */

static void test_threshold_clamping(void)
{
    printf("Test: Threshold lookup clamping at QP boundaries... ");

    /* QP 0 should give zero thresholds */
    int beta0 = vcx_deblock_beta(0);
    int tc0   = vcx_deblock_tc(0);
    assert(beta0 == 0);
    assert(tc0 == 0);

    /* Negative QP should be clamped to 0 */
    int beta_neg = vcx_deblock_beta(-5);
    assert(beta_neg == 0);

    /* QP > 51 should be clamped to 51 */
    int beta_high = vcx_deblock_beta(60);
    int beta51    = vcx_deblock_beta(51);
    assert(beta_high == beta51);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 7: 4-tap filter smooths a step edge                       */
/* --------------------------------------------------------------- */

static void test_4tap_step_edge(void)
{
    printf("Test: 4-tap filter smooths step edge... ");

    /* Create a buffer with a vertical step edge in the middle.
     * 8 columns wide, 4 rows. Left side = 50, right side = 200.
     * Edge boundary is between column 3 and 4. */
    int stride = 8;
    uint8_t buf[4 * 8];

    for (int y = 0; y < 4; y++) {
        for (int x = 0; x < 8; x++) {
            buf[y * stride + x] = (x < 4) ? 50 : 200;
        }
    }

    /* Save original boundary values */
    uint8_t orig_p0[4], orig_q0[4];
    for (int i = 0; i < 4; i++) {
        orig_p0[i] = buf[i * stride + 3];
        orig_q0[i] = buf[i * stride + 4];
    }

    /* Apply vertical edge filter at column 4 */
    int beta = 30;
    int tc = 10;
    vcx_deblock_edge_v(&buf[4], stride, beta, tc);

    /* Verify that boundary was smoothed: p0 should increase, q0 decrease */
    for (int i = 0; i < 4; i++) {
        uint8_t new_p0 = buf[i * stride + 3];
        uint8_t new_q0 = buf[i * stride + 4];

        assert(new_p0 >= orig_p0[i]);  /* p0 moves toward q0 */
        assert(new_q0 <= orig_q0[i]);  /* q0 moves toward p0 */
        /* Gap should be smaller */
        assert((new_q0 - new_p0) < (orig_q0[i] - orig_p0[i]));
    }

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 8: 7-tap strong filter on step edge with block_size >= 32 */
/* --------------------------------------------------------------- */

static void test_7tap_strong_filter(void)
{
    printf("Test: 7-tap strong filter on step edge (block_size>=32)... ");

    /* Create a vertical step edge with enough margin for 7-tap filter.
     * We need at least 4 samples on each side (p3..p0 | q0..q3).
     * Total width: 16, height: 4. Edge at column 8. */
    int stride = 16;
    uint8_t buf[4 * 16];

    for (int y = 0; y < 4; y++) {
        for (int x = 0; x < 16; x++) {
            buf[y * stride + x] = (x < 8) ? 60 : 200;
        }
    }

    /* Save boundary values */
    uint8_t orig_vals[4][8];
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 8; j++) {
            orig_vals[i][j] = buf[i * stride + 4 + j]; /* columns 4..11 */
        }
    }

    /* Apply 7-tap filter through filter_edge with bs=2, block_size=32 */
    int qp = 30;
    vcx_deblock_filter_edge(&buf[8], stride, 2, qp, 32, 1);

    /* The filter should have modified some boundary samples */
    int changed = 0;
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 8; j++) {
            if (buf[i * stride + 4 + j] != orig_vals[i][j])
                changed++;
        }
    }
    assert(changed > 0);

    /* Boundary gap should be reduced */
    for (int i = 0; i < 4; i++) {
        int p0 = buf[i * stride + 7];
        int q0 = buf[i * stride + 8];
        /* After filtering, the gap should be smaller than original 140 */
        assert((q0 - p0) < 140);
    }

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 9: Filter preserves flat regions                          */
/* --------------------------------------------------------------- */

static void test_filter_preserves_flat(void)
{
    printf("Test: Filter preserves flat regions (no edge)... ");

    /* Create a flat region - all pixels = 128 */
    int stride = 16;
    uint8_t buf[8 * 16];
    memset(buf, 128, sizeof(buf));

    /* Save original */
    uint8_t orig[8 * 16];
    memcpy(orig, buf, sizeof(buf));

    /* Apply 4-tap vertical filter in the middle */
    vcx_deblock_edge_v(&buf[8], stride, 30, 10);

    /* Should be unchanged since there's no edge */
    for (int y = 0; y < 8; y++) {
        for (int x = 0; x < 16; x++) {
            assert(buf[y * stride + x] == orig[y * stride + x]);
        }
    }

    /* Apply through filter_edge as well */
    memset(buf, 128, sizeof(buf));
    vcx_deblock_filter_edge(&buf[8], stride, 2, 30, 32, 1);

    for (int y = 0; y < 8; y++) {
        for (int x = 0; x < 16; x++) {
            assert(buf[y * stride + x] == 128);
        }
    }

    /* Also test horizontal edge on flat data */
    memset(buf, 128, sizeof(buf));
    vcx_deblock_filter_edge(&buf[4 * stride], stride, 2, 30, 32, 0);

    for (int y = 0; y < 8; y++) {
        for (int x = 0; x < 16; x++) {
            assert(buf[y * stride + x] == 128);
        }
    }

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 10: filter_edge with BS=0 is a no-op                     */
/* --------------------------------------------------------------- */

static void test_filter_edge_bs0_noop(void)
{
    printf("Test: filter_edge with BS=0 is a no-op... ");

    int stride = 16;
    uint8_t buf[8 * 16];

    /* Create a step edge */
    for (int y = 0; y < 8; y++) {
        for (int x = 0; x < 16; x++) {
            buf[y * stride + x] = (x < 8) ? 50 : 200;
        }
    }

    uint8_t orig[8 * 16];
    memcpy(orig, buf, sizeof(buf));

    /* BS=0 should not modify anything */
    vcx_deblock_filter_edge(&buf[8], stride, 0, 30, 16, 1);

    assert(memcmp(buf, orig, sizeof(buf)) == 0);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 11: filter_edge uses 4-tap for small blocks               */
/* --------------------------------------------------------------- */

static void test_filter_edge_small_block_4tap(void)
{
    printf("Test: filter_edge uses 4-tap for block_size < 32... ");

    int stride = 16;
    uint8_t buf[8 * 16];

    /* Step edge */
    for (int y = 0; y < 8; y++) {
        for (int x = 0; x < 16; x++) {
            buf[y * stride + x] = (x < 8) ? 60 : 200;
        }
    }

    /* Apply with block_size=16 (should use 4-tap) */
    int qp = 30;
    vcx_deblock_filter_edge(&buf[8], stride, 1, qp, 16, 1);

    /* Boundary gap should be reduced by 4-tap filter */
    for (int i = 0; i < 4; i++) {
        int p0 = buf[i * stride + 7];
        int q0 = buf[i * stride + 8];
        assert((q0 - p0) < 140);
    }

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Main                                                           */
/* --------------------------------------------------------------- */

int main(void)
{
    test_bs_same_mode_same_mv();
    test_bs_different_mode();
    test_bs_large_mv_diff();
    test_bs_has_coeff();
    test_threshold_lookup();
    test_threshold_clamping();
    test_4tap_step_edge();
    test_7tap_strong_filter();
    test_filter_preserves_flat();
    test_filter_edge_bs0_noop();
    test_filter_edge_small_block_4tap();

    printf("All deblock tests passed.\n");
    return 0;
}
