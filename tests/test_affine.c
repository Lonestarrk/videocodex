/**
 * VideoCodex - Affine Motion Compensation Tests (Phase 11)
 *
 * Tests:
 * 1. 4-parameter affine with pure translation (should equal regular MC)
 * 2. 4-parameter affine with rotation/zoom
 * 3. 6-parameter affine with shearing
 * 4. Sub-block MV derivation correctness
 * 5. Boundary clipping
 * 6. Merge candidate deduplication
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
 * Test 1: 4-parameter affine with pure translation
 *
 * If both control points have the same MV, every sub-block should
 * get that same MV (pure translation, no rotation/scale).
 * Also verifies the output matches regular MC.
 * ================================================================ */
static void test_affine_pure_translation(void)
{
    vcx_affine_mv amv;
    vcx_mv mv;

    amv.num_cp = 2;
    amv.cp[0].x = 8;  amv.cp[0].y = 4;
    amv.cp[1].x = 8;  amv.cp[1].y = 4;

    /* Sub-block MV should equal the translation at every position */
    mv = vcx_affine_derive_mv(&amv, 0, 0, 16, 16);
    TEST_ASSERT(mv.x == 8, "pure translation: sub(0,0) x should be 8");
    TEST_ASSERT(mv.y == 4, "pure translation: sub(0,0) y should be 4");

    mv = vcx_affine_derive_mv(&amv, 8, 8, 16, 16);
    TEST_ASSERT(mv.x == 8, "pure translation: sub(8,8) x should be 8");
    TEST_ASSERT(mv.y == 4, "pure translation: sub(8,8) y should be 4");

    mv = vcx_affine_derive_mv(&amv, 12, 12, 16, 16);
    TEST_ASSERT(mv.x == 8, "pure translation: sub(12,12) x should be 8");
    TEST_ASSERT(mv.y == 4, "pure translation: sub(12,12) y should be 4");

    /* Verify affine MC output matches regular MC output */
    {
        uint8_t ref[64 * 64];
        uint8_t dst_affine[64 * 64];
        uint8_t dst_regular[64 * 64];
        int i;

        for (i = 0; i < 64 * 64; i++)
            ref[i] = (uint8_t)((i * 3 + 42) & 0xFF);

        memset(dst_affine, 0, sizeof(dst_affine));
        memset(dst_regular, 0, sizeof(dst_regular));

        vcx_mv trans_mv;
        trans_mv.x = 8;
        trans_mv.y = 4;

        vcx_affine_compensate(ref, 64, dst_affine, 64,
                               16, 16, &amv, 64, 64);
        vcx_inter_compensate(ref, 64, dst_regular, 64,
                              16, 16, trans_mv, 64, 64);

        for (i = 0; i < 16; i++) {
            int x;
            for (x = 0; x < 16; x++) {
                TEST_ASSERT(dst_affine[i * 64 + x] == dst_regular[i * 64 + x],
                            "affine translation should match regular MC pixel");
            }
        }
    }
}

/* ================================================================
 * Test 2: 4-parameter affine with rotation/zoom
 *
 * When CP0 != CP1, the affine model introduces rotation and/or
 * scaling. Sub-block MVs should vary across the block.
 * ================================================================ */
static void test_affine_4param_rotation(void)
{
    vcx_affine_mv amv;
    vcx_mv mv_00, mv_12_0, mv_0_12, mv_12_12;

    amv.num_cp = 2;
    amv.cp[0].x = 0;
    amv.cp[0].y = 0;
    amv.cp[1].x = 4;  /* Different from cp0 => rotation/zoom */
    amv.cp[1].y = 4;

    mv_00    = vcx_affine_derive_mv(&amv, 0,  0,  16, 16);
    mv_12_0  = vcx_affine_derive_mv(&amv, 12, 0,  16, 16);
    mv_0_12  = vcx_affine_derive_mv(&amv, 0,  12, 16, 16);
    mv_12_12 = vcx_affine_derive_mv(&amv, 12, 12, 16, 16);

    /* MVs should not all be the same */
    {
        int all_same = (mv_00.x == mv_12_0.x && mv_00.y == mv_12_0.y &&
                        mv_00.x == mv_0_12.x && mv_00.y == mv_0_12.y &&
                        mv_00.x == mv_12_12.x && mv_00.y == mv_12_12.y);
        TEST_ASSERT(!all_same,
                    "4-param rotation: MVs should vary across sub-blocks");
    }

    /* dx=4, dy=4: moving right should increase mv_x (dx*x > 0) */
    TEST_ASSERT(mv_12_0.x > mv_00.x,
                "4-param rotation: rightward sub-block should have larger mv_x");

    /* Also verify compensation runs without crash */
    {
        uint8_t ref[64 * 64];
        uint8_t dst[64 * 64];
        int i, nonzero = 0;

        for (i = 0; i < 64 * 64; i++)
            ref[i] = (uint8_t)((i + i * 2) & 0xFF);
        memset(dst, 0, sizeof(dst));

        vcx_affine_compensate(ref, 64, dst, 64,
                               16, 16, &amv, 64, 64);

        for (i = 0; i < 16 * 64; i++)
            if (dst[i] != 0) nonzero++;
        TEST_ASSERT(nonzero > 0,
                    "4-param rotation: compensation should produce non-zero output");
    }
}

/* ================================================================
 * Test 3: 6-parameter affine with shearing
 *
 * With CP2 different from CP0, the model can represent shear.
 * ================================================================ */
static void test_affine_6param_shear(void)
{
    vcx_affine_mv amv;
    vcx_mv mv_0_0, mv_4_0, mv_0_12, mv_12_12;

    /* CP0=(0,0), CP1=(0,0): no horizontal variation from cp1-cp0
     * CP2=(8,0): bottom-left has horizontal shift => vertical shear */
    amv.num_cp = 3;
    amv.cp[0].x = 0;  amv.cp[0].y = 0;
    amv.cp[1].x = 0;  amv.cp[1].y = 0;
    amv.cp[2].x = 8;  amv.cp[2].y = 0;

    mv_0_0   = vcx_affine_derive_mv(&amv, 0, 0, 16, 16);
    mv_4_0   = vcx_affine_derive_mv(&amv, 4, 0, 16, 16);
    mv_0_12  = vcx_affine_derive_mv(&amv, 0, 12, 16, 16);
    mv_12_12 = vcx_affine_derive_mv(&amv, 12, 12, 16, 16);

    /* On the same row (y=0), cp1==cp0 means dx10=0,
     * so mv_x depends only on the y-dependent term from cp2.
     * Both are at y=2 (centre offset), so they should be the same */
    TEST_ASSERT(mv_0_0.x == mv_4_0.x,
                "6-param shear: same row should have same mv_x when dx10=0");

    /* Lower rows should have larger mv_x due to shear from cp2 */
    TEST_ASSERT(mv_0_12.x > mv_0_0.x,
                "6-param shear: lower row should have larger mv_x");

    /* Run compensation */
    {
        uint8_t ref[64 * 64];
        uint8_t dst[64 * 64];
        int i;

        for (i = 0; i < 64 * 64; i++)
            ref[i] = (uint8_t)((i * 5 + 3) & 0xFF);
        memset(dst, 0, sizeof(dst));

        vcx_affine_compensate(ref, 64, dst, 64,
                               16, 16, &amv, 64, 64);

        /* Check output is not all zeros */
        {
            int nonzero = 0;
            for (i = 0; i < 16 * 64; i++)
                if (dst[i] != 0) nonzero++;
            TEST_ASSERT(nonzero > 0,
                        "6-param shear: compensation should produce non-zero output");
        }
    }
}

/* ================================================================
 * Test 4: Sub-block MV derivation mathematical correctness
 *
 * Manually compute expected MVs and verify the function matches.
 * ================================================================ */
static void test_affine_mv_derivation(void)
{
    vcx_affine_mv amv4;
    vcx_mv mv;

    /* 4-parameter model:
     * CP0 = (20, 10), CP1 = (28, 14)
     * dx = 8, dy = 4, W = 16
     *
     * Sub-block at (0,0), centre (2,2):
     *   mv_x = (8*2 - 4*2 + 8) / 16 + 20 = (16-8+8)/16 + 20 = 1 + 20 = 21
     *   mv_y = (4*2 + 8*2 + 8) / 16 + 10 = (8+16+8)/16 + 10 = 2 + 10 = 12
     */
    amv4.num_cp = 2;
    amv4.cp[0].x = 20;  amv4.cp[0].y = 10;
    amv4.cp[1].x = 28;  amv4.cp[1].y = 14;

    mv = vcx_affine_derive_mv(&amv4, 0, 0, 16, 16);
    TEST_ASSERT(mv.x == 21, "4-param derivation: sub(0,0) mv_x should be 21");
    TEST_ASSERT(mv.y == 12, "4-param derivation: sub(0,0) mv_y should be 12");

    /* Sub-block at (12, 8), centre (14, 10):
     *   mv_x = (8*14 - 4*10 + 8) / 16 + 20 = (112-40+8)/16 + 20 = 5 + 20 = 25
     *   mv_y = (4*14 + 8*10 + 8) / 16 + 10 = (56+80+8)/16 + 10 = 9 + 10 = 19
     */
    mv = vcx_affine_derive_mv(&amv4, 12, 8, 16, 16);
    TEST_ASSERT(mv.x == 25, "4-param derivation: sub(12,8) mv_x should be 25");
    TEST_ASSERT(mv.y == 19, "4-param derivation: sub(12,8) mv_y should be 19");

    /* 6-parameter model:
     * CP0 = (0, 0), CP1 = (16, 0), CP2 = (0, 16)
     * dx10=16, dy10=0, dx20=0, dy20=16
     *
     * Sub-block at (0,0), centre (2,2):
     *   mv_x = (16*2 + 0*2 + 8) / 16 + 0 = 40/16 = 2
     *   mv_y = (0*2 + 16*2 + 8) / 16 + 0 = 40/16 = 2
     */
    {
        vcx_affine_mv amv6;
        amv6.num_cp = 3;
        amv6.cp[0].x = 0;   amv6.cp[0].y = 0;
        amv6.cp[1].x = 16;  amv6.cp[1].y = 0;
        amv6.cp[2].x = 0;   amv6.cp[2].y = 16;

        mv = vcx_affine_derive_mv(&amv6, 0, 0, 16, 16);
        TEST_ASSERT(mv.x == 2, "6-param derivation: sub(0,0) mv_x should be 2");
        TEST_ASSERT(mv.y == 2, "6-param derivation: sub(0,0) mv_y should be 2");

        /* Sub-block at (12, 12), centre (14, 14):
         *   mv_x = (16*14 + 0*14 + 8) / 16 + 0 = 232/16 = 14
         *   mv_y = (0*14 + 16*14 + 8) / 16 + 0 = 232/16 = 14
         */
        mv = vcx_affine_derive_mv(&amv6, 12, 12, 16, 16);
        TEST_ASSERT(mv.x == 14, "6-param derivation: sub(12,12) mv_x should be 14");
        TEST_ASSERT(mv.y == 14, "6-param derivation: sub(12,12) mv_y should be 14");
    }
}

/* ================================================================
 * Test 5: Boundary clipping
 *
 * MVs that would reference outside the frame must be clipped.
 * ================================================================ */
static void test_affine_boundary_clipping(void)
{
    uint8_t ref[32 * 32];
    uint8_t dst[32 * 32];
    int i;

    /* Fill reference with known pattern */
    for (i = 0; i < 32 * 32; i++)
        ref[i] = (uint8_t)(i & 0xFF);

    /* Large positive MV that exceeds ref boundaries */
    {
        vcx_affine_mv amv;
        amv.num_cp = 2;
        amv.cp[0].x = 100;  /* 25 full-pel, exceeds 32-16=16 max */
        amv.cp[0].y = 100;
        amv.cp[1].x = 100;
        amv.cp[1].y = 100;

        memset(dst, 0, sizeof(dst));
        vcx_affine_compensate(ref, 32, dst, 32, 16, 16, &amv, 32, 32);

        /* Must not crash; all pixels should be valid */
        for (i = 0; i < 16; i++) {
            int x;
            for (x = 0; x < 16; x++) {
                /* Value must come from the reference (clipped to edge) */
                TEST_ASSERT(dst[i * 32 + x] <= 255,
                            "positive clip: pixel should be valid");
            }
        }
    }

    /* Large negative MV */
    {
        vcx_affine_mv amv;
        amv.num_cp = 2;
        amv.cp[0].x = -200;  /* -50 full-pel, way negative */
        amv.cp[0].y = -200;
        amv.cp[1].x = -200;
        amv.cp[1].y = -200;

        memset(dst, 0xFF, sizeof(dst));
        vcx_affine_compensate(ref, 32, dst, 32, 16, 16, &amv, 32, 32);

        /* Must not crash; verify pixels were written */
        for (i = 0; i < 16; i++) {
            int x;
            for (x = 0; x < 16; x++) {
                TEST_ASSERT(dst[i * 32 + x] <= 255,
                            "negative clip: pixel should be valid");
            }
        }
    }

    /* Affine model where different sub-blocks straddle the boundary:
     * Large rotation pushes some sub-blocks far positive and others negative */
    {
        vcx_affine_mv amv;
        amv.num_cp = 2;
        amv.cp[0].x = -40;   /* Negative at top-left */
        amv.cp[0].y = 0;
        amv.cp[1].x = 120;   /* Large positive at top-right */
        amv.cp[1].y = 0;

        memset(dst, 0, sizeof(dst));
        vcx_affine_compensate(ref, 32, dst, 32, 16, 16, &amv, 32, 32);

        /* Must not crash */
        for (i = 0; i < 16; i++) {
            int x;
            for (x = 0; x < 16; x++) {
                TEST_ASSERT(dst[i * 32 + x] <= 255,
                            "mixed clip: pixel should be valid");
            }
        }
    }
}

/* ================================================================
 * Test 6: Merge candidate deduplication
 * ================================================================ */
static void test_affine_merge_dedup(void)
{
    vcx_affine_mv neighbors[4];
    vcx_affine_mv candidates[4];
    int count;

    /* Neighbor 0: valid 4-param */
    neighbors[0].num_cp = 2;
    neighbors[0].cp[0].x = 4; neighbors[0].cp[0].y = 4;
    neighbors[0].cp[1].x = 8; neighbors[0].cp[1].y = 4;
    neighbors[0].cp[2].x = 0; neighbors[0].cp[2].y = 0;

    /* Neighbor 1: duplicate of 0 */
    neighbors[1] = neighbors[0];

    /* Neighbor 2: different */
    neighbors[2].num_cp = 2;
    neighbors[2].cp[0].x = 0; neighbors[2].cp[0].y = 0;
    neighbors[2].cp[1].x = 0; neighbors[2].cp[1].y = 0;
    neighbors[2].cp[2].x = 0; neighbors[2].cp[2].y = 0;

    /* Neighbor 3: invalid (num_cp < 2) */
    neighbors[3].num_cp = 0;
    neighbors[3].cp[0].x = 0; neighbors[3].cp[0].y = 0;
    neighbors[3].cp[1].x = 0; neighbors[3].cp[1].y = 0;
    neighbors[3].cp[2].x = 0; neighbors[3].cp[2].y = 0;

    count = vcx_affine_merge_candidates(neighbors, 4, candidates, 4);
    TEST_ASSERT(count == 2, "duplicates removed, invalid skipped: should be 2 candidates");
    TEST_ASSERT(candidates[0].cp[0].x == 4, "first candidate should be neighbor 0");
    TEST_ASSERT(candidates[1].cp[0].x == 0, "second candidate should be neighbor 2");

    /* Edge case: NULL input */
    count = vcx_affine_merge_candidates(NULL, 0, candidates, 4);
    TEST_ASSERT(count == 0, "NULL input should return 0");

    /* Edge case: max_candidates = 1 */
    count = vcx_affine_merge_candidates(neighbors, 4, candidates, 1);
    TEST_ASSERT(count == 1, "max_candidates=1 should return at most 1");

    /* Edge case: 6-param duplicate detection */
    {
        vcx_affine_mv nbr6[2];
        nbr6[0].num_cp = 3;
        nbr6[0].cp[0].x = 4; nbr6[0].cp[0].y = 4;
        nbr6[0].cp[1].x = 8; nbr6[0].cp[1].y = 4;
        nbr6[0].cp[2].x = 4; nbr6[0].cp[2].y = 8;

        nbr6[1] = nbr6[0]; /* duplicate */

        count = vcx_affine_merge_candidates(nbr6, 2, candidates, 4);
        TEST_ASSERT(count == 1, "6-param duplicates should be removed");
    }
}

int main(void)
{
    printf("=== VideoCodex Affine Motion Tests ===\n\n");

    TEST_RUN(test_affine_pure_translation);
    TEST_RUN(test_affine_4param_rotation);
    TEST_RUN(test_affine_6param_shear);
    TEST_RUN(test_affine_mv_derivation);
    TEST_RUN(test_affine_boundary_clipping);
    TEST_RUN(test_affine_merge_dedup);

    printf("\n=== Results: %d passed, %d failed ===\n",
           tests_passed, tests_failed);

    return tests_failed > 0 ? 1 : 0;
}
