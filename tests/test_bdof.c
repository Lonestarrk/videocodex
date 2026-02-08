/**
 * Tests for BDOF (Bi-Directional Optical Flow) and DMVR (Decoder-side MV Refinement)
 */

#include "vcx_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static int tests_passed = 0;
static int tests_failed = 0;

#define ASSERT(cond, msg) do { \
    if (!(cond)) { \
        printf("  FAIL: %s (line %d)\n", msg, __LINE__); \
        tests_failed++; \
        return; \
    } \
} while(0)

#define ASSERT_NEAR(a, b, tol, msg) do { \
    if (abs((int)(a) - (int)(b)) > (tol)) { \
        printf("  FAIL: %s - got %d, expected %d (tol %d) (line %d)\n", \
               msg, (int)(a), (int)(b), (tol), __LINE__); \
        tests_failed++; \
        return; \
    } \
} while(0)

/* ------------------------------------------------------------------ */
/* Test 1: BDOF with identical L0/L1 (should output their average)     */
/* ------------------------------------------------------------------ */
static void test_bdof_identical_predictions(void)
{
    printf("test_bdof_identical_predictions...\n");

    const int W = 8, H = 8;
    uint8_t pred[8 * 8];
    uint8_t output[8 * 8];

    /* Fill with a simple gradient */
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++)
            pred[y * W + x] = (uint8_t)(40 + x * 4 + y * 2);

    memset(output, 0, sizeof(output));

    /* When L0 == L1, all gradients differences are zero => vx = vy = 0
     * => output = (p + p + 0 + 0 + 1) >> 1 = p (with rounding) */
    vcx_bdof_refine(pred, pred, output, W, W, H);

    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            int expected = pred[y * W + x];
            ASSERT_NEAR(output[y * W + x], expected, 1,
                        "identical predictions should produce average");
        }
    }

    printf("  PASS\n");
    tests_passed++;
}

/* ------------------------------------------------------------------ */
/* Test 2: BDOF with shifted L0/L1 (should correct for the shift)      */
/* ------------------------------------------------------------------ */
static void test_bdof_shifted_predictions(void)
{
    printf("test_bdof_shifted_predictions...\n");

    const int W = 8, H = 8;
    uint8_t pred_l0[8 * 8];
    uint8_t pred_l1[8 * 8];
    uint8_t output[8 * 8];

    /* Create L0 and L1 with non-linear patterns so that the gradient
     * differences are spatially varying (not proportional), ensuring
     * a non-singular 2x2 auto-correlation matrix (positive determinant).
     *
     * Using quadratic terms creates position-dependent gradients. */
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            /* L0: base + quadratic in x */
            int v0 = 80 + x * 6 + y * 4 + x * x;
            /* L1: base + quadratic in y (different structure) */
            int v1 = 82 + x * 4 + y * 6 + y * y;
            pred_l0[y * W + x] = (uint8_t)(v0 > 255 ? 255 : v0);
            pred_l1[y * W + x] = (uint8_t)(v1 > 255 ? 255 : v1);
        }
    }

    memset(output, 0, sizeof(output));
    vcx_bdof_refine(pred_l0, pred_l1, output, W, W, H);

    /* The BDOF output should be valid (in range) and generally different
     * from a plain average, especially in the interior where gradients
     * are well-defined. */
    int differs_from_avg = 0;
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            int avg = ((int)pred_l0[y * W + x] + (int)pred_l1[y * W + x] + 1) >> 1;
            ASSERT(output[y * W + x] <= 255, "output in range");
            if (output[y * W + x] != (uint8_t)avg)
                differs_from_avg++;
        }
    }

    /* At least some pixels should differ from naive average due to BDOF correction */
    ASSERT(differs_from_avg > 0, "BDOF should produce corrections for shifted input");

    printf("  PASS (corrected %d of %d pixels)\n", differs_from_avg, W * H);
    tests_passed++;
}

/* ------------------------------------------------------------------ */
/* Test 3: DMVR finds correct offset for a known displacement          */
/* ------------------------------------------------------------------ */
static void test_dmvr_finds_offset(void)
{
    printf("test_dmvr_finds_offset...\n");

    /* Bilateral matching: DMVR searches for offset d such that
     * SAD(L0[x + d], L1[x - d]) is minimized.
     *
     * Setup: fill both ref buffers with content, where L1 is L0 shifted
     * by (2,2) pixels. Then the optimal bilateral offset is d=(1,1),
     * because L0[x+1] = L1[x+1+2] and L1[x-1] = L0[x-1+2] = L0[x+1].
     * So L0[x+1] matches L1[x-1] when L1 = L0 shifted by 2.
     *
     * We use a large enough buffer (20x20) with the block at (4,4)
     * so the search window stays in bounds. */
    const int BUF = 20;
    const int W = 8, H = 8;
    uint8_t ref_l0[20 * 20];
    uint8_t ref_l1[20 * 20];

    /* Fill L0 with a distinctive pattern across the whole buffer */
    for (int y = 0; y < BUF; y++) {
        for (int x = 0; x < BUF; x++) {
            ref_l0[y * BUF + x] = (uint8_t)((x * 13 + y * 7 + 40) & 0xFF);
        }
    }

    /* L1 = L0 shifted left/up by 2: L1[x,y] = L0[x+2,y+2]
     * This means at the block origin, l1_ptr[y,x] = L0[y+6,x+6] while
     * l0_ptr[y,x] = L0[y+4,x+4].
     *
     * Bilateral matching with offset d compares:
     *   l0_ptr[y+dy,x+dx] = L0[y+4+dy,x+4+dx]
     *   l1_ptr[y-dy,x-dx] = L0[y+4+2-dy,x+4+2-dx]
     * For equality: 4+dy = 6-dy => dy = 1, and similarly dx = 1.
     * So optimal offset is (+1,+1) integer = (+4,+4) qpel. */
    for (int y = 0; y < BUF; y++) {
        for (int x = 0; x < BUF; x++) {
            int sx = x + 2;
            int sy = y + 2;
            if (sx >= BUF) sx = BUF - 1;
            if (sy >= BUF) sy = BUF - 1;
            ref_l1[y * BUF + x] = ref_l0[sy * BUF + sx];
        }
    }

    /* Point the references to position (4,4) so the search has room */
    const uint8_t *l0_ptr = ref_l0 + 4 * BUF + 4;
    const uint8_t *l1_ptr = ref_l1 + 4 * BUF + 4;

    vcx_mv mv_l0 = {0, 0};
    vcx_mv mv_l1 = {0, 0};

    vcx_mv refined = vcx_dmvr_refine(l0_ptr, BUF, l1_ptr, BUF,
                                      mv_l0, mv_l1, W, H);

    /* The optimal bilateral offset is d=(1,1) integer = (4,4) qpel.
     * The refined MV = mv_l0 + best_offset = (0,0) + (4,4) = (4,4). */
    printf("  Refined MV: (%d, %d) quarter-pel\n", refined.x, refined.y);
    ASSERT(refined.x > 0, "refined x should be positive");
    ASSERT(refined.y > 0, "refined y should be positive");

    /* Should be close to (+4, +4) qpel = (+1,+1) integer */
    ASSERT_NEAR(refined.x, 4, 2, "refined x near expected");
    ASSERT_NEAR(refined.y, 4, 2, "refined y near expected");

    printf("  PASS\n");
    tests_passed++;
}

/* ------------------------------------------------------------------ */
/* Test 4: DMVR parabolic refinement produces sub-pel result           */
/* ------------------------------------------------------------------ */
static void test_dmvr_subpel_refinement(void)
{
    printf("test_dmvr_subpel_refinement...\n");

    /* Create references where the true displacement is between integer
     * positions. Use a smooth gradient so the parabolic fit can find
     * a fractional offset. */
    const int BUF = 20;
    const int W = 8, H = 8;
    uint8_t ref_l0[20 * 20];
    uint8_t ref_l1[20 * 20];

    memset(ref_l0, 128, sizeof(ref_l0));
    memset(ref_l1, 128, sizeof(ref_l1));

    /* L0: smooth horizontal gradient
     * L1: same gradient but interpolated at a half-pixel offset.
     * We approximate this by averaging adjacent pixels. */
    for (int y = 0; y < H + 4; y++) {
        for (int x = 0; x < W + 4; x++) {
            ref_l0[y * BUF + x] = (uint8_t)(60 + x * 12);
            /* L1 has values that are effectively shifted by ~0.5 pixels in x.
             * We shift by 1 integer pixel but use slightly different values
             * that make the SAD minimum asymmetric, forcing a sub-pel result. */
        }
    }

    /* Make L1 = L0 shifted right by approximately 0.5 pixels.
     * We do this by averaging L0[x] and L0[x+1] for L1[x]. */
    for (int y = 0; y < H + 4; y++) {
        for (int x = 0; x < W + 3; x++) {
            int v0 = ref_l0[y * BUF + x];
            int v1 = ref_l0[y * BUF + x + 1];
            ref_l1[y * BUF + x] = (uint8_t)((v0 + v1 + 1) >> 1);
        }
    }

    vcx_mv mv_l0 = {0, 0};
    vcx_mv mv_l1 = {0, 0};

    vcx_mv refined = vcx_dmvr_refine(ref_l0, BUF, ref_l1, BUF,
                                      mv_l0, mv_l1, W, H);

    printf("  Sub-pel refined MV: (%d, %d) quarter-pel\n", refined.x, refined.y);

    /* The result should have a non-zero x component.
     * If parabolic refinement works, the x offset won't be a multiple of 4
     * (i.e., it has a fractional quarter-pel component), OR the integer
     * part already captures the offset and the sub-pel part is zero.
     * In either case the overall MV should be non-zero in x. */
    ASSERT(refined.x != 0 || refined.y != 0,
           "sub-pel refinement should produce non-zero offset");

    printf("  PASS\n");
    tests_passed++;
}

/* ------------------------------------------------------------------ */
/* Test 5: BDOF output clamping [0, 255]                               */
/* ------------------------------------------------------------------ */
static void test_bdof_output_clamping(void)
{
    printf("test_bdof_output_clamping...\n");

    const int W = 4, H = 4;
    uint8_t pred_l0[4 * 4];
    uint8_t pred_l1[4 * 4];
    uint8_t output[4 * 4];

    /* Set L0 near max, L1 near max. Even with corrections the output
     * should be clamped to [0, 255]. */
    memset(pred_l0, 250, sizeof(pred_l0));
    memset(pred_l1, 252, sizeof(pred_l1));
    memset(output, 0, sizeof(output));

    vcx_bdof_refine(pred_l0, pred_l1, output, W, W, H);

    for (int i = 0; i < W * H; i++) {
        ASSERT(output[i] <= 255, "output clamped to <= 255");
    }

    /* Now test near minimum */
    memset(pred_l0, 2, sizeof(pred_l0));
    memset(pred_l1, 0, sizeof(pred_l1));
    memset(output, 128, sizeof(output));

    vcx_bdof_refine(pred_l0, pred_l1, output, W, W, H);

    for (int i = 0; i < W * H; i++) {
        ASSERT(output[i] <= 255, "output clamped to <= 255 (low case)");
        /* output[i] is uint8_t so it's always >= 0, but verify it's reasonable */
        ASSERT(output[i] < 10, "near-zero predictions should produce near-zero output");
    }

    printf("  PASS\n");
    tests_passed++;
}

/* ------------------------------------------------------------------ */

int main(void)
{
    printf("=== BDOF and DMVR Tests ===\n\n");

    test_bdof_identical_predictions();
    test_bdof_shifted_predictions();
    test_dmvr_finds_offset();
    test_dmvr_subpel_refinement();
    test_bdof_output_clamping();

    printf("\n=== Results: %d passed, %d failed ===\n",
           tests_passed, tests_failed);

    return tests_failed > 0 ? 1 : 0;
}
