#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <limits.h>
#include "vcx_internal.h"

/* Forward declarations for IBC functions (Phase 22) */
uint32_t vcx_ibc_hash_4x4(const uint8_t *src, int stride);

int vcx_ibc_build_hash_table(const uint8_t *recon, int stride,
                              int width, int height,
                              uint32_t *hash_keys, int16_t *hash_x, int16_t *hash_y,
                              int max_entries);

int vcx_ibc_search(const uint8_t *src, int src_stride,
                   const uint8_t *recon, int recon_stride,
                   int width, int height,
                   int recon_width, int recon_height,
                   int *out_bv_x, int *out_bv_y);

/* --------------------------------------------------------------- */
/*  Test 1: Same 4x4 block always produces the same hash           */
/* --------------------------------------------------------------- */

static void test_hash_deterministic(void)
{
    printf("Test: IBC hash deterministic (same block -> same hash)... ");

    uint8_t block[4 * 8];  /* 4 rows, stride 8 */
    int stride = 8;

    /* Fill with a known pattern */
    for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++)
            block[y * stride + x] = (uint8_t)(y * 4 + x + 10);

    uint32_t h1 = vcx_ibc_hash_4x4(block, stride);
    uint32_t h2 = vcx_ibc_hash_4x4(block, stride);
    uint32_t h3 = vcx_ibc_hash_4x4(block, stride);

    assert(h1 == h2);
    assert(h2 == h3);

    /* Also check with a different stride but same pixel content */
    uint8_t block2[4 * 16];
    int stride2 = 16;
    for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++)
            block2[y * stride2 + x] = (uint8_t)(y * 4 + x + 10);

    uint32_t h4 = vcx_ibc_hash_4x4(block2, stride2);
    assert(h1 == h4);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 2: Different blocks produce different hashes               */
/* --------------------------------------------------------------- */

static void test_hash_different_blocks(void)
{
    printf("Test: IBC hash different blocks -> different hashes... ");

    uint8_t block_a[4 * 4];
    uint8_t block_b[4 * 4];
    uint8_t block_c[4 * 4];

    /* Block A: all zeros */
    memset(block_a, 0, sizeof(block_a));

    /* Block B: all 255 */
    memset(block_b, 255, sizeof(block_b));

    /* Block C: gradient */
    for (int i = 0; i < 16; i++)
        block_c[i] = (uint8_t)(i * 16);

    uint32_t ha = vcx_ibc_hash_4x4(block_a, 4);
    uint32_t hb = vcx_ibc_hash_4x4(block_b, 4);
    uint32_t hc = vcx_ibc_hash_4x4(block_c, 4);

    assert(ha != hb);
    assert(ha != hc);
    assert(hb != hc);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 3: Hash table build has entries for all 4x4 blocks         */
/* --------------------------------------------------------------- */

static void test_hash_table_build(void)
{
    printf("Test: IBC hash table build covers all 4x4 blocks... ");

    int recon_w = 16;
    int recon_h = 16;
    int stride  = recon_w;

    uint8_t *recon = (uint8_t *)malloc(recon_w * recon_h);
    assert(recon);

    /* Fill with a pattern so each 4x4 block is distinct */
    for (int y = 0; y < recon_h; y++)
        for (int x = 0; x < recon_w; x++)
            recon[y * stride + x] = (uint8_t)((y * recon_w + x) & 0xFF);

    /* Expected number of 4x4 blocks: (16/4) * (16/4) = 16 */
    int expected = (recon_w / 4) * (recon_h / 4);
    int max_entries = expected + 10;  /* allocate a bit extra */

    uint32_t *keys = (uint32_t *)malloc(max_entries * sizeof(uint32_t));
    int16_t  *hx   = (int16_t  *)malloc(max_entries * sizeof(int16_t));
    int16_t  *hy   = (int16_t  *)malloc(max_entries * sizeof(int16_t));
    assert(keys && hx && hy);

    int count = vcx_ibc_build_hash_table(recon, stride, recon_w, recon_h,
                                          keys, hx, hy, max_entries);

    assert(count == expected);

    /* Verify that all expected positions are present */
    for (int by = 0; by < recon_h / 4; by++) {
        for (int bx = 0; bx < recon_w / 4; bx++) {
            int found = 0;
            for (int i = 0; i < count; i++) {
                if (hx[i] == bx * 4 && hy[i] == by * 4) {
                    found = 1;
                    break;
                }
            }
            assert(found);
        }
    }

    free(recon);
    free(keys);
    free(hx);
    free(hy);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 4: Exact match -- source block exists in recon -> SAD=0    */
/* --------------------------------------------------------------- */

static void test_ibc_exact_match(void)
{
    printf("Test: IBC exact match (source exists in recon, SAD=0)... ");

    int block_w = 4;
    int block_h = 4;
    int recon_w = 32;
    int recon_h = 8;
    int stride  = recon_w;

    uint8_t *recon = (uint8_t *)calloc(recon_w * recon_h, 1);
    assert(recon);

    /* Place a unique pattern at position (8, 0) in the recon buffer */
    for (int y = 0; y < block_h; y++)
        for (int x = 0; x < block_w; x++)
            recon[y * stride + (8 + x)] = (uint8_t)(100 + y * 4 + x);

    /* Create source block with the same pattern */
    uint8_t src[4 * 4];
    for (int y = 0; y < block_h; y++)
        for (int x = 0; x < block_w; x++)
            src[y * block_w + x] = (uint8_t)(100 + y * 4 + x);

    int bv_x = 0, bv_y = 0;
    int sad = vcx_ibc_search(src, block_w, recon, stride,
                              block_w, block_h, recon_w, recon_h,
                              &bv_x, &bv_y);

    assert(sad == 0);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 5: Random/distinct blocks produce high SAD                 */
/* --------------------------------------------------------------- */

static void test_ibc_no_match(void)
{
    printf("Test: IBC no exact match (random blocks produce high SAD)... ");

    int block_w = 4;
    int block_h = 4;
    int recon_w = 16;
    int recon_h = 16;
    int stride  = recon_w;

    uint8_t *recon = (uint8_t *)malloc(recon_w * recon_h);
    assert(recon);

    /* Fill recon with low values */
    memset(recon, 10, recon_w * recon_h);

    /* Source block with very different values */
    uint8_t src[4 * 4];
    memset(src, 250, sizeof(src));

    int bv_x = 0, bv_y = 0;
    int sad = vcx_ibc_search(src, block_w, recon, stride,
                              block_w, block_h, recon_w, recon_h,
                              &bv_x, &bv_y);

    /* SAD should be high: each pixel differs by 240, 16 pixels = 3840 */
    assert(sad > 0);
    assert(sad >= 16 * 240);  /* minimum SAD for 16 pixels with diff=240 */

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 6: Block vector points to valid (non-overlapping) region   */
/* --------------------------------------------------------------- */

static void test_ibc_block_vector_valid(void)
{
    printf("Test: IBC block vector points to non-overlapping region... ");

    int block_w = 8;
    int block_h = 8;
    int recon_w = 32;
    int recon_h = 16;
    int stride  = recon_w;

    uint8_t *recon = (uint8_t *)malloc(recon_w * recon_h);
    assert(recon);

    /* Fill with a gradient so matches will be found */
    for (int y = 0; y < recon_h; y++)
        for (int x = 0; x < recon_w; x++)
            recon[y * stride + x] = (uint8_t)((x + y * 3) & 0xFF);

    /* Source block: copy a region from recon */
    uint8_t src[8 * 8];
    for (int y = 0; y < block_h; y++)
        for (int x = 0; x < block_w; x++)
            src[y * block_w + x] = recon[y * stride + x];

    int bv_x = 0, bv_y = 0;
    int sad = vcx_ibc_search(src, block_w, recon, stride,
                              block_w, block_h, recon_w, recon_h,
                              &bv_x, &bv_y);

    if (sad < INT_MAX) {
        /* The BV should produce a reference position within the recon area */
        /* Source is conceptually at (recon_w, 0), so ref = src + bv */
        int ref_x = recon_w + bv_x;
        int ref_y = 0 + bv_y;

        /* Reference must be inside recon region */
        assert(ref_x >= 0);
        assert(ref_y >= 0);
        assert(ref_x + block_w <= recon_w);
        assert(ref_y + block_h <= recon_h);

        /* Reference must not overlap source (src is at recon_w, 0) */
        int src_x = recon_w;
        int src_y = 0;
        int no_overlap = (ref_x + block_w <= src_x || src_x + block_w <= ref_x ||
                          ref_y + block_h <= src_y || src_y + block_h <= ref_y);
        assert(no_overlap);
    }

    free(recon);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Main                                                           */
/* --------------------------------------------------------------- */

int main(void)
{
    test_hash_deterministic();
    test_hash_different_blocks();
    test_hash_table_build();
    test_ibc_exact_match();
    test_ibc_no_match();
    test_ibc_block_vector_valid();

    printf("\nAll IBC tests passed.\n");
    return 0;
}
