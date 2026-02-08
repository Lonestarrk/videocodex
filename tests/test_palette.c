#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <limits.h>
#include "vcx_internal.h"

/* Forward declarations for palette functions (Phase 22) */
int vcx_palette_build(const uint8_t *src, int stride,
                      int width, int height,
                      uint8_t *palette, int max_palette_size);

void vcx_palette_encode(const uint8_t *src, int stride,
                        int width, int height,
                        const uint8_t *palette, int palette_size,
                        uint8_t *index_map);

void vcx_palette_reconstruct(const uint8_t *palette, const uint8_t *index_map,
                              uint8_t *dst, int stride,
                              int width, int height);

int vcx_palette_distortion(const uint8_t *src, int stride,
                           int width, int height,
                           const uint8_t *palette, int palette_size,
                           const uint8_t *index_map);

/* --------------------------------------------------------------- */
/*  Test 1: Uniform block produces palette with 1 entry             */
/* --------------------------------------------------------------- */

static void test_palette_build_uniform(void)
{
    printf("Test: palette build uniform block -> 1 entry... ");

    int width  = 8;
    int height = 8;
    int stride = width;

    uint8_t src[64];
    memset(src, 128, sizeof(src));

    uint8_t palette[31];
    int palette_size = vcx_palette_build(src, stride, width, height, palette, 31);

    assert(palette_size == 1);
    assert(palette[0] == 128);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 2: Two-color block produces palette with 2 entries         */
/* --------------------------------------------------------------- */

static void test_palette_build_two_colors(void)
{
    printf("Test: palette build two-color block -> 2 entries... ");

    int width  = 8;
    int height = 8;
    int stride = width;

    uint8_t src[64];
    /* Checkerboard of 50 and 200 -- values far apart so no merging */
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
            src[y * stride + x] = ((x + y) % 2 == 0) ? 50 : 200;

    uint8_t palette[31];
    int palette_size = vcx_palette_build(src, stride, width, height, palette, 31);

    assert(palette_size == 2);
    /* Palette should be sorted: [50, 200] */
    assert(palette[0] == 50);
    assert(palette[1] == 200);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 3: Index map correctly maps pixels to nearest palette entry */
/* --------------------------------------------------------------- */

static void test_palette_encode_exact(void)
{
    printf("Test: palette encode maps to nearest palette entry... ");

    int width  = 4;
    int height = 4;
    int stride = width;

    /* Source with three distinct values */
    uint8_t src[16];
    for (int i = 0; i < 16; i++) {
        if (i < 5)       src[i] = 30;
        else if (i < 10) src[i] = 100;
        else             src[i] = 220;
    }

    uint8_t palette[3] = { 30, 100, 220 };
    int palette_size = 3;

    uint8_t index_map[16];
    vcx_palette_encode(src, stride, width, height, palette, palette_size, index_map);

    /* Verify each index maps to the correct palette entry */
    for (int i = 0; i < 16; i++) {
        assert(palette[index_map[i]] == src[i]);
    }

    /* Also verify with a pixel not in the palette: it maps to nearest */
    uint8_t src2[1] = { 95 };  /* nearest to 100 */
    uint8_t imap2[1];
    vcx_palette_encode(src2, 1, 1, 1, palette, palette_size, imap2);
    assert(imap2[0] == 1);  /* index 1 = palette value 100 */

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 4: build -> encode -> reconstruct produces original        */
/*          for blocks with exact palette representation             */
/* --------------------------------------------------------------- */

static void test_palette_reconstruct_roundtrip(void)
{
    printf("Test: palette build->encode->reconstruct roundtrip... ");

    int width  = 8;
    int height = 8;
    int stride = width;

    /* Block with exactly 3 distinct values, far apart (no merging) */
    uint8_t src[64];
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++) {
            int idx = (y * width + x) % 3;
            if (idx == 0)      src[y * stride + x] = 10;
            else if (idx == 1) src[y * stride + x] = 128;
            else               src[y * stride + x] = 245;
        }

    /* Build palette */
    uint8_t palette[31];
    int palette_size = vcx_palette_build(src, stride, width, height, palette, 31);
    assert(palette_size == 3);

    /* Encode */
    uint8_t index_map[64];
    vcx_palette_encode(src, stride, width, height, palette, palette_size, index_map);

    /* Reconstruct */
    uint8_t recon[64];
    memset(recon, 0, sizeof(recon));
    vcx_palette_reconstruct(palette, index_map, recon, stride, width, height);

    /* Compare: should be identical */
    for (int i = 0; i < width * height; i++) {
        assert(recon[i] == src[i]);
    }

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 5: Exact palette has zero distortion                       */
/* --------------------------------------------------------------- */

static void test_palette_distortion_zero(void)
{
    printf("Test: palette distortion is zero for exact palette... ");

    int width  = 4;
    int height = 4;
    int stride = width;

    uint8_t src[16];
    memset(src, 77, sizeof(src));

    uint8_t palette[1] = { 77 };
    uint8_t index_map[16];
    memset(index_map, 0, sizeof(index_map));

    int dist = vcx_palette_distortion(src, stride, width, height,
                                      palette, 1, index_map);

    assert(dist == 0);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 6: Palette size respects max_palette_size limit            */
/* --------------------------------------------------------------- */

static void test_palette_max_size(void)
{
    printf("Test: palette size respects max_palette_size limit... ");

    int width  = 16;
    int height = 16;
    int stride = width;

    /* Block with many distinct values (ramp 0..255) */
    uint8_t src[256];
    for (int i = 0; i < 256; i++)
        src[i] = (uint8_t)i;

    /* Test with small max palette size */
    for (int max_size = 1; max_size <= 8; max_size++) {
        uint8_t palette[31];
        int palette_size = vcx_palette_build(src, stride, width, height,
                                             palette, max_size);

        assert(palette_size <= max_size);
        assert(palette_size >= 1);  /* at least one entry */

        /* Verify palette is sorted */
        for (int i = 1; i < palette_size; i++) {
            assert(palette[i] >= palette[i - 1]);
        }
    }

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 7: Similar colors are merged in palette                    */
/* --------------------------------------------------------------- */

static void test_palette_merge_similar(void)
{
    printf("Test: palette merges similar colors (within threshold)... ");

    int width  = 8;
    int height = 4;
    int stride = width;

    /* Block with two groups of similar values:
     * Group A: 100 (16 pixels), 102 (8 pixels) -- diff 2, should merge
     * Group B: 200 (8 pixels) -- distinct */
    uint8_t src[32];
    for (int i = 0; i < 16; i++) src[i] = 100;
    for (int i = 16; i < 24; i++) src[i] = 102;  /* within threshold of 4 from 100 */
    for (int i = 24; i < 32; i++) src[i] = 200;

    uint8_t palette[31];
    int palette_size = vcx_palette_build(src, stride, width, height, palette, 31);

    /* 100 and 102 should merge, leaving 2 palette entries */
    assert(palette_size == 2);

    /* The merged group should keep the more frequent value (100) */
    /* Palette is sorted, so check both entries are reasonable */
    int has_group_a = 0;
    int has_group_b = 0;
    for (int i = 0; i < palette_size; i++) {
        if (palette[i] == 100) has_group_a = 1;
        if (palette[i] == 200) has_group_b = 1;
    }
    assert(has_group_a);
    assert(has_group_b);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Main                                                           */
/* --------------------------------------------------------------- */

int main(void)
{
    test_palette_build_uniform();
    test_palette_build_two_colors();
    test_palette_encode_exact();
    test_palette_reconstruct_roundtrip();
    test_palette_distortion_zero();
    test_palette_max_size();
    test_palette_merge_similar();

    printf("\nAll palette tests passed.\n");
    return 0;
}
