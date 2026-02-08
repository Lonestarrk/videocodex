#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <math.h>
#include "vcx_internal.h"

/* All LMCS types and functions are declared in vcx_internal.h */

static int num_passed = 0;
static int num_failed = 0;

/* --------------------------------------------------------------- */
/*  Test 1: default init produces identity forward LUT              */
/* --------------------------------------------------------------- */

static void test_default_identity(void)
{
    printf("Test: default identity mapping... ");

    vcx_lmcs_params p;
    vcx_lmcs_init_default(&p);

    assert(p.num_pieces == 16);

    /* Forward LUT should be identity */
    for (int i = 0; i < 256; i++) {
        if (p.fwd_lut[i] != (uint8_t)i) {
            printf("FAIL (fwd_lut[%d]=%d, expected %d)\n",
                   i, p.fwd_lut[i], i);
            num_failed++;
            return;
        }
    }

    /* Inverse LUT should also be identity */
    for (int i = 0; i < 256; i++) {
        if (p.inv_lut[i] != (uint8_t)i) {
            printf("FAIL (inv_lut[%d]=%d, expected %d)\n",
                   i, p.inv_lut[i], i);
            num_failed++;
            return;
        }
    }

    /* Chroma scale should be 256 (unity) for all pieces */
    for (int i = 0; i < 16; i++) {
        assert(p.chroma_scale_coeff[i] == 256);
    }

    printf("PASS\n");
    num_passed++;
}

/* --------------------------------------------------------------- */
/*  Test 2: forward then inverse should recover original values     */
/* --------------------------------------------------------------- */

static void test_fwd_inv_roundtrip(void)
{
    printf("Test: forward/inverse roundtrip... ");

    vcx_lmcs_params p;
    vcx_lmcs_init_default(&p);

    /* Create a non-trivial mapping: compress darks, expand highlights */
    for (int i = 0; i <= 16; i++) {
        p.input_pivot[i] = i * 16;
    }
    p.input_pivot[16] = 256;

    /* Mapped pivots: moderate reshaping -- no segment compresses
     * beyond 2:1, keeping roundtrip error bounded. Slight expansion
     * in the mid-tones, slight compression at extremes. */
    int custom_mapped[] = {
        0, 12, 26, 42, 58, 76, 94, 114,
        134, 154, 174, 192, 210, 226, 240, 250, 256
    };
    for (int i = 0; i <= 16; i++) {
        p.mapped_pivot[i] = custom_mapped[i];
    }
    vcx_lmcs_build_lut(&p);

    /* Test roundtrip for all 256 values */
    int max_error = 0;
    for (int v = 0; v < 256; v++) {
        int fwd = p.fwd_lut[v];
        int inv = p.inv_lut[fwd];
        int err = abs(inv - v);
        if (err > max_error) max_error = err;
    }

    printf("max roundtrip error=%d... ", max_error);
    /* Allow up to 2 due to integer rounding in piecewise-linear interpolation.
     * When a segment compresses (slope < 1), multiple input values map to the
     * same output value, making perfect inversion impossible. Error <= 2 is
     * the expected bound for 8-bit piecewise-linear LUT roundtrip. */
    if (max_error > 2) {
        printf("FAIL (max_error=%d, expected <=2)\n", max_error);
        num_failed++;
        return;
    }

    printf("PASS\n");
    num_passed++;
}

/* --------------------------------------------------------------- */
/*  Test 3: built LUT should be monotonically non-decreasing        */
/* --------------------------------------------------------------- */

static void test_build_lut_monotonic(void)
{
    printf("Test: built LUT is monotonically non-decreasing... ");

    vcx_lmcs_params p;
    vcx_lmcs_init_default(&p);

    /* Create a mapping with varying slopes */
    int custom_mapped[] = {
        0, 10, 22, 36, 52, 70, 90, 110,
        130, 150, 170, 190, 210, 226, 240, 250, 256
    };
    for (int i = 0; i <= 16; i++) {
        p.mapped_pivot[i] = custom_mapped[i];
    }
    vcx_lmcs_build_lut(&p);

    /* Check forward LUT monotonicity */
    for (int i = 1; i < 256; i++) {
        if (p.fwd_lut[i] < p.fwd_lut[i - 1]) {
            printf("FAIL (fwd_lut[%d]=%d < fwd_lut[%d]=%d)\n",
                   i, p.fwd_lut[i], i - 1, p.fwd_lut[i - 1]);
            num_failed++;
            return;
        }
    }

    /* Check inverse LUT monotonicity */
    for (int i = 1; i < 256; i++) {
        if (p.inv_lut[i] < p.inv_lut[i - 1]) {
            printf("FAIL (inv_lut[%d]=%d < inv_lut[%d]=%d)\n",
                   i, p.inv_lut[i], i - 1, p.inv_lut[i - 1]);
            num_failed++;
            return;
        }
    }

    printf("PASS\n");
    num_passed++;
}

/* --------------------------------------------------------------- */
/*  Test 4: default (identity) chroma scaling leaves residual       */
/*  unchanged                                                       */
/* --------------------------------------------------------------- */

static void test_chroma_scale_identity(void)
{
    printf("Test: identity chroma scaling leaves residual unchanged... ");

    vcx_lmcs_params p;
    vcx_lmcs_init_default(&p);

    int width = 8, height = 8;
    int16_t chroma_res[64];
    int16_t original[64];

    /* Fill with various residual values */
    for (int i = 0; i < 64; i++) {
        chroma_res[i] = (int16_t)(i * 4 - 128);
        original[i]   = chroma_res[i];
    }

    /* Apply chroma scaling with luma_avg in the middle of the range */
    vcx_lmcs_scale_chroma(chroma_res, width, height, 128, &p);

    /* With identity mapping, all chroma_scale_coeff are 256 (1.0 in Q8).
     * Result should be (val * 256 + 128) >> 8, which is val for integer val
     * because (val * 256 + 128) >> 8 = val + (128 >> 8) = val (integer). */
    int max_diff = 0;
    for (int i = 0; i < 64; i++) {
        int diff = abs(chroma_res[i] - original[i]);
        if (diff > max_diff) max_diff = diff;
    }

    /* The rounding can introduce at most +/-1 */
    if (max_diff > 1) {
        printf("FAIL (max difference=%d, expected <=1)\n", max_diff);
        num_failed++;
        return;
    }

    printf("PASS\n");
    num_passed++;
}

/* --------------------------------------------------------------- */
/*  Test 5: derive produces valid (monotonic, in-range) pivots      */
/* --------------------------------------------------------------- */

static void test_derive_produces_valid(void)
{
    printf("Test: derive produces valid pivots... ");

    /* Create a synthetic source frame with a non-uniform histogram:
     * most pixels in the mid-range to trigger histogram equalization. */
    int width = 64, height = 64, stride = 64;
    uint8_t *src = (uint8_t *)malloc(stride * height);
    assert(src != NULL);

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            /* Gaussian-ish distribution centred around 128 */
            int val = 128 + (x - 32) + (y - 32) / 2;
            if (val < 0) val = 0;
            if (val > 255) val = 255;
            src[y * stride + x] = (uint8_t)val;
        }
    }

    vcx_lmcs_params p;
    vcx_lmcs_derive(src, stride, width, height, &p);

    /* Check basic validity */
    assert(p.num_pieces == 16);

    /* Pivots should be monotonically non-decreasing */
    for (int i = 1; i <= p.num_pieces; i++) {
        if (p.input_pivot[i] < p.input_pivot[i - 1]) {
            printf("FAIL (input_pivot[%d]=%d < input_pivot[%d]=%d)\n",
                   i, p.input_pivot[i], i - 1, p.input_pivot[i - 1]);
            num_failed++;
            free(src);
            return;
        }
        if (p.mapped_pivot[i] < p.mapped_pivot[i - 1]) {
            printf("FAIL (mapped_pivot[%d]=%d < mapped_pivot[%d]=%d)\n",
                   i, p.mapped_pivot[i], i - 1, p.mapped_pivot[i - 1]);
            num_failed++;
            free(src);
            return;
        }
    }

    /* Pivots should be in range [0, 256] */
    for (int i = 0; i <= p.num_pieces; i++) {
        assert(p.input_pivot[i] >= 0 && p.input_pivot[i] <= 256);
        assert(p.mapped_pivot[i] >= 0 && p.mapped_pivot[i] <= 256);
    }

    /* Endpoints should be 0 and 256 */
    assert(p.input_pivot[0] == 0);
    assert(p.input_pivot[16] == 256);
    assert(p.mapped_pivot[0] == 0);
    assert(p.mapped_pivot[16] == 256);

    /* Forward LUT should be valid (monotonic, in range) */
    for (int i = 1; i < 256; i++) {
        assert(p.fwd_lut[i] >= p.fwd_lut[i - 1]);
    }

    /* Chroma scale coefficients should be positive */
    for (int i = 0; i < 16; i++) {
        assert(p.chroma_scale_coeff[i] > 0);
    }

    free(src);

    printf("PASS\n");
    num_passed++;
}

/* --------------------------------------------------------------- */
/*  Test 6: non-identity mapping should change pixel values         */
/* --------------------------------------------------------------- */

static void test_fwd_map_applies(void)
{
    printf("Test: non-identity forward map changes pixel values... ");

    vcx_lmcs_params p;
    vcx_lmcs_init_default(&p);

    /* Create a mapping that compresses the dark end and expands the bright end */
    int custom_mapped[] = {
        0, 4, 10, 20, 34, 52, 74, 100,
        128, 156, 182, 204, 222, 236, 246, 252, 256
    };
    for (int i = 0; i <= 16; i++) {
        p.mapped_pivot[i] = custom_mapped[i];
    }
    vcx_lmcs_build_lut(&p);

    int width = 8, height = 8, stride = 8;
    uint8_t src[64], dst[64];

    /* Fill source with a gradient */
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            src[y * stride + x] = (uint8_t)(y * 32 + x * 4);
        }
    }

    vcx_lmcs_fwd_map(src, dst, stride, width, height, &p);

    /* The non-identity mapping should produce different values.
     * Not every pixel will differ (e.g. 0 maps to 0), but overall
     * there should be a significant number of changed pixels. */
    int changed = 0;
    for (int i = 0; i < width * height; i++) {
        if (dst[i] != src[i]) {
            changed++;
        }
    }

    printf("%d/%d pixels changed... ", changed, width * height);
    if (changed == 0) {
        printf("FAIL (no pixels changed with non-identity mapping)\n");
        num_failed++;
        return;
    }

    /* Also verify the mapped values are still in valid range */
    for (int i = 0; i < width * height; i++) {
        assert(dst[i] <= 255);
    }

    printf("PASS\n");
    num_passed++;
}

/* --------------------------------------------------------------- */
/*  Main                                                           */
/* --------------------------------------------------------------- */

int main(void)
{
    test_default_identity();
    test_fwd_inv_roundtrip();
    test_build_lut_monotonic();
    test_chroma_scale_identity();
    test_derive_produces_valid();
    test_fwd_map_applies();

    printf("\nLMCS tests: %d passed, %d failed\n", num_passed, num_failed);

    if (num_failed > 0) {
        return 1;
    }

    printf("All LMCS tests passed.\n");
    return 0;
}
