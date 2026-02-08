#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include "vcx_internal.h"

/* --------------------------------------------------------------- */
/*  Test 1: classification produces valid class indices (0-24)     */
/* --------------------------------------------------------------- */

static void test_classify_valid_range(void)
{
    printf("Test: ALF classification produces valid class indices... ");

    int width  = 64;
    int height = 64;
    int stride = width;
    int bw = (width  + 3) / 4;
    int bh = (height + 3) / 4;

    uint8_t *recon = (uint8_t *)malloc((size_t)stride * height);
    uint8_t *class_map = (uint8_t *)malloc((size_t)bw * bh);
    assert(recon && class_map);

    /* Fill with a gradient that exercises multiple activity/direction levels */
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            /* Mix of horizontal ramp and vertical step to create varied gradients */
            int val = (x * 4) + (y & 8 ? 40 : 0);
            recon[y * stride + x] = (uint8_t)(val > 255 ? 255 : val);
        }
    }

    vcx_alf_classify(recon, stride, width, height, class_map);

    for (int i = 0; i < bw * bh; i++) {
        assert(class_map[i] < VCX_ALF_NUM_CLASSES);
    }

    free(recon);
    free(class_map);
    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 2: classification on flat image yields low-activity class */
/* --------------------------------------------------------------- */

static void test_classify_flat(void)
{
    printf("Test: ALF classification on flat image gives low activity... ");

    int width  = 16;
    int height = 16;
    int stride = width;
    int bw = (width  + 3) / 4;
    int bh = (height + 3) / 4;

    uint8_t *recon = (uint8_t *)malloc((size_t)stride * height);
    uint8_t *class_map = (uint8_t *)malloc((size_t)bw * bh);
    assert(recon && class_map);

    /* Constant image -- activity should be 0 */
    memset(recon, 128, (size_t)stride * height);

    vcx_alf_classify(recon, stride, width, height, class_map);

    for (int i = 0; i < bw * bh; i++) {
        /* activity 0, direction 0 => class 0 */
        assert(class_map[i] == 0);
    }

    free(recon);
    free(class_map);
    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 3: filter with identity coefficients is a no-op           */
/* --------------------------------------------------------------- */

static void test_filter_identity(void)
{
    printf("Test: ALF filter with zero coefficients is identity... ");

    int width  = 32;
    int height = 32;
    int stride = width;
    int bw = (width  + 3) / 4;
    int bh = (height + 3) / 4;

    uint8_t *src = (uint8_t *)malloc((size_t)stride * height);
    uint8_t *dst = (uint8_t *)malloc((size_t)stride * height);
    uint8_t *class_map = (uint8_t *)malloc((size_t)bw * bh);
    assert(src && dst && class_map);

    /* Random-ish content */
    for (int i = 0; i < stride * height; i++)
        src[i] = (uint8_t)((i * 73 + 17) & 0xFF);

    memset(class_map, 0, (size_t)bw * bh);

    /* Identity filter: all coefficients zero (centre = 128 implicitly) */
    vcx_alf_params p;
    memset(&p, 0, sizeof(p));
    p.num_filters = VCX_ALF_NUM_CLASSES;
    for (int c = 0; c < VCX_ALF_NUM_CLASSES; c++) {
        p.class_to_filter[c] = c;
        for (int k = 0; k < VCX_ALF_NUM_COEFF_LUMA; k++) {
            p.coeff[c][k] = 0;
            p.clip[c][k]  = 128;
        }
    }

    vcx_alf_filter(src, dst, stride, width, height, &p, class_map);

    for (int i = 0; i < stride * height; i++) {
        assert(dst[i] == src[i]);
    }

    free(src);
    free(dst);
    free(class_map);
    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 4: filter with known coefficients reduces distortion      */
/* --------------------------------------------------------------- */

static void test_filter_reduces_distortion(void)
{
    printf("Test: ALF filter with derived coefficients reduces distortion... ");

    int width  = 64;
    int height = 64;
    int stride = width;
    int bw = (width  + 3) / 4;
    int bh = (height + 3) / 4;

    uint8_t *orig  = (uint8_t *)malloc((size_t)stride * height);
    uint8_t *recon = (uint8_t *)malloc((size_t)stride * height);
    uint8_t *dst   = (uint8_t *)malloc((size_t)stride * height);
    uint8_t *class_map = (uint8_t *)malloc((size_t)bw * bh);
    assert(orig && recon && dst && class_map);

    /* Original: smooth gradient */
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            orig[y * stride + x] = (uint8_t)((x * 4) > 255 ? 255 : (x * 4));
        }
    }

    /* Reconstructed: original + noise */
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int val = orig[y * stride + x];
            /* Deterministic pseudo-noise */
            int noise = ((x * 7 + y * 13 + 5) % 11) - 5;  /* range [-5, 5] */
            val += noise;
            recon[y * stride + x] = (uint8_t)(val < 0 ? 0 : val > 255 ? 255 : val);
        }
    }

    /* Classify and derive filter */
    vcx_alf_classify(recon, stride, width, height, class_map);

    vcx_alf_params p;
    memset(&p, 0, sizeof(p));
    vcx_alf_derive(orig, stride, recon, stride, width, height, class_map, &p);

    /* Apply filter */
    vcx_alf_filter(recon, dst, stride, width, height, &p, class_map);

    /* Compute MSE before and after */
    double mse_before = 0.0;
    double mse_after  = 0.0;
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int db = (int)recon[y * stride + x] - (int)orig[y * stride + x];
            int da = (int)dst[y * stride + x]   - (int)orig[y * stride + x];
            mse_before += db * db;
            mse_after  += da * da;
        }
    }
    mse_before /= (width * height);
    mse_after  /= (width * height);

    /* ALF should reduce or maintain distortion */
    assert(mse_after <= mse_before);

    free(orig);
    free(recon);
    free(dst);
    free(class_map);
    printf("PASS (MSE: %.2f -> %.2f)\n", mse_before, mse_after);
}

/* --------------------------------------------------------------- */
/*  Main                                                           */
/* --------------------------------------------------------------- */

int main(void)
{
    test_classify_valid_range();
    test_classify_flat();
    test_filter_identity();
    test_filter_reduces_distortion();

    printf("All ALF tests passed.\n");
    return 0;
}
