#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <math.h>
#include "vcx_internal.h"

/* All Diffusion types and functions declared in vcx_internal.h */

/* ------------------------------------------------------------------ */
/*  Test 1: init produces a decreasing noise schedule                 */
/* ------------------------------------------------------------------ */

static void test_init_schedule(void)
{
    printf("Test: diffusion init produces decreasing noise schedule... ");

    vcx_diffusion_params params;
    vcx_diff_init(&params);

    assert(params.num_steps == 10);
    assert(params.step_size > 0.0f);

    /* The cosine schedule should be monotonically decreasing */
    for (int i = 1; i < params.num_steps; i++) {
        assert(params.noise_schedule[i] <= params.noise_schedule[i - 1]);
    }

    /* First value should be near 1.0, last value should be near 0.0 */
    assert(params.noise_schedule[0] > 0.9f);
    assert(params.noise_schedule[params.num_steps - 1] < 0.1f);

    printf("PASS\n");
}

/* ------------------------------------------------------------------ */
/*  Test 2: encode produces a seed with size > 0                      */
/* ------------------------------------------------------------------ */

static void test_encode_produces_seed(void)
{
    printf("Test: diffusion encode produces seed with size > 0... ");

    int width  = 32;
    int height = 32;
    int stride = width;

    uint8_t *src = (uint8_t *)malloc(width * height);
    assert(src);

    /* Fill with a gradient pattern */
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            src[y * stride + x] = (uint8_t)((x + y * 4) % 256);
        }
    }

    int seed_w = width  / 4;
    int seed_h = height / 4;
    uint8_t *seed_data = (uint8_t *)malloc(seed_w * seed_h);
    assert(seed_data);

    vcx_diffusion_params params;
    vcx_diff_init(&params);

    int seed_size = 0;
    vcx_diff_encode(src, stride, width, height, seed_data, &seed_size, &params);

    assert(seed_size > 0);
    assert(seed_size == seed_w * seed_h);

    /* Seed values should be non-trivial (not all zero for non-zero input) */
    int has_nonzero = 0;
    for (int i = 0; i < seed_size; i++) {
        if (seed_data[i] != 0) {
            has_nonzero = 1;
            break;
        }
    }
    assert(has_nonzero);

    free(src);
    free(seed_data);

    printf("PASS\n");
}

/* ------------------------------------------------------------------ */
/*  Test 3: decode produces output with all pixels in [0, 255]        */
/* ------------------------------------------------------------------ */

static void test_decode_produces_output(void)
{
    printf("Test: diffusion decode produces output pixels in [0, 255]... ");

    int width  = 32;
    int height = 32;
    int stride = width;
    int seed_w = width  / 4;
    int seed_h = height / 4;

    uint8_t *seed_data = (uint8_t *)malloc(seed_w * seed_h);
    uint8_t *output    = (uint8_t *)malloc(width * height);
    assert(seed_data && output);

    /* Fill seed with mid-grey */
    memset(seed_data, 128, seed_w * seed_h);
    memset(output, 0, width * height);

    vcx_diffusion_params params;
    vcx_diff_init(&params);

    vcx_diff_decode(seed_data, seed_w, seed_h,
                    output, stride, width, height, &params);

    /* All output pixels must be in [0, 255] (they are uint8_t, so
     * this is inherently true, but we verify they were written) */
    int has_written = 0;
    for (int i = 0; i < width * height; i++) {
        assert(output[i] <= 255);
        if (output[i] != 0) {
            has_written = 1;
        }
    }
    assert(has_written);

    free(seed_data);
    free(output);

    printf("PASS\n");
}

/* ------------------------------------------------------------------ */
/*  Test 4: encode-decode roundtrip produces finite nonzero PSNR      */
/* ------------------------------------------------------------------ */

static void test_roundtrip_nonzero_psnr(void)
{
    printf("Test: diffusion roundtrip produces finite nonzero PSNR... ");

    int width  = 32;
    int height = 32;
    int stride = width;

    uint8_t *src    = (uint8_t *)malloc(width * height);
    uint8_t *output = (uint8_t *)malloc(width * height);
    assert(src && output);

    /* Generate a smooth test pattern (gradient) */
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            src[y * stride + x] = (uint8_t)((x * 8 + y * 4) % 256);
        }
    }

    int seed_w = width  / 4;
    int seed_h = height / 4;
    uint8_t *seed_data = (uint8_t *)malloc(seed_w * seed_h);
    assert(seed_data);

    vcx_diffusion_params params;
    vcx_diff_init(&params);

    int seed_size = 0;
    vcx_diff_encode(src, stride, width, height, seed_data, &seed_size, &params);
    assert(seed_size > 0);

    memset(output, 0, width * height);
    vcx_diff_decode(seed_data, seed_w, seed_h,
                    output, stride, width, height, &params);

    double psnr = vcx_diff_quality(src, output, stride, width, height);

    /* PSNR should be finite and positive (some reconstruction quality) */
    assert(psnr > 0.0);
    assert(isfinite(psnr));

    free(src);
    free(output);
    free(seed_data);

    printf("PASS (PSNR = %.2f dB)\n", psnr);
}

/* ------------------------------------------------------------------ */
/*  Test 5: deterministic -- same seed produces same output           */
/* ------------------------------------------------------------------ */

static void test_deterministic(void)
{
    printf("Test: diffusion decode is deterministic (same seed -> same output)... ");

    int width  = 16;
    int height = 16;
    int stride = width;
    int seed_w = width  / 4;
    int seed_h = height / 4;

    uint8_t *seed_data = (uint8_t *)malloc(seed_w * seed_h);
    uint8_t *output1   = (uint8_t *)malloc(width * height);
    uint8_t *output2   = (uint8_t *)malloc(width * height);
    assert(seed_data && output1 && output2);

    /* Fill seed with a known pattern */
    for (int i = 0; i < seed_w * seed_h; i++) {
        seed_data[i] = (uint8_t)(i * 17 + 50);
    }

    vcx_diffusion_params params;
    vcx_diff_init(&params);
    params.seed = 12345;

    /* Decode twice with identical parameters */
    memset(output1, 0, width * height);
    vcx_diff_decode(seed_data, seed_w, seed_h,
                    output1, stride, width, height, &params);

    memset(output2, 0, width * height);
    vcx_diff_decode(seed_data, seed_w, seed_h,
                    output2, stride, width, height, &params);

    /* Outputs must be identical */
    assert(memcmp(output1, output2, width * height) == 0);

    free(seed_data);
    free(output1);
    free(output2);

    printf("PASS\n");
}

/* ------------------------------------------------------------------ */
/*  Test 6: quality metric returns finite positive value              */
/* ------------------------------------------------------------------ */

static void test_quality_metric(void)
{
    printf("Test: diffusion quality metric returns finite positive value... ");

    int width  = 16;
    int height = 16;
    int stride = width;

    uint8_t *orig  = (uint8_t *)malloc(width * height);
    uint8_t *recon = (uint8_t *)malloc(width * height);
    assert(orig && recon);

    /* Original: gradient. Reconstruction: slightly different. */
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            orig[y * stride + x]  = (uint8_t)((x * 16 + y * 8) % 256);
            recon[y * stride + x] = (uint8_t)(((x * 16 + y * 8) + 5) % 256);
        }
    }

    double psnr = vcx_diff_quality(orig, recon, stride, width, height);

    assert(psnr > 0.0);
    assert(isfinite(psnr));

    /* For a small constant offset of ~5, PSNR should be around 30-40 dB */
    assert(psnr > 10.0);

    /* Test with identical images -- should return the "perfect" value */
    memcpy(recon, orig, width * height);
    double perfect = vcx_diff_quality(orig, recon, stride, width, height);
    assert(perfect > 50.0);  /* Should be very high (100.0 in our impl) */
    assert(isfinite(perfect));

    free(orig);
    free(recon);

    printf("PASS (PSNR with offset=5: %.2f dB, perfect: %.2f dB)\n", psnr, perfect);
}

/* ------------------------------------------------------------------ */
/*  Main                                                              */
/* ------------------------------------------------------------------ */

int main(void)
{
    test_init_schedule();
    test_encode_produces_seed();
    test_decode_produces_output();
    test_roundtrip_nonzero_psnr();
    test_deterministic();
    test_quality_metric();

    printf("\nAll diffusion tests passed.\n");
    return 0;
}
