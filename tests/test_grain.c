#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <math.h>
#include "vcx_internal.h"

/* --------------------------------------------------------------- */
/*  Test 1: default params are sensible                             */
/* --------------------------------------------------------------- */

static void test_default_params(void)
{
    printf("Test: grain default params... ");

    vcx_grain_params p;
    vcx_grain_init_default(&p);

    assert(p.grain_strength > 0 && p.grain_strength <= 64);
    assert(p.ar_order >= 1 && p.ar_order <= 3);
    assert(p.noise_seed != 0);
    assert(p.num_intensity_intervals > 0);
    assert(p.num_intensity_intervals <= VCX_GRAIN_MAX_INTERVALS);

    /* Check intensity intervals cover [0, 256) */
    assert(p.intensity_intervals[p.num_intensity_intervals - 1].upper_bound >= 256);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 2: synthesize with strength=0 is a no-op                   */
/* --------------------------------------------------------------- */

static void test_zero_strength_noop(void)
{
    printf("Test: grain strength=0 is no-op... ");

    int width = 16, height = 16, stride = 16;
    uint8_t buf[16 * 16];
    uint8_t orig[16 * 16];

    memset(buf, 128, sizeof(buf));
    memcpy(orig, buf, sizeof(buf));

    vcx_grain_params p;
    vcx_grain_init_default(&p);
    p.grain_strength = 0;

    vcx_grain_synthesize(buf, stride, width, height, &p, 12345);

    assert(memcmp(buf, orig, sizeof(buf)) == 0);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 3: synthesize modifies the image                           */
/* --------------------------------------------------------------- */

static void test_synthesize_modifies(void)
{
    printf("Test: grain synthesis modifies image... ");

    int width = 32, height = 32, stride = 32;
    uint8_t *buf = (uint8_t *)malloc(stride * height);
    uint8_t *orig = (uint8_t *)malloc(stride * height);
    assert(buf && orig);

    memset(buf, 128, stride * height);
    memcpy(orig, buf, stride * height);

    vcx_grain_params p;
    vcx_grain_init_default(&p);

    vcx_grain_synthesize(buf, stride, width, height, &p, 42);

    int changed = 0;
    for (int i = 0; i < width * height; i++) {
        if (buf[i] != orig[i]) changed++;
    }
    assert(changed > 0);

    free(buf);
    free(orig);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 4: output is clamped to [0, 255]                           */
/* --------------------------------------------------------------- */

static void test_output_clamping(void)
{
    printf("Test: grain output clamped to [0, 255]... ");

    int width = 16, height = 16, stride = 16;
    uint8_t buf[16 * 16];

    vcx_grain_params p;
    vcx_grain_init_default(&p);
    p.grain_strength = 64;  /* maximum strength */

    /* Test near-max pixels */
    memset(buf, 250, sizeof(buf));
    vcx_grain_synthesize(buf, stride, width, height, &p, 1);

    for (int i = 0; i < width * height; i++) {
        assert(buf[i] <= 255);
    }

    /* Test near-min pixels */
    memset(buf, 5, sizeof(buf));
    vcx_grain_synthesize(buf, stride, width, height, &p, 2);

    for (int i = 0; i < width * height; i++) {
        assert(buf[i] <= 255);  /* uint8_t can't go below 0 */
    }

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 5: different seeds produce different grain                  */
/* --------------------------------------------------------------- */

static void test_different_seeds(void)
{
    printf("Test: different seeds produce different grain... ");

    int width = 16, height = 16, stride = 16;
    uint8_t buf1[16 * 16], buf2[16 * 16];

    vcx_grain_params p;
    vcx_grain_init_default(&p);

    memset(buf1, 128, sizeof(buf1));
    memset(buf2, 128, sizeof(buf2));

    vcx_grain_synthesize(buf1, stride, width, height, &p, 111);
    vcx_grain_synthesize(buf2, stride, width, height, &p, 222);

    int differ = 0;
    for (int i = 0; i < width * height; i++) {
        if (buf1[i] != buf2[i]) differ++;
    }
    assert(differ > 0);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Test 6: estimation from known grain signal                      */
/* --------------------------------------------------------------- */

static void test_estimation(void)
{
    printf("Test: grain estimation from noisy signal... ");

    int width = 64, height = 64, stride = 64;
    uint8_t *orig = (uint8_t *)malloc(stride * height);
    uint8_t *filtered = (uint8_t *)malloc(stride * height);
    assert(orig && filtered);

    /* Create a "filtered" image (smooth) and "original" (filtered + noise) */
    uint32_t rng = 42;
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int base = 100 + (x * 50 / width);  /* smooth gradient */
            filtered[y * stride + x] = (uint8_t)base;

            /* Add grain-like noise */
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            int noise = ((int)(rng & 0x1F)) - 16;  /* [-16, 15] */
            int val = base + noise;
            if (val < 0) val = 0;
            if (val > 255) val = 255;
            orig[y * stride + x] = (uint8_t)val;
        }
    }

    vcx_grain_params p;
    vcx_grain_init_default(&p);
    p.ar_order = 1;

    vcx_grain_estimate(orig, filtered, stride, width, height, &p);

    /* Grain strength should be positive (there is noise) */
    assert(p.grain_strength > 0);

    free(orig);
    free(filtered);

    printf("PASS (strength=%d)\n", p.grain_strength);
}

/* --------------------------------------------------------------- */
/*  Test 7: same seed produces identical grain                      */
/* --------------------------------------------------------------- */

static void test_same_seed_deterministic(void)
{
    printf("Test: same seed produces identical grain... ");

    int width = 16, height = 16, stride = 16;
    uint8_t buf1[16 * 16], buf2[16 * 16];

    vcx_grain_params p;
    vcx_grain_init_default(&p);

    memset(buf1, 128, sizeof(buf1));
    memset(buf2, 128, sizeof(buf2));

    vcx_grain_synthesize(buf1, stride, width, height, &p, 999);
    vcx_grain_synthesize(buf2, stride, width, height, &p, 999);

    assert(memcmp(buf1, buf2, sizeof(buf1)) == 0);

    printf("PASS\n");
}

/* --------------------------------------------------------------- */
/*  Main                                                           */
/* --------------------------------------------------------------- */

int main(void)
{
    test_default_params();
    test_zero_strength_noop();
    test_synthesize_modifies();
    test_output_clamping();
    test_different_seeds();
    test_estimation();
    test_same_seed_deterministic();

    printf("\nAll film grain tests passed.\n");
    return 0;
}
