/**
 * Encoder open/close tests
 *
 * Tests the public encoder API: default params, open/close lifecycle,
 * and rejection of invalid parameters.
 */

#include <stdio.h>
#include <string.h>
#include "vcx.h"

static int test_default_params(void)
{
    vcx_encoder_params params;

    printf("Test: encoder default params... ");

    vcx_encoder_default_params(&params);

    /* Check that defaults are set correctly */
    if (params.pixel_format != VCX_PIX_FMT_YUV420P) {
        printf("FAIL (pixel_format expected %d, got %d)\n",
               VCX_PIX_FMT_YUV420P, params.pixel_format);
        return 1;
    }
    if (params.preset != VCX_PRESET_MEDIUM) {
        printf("FAIL (preset expected %d, got %d)\n",
               VCX_PRESET_MEDIUM, params.preset);
        return 1;
    }
    if (params.crf != 23) {
        printf("FAIL (crf expected 23, got %d)\n", params.crf);
        return 1;
    }
    if (params.bitrate != 0) {
        printf("FAIL (bitrate expected 0, got %d)\n", params.bitrate);
        return 1;
    }
    if (params.keyint != 250) {
        printf("FAIL (keyint expected 250, got %d)\n", params.keyint);
        return 1;
    }
    if (params.bframes != 4) {
        printf("FAIL (bframes expected 4, got %d)\n", params.bframes);
        return 1;
    }
    if (params.fps_num != 30) {
        printf("FAIL (fps_num expected 30, got %d)\n", params.fps_num);
        return 1;
    }
    if (params.fps_den != 1) {
        printf("FAIL (fps_den expected 1, got %d)\n", params.fps_den);
        return 1;
    }

    printf("PASS\n");
    return 0;
}

static int test_open_close(void)
{
    vcx_encoder_params params;
    vcx_encoder *enc;

    printf("Test: encoder open/close... ");

    vcx_encoder_default_params(&params);
    params.width  = 1920;
    params.height = 1080;

    enc = vcx_encoder_open(&params);
    if (!enc) {
        printf("FAIL (vcx_encoder_open returned NULL)\n");
        return 1;
    }

    /* Close should not crash */
    vcx_encoder_close(enc);

    printf("PASS\n");
    return 0;
}

static int test_close_null(void)
{
    printf("Test: encoder close NULL... ");

    /* Closing NULL should be safe (no crash) */
    vcx_encoder_close(NULL);

    printf("PASS\n");
    return 0;
}

static int test_reject_null_params(void)
{
    vcx_encoder *enc;

    printf("Test: reject NULL params... ");

    enc = vcx_encoder_open(NULL);
    if (enc != NULL) {
        printf("FAIL (expected NULL, got non-NULL encoder)\n");
        vcx_encoder_close(enc);
        return 1;
    }

    printf("PASS\n");
    return 0;
}

static int test_reject_zero_dimensions(void)
{
    vcx_encoder_params params;
    vcx_encoder *enc;

    printf("Test: reject zero width/height... ");

    vcx_encoder_default_params(&params);
    params.width  = 0;
    params.height = 0;

    enc = vcx_encoder_open(&params);
    if (enc != NULL) {
        printf("FAIL (expected NULL for 0x0)\n");
        vcx_encoder_close(enc);
        return 1;
    }

    printf("PASS\n");
    return 0;
}

static int test_reject_negative_dimensions(void)
{
    vcx_encoder_params params;
    vcx_encoder *enc;

    printf("Test: reject negative dimensions... ");

    vcx_encoder_default_params(&params);
    params.width  = -1;
    params.height = 1080;

    enc = vcx_encoder_open(&params);
    if (enc != NULL) {
        printf("FAIL (expected NULL for negative width)\n");
        vcx_encoder_close(enc);
        return 1;
    }

    params.width  = 1920;
    params.height = -1;

    enc = vcx_encoder_open(&params);
    if (enc != NULL) {
        printf("FAIL (expected NULL for negative height)\n");
        vcx_encoder_close(enc);
        return 1;
    }

    printf("PASS\n");
    return 0;
}

static int test_open_small_resolution(void)
{
    vcx_encoder_params params;
    vcx_encoder *enc;

    printf("Test: encoder open with small resolution... ");

    vcx_encoder_default_params(&params);
    params.width  = 64;
    params.height = 64;

    enc = vcx_encoder_open(&params);
    if (!enc) {
        printf("FAIL (vcx_encoder_open returned NULL for 64x64)\n");
        return 1;
    }

    vcx_encoder_close(enc);

    printf("PASS\n");
    return 0;
}

int main(void)
{
    int failures = 0;

    failures += test_default_params();
    failures += test_open_close();
    failures += test_close_null();
    failures += test_reject_null_params();
    failures += test_reject_zero_dimensions();
    failures += test_reject_negative_dimensions();
    failures += test_open_small_resolution();

    if (failures == 0) {
        printf("\nAll encoder tests passed.\n");
    } else {
        printf("\n%d encoder test(s) FAILED.\n", failures);
    }

    return failures;
}
