/**
 * VideoCodex - Pipeline integration test
 *
 * Tests that the encoder produces actual compressed bitstream output
 * for various input scenarios.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "videocodex/vcx.h"

static int tests_passed = 0;
static int tests_failed = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        printf("  FAIL: %s (line %d)\n", msg, __LINE__); \
        tests_failed++; \
        return; \
    } \
} while (0)

/* Test 1: Encode a solid-color frame — should produce bitstream output */
static void test_encode_solid_frame(void)
{
    vcx_encoder_params p;
    vcx_encoder *enc;
    vcx_frame *frame;
    vcx_packet pkt;

    printf("Test: encode solid 64x64 frame... ");

    vcx_encoder_default_params(&p);
    p.width = 64;
    p.height = 64;

    enc = vcx_encoder_open(&p);
    CHECK(enc != NULL, "encoder open failed");

    frame = vcx_frame_alloc(64, 64, VCX_PIX_FMT_YUV420P);
    CHECK(frame != NULL, "frame alloc failed");

    /* Fill with solid gray */
    memset(frame->planes[0], 128, (size_t)(frame->stride[0] * 64));
    if (frame->planes[1])
        memset(frame->planes[1], 128, (size_t)(frame->stride[1] * 32));
    if (frame->planes[2])
        memset(frame->planes[2], 128, (size_t)(frame->stride[2] * 32));
    frame->pts = 0;

    memset(&pkt, 0, sizeof(pkt));
    vcx_error err = vcx_encoder_encode(enc, frame, &pkt);

    CHECK(err == VCX_OK, "encode returned error");
    CHECK(pkt.data != NULL, "packet data is NULL");
    CHECK(pkt.size > 0, "packet size is 0");
    CHECK(pkt.keyframe == 1, "first frame should be keyframe");
    CHECK(pkt.type == VCX_FRAME_I, "first frame should be I-frame");

    printf("PASS (size=%zu bytes)\n", pkt.size);
    tests_passed++;

    free(pkt.data);
    vcx_frame_free(frame);
    vcx_encoder_close(enc);
}

/* Test 2: Encode a gradient frame — should compress (non-trivially) */
static void test_encode_gradient_frame(void)
{
    vcx_encoder_params p;
    vcx_encoder *enc;
    vcx_frame *frame;
    vcx_packet pkt;
    int x, y;

    printf("Test: encode gradient 128x128 frame... ");

    vcx_encoder_default_params(&p);
    p.width = 128;
    p.height = 128;

    enc = vcx_encoder_open(&p);
    CHECK(enc != NULL, "encoder open failed");

    frame = vcx_frame_alloc(128, 128, VCX_PIX_FMT_YUV420P);
    CHECK(frame != NULL, "frame alloc failed");

    /* Fill with diagonal gradient */
    for (y = 0; y < 128; y++)
        for (x = 0; x < 128; x++)
            frame->planes[0][y * frame->stride[0] + x] =
                (uint8_t)((x + y) & 0xFF);
    if (frame->planes[1])
        memset(frame->planes[1], 128, (size_t)(frame->stride[1] * 64));
    if (frame->planes[2])
        memset(frame->planes[2], 128, (size_t)(frame->stride[2] * 64));
    frame->pts = 0;

    memset(&pkt, 0, sizeof(pkt));
    vcx_error err = vcx_encoder_encode(enc, frame, &pkt);

    CHECK(err == VCX_OK, "encode returned error");
    CHECK(pkt.data != NULL, "packet data is NULL");
    CHECK(pkt.size > 0, "packet size is 0");

    printf("PASS (size=%zu bytes)\n", pkt.size);
    tests_passed++;

    free(pkt.data);
    vcx_frame_free(frame);
    vcx_encoder_close(enc);
}

/* Test 3: Encode two frames — second should be P-frame with inter prediction */
static void test_encode_two_frames(void)
{
    vcx_encoder_params p;
    vcx_encoder *enc;
    vcx_frame *frame;
    vcx_packet pkt1, pkt2;
    int x, y;

    printf("Test: encode two 64x64 frames (I + P)... ");

    vcx_encoder_default_params(&p);
    p.width = 64;
    p.height = 64;

    enc = vcx_encoder_open(&p);
    CHECK(enc != NULL, "encoder open failed");

    frame = vcx_frame_alloc(64, 64, VCX_PIX_FMT_YUV420P);
    CHECK(frame != NULL, "frame alloc failed");

    /* Frame 0: solid */
    memset(frame->planes[0], 100, (size_t)(frame->stride[0] * 64));
    if (frame->planes[1])
        memset(frame->planes[1], 128, (size_t)(frame->stride[1] * 32));
    if (frame->planes[2])
        memset(frame->planes[2], 128, (size_t)(frame->stride[2] * 32));
    frame->pts = 0;

    memset(&pkt1, 0, sizeof(pkt1));
    vcx_error err = vcx_encoder_encode(enc, frame, &pkt1);
    CHECK(err == VCX_OK, "first encode failed");
    CHECK(pkt1.data != NULL, "first packet data NULL");
    CHECK(pkt1.size > 0, "first packet size 0");
    CHECK(pkt1.type == VCX_FRAME_I, "first frame should be I");

    /* Frame 1: slightly different (small motion) */
    for (y = 0; y < 64; y++)
        for (x = 0; x < 64; x++)
            frame->planes[0][y * frame->stride[0] + x] = (uint8_t)(100 + (x > 32 ? 5 : 0));
    frame->pts = 1;

    memset(&pkt2, 0, sizeof(pkt2));
    err = vcx_encoder_encode(enc, frame, &pkt2);
    CHECK(err == VCX_OK, "second encode failed");
    CHECK(pkt2.data != NULL, "second packet data NULL");
    CHECK(pkt2.size > 0, "second packet size 0");
    CHECK(pkt2.type == VCX_FRAME_P, "second frame should be P");

    printf("PASS (I=%zu bytes, P=%zu bytes)\n", pkt1.size, pkt2.size);
    tests_passed++;

    free(pkt1.data);
    free(pkt2.data);
    vcx_frame_free(frame);
    vcx_encoder_close(enc);
}

/* Test 4: Verify NAL start codes in bitstream */
static void test_nal_start_codes(void)
{
    vcx_encoder_params p;
    vcx_encoder *enc;
    vcx_frame *frame;
    vcx_packet pkt;

    printf("Test: NAL start codes in bitstream... ");

    vcx_encoder_default_params(&p);
    p.width = 32;
    p.height = 32;

    enc = vcx_encoder_open(&p);
    CHECK(enc != NULL, "encoder open failed");

    frame = vcx_frame_alloc(32, 32, VCX_PIX_FMT_YUV420P);
    CHECK(frame != NULL, "frame alloc failed");

    memset(frame->planes[0], 64, (size_t)(frame->stride[0] * 32));
    if (frame->planes[1])
        memset(frame->planes[1], 128, (size_t)(frame->stride[1] * 16));
    if (frame->planes[2])
        memset(frame->planes[2], 128, (size_t)(frame->stride[2] * 16));
    frame->pts = 0;

    memset(&pkt, 0, sizeof(pkt));
    vcx_error err = vcx_encoder_encode(enc, frame, &pkt);

    CHECK(err == VCX_OK, "encode failed");
    CHECK(pkt.data != NULL, "packet data NULL");
    CHECK(pkt.size >= 3, "packet too small for start code");

    /* Check that bitstream starts with start code 0x000001 */
    CHECK(pkt.data[0] == 0x00, "start code byte 0");
    CHECK(pkt.data[1] == 0x00, "start code byte 1");
    CHECK(pkt.data[2] == 0x01, "start code byte 2");

    printf("PASS\n");
    tests_passed++;

    free(pkt.data);
    vcx_frame_free(frame);
    vcx_encoder_close(enc);
}

int main(void)
{
    printf("=== VideoCodex Pipeline Integration Tests ===\n\n");

    test_encode_solid_frame();
    test_encode_gradient_frame();
    test_encode_two_frames();
    test_nal_start_codes();

    printf("\n=== Results: %d passed, %d failed ===\n",
           tests_passed, tests_failed);

    return tests_failed > 0 ? 1 : 0;
}
