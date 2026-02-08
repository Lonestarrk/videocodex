/**
 * VideoCodex - Decoder tests (Phase 18)
 *
 * Tests:
 *   1. Encode/decode round-trip: encode a frame, decode it, verify output
 *   2. SPS/PPS parsing: verify parsed parameters match encoder settings
 *   3. PSNR check: decoded frame has >= 25 dB PSNR vs original at QP 30
 *   4. IDR frame decode: first frame decodes correctly
 *   5. Error handling: NULL input, zero-size buffer, invalid data
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "videocodex/vcx.h"
#include "videocodex/vcx_internal.h"

static int tests_passed = 0;
static int tests_failed = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        printf("  FAIL: %s (line %d)\n", msg, __LINE__); \
        tests_failed++; \
        return; \
    } \
} while (0)

/* ---- Helpers ---- */

/**
 * Compute PSNR between two luma planes.
 * Returns PSNR in dB; returns 999.0 for identical frames.
 */
static double compute_psnr(const uint8_t *orig, int orig_stride,
                            const uint8_t *recon, int recon_stride,
                            int width, int height)
{
    double mse = 0.0;
    int x, y;

    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            int diff = (int)orig[y * orig_stride + x] -
                       (int)recon[y * recon_stride + x];
            mse += (double)(diff * diff);
        }
    }

    mse /= (double)(width * height);

    if (mse < 0.01)
        return 999.0;

    return 10.0 * log10(255.0 * 255.0 / mse);
}

/**
 * Create a test frame with specified fill pattern.
 */
static vcx_frame *create_test_frame(int width, int height, uint8_t fill_value)
{
    vcx_frame *f = vcx_frame_alloc(width, height, VCX_PIX_FMT_YUV420P);
    if (!f) return NULL;

    /* Fill luma */
    int y;
    for (y = 0; y < height; y++)
        memset(f->planes[0] + y * f->stride[0], fill_value, (size_t)width);

    /* Fill chroma with neutral */
    if (f->planes[1]) {
        for (y = 0; y < height / 2; y++)
            memset(f->planes[1] + y * f->stride[1], 128, (size_t)(width / 2));
    }
    if (f->planes[2]) {
        for (y = 0; y < height / 2; y++)
            memset(f->planes[2] + y * f->stride[2], 128, (size_t)(width / 2));
    }

    f->pts = 0;
    return f;
}

/**
 * Encode a single frame and return the bitstream packet.
 */
static vcx_error encode_one_frame(vcx_frame *frame, int width, int height,
                                   vcx_packet *pkt)
{
    vcx_encoder_params p;
    vcx_encoder *enc;
    vcx_error err;

    vcx_encoder_default_params(&p);
    p.width  = width;
    p.height = height;

    enc = vcx_encoder_open(&p);
    if (!enc) return VCX_ERR_ALLOC;

    memset(pkt, 0, sizeof(*pkt));
    err = vcx_encoder_encode(enc, frame, pkt);
    vcx_encoder_close(enc);
    return err;
}

/* ---- Test 1: Round-trip encode/decode of a solid frame ---- */

static void test_roundtrip_solid(void)
{
    printf("Test: round-trip encode/decode solid 64x64 frame... ");

    int w = 64, h = 64;
    vcx_frame *src_frame = create_test_frame(w, h, 128);
    CHECK(src_frame != NULL, "source frame alloc failed");

    /* Encode */
    vcx_packet pkt;
    vcx_error err = encode_one_frame(src_frame, w, h, &pkt);
    CHECK(err == VCX_OK, "encode failed");
    CHECK(pkt.data != NULL, "encoded data is NULL");
    CHECK(pkt.size > 0, "encoded size is 0");

    /* Decode */
    vcx_decoder *dec = vcx_decoder_open();
    CHECK(dec != NULL, "decoder open failed");

    vcx_frame *dec_frame = vcx_frame_alloc(w, h, VCX_PIX_FMT_YUV420P);
    CHECK(dec_frame != NULL, "decoded frame alloc failed");

    err = vcx_decoder_decode(dec, pkt.data, pkt.size, dec_frame);
    CHECK(err == VCX_OK, "decode failed");

    /* Verify decoded frame dimensions */
    CHECK(dec_frame->width == w, "width mismatch");
    CHECK(dec_frame->height == h, "height mismatch");

    /* Verify decoded luma is not all zeros (actually has content) */
    int has_nonzero = 0;
    for (int y = 0; y < h && !has_nonzero; y++) {
        for (int x = 0; x < w; x++) {
            if (dec_frame->planes[0][y * dec_frame->stride[0] + x] != 0) {
                has_nonzero = 1;
                break;
            }
        }
    }
    CHECK(has_nonzero, "decoded frame is all zeros");

    printf("PASS\n");
    tests_passed++;

    free(pkt.data);
    vcx_frame_free(src_frame);
    vcx_frame_free(dec_frame);
    vcx_decoder_close(dec);
}

/* ---- Test 2: SPS/PPS parsing verification ---- */

static void test_sps_pps_parsing(void)
{
    printf("Test: SPS/PPS parsing... ");

    int w = 64, h = 64;
    vcx_frame *src_frame = create_test_frame(w, h, 100);
    CHECK(src_frame != NULL, "source frame alloc failed");

    /* Encode to generate a bitstream with SPS+PPS */
    vcx_packet pkt;
    vcx_error err = encode_one_frame(src_frame, w, h, &pkt);
    CHECK(err == VCX_OK, "encode failed");
    CHECK(pkt.data != NULL, "no bitstream data");

    /* Verify bitstream starts with start code */
    CHECK(pkt.size >= 3, "bitstream too short");
    CHECK(pkt.data[0] == 0x00, "start code byte 0");
    CHECK(pkt.data[1] == 0x00, "start code byte 1");
    CHECK(pkt.data[2] == 0x01, "start code byte 2");

    /* Parse first NAL unit header to verify SPS type */
    vcx_bs bs;
    vcx_bs_init_read(&bs, pkt.data + 3, pkt.size - 3);
    uint32_t nal_type = vcx_bs_read_bits(&bs, 6);
    vcx_bs_read_bits(&bs, 2); /* reserved */

    CHECK(nal_type == VCX_NAL_SPS, "first NAL should be SPS");

    /* Parse SPS fields */
    uint32_t sps_id = vcx_bs_read_ue(&bs);
    uint32_t sps_width = vcx_bs_read_ue(&bs);
    uint32_t sps_height = vcx_bs_read_ue(&bs);
    uint32_t bit_depth = vcx_bs_read_bits(&bs, 4);

    (void)sps_id;

    CHECK((int)sps_width == w, "SPS width mismatch");
    CHECK((int)sps_height == h, "SPS height mismatch");
    CHECK(bit_depth == 8, "SPS bit_depth should be 8");

    /* Decode the frame to verify SPS/PPS are used correctly */
    vcx_decoder *dec = vcx_decoder_open();
    CHECK(dec != NULL, "decoder open failed");

    vcx_frame *dec_frame = vcx_frame_alloc(w, h, VCX_PIX_FMT_YUV420P);
    CHECK(dec_frame != NULL, "decoded frame alloc failed");

    err = vcx_decoder_decode(dec, pkt.data, pkt.size, dec_frame);
    CHECK(err == VCX_OK, "decode after SPS/PPS parse failed");

    /* Verify decoder stored the SPS dimensions correctly */
    CHECK(dec_frame->width == w, "decoded width mismatch");
    CHECK(dec_frame->height == h, "decoded height mismatch");

    printf("PASS\n");
    tests_passed++;

    free(pkt.data);
    vcx_frame_free(src_frame);
    vcx_frame_free(dec_frame);
    vcx_decoder_close(dec);
}

/* ---- Test 3: PSNR check (decoded frame vs original, >= 25 dB at QP 30) ---- */

static void test_psnr_check(void)
{
    printf("Test: PSNR >= 25 dB for solid frame at QP 30... ");

    int w = 64, h = 64;
    vcx_frame *src_frame = create_test_frame(w, h, 128);
    CHECK(src_frame != NULL, "source frame alloc failed");

    /* Encode with default QP (driven by CRF 23, typically around QP 23-30) */
    vcx_packet pkt;
    vcx_error err = encode_one_frame(src_frame, w, h, &pkt);
    CHECK(err == VCX_OK, "encode failed");

    /* Decode */
    vcx_decoder *dec = vcx_decoder_open();
    CHECK(dec != NULL, "decoder open failed");

    vcx_frame *dec_frame = vcx_frame_alloc(w, h, VCX_PIX_FMT_YUV420P);
    CHECK(dec_frame != NULL, "decoded frame alloc failed");

    err = vcx_decoder_decode(dec, pkt.data, pkt.size, dec_frame);
    CHECK(err == VCX_OK, "decode failed");

    /* Compute PSNR */
    double psnr = compute_psnr(src_frame->planes[0], src_frame->stride[0],
                                dec_frame->planes[0], dec_frame->stride[0],
                                w, h);

    printf("(PSNR=%.2f dB) ", psnr);
    CHECK(psnr >= 25.0, "PSNR too low (< 25 dB)");

    printf("PASS\n");
    tests_passed++;

    free(pkt.data);
    vcx_frame_free(src_frame);
    vcx_frame_free(dec_frame);
    vcx_decoder_close(dec);
}

/* ---- Test 4: IDR frame decode ---- */

static void test_idr_frame_decode(void)
{
    printf("Test: IDR frame decode... ");

    int w = 32, h = 32;
    vcx_frame *src_frame = create_test_frame(w, h, 200);
    CHECK(src_frame != NULL, "source frame alloc failed");

    /* Encode (first frame is always IDR) */
    vcx_packet pkt;
    vcx_error err = encode_one_frame(src_frame, w, h, &pkt);
    CHECK(err == VCX_OK, "encode failed");
    CHECK(pkt.keyframe == 1, "first frame should be keyframe");
    CHECK(pkt.type == VCX_FRAME_I, "first frame should be I-type");

    /* Find the IDR NAL in the bitstream using bit-level parse
     * (NAL start codes may not be byte-aligned after variable-length fields) */
    int found_idr = 0;
    {
        vcx_bs scan;
        vcx_bs_init_read(&scan, pkt.data, pkt.size);
        while (scan.byte_pos + 3 < pkt.size) {
            uint32_t sc = vcx_bs_read_bits(&scan, 24);
            if (sc != 0x000001) break;
            int nal_type = (int)vcx_bs_read_bits(&scan, 6);
            vcx_bs_read_bits(&scan, 2); /* reserved */
            if (nal_type == VCX_NAL_IDR) {
                found_idr = 1;
                break;
            }
            /* Skip NAL content: for SPS/PPS we need to skip their fields.
             * Since we only need to find IDR, scan through known NAL types. */
            if (nal_type == VCX_NAL_SPS) {
                vcx_bs_read_ue(&scan); /* sps_id */
                vcx_bs_read_ue(&scan); /* width */
                vcx_bs_read_ue(&scan); /* height */
                vcx_bs_read_bits(&scan, 4); /* bit_depth */
                vcx_bs_read_bits(&scan, 4); /* luma_bit_depth */
                vcx_bs_read_ue(&scan); /* max_ctu */
                vcx_bs_read_ue(&scan); /* min_cu */
                vcx_bs_read_ue(&scan); /* max_tu */
                vcx_bs_read_ue(&scan); /* fps_num */
                vcx_bs_read_ue(&scan); /* fps_den */
            } else if (nal_type == VCX_NAL_PPS) {
                vcx_bs_read_ue(&scan); /* pps_id */
                vcx_bs_read_ue(&scan); /* sps_id */
                vcx_bs_read_se(&scan); /* init_qp_minus26 */
                vcx_bs_read_bits(&scan, 1); /* deblock */
                vcx_bs_read_bits(&scan, 1); /* sao */
                vcx_bs_read_bits(&scan, 1); /* alf */
                vcx_bs_read_bits(&scan, 1); /* nn_filter */
                vcx_bs_read_bits(&scan, 1); /* perceptual_qp */
            } else {
                break; /* Unknown NAL, stop */
            }
        }
    }
    CHECK(found_idr, "no IDR NAL found in bitstream");

    /* Decode */
    vcx_decoder *dec = vcx_decoder_open();
    CHECK(dec != NULL, "decoder open failed");

    vcx_frame *dec_frame = vcx_frame_alloc(w, h, VCX_PIX_FMT_YUV420P);
    CHECK(dec_frame != NULL, "decoded frame alloc failed");

    err = vcx_decoder_decode(dec, pkt.data, pkt.size, dec_frame);
    CHECK(err == VCX_OK, "IDR decode failed");

    /* Verify output is reasonable (not all zeros, not all 255) */
    long sum = 0;
    int x, y;
    for (y = 0; y < h; y++)
        for (x = 0; x < w; x++)
            sum += dec_frame->planes[0][y * dec_frame->stride[0] + x];

    double avg = (double)sum / (double)(w * h);
    /* For a frame filled with 200, the decoded average should be in a
     * reasonable range (say 100-255) after encode/decode at moderate QP */
    CHECK(avg > 50.0, "decoded average too low");
    CHECK(avg < 255.0, "decoded average too high");

    printf("(avg=%.1f) PASS\n", avg);
    tests_passed++;

    free(pkt.data);
    vcx_frame_free(src_frame);
    vcx_frame_free(dec_frame);
    vcx_decoder_close(dec);
}

/* ---- Test 5: Error handling ---- */

static void test_error_handling(void)
{
    printf("Test: error handling... ");

    vcx_decoder *dec = vcx_decoder_open();
    CHECK(dec != NULL, "decoder open failed");

    vcx_frame out;
    memset(&out, 0, sizeof(out));

    /* NULL decoder */
    vcx_error err = vcx_decoder_decode(NULL, (const uint8_t *)"data", 4, &out);
    CHECK(err == VCX_ERR_INVALID_PARAM, "NULL decoder not rejected");

    /* NULL data */
    err = vcx_decoder_decode(dec, NULL, 100, &out);
    CHECK(err == VCX_ERR_INVALID_PARAM, "NULL data not rejected");

    /* NULL output frame */
    uint8_t dummy[4] = {0};
    err = vcx_decoder_decode(dec, dummy, 4, NULL);
    CHECK(err == VCX_ERR_INVALID_PARAM, "NULL output not rejected");

    /* Zero-size buffer */
    err = vcx_decoder_decode(dec, dummy, 0, &out);
    CHECK(err == VCX_ERR_INVALID_PARAM, "zero size not rejected");

    /* Too small buffer */
    err = vcx_decoder_decode(dec, dummy, 3, &out);
    CHECK(err == VCX_ERR_BITSTREAM, "small buffer not rejected");

    /* Invalid data (no start code) */
    uint8_t bad_data[16] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
                             0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
    err = vcx_decoder_decode(dec, bad_data, sizeof(bad_data), &out);
    CHECK(err == VCX_ERR_BITSTREAM, "invalid data not rejected");

    /* Close NULL decoder (should not crash) */
    vcx_decoder_close(NULL);

    printf("PASS\n");
    tests_passed++;

    vcx_decoder_close(dec);
}

/* ---- Test 6: Decode gradient frame and verify reasonable output ---- */

static void test_decode_gradient(void)
{
    printf("Test: decode gradient 64x64 frame... ");

    int w = 64, h = 64;
    vcx_frame *src_frame = vcx_frame_alloc(w, h, VCX_PIX_FMT_YUV420P);
    CHECK(src_frame != NULL, "source frame alloc failed");

    /* Fill with diagonal gradient */
    int x, y;
    for (y = 0; y < h; y++)
        for (x = 0; x < w; x++)
            src_frame->planes[0][y * src_frame->stride[0] + x] =
                (uint8_t)((x + y) & 0xFF);

    if (src_frame->planes[1])
        memset(src_frame->planes[1], 128, (size_t)(src_frame->stride[1] * (h / 2)));
    if (src_frame->planes[2])
        memset(src_frame->planes[2], 128, (size_t)(src_frame->stride[2] * (h / 2)));
    src_frame->pts = 0;

    /* Encode */
    vcx_packet pkt;
    vcx_error err = encode_one_frame(src_frame, w, h, &pkt);
    CHECK(err == VCX_OK, "encode failed");

    /* Decode */
    vcx_decoder *dec = vcx_decoder_open();
    CHECK(dec != NULL, "decoder open failed");

    vcx_frame *dec_frame = vcx_frame_alloc(w, h, VCX_PIX_FMT_YUV420P);
    CHECK(dec_frame != NULL, "decoded frame alloc failed");

    err = vcx_decoder_decode(dec, pkt.data, pkt.size, dec_frame);
    CHECK(err == VCX_OK, "decode failed");

    /* Verify output has varied pixel values (not flat) */
    int min_val = 255, max_val = 0;
    for (y = 0; y < h; y++) {
        for (x = 0; x < w; x++) {
            int val = dec_frame->planes[0][y * dec_frame->stride[0] + x];
            if (val < min_val) min_val = val;
            if (val > max_val) max_val = val;
        }
    }

    int range = max_val - min_val;
    printf("(range=%d) ", range);
    /* A gradient should produce varied output even after lossy compression */
    CHECK(range > 10, "decoded gradient has too little variation");

    printf("PASS\n");
    tests_passed++;

    free(pkt.data);
    vcx_frame_free(src_frame);
    vcx_frame_free(dec_frame);
    vcx_decoder_close(dec);
}

/* ---- Test 7: Decoder open/close lifecycle ---- */

static void test_decoder_lifecycle(void)
{
    printf("Test: decoder open/close lifecycle... ");

    /* Open and immediately close */
    vcx_decoder *dec = vcx_decoder_open();
    CHECK(dec != NULL, "decoder open failed");
    vcx_decoder_close(dec);

    /* Double close (first close, then close NULL - should be safe) */
    dec = vcx_decoder_open();
    CHECK(dec != NULL, "decoder open failed (2)");
    vcx_decoder_close(dec);
    vcx_decoder_close(NULL);

    printf("PASS\n");
    tests_passed++;
}

/* ---- Main ---- */

int main(void)
{
    printf("=== VideoCodex Decoder Tests (Phase 18) ===\n\n");

    test_roundtrip_solid();
    test_sps_pps_parsing();
    test_psnr_check();
    test_idr_frame_decode();
    test_error_handling();
    test_decode_gradient();
    test_decoder_lifecycle();

    printf("\n=== Results: %d passed, %d failed ===\n",
           tests_passed, tests_failed);

    return tests_failed > 0 ? 1 : 0;
}
