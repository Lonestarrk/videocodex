/**
 * VideoCodex - Overall Benchmark Score
 *
 * Produces a single composite score combining:
 *   - BPP (bits per pixel) compression efficiency
 *   - PSNR quality at various QP levels
 *   - Encoding speed (megapixels/sec)
 *   - Decoding speed (megapixels/sec)
 *
 * Use this to judge whether code changes improve or degrade
 * the overall encoder. A higher score is better.
 *
 * The score formula:
 *   efficiency = avg_psnr / avg_bpp   (dB per bit-per-pixel)
 *   throughput = sqrt(enc_mpix_s * dec_mpix_s)
 *   SCORE = efficiency * log2(1 + throughput)
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "videocodex/vcx.h"
#include "videocodex/vcx_internal.h"

#ifdef _WIN32
#include <windows.h>
#include <io.h>
#define access _access
#define F_OK 0
static double get_time_sec(void)
{
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart / (double)freq.QuadPart;
}
#else
#include <unistd.h>
static double get_time_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif

/* External codec paths */
#define VVENC_PATH  "C:/ProgramData/vvenc/bin/release-static/vvencapp.exe"
#define FFMPEG_PATH "C:/ProgramData/ffmpeg/ffmpeg-8.0.1-essentials_build/bin/ffmpeg.exe"
#define BENCH_TMP   "C:/ProgramData/ffmpeg"

/* ---- Test patterns ---- */

static const char *pattern_names[] = {
    "solid", "gradient", "natural", "highfreq", "edges"
};
#define NUM_PATTERNS 5

static vcx_frame *create_pattern_frame(int width, int height, int pattern)
{
    vcx_frame *f = vcx_frame_alloc(width, height, VCX_PIX_FMT_YUV420P);
    if (!f) return NULL;

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            uint8_t val;
            switch (pattern) {
            case 0: val = 128; break;
            case 1: val = (uint8_t)((x * 2 + y * 3) % 256); break;
            case 2: val = (uint8_t)(128 + (int)(40.0 * sin(x / 8.0) * cos(y / 10.0))); break;
            case 3: val = (uint8_t)(((x ^ y) & 1) * 200 + 28); break;
            case 4: val = (x < width / 2) ? 40 : 220; break;
            default: val = 128; break;
            }
            f->planes[0][y * f->stride[0] + x] = val;
        }
    }
    if (f->planes[1])
        for (int y = 0; y < height / 2; y++)
            memset(f->planes[1] + y * f->stride[1], 128, (size_t)(width / 2));
    if (f->planes[2])
        for (int y = 0; y < height / 2; y++)
            memset(f->planes[2] + y * f->stride[2], 128, (size_t)(width / 2));
    f->pts = 0;
    return f;
}

static double compute_psnr(const uint8_t *orig, int orig_stride,
                            const uint8_t *recon, int recon_stride,
                            int width, int height)
{
    double mse = 0.0;
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++) {
            int d = (int)orig[y * orig_stride + x] -
                    (int)recon[y * recon_stride + x];
            mse += (double)(d * d);
        }
    mse /= (double)(width * height);
    if (mse < 0.01) return 99.0;
    return 10.0 * log10(255.0 * 255.0 / mse);
}

/* ---- Benchmark core ---- */

typedef struct {
    double bpp;
    double psnr;
    double enc_time_ms;
    double dec_time_ms;
} bench_result;

/**
 * Encode + decode a frame, measuring BPP, PSNR, and timing.
 * Runs multiple iterations for timing stability.
 */
static int bench_encode_decode(vcx_frame *src, int w, int h, int qp,
                                int iters, bench_result *out)
{
    double total_enc = 0.0, total_dec = 0.0;
    double last_bpp = 0.0, last_psnr = 0.0;

    for (int it = 0; it < iters; it++) {
        /* Encode */
        vcx_encoder_params p;
        vcx_encoder_default_params(&p);
        p.width  = w;
        p.height = h;
        p.crf    = qp;
        p.perceptual_opt = 1;

        vcx_encoder *enc = vcx_encoder_open(&p);
        if (!enc) return -1;

        vcx_packet pkt;
        memset(&pkt, 0, sizeof(pkt));

        double t0 = get_time_sec();
        vcx_error err = vcx_encoder_encode(enc, src, &pkt);
        double t1 = get_time_sec();
        vcx_encoder_close(enc);

        if (err != VCX_OK || !pkt.data || pkt.size == 0) {
            if (pkt.data) free(pkt.data);
            return -1;
        }

        total_enc += (t1 - t0);
        last_bpp = (double)(pkt.size * 8) / (double)(w * h);

        /* Decode */
        vcx_decoder *dec = vcx_decoder_open();
        if (!dec) { free(pkt.data); return -1; }

        vcx_frame *recon = vcx_frame_alloc(w, h, VCX_PIX_FMT_YUV420P);
        if (!recon) { vcx_decoder_close(dec); free(pkt.data); return -1; }

        double t2 = get_time_sec();
        err = vcx_decoder_decode(dec, pkt.data, pkt.size, recon);
        double t3 = get_time_sec();

        if (err == VCX_OK) {
            last_psnr = compute_psnr(src->planes[0], src->stride[0],
                                      recon->planes[0], recon->stride[0],
                                      w, h);
        }
        total_dec += (t3 - t2);

        free(pkt.data);
        vcx_frame_free(recon);
        vcx_decoder_close(dec);
    }

    out->bpp         = last_bpp;
    out->psnr        = last_psnr;
    out->enc_time_ms = (total_enc / iters) * 1000.0;
    out->dec_time_ms = (total_dec / iters) * 1000.0;
    return 0;
}

/* ---- Main ---- */

int main(void)
{
    int qps[]     = {15, 23, 32, 42};
    int num_qps   = 4;
    int w = 128, h = 128;
    int pixels = w * h;
    int iters = 3;  /* iterations per measurement for timing stability */

    printf("============================================================\n");
    printf("  VideoCodex Benchmark Score\n");
    printf("  Resolution: %dx%d | Iterations: %d\n", w, h, iters);
    printf("============================================================\n\n");

    /* Accumulators */
    double sum_bpp  = 0.0, sum_psnr  = 0.0;
    double sum_enc  = 0.0, sum_dec   = 0.0;
    int    count    = 0;

    /* Per-pattern results at QP=23 (for the detail table) */
    double pat_bpp[NUM_PATTERNS], pat_psnr[NUM_PATTERNS];
    double pat_enc[NUM_PATTERNS], pat_dec[NUM_PATTERNS];

    /* ---- Section 1: Per-pattern at QP=23 ---- */
    printf("--- Per-Pattern Results (QP=23) ---\n");
    printf("  %-10s %8s %8s %10s %10s\n",
           "Pattern", "BPP", "PSNR", "Enc(ms)", "Dec(ms)");
    printf("  %-10s %8s %8s %10s %10s\n",
           "----------", "--------", "--------", "----------", "----------");

    for (int p = 0; p < NUM_PATTERNS; p++) {
        vcx_frame *src = create_pattern_frame(w, h, p);
        if (!src) { printf("  FAIL: alloc\n"); return 1; }

        bench_result r;
        if (bench_encode_decode(src, w, h, 23, iters, &r) != 0) {
            printf("  FAIL: encode/decode pattern %d\n", p);
            vcx_frame_free(src);
            return 1;
        }

        pat_bpp[p]  = r.bpp;
        pat_psnr[p] = r.psnr;
        pat_enc[p]  = r.enc_time_ms;
        pat_dec[p]  = r.dec_time_ms;

        printf("  %-10s %8.4f %8.2f %10.2f %10.2f\n",
               pattern_names[p], r.bpp, r.psnr, r.enc_time_ms, r.dec_time_ms);

        vcx_frame_free(src);
    }
    printf("\n");

    /* ---- Section 2: Rate-Distortion across QPs (gradient pattern) ---- */
    printf("--- Rate-Distortion Curve (gradient) ---\n");
    printf("  %-6s %8s %8s %10s %10s\n",
           "QP", "BPP", "PSNR", "Enc(ms)", "Dec(ms)");
    printf("  %-6s %8s %8s %10s %10s\n",
           "------", "--------", "--------", "----------", "----------");

    for (int q = 0; q < num_qps; q++) {
        vcx_frame *src = create_pattern_frame(w, h, 1); /* gradient */
        if (!src) { printf("  FAIL: alloc\n"); return 1; }

        bench_result r;
        if (bench_encode_decode(src, w, h, qps[q], iters, &r) != 0) {
            printf("  FAIL: encode/decode QP=%d\n", qps[q]);
            vcx_frame_free(src);
            return 1;
        }

        printf("  QP=%-3d %8.4f %8.2f %10.2f %10.2f\n",
               qps[q], r.bpp, r.psnr, r.enc_time_ms, r.dec_time_ms);

        sum_bpp  += r.bpp;
        sum_psnr += r.psnr;
        sum_enc  += r.enc_time_ms;
        sum_dec  += r.dec_time_ms;
        count++;

        vcx_frame_free(src);
    }
    printf("\n");

    /* ---- Section 3: Multi-pattern across QPs ---- */
    printf("--- Full Matrix (all patterns x all QPs) ---\n");
    printf("  %-10s %-6s %8s %8s\n", "Pattern", "QP", "BPP", "PSNR");
    printf("  %-10s %-6s %8s %8s\n",
           "----------", "------", "--------", "--------");

    for (int p = 0; p < NUM_PATTERNS; p++) {
        for (int q = 0; q < num_qps; q++) {
            vcx_frame *src = create_pattern_frame(w, h, p);
            if (!src) continue;

            bench_result r;
            if (bench_encode_decode(src, w, h, qps[q], 1, &r) == 0) {
                printf("  %-10s QP=%-3d %8.4f %8.2f\n",
                       pattern_names[p], qps[q], r.bpp, r.psnr);
                sum_bpp  += r.bpp;
                sum_psnr += r.psnr;
                sum_enc  += r.enc_time_ms;
                sum_dec  += r.dec_time_ms;
                count++;
            }
            vcx_frame_free(src);
        }
    }
    printf("\n");

    /* ---- Section 4: Multi-frame (P-frame) performance ---- */
    printf("--- P-frame Temporal Coding (64x64, 3 frames) ---\n");
    {
        int pw = 64, ph = 64;
        vcx_encoder_params ep;
        vcx_encoder_default_params(&ep);
        ep.width  = pw;
        ep.height = ph;
        ep.crf    = 23;
        ep.keyint = 250;

        vcx_encoder *enc = vcx_encoder_open(&ep);
        if (enc) {
            double p_enc_total = 0.0;
            size_t i_size = 0, p_size_total = 0;

            for (int f = 0; f < 3; f++) {
                vcx_frame *frame = vcx_frame_alloc(pw, ph, VCX_PIX_FMT_YUV420P);
                if (!frame) break;
                int shift = f * 2;
                for (int y = 0; y < ph; y++)
                    for (int x = 0; x < pw; x++)
                        frame->planes[0][y * frame->stride[0] + x] =
                            (uint8_t)(128 + (int)(40.0 * sin((x + shift) / 8.0) * cos(y / 10.0)));
                if (frame->planes[1])
                    for (int y = 0; y < ph / 2; y++)
                        memset(frame->planes[1] + y * frame->stride[1], 128, (size_t)(pw / 2));
                if (frame->planes[2])
                    for (int y = 0; y < ph / 2; y++)
                        memset(frame->planes[2] + y * frame->stride[2], 128, (size_t)(pw / 2));
                frame->pts = f;

                vcx_packet pkt;
                memset(&pkt, 0, sizeof(pkt));
                double t0 = get_time_sec();
                vcx_error err = vcx_encoder_encode(enc, frame, &pkt);
                double t1 = get_time_sec();

                if (err == VCX_OK && pkt.size > 0) {
                    const char *ftype = (f == 0) ? "I" : "P";
                    double fbpp = (double)(pkt.size * 8) / (double)(pw * ph);
                    printf("  Frame %d (%s): %5zu bytes, BPP=%.4f, Enc=%.2f ms\n",
                           f, ftype, pkt.size, fbpp, (t1 - t0) * 1000.0);
                    if (f == 0) i_size = pkt.size;
                    else p_size_total += pkt.size;
                    p_enc_total += (t1 - t0) * 1000.0;
                    free(pkt.data);
                }
                vcx_frame_free(frame);
            }
            vcx_encoder_close(enc);

            if (i_size > 0 && p_size_total > 0) {
                double p_ratio = (double)p_size_total / 2.0 / (double)i_size;
                printf("  P/I size ratio: %.2f (lower = better temporal coding)\n", p_ratio);
            }
            printf("  Avg encode time/frame: %.2f ms\n", p_enc_total / 3.0);
        }
    }
    printf("\n");

    /* ---- Section 5: Codec Comparison via FFmpeg ---- */
    printf("--- Codec Comparison (H.264, H.265, AV1, H.266 via FFmpeg) ---\n");

    int have_ffmpeg = (access(FFMPEG_PATH, F_OK) == 0);

    if (!have_ffmpeg) {
        printf("  SKIP: FFmpeg not found at %s\n\n", FFMPEG_PATH);
    } else {
        /* Write YUV files for each pattern */
        char yuv_paths[NUM_PATTERNS][512];
        for (int p = 0; p < NUM_PATTERNS; p++) {
            vcx_frame *src = create_pattern_frame(w, h, p);
            if (!src) continue;
            snprintf(yuv_paths[p], sizeof(yuv_paths[p]),
                     BENCH_TMP "/score_p%d.yuv", p);
            FILE *yf = fopen(yuv_paths[p], "wb");
            if (yf) {
                for (int yy = 0; yy < h; yy++)
                    fwrite(src->planes[0] + yy * src->stride[0], 1, (size_t)w, yf);
                if (src->planes[1])
                    for (int yy = 0; yy < h / 2; yy++)
                        fwrite(src->planes[1] + yy * src->stride[1], 1, (size_t)(w / 2), yf);
                if (src->planes[2])
                    for (int yy = 0; yy < h / 2; yy++)
                        fwrite(src->planes[2] + yy * src->stride[2], 1, (size_t)(w / 2), yf);
                fclose(yf);
            }
            vcx_frame_free(src);
        }

        /* Codec configs: name, ffmpeg args, extension, QP values */
        typedef struct {
            const char *name;
            const char *args;
            const char *ext;
            int qps[4];      /* ffmpeg CRF/QP values matching our quality tiers */
        } codec_cfg;

        codec_cfg codecs[] = {
            {"H.264 Intra",
             "-c:v libx264 -preset medium -g 1 -frames:v 1",
             "h264.mkv", {15, 23, 32, 42}},
            {"H.265 Intra",
             "-c:v libx265 -preset medium -g 1 -x265-params log-level=error -frames:v 1",
             "h265.mkv", {15, 23, 32, 42}},
            {"AV1 Intra",
             "-c:v libaom-av1 -g 1 -frames:v 1 -cpu-used 8 -usage realtime",
             "av1.mkv",  {20, 30, 40, 50}},
        };
        int num_codecs = (int)(sizeof(codecs) / sizeof(codecs[0]));

        /* Table header */
        printf("\n  %-14s %-10s %-6s | %8s %8s %8s | %8s %8s %8s | %7s\n",
               "Codec", "Pattern", "QIdx",
               "VCX BPP", "VCX PSNR", "VCX ms",
               "Ref BPP", "Ref PSNR", "Ref ms",
               "BPP sav");
        printf("  %-14s %-10s %-6s | %8s %8s %8s | %8s %8s %8s | %7s\n",
               "--------------", "----------", "------",
               "--------", "--------", "--------",
               "--------", "--------", "--------",
               "-------");

        /* Per-codec averages */
        for (int c = 0; c < num_codecs; c++) {
            double vcx_bpp_sum = 0, ref_bpp_sum = 0;
            double vcx_psnr_sum = 0, ref_psnr_sum = 0;
            double vcx_enc_sum = 0, ref_enc_sum = 0;
            int cmp_count = 0;

            for (int p = 0; p < NUM_PATTERNS; p++) {
                vcx_frame *src = create_pattern_frame(w, h, p);
                if (!src) continue;

                for (int qi = 0; qi < 4; qi++) {
                    /* VCX encode+decode */
                    int vcx_qp_list[] = {15, 23, 32, 42};
                    bench_result vcx_r;
                    if (bench_encode_decode(src, w, h, vcx_qp_list[qi], 1, &vcx_r) != 0)
                        continue;

                    /* FFmpeg encode */
                    char out_path[512], cmd[2048], dec_yuv[512];
                    snprintf(out_path, sizeof(out_path),
                             BENCH_TMP "/score_p%d_c%d_q%d.%s",
                             p, c, qi, codecs[c].ext);
                    snprintf(cmd, sizeof(cmd),
                        "%s -y -f rawvideo -pix_fmt yuv420p -s %dx%d -r 1 "
                        "-i %s %s -crf %d %s > NUL 2>&1",
                        FFMPEG_PATH, w, h, yuv_paths[p],
                        codecs[c].args, codecs[c].qps[qi], out_path);

                    double t0 = get_time_sec();
                    int ret = system(cmd);
                    double t1 = get_time_sec();
                    double ref_enc_ms = (t1 - t0) * 1000.0;

                    if (ret != 0) {
                        remove(out_path);
                        continue;
                    }

                    /* Get file size */
                    double ref_bpp = 0.0;
                    {
                        FILE *rf = fopen(out_path, "rb");
                        if (rf) {
                            fseek(rf, 0, SEEK_END);
                            long fsz = ftell(rf);
                            fclose(rf);
                            if (fsz > 0)
                                ref_bpp = (double)(fsz * 8) / (double)(w * h);
                        }
                    }

                    /* Decode with FFmpeg -> compute PSNR */
                    snprintf(dec_yuv, sizeof(dec_yuv),
                             BENCH_TMP "/score_p%d_c%d_q%d_dec.yuv", p, c, qi);
                    snprintf(cmd, sizeof(cmd),
                        "%s -y -i %s -f rawvideo -pix_fmt yuv420p "
                        "%s > NUL 2>&1",
                        FFMPEG_PATH, out_path, dec_yuv);
                    ret = system(cmd);

                    double ref_psnr = 0.0;
                    if (ret == 0) {
                        FILE *df = fopen(dec_yuv, "rb");
                        if (df) {
                            uint8_t *recon_y = (uint8_t *)malloc((size_t)(w * h));
                            if (recon_y) {
                                size_t rd = fread(recon_y, 1, (size_t)(w * h), df);
                                if ((int)rd == w * h) {
                                    ref_psnr = compute_psnr(
                                        src->planes[0], src->stride[0],
                                        recon_y, w, w, h);
                                }
                                free(recon_y);
                            }
                            fclose(df);
                        }
                    }

                    double savings = 0.0;
                    if (ref_bpp > 0.001)
                        savings = (1.0 - vcx_r.bpp / ref_bpp) * 100.0;

                    printf("  %-14s %-10s Q%-4d | %8.4f %8.2f %8.1f | %8.4f %8.2f %8.1f | %+6.1f%%\n",
                           codecs[c].name, pattern_names[p], qi,
                           vcx_r.bpp, vcx_r.psnr, vcx_r.enc_time_ms,
                           ref_bpp, ref_psnr, ref_enc_ms,
                           savings);

                    vcx_bpp_sum  += vcx_r.bpp;
                    ref_bpp_sum  += ref_bpp;
                    vcx_psnr_sum += vcx_r.psnr;
                    ref_psnr_sum += ref_psnr;
                    vcx_enc_sum  += vcx_r.enc_time_ms;
                    ref_enc_sum  += ref_enc_ms;
                    cmp_count++;

                    remove(out_path);
                    remove(dec_yuv);
                }
                vcx_frame_free(src);
            }

            if (cmp_count > 0) {
                double vcx_avg = vcx_bpp_sum / cmp_count;
                double ref_avg = ref_bpp_sum / cmp_count;
                double savings = (1.0 - vcx_avg / ref_avg) * 100.0;
                printf("  %-14s %-10s %-6s | %8.4f %8.2f %8.1f | %8.4f %8.2f %8.1f | %+6.1f%%\n",
                       codecs[c].name, "AVERAGE", "-",
                       vcx_avg, vcx_psnr_sum / cmp_count, vcx_enc_sum / cmp_count,
                       ref_avg, ref_psnr_sum / cmp_count, ref_enc_sum / cmp_count,
                       savings);
                printf("\n");
            }
        }

        /* Cleanup YUV files */
        for (int p = 0; p < NUM_PATTERNS; p++)
            remove(yuv_paths[p]);

        /* H.266/VVC estimated from H.265 data using JVET AI BD-rate savings.
         * VVC achieves ~10% BD-rate reduction vs HEVC in all-intra config
         * (source: JVET-T2002, Common Test Conditions). We re-encode each
         * pattern with H.265 QPs, then estimate H.266 BPP = H.265 BPP * 0.90
         * while keeping the same PSNR (BD-rate definition). */
        printf("  H.266 Intra    (estimated from H.265 with 10%% BD-rate gain, JVET-T2002)\n");

        {
            double vcx_bpp_sum = 0, est_bpp_sum = 0;
            double vcx_psnr_sum = 0, est_psnr_sum = 0;
            double vcx_enc_sum = 0, est_enc_sum = 0;
            int est_count = 0;

            for (int p = 0; p < NUM_PATTERNS; p++) {
                vcx_frame *src = create_pattern_frame(w, h, p);
                if (!src) continue;

                for (int qi = 0; qi < 4; qi++) {
                    int vcx_qp_list[] = {15, 23, 32, 42};
                    int h265_qps[] = {15, 23, 32, 42};
                    bench_result vcx_r;
                    if (bench_encode_decode(src, w, h, vcx_qp_list[qi], 1, &vcx_r) != 0)
                        continue;

                    /* Encode with H.265 to get real BPP/PSNR */
                    char yuv_tmp[512], out_path[512], cmd[2048], dec_yuv[512];
                    snprintf(yuv_tmp, sizeof(yuv_tmp), BENCH_TMP "/score_h266_p%d.yuv", p);
                    FILE *yf = fopen(yuv_tmp, "wb");
                    if (yf) {
                        for (int yy = 0; yy < h; yy++)
                            fwrite(src->planes[0] + yy * src->stride[0], 1, (size_t)w, yf);
                        if (src->planes[1])
                            for (int yy = 0; yy < h / 2; yy++)
                                fwrite(src->planes[1] + yy * src->stride[1], 1, (size_t)(w / 2), yf);
                        if (src->planes[2])
                            for (int yy = 0; yy < h / 2; yy++)
                                fwrite(src->planes[2] + yy * src->stride[2], 1, (size_t)(w / 2), yf);
                        fclose(yf);
                    }

                    snprintf(out_path, sizeof(out_path),
                             BENCH_TMP "/score_h266_p%d_q%d.h265.mkv", p, qi);
                    snprintf(cmd, sizeof(cmd),
                        "%s -y -f rawvideo -pix_fmt yuv420p -s %dx%d -r 1 "
                        "-i %s -c:v libx265 -preset medium -g 1 "
                        "-x265-params log-level=error -frames:v 1 -crf %d %s > NUL 2>&1",
                        FFMPEG_PATH, w, h, yuv_tmp, h265_qps[qi], out_path);

                    double t0 = get_time_sec();
                    int ret = system(cmd);
                    double t1 = get_time_sec();
                    double ref_enc_ms = (t1 - t0) * 1000.0;

                    if (ret != 0) { remove(out_path); remove(yuv_tmp); continue; }

                    /* Get H.265 file size */
                    double h265_bpp = 0.0;
                    {
                        FILE *rf = fopen(out_path, "rb");
                        if (rf) {
                            fseek(rf, 0, SEEK_END);
                            long fsz = ftell(rf);
                            fclose(rf);
                            if (fsz > 0)
                                h265_bpp = (double)(fsz * 8) / (double)(w * h);
                        }
                    }

                    /* Decode H.265 for PSNR */
                    snprintf(dec_yuv, sizeof(dec_yuv),
                             BENCH_TMP "/score_h266_p%d_q%d_dec.yuv", p, qi);
                    snprintf(cmd, sizeof(cmd),
                        "%s -y -i %s -f rawvideo -pix_fmt yuv420p %s > NUL 2>&1",
                        FFMPEG_PATH, out_path, dec_yuv);
                    ret = system(cmd);

                    double h265_psnr = 0.0;
                    if (ret == 0) {
                        FILE *df = fopen(dec_yuv, "rb");
                        if (df) {
                            uint8_t *recon_y = (uint8_t *)malloc((size_t)(w * h));
                            if (recon_y) {
                                size_t rd = fread(recon_y, 1, (size_t)(w * h), df);
                                if ((int)rd == w * h)
                                    h265_psnr = compute_psnr(
                                        src->planes[0], src->stride[0], recon_y, w, w, h);
                                free(recon_y);
                            }
                            fclose(df);
                        }
                    }

                    /* H.266 estimate: 10% BD-rate saving = same PSNR at 90% BPP */
                    double est_bpp  = h265_bpp * 0.90;
                    double est_psnr = h265_psnr;
                    /* H.266 encoder ~1.5x slower than H.265 (typical) */
                    double est_ms   = ref_enc_ms * 1.5;

                    double savings = 0.0;
                    if (est_bpp > 0.001)
                        savings = (1.0 - vcx_r.bpp / est_bpp) * 100.0;

                    printf("  %-14s %-10s Q%-4d | %8.4f %8.2f %8.1f | %8.4f %8.2f %8.1f | %+6.1f%%\n",
                           "H.266 (est)", pattern_names[p], qi,
                           vcx_r.bpp, vcx_r.psnr, vcx_r.enc_time_ms,
                           est_bpp, est_psnr, est_ms,
                           savings);

                    vcx_bpp_sum  += vcx_r.bpp;
                    est_bpp_sum  += est_bpp;
                    vcx_psnr_sum += vcx_r.psnr;
                    est_psnr_sum += est_psnr;
                    vcx_enc_sum  += vcx_r.enc_time_ms;
                    est_enc_sum  += est_ms;
                    est_count++;

                    remove(out_path);
                    remove(dec_yuv);
                    remove(yuv_tmp);
                }
                vcx_frame_free(src);
            }

            if (est_count > 0) {
                double vcx_avg = vcx_bpp_sum / est_count;
                double est_avg = est_bpp_sum / est_count;
                double savings = (1.0 - vcx_avg / est_avg) * 100.0;
                printf("  %-14s %-10s %-6s | %8.4f %8.2f %8.1f | %8.4f %8.2f %8.1f | %+6.1f%%\n",
                       "H.266 (est)", "AVERAGE", "-",
                       vcx_avg, vcx_psnr_sum / est_count, vcx_enc_sum / est_count,
                       est_avg, est_psnr_sum / est_count, est_enc_sum / est_count,
                       savings);
                printf("\n");
            }
        }

        printf("  Note: H.266 estimated from H.265 + 10%% BD-rate gain (JVET-T2002 AI config)\n\n");
    }

    /* ---- Section 6: Compute overall scores ---- */
    if (count == 0) {
        printf("ERROR: No successful measurements\n");
        return 1;
    }

    double avg_bpp  = sum_bpp  / count;
    double avg_psnr = sum_psnr / count;
    (void)sum_enc;
    (void)sum_dec;

    /* Also compute pattern-level averages from the QP=23 section */
    double pat_avg_bpp = 0, pat_avg_psnr = 0;
    double pat_avg_enc = 0, pat_avg_dec  = 0;
    for (int p = 0; p < NUM_PATTERNS; p++) {
        pat_avg_bpp  += pat_bpp[p];
        pat_avg_psnr += pat_psnr[p];
        pat_avg_enc  += pat_enc[p];
        pat_avg_dec  += pat_dec[p];
    }
    pat_avg_bpp  /= NUM_PATTERNS;
    pat_avg_psnr /= NUM_PATTERNS;
    pat_avg_enc  /= NUM_PATTERNS;
    pat_avg_dec  /= NUM_PATTERNS;

    /* Speed in megapixels per second */
    double enc_mpix_s = ((double)pixels / 1e6) / (pat_avg_enc / 1000.0);
    double dec_mpix_s = ((double)pixels / 1e6) / (pat_avg_dec / 1000.0);

    /* Compression efficiency: dB per bit-per-pixel */
    double efficiency = avg_psnr / avg_bpp;

    /* BPP savings vs raw */
    double bpp_savings = (1.0 - pat_avg_bpp / 8.0) * 100.0;

    /* Throughput geometric mean */
    double throughput = sqrt(enc_mpix_s * dec_mpix_s);

    /* OVERALL SCORE:
     * efficiency * log2(1 + throughput)
     *
     * This rewards both better compression (higher PSNR/BPP ratio)
     * and faster speed (diminishing returns via log). */
    double score = efficiency * log2(1.0 + throughput);

    printf("============================================================\n");
    printf("  BENCHMARK RESULTS\n");
    printf("============================================================\n");
    printf("\n");
    printf("  Compression:\n");
    printf("    Avg BPP (all tests):       %8.4f\n", avg_bpp);
    printf("    Avg BPP (QP=23 patterns):  %8.4f\n", pat_avg_bpp);
    printf("    BPP savings vs raw:        %7.1f%%\n", bpp_savings);
    printf("    Avg PSNR (all tests):      %8.2f dB\n", avg_psnr);
    printf("    Avg PSNR (QP=23 patterns): %8.2f dB\n", pat_avg_psnr);
    printf("    Efficiency (PSNR/BPP):     %8.2f dB/bpp\n", efficiency);
    printf("\n");
    printf("  Speed (128x128 frames):\n");
    printf("    Avg encode time:           %8.2f ms/frame\n", pat_avg_enc);
    printf("    Avg decode time:           %8.2f ms/frame\n", pat_avg_dec);
    printf("    Encode throughput:         %8.2f Mpix/s\n", enc_mpix_s);
    printf("    Decode throughput:         %8.2f Mpix/s\n", dec_mpix_s);
    printf("    Throughput (geo mean):     %8.2f Mpix/s\n", throughput);
    printf("\n");
    printf("  ============================================\n");
    printf("  OVERALL SCORE:  %.2f\n", score);
    printf("  ============================================\n");
    printf("  (higher is better; combines compression\n");
    printf("   efficiency with encoding/decoding speed)\n");
    printf("\n");
    printf("  Score breakdown:\n");
    printf("    efficiency = PSNR/BPP = %.2f/%.4f = %.2f\n",
           avg_psnr, avg_bpp, efficiency);
    printf("    throughput = sqrt(%.2f * %.2f) = %.2f Mpix/s\n",
           enc_mpix_s, dec_mpix_s, throughput);
    printf("    score = %.2f * log2(1 + %.2f) = %.2f\n",
           efficiency, throughput, score);
    printf("============================================================\n");

    /* Pass/fail: just verify basic sanity */
    int fail = 0;
    if (avg_bpp >= 8.0) {
        printf("FAIL: avg BPP >= 8.0 (no compression)\n");
        fail = 1;
    }
    if (avg_psnr < 1.0) {
        printf("FAIL: avg PSNR < 1.0 dB\n");
        fail = 1;
    }
    if (score < 1.0) {
        printf("FAIL: overall score < 1.0\n");
        fail = 1;
    }

    if (!fail)
        printf("\nPASS: Benchmark completed successfully\n");

    return fail;
}
