#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vcx.h"

static void print_usage(const char *prog)
{
    fprintf(stderr,
        "VideoCodex Encoder %s\n"
        "Usage: %s [options] -o <output.vcx>\n\n"
        "Options:\n"
        "  -i <file>    Input raw YUV420P file (omit for synthetic test pattern)\n"
        "  -o <file>    Output bitstream file\n"
        "  -w <int>     Width (default: 352)\n"
        "  -h <int>     Height (default: 288)\n"
        "  -q <int>     QP value (0-51, default: 32)\n"
        "  -f <int>     Number of frames to encode (default: 1)\n"
        "  --crf <int>  Quality (0-51, default 23)\n"
        "  --preset <s> ultrafast/fast/medium/slow/placebo\n"
        "  --help       Show this help\n"
        "\n"
        "If no input file is specified, a synthetic gradient test pattern is used.\n"
        "\n", vcx_version_string(), prog);
}

/**
 * Generate a synthetic gradient test pattern for a frame.
 * Creates a diagonal gradient across the Y plane.
 */
static void generate_gradient_frame(vcx_frame *frame, int width, int height,
                                     int frame_num)
{
    int x, y;

    /* Y plane: diagonal gradient shifted by frame number */
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            int val = (x + y + frame_num * 7) % 256;
            frame->planes[0][y * frame->stride[0] + x] = (uint8_t)val;
        }
    }

    /* U plane: horizontal gradient */
    if (frame->planes[1]) {
        int cw = width / 2;
        int ch = height / 2;
        for (y = 0; y < ch; y++) {
            for (x = 0; x < cw; x++) {
                frame->planes[1][y * frame->stride[1] + x] = 128;
            }
        }
    }

    /* V plane: neutral */
    if (frame->planes[2]) {
        int cw = width / 2;
        int ch = height / 2;
        for (y = 0; y < ch; y++) {
            for (x = 0; x < cw; x++) {
                frame->planes[2][y * frame->stride[2] + x] = 128;
            }
        }
    }
}

int main(int argc, char **argv)
{
    const char *input_file  = NULL;
    const char *output_file = NULL;
    int width = 352, height = 288, num_frames = 1;
    int qp_override = -1;

    vcx_encoder_params params;
    vcx_encoder_default_params(&params);

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-i") && i + 1 < argc)
            input_file = argv[++i];
        else if (!strcmp(argv[i], "-o") && i + 1 < argc)
            output_file = argv[++i];
        else if (!strcmp(argv[i], "-w") && i + 1 < argc)
            width = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-h") && i + 1 < argc)
            height = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-q") && i + 1 < argc)
            qp_override = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-f") && i + 1 < argc)
            num_frames = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--crf") && i + 1 < argc)
            params.crf = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--frames") && i + 1 < argc)
            num_frames = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--preset") && i + 1 < argc) {
            i++;
            if (!strcmp(argv[i], "ultrafast"))  params.preset = VCX_PRESET_ULTRAFAST;
            else if (!strcmp(argv[i], "fast"))   params.preset = VCX_PRESET_FAST;
            else if (!strcmp(argv[i], "medium")) params.preset = VCX_PRESET_MEDIUM;
            else if (!strcmp(argv[i], "slow"))   params.preset = VCX_PRESET_SLOW;
            else if (!strcmp(argv[i], "placebo"))params.preset = VCX_PRESET_PLACEBO;
        } else if (!strcmp(argv[i], "--help")) {
            print_usage(argv[0]);
            return 0;
        }
    }

    if (!output_file) {
        print_usage(argv[0]);
        return 1;
    }

    if (width <= 0 || height <= 0) {
        fprintf(stderr, "Error: invalid dimensions %dx%d\n", width, height);
        return 1;
    }

    if (num_frames <= 0) num_frames = 1;

    /* Apply QP override to CRF if specified */
    if (qp_override >= 0) {
        params.crf = qp_override;
    }

    params.width  = width;
    params.height = height;

    vcx_encoder *enc = vcx_encoder_open(&params);
    if (!enc) {
        fprintf(stderr, "Error: failed to open encoder\n");
        return 1;
    }

    FILE *fin = NULL;
    if (input_file) {
        fin = fopen(input_file, "rb");
        if (!fin) {
            fprintf(stderr, "Error: cannot open input file '%s'\n", input_file);
            vcx_encoder_close(enc);
            return 1;
        }
    }

    FILE *fout = fopen(output_file, "wb");
    if (!fout) {
        fprintf(stderr, "Error: cannot open output file '%s'\n", output_file);
        if (fin) fclose(fin);
        vcx_encoder_close(enc);
        return 1;
    }

    vcx_frame *frame = vcx_frame_alloc(width, height, params.pixel_format);
    if (!frame) {
        fprintf(stderr, "Error: cannot allocate frame\n");
        if (fin) fclose(fin);
        fclose(fout);
        vcx_encoder_close(enc);
        return 1;
    }

    size_t luma_size   = (size_t)width * height;
    size_t chroma_size = luma_size / 4;
    int frame_count = 0;
    size_t total_bytes = 0;

    fprintf(stderr, "VideoCodex Encoder %s\n", vcx_version_string());
    fprintf(stderr, "Encoding %dx%d, CRF %d, %d frame(s)\n",
            width, height, params.crf, num_frames);
    if (input_file)
        fprintf(stderr, "Input: %s\n", input_file);
    else
        fprintf(stderr, "Input: synthetic gradient pattern\n");
    fprintf(stderr, "Output: %s\n", output_file);

    while (frame_count < num_frames) {
        if (fin) {
            /* Read raw YUV420 frame from file */
            if (fread(frame->planes[0], 1, luma_size, fin) != luma_size)
                break;
            if (fread(frame->planes[1], 1, chroma_size, fin) != chroma_size)
                break;
            if (fread(frame->planes[2], 1, chroma_size, fin) != chroma_size)
                break;
        } else {
            /* Generate synthetic test pattern */
            generate_gradient_frame(frame, width, height, frame_count);
        }

        frame->pts = frame_count;

        vcx_packet pkt;
        vcx_error err = vcx_encoder_encode(enc, frame, &pkt);
        if (err != VCX_OK) {
            fprintf(stderr, "Encode error on frame %d: %s\n",
                    frame_count, vcx_error_string(err));
            break;
        }

        if (pkt.data && pkt.size > 0) {
            fwrite(pkt.data, 1, pkt.size, fout);
            total_bytes += pkt.size;
            fprintf(stderr, "  Frame %d: %zu bytes (%s)\n",
                    frame_count, pkt.size,
                    pkt.keyframe ? "IDR" : "TRAIL");
            free(pkt.data);
        }

        frame_count++;
    }

    fprintf(stderr, "\nEncoded %d frame(s), %zu total bytes\n",
            frame_count, total_bytes);

    vcx_frame_free(frame);
    if (fin) fclose(fin);
    fclose(fout);
    vcx_encoder_close(enc);

    return 0;
}
