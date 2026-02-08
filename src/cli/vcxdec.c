#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vcx.h"

static void print_usage(const char *prog)
{
    fprintf(stderr,
        "VideoCodex Decoder %s\n"
        "Usage: %s -i <input.vcx> -o <output.yuv>\n\n"
        "Options:\n"
        "  -i <file>    Input bitstream file (.vcx)\n"
        "  -o <file>    Output raw YUV420P file (.yuv)\n"
        "  --help       Show this help\n"
        "\n", vcx_version_string(), prog);
}

int main(int argc, char **argv)
{
    const char *input_file  = NULL;
    const char *output_file = NULL;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-i") && i + 1 < argc)
            input_file = argv[++i];
        else if (!strcmp(argv[i], "-o") && i + 1 < argc)
            output_file = argv[++i];
        else if (!strcmp(argv[i], "--help")) {
            print_usage(argv[0]);
            return 0;
        }
    }

    /* Fall back to positional args if flags not used */
    if (!input_file && !output_file && argc >= 3) {
        input_file  = argv[1];
        output_file = argv[2];
    }

    if (!input_file || !output_file) {
        print_usage(argv[0]);
        return 1;
    }

    /* Open and read input file */
    FILE *fin = fopen(input_file, "rb");
    if (!fin) {
        fprintf(stderr, "Error: cannot open input file '%s'\n", input_file);
        return 1;
    }

    fseek(fin, 0, SEEK_END);
    long fsize = ftell(fin);
    fseek(fin, 0, SEEK_SET);

    if (fsize <= 0) {
        fprintf(stderr, "Error: input file is empty\n");
        fclose(fin);
        return 1;
    }

    uint8_t *data = malloc((size_t)fsize);
    if (!data || fread(data, 1, (size_t)fsize, fin) != (size_t)fsize) {
        fprintf(stderr, "Error: cannot read input file\n");
        fclose(fin);
        free(data);
        return 1;
    }
    fclose(fin);

    fprintf(stderr, "VideoCodex Decoder %s\n", vcx_version_string());
    fprintf(stderr, "Input: %s (%ld bytes)\n", input_file, fsize);

    /* Open decoder */
    vcx_decoder *dec = vcx_decoder_open();
    if (!dec) {
        fprintf(stderr, "Error: failed to open decoder\n");
        free(data);
        return 1;
    }

    /* Allocate a generously sized output frame (will be resized by decoder) */
    /* We need to pre-allocate with a reasonable max size; the decoder will
     * fill in actual dimensions from the SPS. We'll use a large size and
     * the decoder will write only what it needs. */
    int max_w = 3840, max_h = 2160;
    vcx_frame *dec_frame = vcx_frame_alloc(max_w, max_h, VCX_PIX_FMT_YUV420P);
    if (!dec_frame) {
        fprintf(stderr, "Error: cannot allocate output frame\n");
        vcx_decoder_close(dec);
        free(data);
        return 1;
    }

    /* Decode the bitstream */
    vcx_error err = vcx_decoder_decode(dec, data, (size_t)fsize, dec_frame);
    if (err != VCX_OK) {
        fprintf(stderr, "Decode error: %s\n", vcx_error_string(err));
        vcx_frame_free(dec_frame);
        vcx_decoder_close(dec);
        free(data);
        return 1;
    }

    int out_w = dec_frame->width;
    int out_h = dec_frame->height;

    fprintf(stderr, "Decoded frame: %dx%d\n", out_w, out_h);

    /* Open output file */
    FILE *fout = fopen(output_file, "wb");
    if (!fout) {
        fprintf(stderr, "Error: cannot open output file '%s'\n", output_file);
        vcx_frame_free(dec_frame);
        vcx_decoder_close(dec);
        free(data);
        return 1;
    }

    /* Write Y plane */
    size_t y_bytes = 0;
    for (int y = 0; y < out_h; y++) {
        fwrite(dec_frame->planes[0] + y * dec_frame->stride[0],
               1, (size_t)out_w, fout);
        y_bytes += (size_t)out_w;
    }

    /* Write U plane (neutral 128 if not available from decoder) */
    int cw = out_w / 2;
    int ch = out_h / 2;
    size_t uv_bytes = 0;

    if (dec_frame->planes[1]) {
        for (int y = 0; y < ch; y++) {
            fwrite(dec_frame->planes[1] + y * dec_frame->stride[1],
                   1, (size_t)cw, fout);
            uv_bytes += (size_t)cw;
        }
    } else {
        uint8_t *neutral_row = malloc((size_t)cw);
        if (neutral_row) {
            memset(neutral_row, 128, (size_t)cw);
            for (int y = 0; y < ch; y++) {
                fwrite(neutral_row, 1, (size_t)cw, fout);
                uv_bytes += (size_t)cw;
            }
            free(neutral_row);
        }
    }

    /* Write V plane */
    if (dec_frame->planes[2]) {
        for (int y = 0; y < ch; y++) {
            fwrite(dec_frame->planes[2] + y * dec_frame->stride[2],
                   1, (size_t)cw, fout);
            uv_bytes += (size_t)cw;
        }
    } else {
        uint8_t *neutral_row = malloc((size_t)cw);
        if (neutral_row) {
            memset(neutral_row, 128, (size_t)cw);
            for (int y = 0; y < ch; y++) {
                fwrite(neutral_row, 1, (size_t)cw, fout);
                uv_bytes += (size_t)cw;
            }
            free(neutral_row);
        }
    }

    size_t total_out = y_bytes + uv_bytes;
    fprintf(stderr, "Output: %s (%zu bytes, YUV420P)\n", output_file, total_out);

    fclose(fout);
    vcx_frame_free(dec_frame);
    vcx_decoder_close(dec);
    free(data);

    return 0;
}
