#include "vcx_internal.h"

static int pixel_size(vcx_pixel_format fmt)
{
    switch (fmt) {
    case VCX_PIX_FMT_YUV420P:
    case VCX_PIX_FMT_YUV444P:
        return 1;
    case VCX_PIX_FMT_YUV420P10:
    case VCX_PIX_FMT_YUV420P12:
    case VCX_PIX_FMT_YUV444P10:
        return 2;
    default:
        return 1;
    }
}

static int chroma_subsample(vcx_pixel_format fmt)
{
    switch (fmt) {
    case VCX_PIX_FMT_YUV420P:
    case VCX_PIX_FMT_YUV420P10:
    case VCX_PIX_FMT_YUV420P12:
        return 1; /* halved in both dimensions */
    case VCX_PIX_FMT_YUV444P:
    case VCX_PIX_FMT_YUV444P10:
        return 0; /* no subsampling */
    default:
        return 1;
    }
}

vcx_frame *vcx_frame_alloc(int width, int height, vcx_pixel_format format)
{
    if (width <= 0 || height <= 0)
        return NULL;

    vcx_frame *f = vcx_calloc(1, sizeof(*f));
    if (!f)
        return NULL;

    int ps = pixel_size(format);
    int ss = chroma_subsample(format);
    int cw = ss ? width / 2 : width;
    int ch = ss ? height / 2 : height;

    /* Align strides to 64 bytes for SIMD */
    f->stride[0] = (width * ps + 63) & ~63;
    f->stride[1] = (cw * ps + 63) & ~63;
    f->stride[2] = (cw * ps + 63) & ~63;

    size_t luma_size   = (size_t)f->stride[0] * height;
    size_t chroma_size = (size_t)f->stride[1] * ch;

    f->planes[0] = vcx_malloc(luma_size);
    f->planes[1] = vcx_malloc(chroma_size);
    f->planes[2] = vcx_malloc(chroma_size);

    if (!f->planes[0] || !f->planes[1] || !f->planes[2]) {
        vcx_frame_free(f);
        return NULL;
    }

    f->width     = width;
    f->height    = height;
    f->format    = format;
    f->bit_depth = (format == VCX_PIX_FMT_YUV420P12) ? 12 :
                   (format == VCX_PIX_FMT_YUV420P10 ||
                    format == VCX_PIX_FMT_YUV444P10) ? 10 : 8;
    f->pts       = 0;

    return f;
}

void vcx_frame_free(vcx_frame *frame)
{
    if (!frame)
        return;
    vcx_free(frame->planes[0]);
    vcx_free(frame->planes[1]);
    vcx_free(frame->planes[2]);
    vcx_free(frame->planes[3]);
    vcx_free(frame);
}
