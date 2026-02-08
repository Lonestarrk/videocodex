#include <stdio.h>
#include <assert.h>
#include "vcx.h"

int main(void)
{
    printf("Test: frame allocation... ");

    vcx_frame *f = vcx_frame_alloc(1920, 1080, VCX_PIX_FMT_YUV420P);
    assert(f != NULL);
    assert(f->width == 1920);
    assert(f->height == 1080);
    assert(f->bit_depth == 8);
    assert(f->planes[0] != NULL);
    assert(f->planes[1] != NULL);
    assert(f->planes[2] != NULL);
    assert(f->stride[0] >= 1920);
    assert(f->stride[1] >= 960);
    vcx_frame_free(f);

    printf("PASS\n");

    printf("Test: 10-bit frame... ");
    f = vcx_frame_alloc(3840, 2160, VCX_PIX_FMT_YUV420P10);
    assert(f != NULL);
    assert(f->bit_depth == 10);
    assert(f->stride[0] >= 3840 * 2);
    vcx_frame_free(f);

    printf("PASS\n");

    printf("Test: invalid frame... ");
    f = vcx_frame_alloc(0, 0, VCX_PIX_FMT_YUV420P);
    assert(f == NULL);
    printf("PASS\n");

    printf("All frame tests passed.\n");
    return 0;
}
