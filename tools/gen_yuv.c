#include <stdio.h>
#include <string.h>
#include <math.h>
#include "videocodex/vcx.h"

int main(void) {
    int w = 128, h = 128;
    const char *names[] = {"solid","gradient","natural","highfreq","edges"};
    char path[256];

    for (int p = 0; p < 5; p++) {
        vcx_frame *f = vcx_frame_alloc(w, h, VCX_PIX_FMT_YUV420P);
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                uint8_t v;
                switch (p) {
                case 0: v = 128; break;
                case 1: v = (uint8_t)((x*2+y*3)%256); break;
                case 2: v = (uint8_t)(128+(int)(40.0*sin(x/8.0)*cos(y/10.0))); break;
                case 3: v = (uint8_t)(((x^y)&1)*200+28); break;
                case 4: v = (x < w/2) ? 40 : 220; break;
                default: v = 128;
                }
                f->planes[0][y*f->stride[0]+x] = v;
            }
        for (int y = 0; y < h/2; y++) {
            memset(f->planes[1]+y*f->stride[1], 128, w/2);
            memset(f->planes[2]+y*f->stride[2], 128, w/2);
        }

        snprintf(path, sizeof(path), "C:/ProgramData/ffmpeg/cmp_%s.yuv", names[p]);
        FILE *fp = fopen(path, "wb");
        for (int y = 0; y < h; y++)
            fwrite(f->planes[0]+y*f->stride[0], 1, w, fp);
        for (int y = 0; y < h/2; y++)
            fwrite(f->planes[1]+y*f->stride[1], 1, w/2, fp);
        for (int y = 0; y < h/2; y++)
            fwrite(f->planes[2]+y*f->stride[2], 1, w/2, fp);
        fclose(fp);
        printf("Wrote %s\n", path);
        vcx_frame_free(f);
    }
    return 0;
}
