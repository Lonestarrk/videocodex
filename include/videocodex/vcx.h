/**
 * VideoCodex - Next-generation video codec
 * Public API header
 */
#ifndef VCX_H
#define VCX_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Version */
#define VCX_VERSION_MAJOR 0
#define VCX_VERSION_MINOR 1
#define VCX_VERSION_PATCH 0

/* Return codes */
typedef enum {
    VCX_OK                =  0,
    VCX_ERR_INVALID_PARAM = -1,
    VCX_ERR_ALLOC         = -2,
    VCX_ERR_UNSUPPORTED   = -3,
    VCX_ERR_BITSTREAM     = -4,
    VCX_ERR_INTERNAL      = -5,
} vcx_error;

/* Pixel formats */
typedef enum {
    VCX_PIX_FMT_YUV420P,    /* 8-bit 4:2:0 planar */
    VCX_PIX_FMT_YUV420P10,  /* 10-bit 4:2:0 planar */
    VCX_PIX_FMT_YUV420P12,  /* 12-bit 4:2:0 planar */
    VCX_PIX_FMT_YUV444P,    /* 8-bit 4:4:4 planar */
    VCX_PIX_FMT_YUV444P10,  /* 10-bit 4:4:4 planar */
} vcx_pixel_format;

/* Frame type */
typedef enum {
    VCX_FRAME_I,   /* Intra frame (keyframe) */
    VCX_FRAME_P,   /* Predictive frame */
    VCX_FRAME_B,   /* Bi-predictive frame */
} vcx_frame_type;

/* Preset (speed vs compression tradeoff) */
typedef enum {
    VCX_PRESET_ULTRAFAST,
    VCX_PRESET_FAST,
    VCX_PRESET_MEDIUM,
    VCX_PRESET_SLOW,
    VCX_PRESET_PLACEBO,
} vcx_preset;

/* ---- Frame ---- */

typedef struct {
    uint8_t  *planes[4];      /* Plane data pointers (Y, U, V, optional A) */
    int       stride[4];      /* Bytes per row for each plane */
    int       width;
    int       height;
    int       bit_depth;
    vcx_pixel_format format;
    int64_t   pts;            /* Presentation timestamp */
} vcx_frame;

vcx_frame *vcx_frame_alloc(int width, int height, vcx_pixel_format format);
void       vcx_frame_free(vcx_frame *frame);

/* ---- Encoder ---- */

typedef struct vcx_encoder vcx_encoder;

typedef struct {
    int              width;
    int              height;
    vcx_pixel_format pixel_format;
    vcx_preset       preset;
    int              bitrate;       /* Target bitrate in kbps (0 = CRF mode) */
    int              crf;           /* Constant rate factor (0-51, default 23) */
    int              keyint;        /* Max keyframe interval */
    int              bframes;       /* Max consecutive B-frames */
    int              threads;       /* 0 = auto */
    int              fps_num;       /* Framerate numerator */
    int              fps_den;       /* Framerate denominator */

    /* VideoCodex-specific advanced features */
    int              adaptive_block;    /* Enable adaptive block partitioning */
    int              neural_intra;      /* Enable neural-network assisted intra prediction */
    int              perceptual_opt;    /* Enable perceptual optimization */
} vcx_encoder_params;

void         vcx_encoder_default_params(vcx_encoder_params *params);
vcx_encoder *vcx_encoder_open(const vcx_encoder_params *params);
void         vcx_encoder_close(vcx_encoder *encoder);

typedef struct {
    uint8_t       *data;
    size_t         size;
    int64_t        pts;
    int64_t        dts;
    vcx_frame_type type;
    int            keyframe;
} vcx_packet;

vcx_error vcx_encoder_encode(vcx_encoder *encoder, const vcx_frame *frame, vcx_packet *pkt);
vcx_error vcx_encoder_flush(vcx_encoder *encoder, vcx_packet *pkt);

/* ---- Decoder ---- */

typedef struct vcx_decoder vcx_decoder;

vcx_decoder *vcx_decoder_open(void);
void         vcx_decoder_close(vcx_decoder *decoder);
vcx_error    vcx_decoder_decode(vcx_decoder *decoder, const uint8_t *data, size_t size, vcx_frame *out);

/* ---- Utility ---- */

const char *vcx_version_string(void);
const char *vcx_error_string(vcx_error err);

#ifdef __cplusplus
}
#endif

#endif /* VCX_H */
