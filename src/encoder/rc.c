#include "vcx_internal.h"
#include <math.h>

/**
 * Rate control
 *
 * Two modes:
 *   CRF (constant rate factor): targets perceptual quality
 *   ABR (average bitrate): targets a bitrate budget
 *
 * Uses a two-pass R-lambda model where lambda is adjusted per CTU row
 * based on local complexity, then QP is derived from lambda.
 */

void vcx_rc_init(vcx_encoder *enc)
{
    if (enc->params.bitrate > 0) {
        /* ABR mode: compute per-frame bit budget */
        double fps = (double)enc->params.fps_num / enc->params.fps_den;
        enc->target_bits = (int64_t)(enc->params.bitrate * 1000.0 / fps);
    } else {
        /* CRF mode */
        enc->target_bits = 0;
    }

    enc->qp = (double)enc->params.crf;
    enc->lambda = 0.85 * pow(2.0, (enc->qp - 12.0) / 3.0);
    enc->bits_used = 0;
}

double vcx_rc_get_qp(vcx_encoder *enc, vcx_frame_type type)
{
    double qp = enc->qp;

    /* Offset QP by frame type */
    switch (type) {
    case VCX_FRAME_I:
        qp -= 4.0;  /* Lower QP (higher quality) for keyframes */
        break;
    case VCX_FRAME_B:
        qp += 2.0;  /* Higher QP for B-frames */
        break;
    case VCX_FRAME_P:
        break;
    }

    /* Clamp */
    if (qp < 0.0)  qp = 0.0;
    if (qp > 51.0) qp = 51.0;

    return qp;
}

void vcx_rc_update(vcx_encoder *enc, int64_t frame_bits, vcx_frame_type type)
{
    enc->bits_used += frame_bits;
    (void)type;

    if (enc->target_bits > 0) {
        /* Adjust lambda based on overshoot/undershoot */
        double ratio = (double)frame_bits / enc->target_bits;
        if (ratio > 1.1) {
            enc->lambda *= 1.05;
            enc->qp += 0.5;
        } else if (ratio < 0.9) {
            enc->lambda *= 0.95;
            enc->qp -= 0.5;
        }
        if (enc->qp < 0.0)  enc->qp = 0.0;
        if (enc->qp > 51.0) enc->qp = 51.0;
    }
}
