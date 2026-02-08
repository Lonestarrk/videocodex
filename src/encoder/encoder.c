/**
 * VideoCodex - Main encoder pipeline
 *
 * Encodes frames by: partitioning CTUs → predicting blocks → computing
 * residuals → transforming → quantizing → entropy coding → reconstructing.
 * Produces NAL unit packets with SPS/PPS at stream start and slice data
 * per frame.
 */

#include "vcx_internal.h"
#include <math.h>

/* Maximum output buffer per frame: generous upper bound */
#define VCX_MAX_FRAME_BYTES (4 * 1024 * 1024)

/* CABAC context states for coefficient coding */
#define VCX_CTX_SIG_FLAG    0
#define VCX_CTX_LAST_X      1
#define VCX_CTX_LAST_Y      2
#define VCX_CTX_ABS_LEVEL   3
#define VCX_NUM_CTX_STATES  4

/* QP-based deblocking thresholds */
static int derive_beta(int qp)
{
    /* Simplified: beta increases with QP */
    if (qp < 16) return 0;
    return (qp - 12) * 2;
}

static int derive_tc(int qp)
{
    /* Simplified: tc increases with QP */
    if (qp < 16) return 0;
    return (qp - 12);
}

/* ---- SPS / PPS writing ---- */

static void write_nal_header(vcx_bs *bs, vcx_nal_type type)
{
    /* Start code prefix (3 bytes: 0x000001) */
    vcx_bs_write_bits(bs, 0x000001, 24);
    /* NAL unit type (6 bits) + reserved (2 bits) */
    vcx_bs_write_bits(bs, (uint32_t)type, 6);
    vcx_bs_write_bits(bs, 0, 2);
}

static void write_sps(vcx_bs *bs, const vcx_encoder_params *p)
{
    write_nal_header(bs, VCX_NAL_SPS);

    vcx_bs_write_ue(bs, 0);             /* sps_id */
    vcx_bs_write_ue(bs, (uint32_t)p->width);
    vcx_bs_write_ue(bs, (uint32_t)p->height);
    vcx_bs_write_bits(bs, 8, 4);        /* bit_depth_luma (8-bit) */
    vcx_bs_write_bits(bs, 8, 4);        /* bit_depth_chroma */
    vcx_bs_write_ue(bs, VCX_MAX_CTU_SIZE);
    vcx_bs_write_ue(bs, VCX_MIN_CU_SIZE);
    vcx_bs_write_ue(bs, VCX_MAX_TU_SIZE);
    vcx_bs_write_ue(bs, (uint32_t)p->fps_num);
    vcx_bs_write_ue(bs, (uint32_t)p->fps_den);
}

static void write_pps(vcx_bs *bs, int init_qp)
{
    write_nal_header(bs, VCX_NAL_PPS);

    vcx_bs_write_ue(bs, 0);             /* pps_id */
    vcx_bs_write_ue(bs, 0);             /* sps_id ref */
    vcx_bs_write_se(bs, init_qp - 26);  /* init_qp_minus26 */
    vcx_bs_write_bits(bs, 1, 1);        /* deblock_enabled */
    vcx_bs_write_bits(bs, 1, 1);        /* sao_enabled */
    vcx_bs_write_bits(bs, 0, 1);        /* alf_enabled (later phase) */
}

/* ---- Leaf block encoding ---- */

/**
 * Encode a single leaf block from the partition tree.
 * For I-frames: intra prediction with DC mode (fast path).
 * For P-frames: inter prediction via motion estimation, fallback to intra.
 */
static void encode_leaf_block(vcx_encoder *enc,
                              vcx_partition_node *leaf,
                              const uint8_t *src, int src_stride,
                              uint8_t *recon_frame, int recon_stride,
                              const vcx_frame *ref_frame,
                              vcx_frame_type frame_type,
                              int qp, double lambda,
                              vcx_cabac_ctx *cabac,
                              uint8_t *ctx_states)
{
    int w = leaf->width;
    int h = leaf->height;
    int x = leaf->x;
    int y = leaf->y;
    int fw = enc->params.width;
    int fh = enc->params.height;
    int bw, bh, tx_size;
    int i, j;

    /* Clamp to frame boundaries */
    bw = (x + w > fw) ? fw - x : w;
    bh = (y + h > fh) ? fh - y : h;
    if (bw <= 0 || bh <= 0) return;

    /* Use square transform size that fits in the block */
    tx_size = bw < bh ? bw : bh;
    if (tx_size > VCX_MAX_TU_SIZE) tx_size = VCX_MAX_TU_SIZE;
    /* Round down to power of 2 */
    if (tx_size >= 32) tx_size = 32;
    else if (tx_size >= 16) tx_size = 16;
    else if (tx_size >= 8) tx_size = 8;
    else tx_size = 4;

    /* Working buffers */
    uint8_t pred[64 * 64];
    int16_t residual[64 * 64];
    int16_t inv_residual[64 * 64];
    uint8_t recon_blk[64 * 64];

    memset(pred, 128, sizeof(pred));
    memset(residual, 0, sizeof(residual));
    memset(inv_residual, 0, sizeof(inv_residual));

    leaf->is_intra = 1;
    leaf->intra_mode = VCX_INTRA_DC;
    leaf->qp = qp;

    if (frame_type != VCX_FRAME_I && ref_frame && ref_frame->planes[0]) {
        /* Inter prediction: try motion estimation */
        vcx_mv mv = vcx_me_diamond(
            src + y * src_stride + x, src_stride,
            ref_frame->planes[0], ref_frame->stride[0],
            bw, bh,
            ref_frame->width, ref_frame->height,
            32);

        vcx_inter_compensate(ref_frame->planes[0], ref_frame->stride[0],
                             pred, bw, bw, bh, mv,
                             ref_frame->width, ref_frame->height);

        leaf->is_intra = 0;
        leaf->mv = mv;
        leaf->ref_idx = 0;
    } else {
        /* Intra prediction: build reference samples from reconstruction */
        uint8_t above[128 + 1];
        uint8_t left_buf[128 + 1];

        memset(above, 128, sizeof(above));
        memset(left_buf, 128, sizeof(left_buf));

        /* Gather above reference samples */
        if (y > 0) {
            int avail = (x + bw * 2 > fw) ? fw - x : bw * 2;
            if (avail > 0)
                memcpy(above, recon_frame + (y - 1) * recon_stride + x,
                       (size_t)(avail > (int)sizeof(above) ? (int)sizeof(above) : avail));
        }

        /* Gather left reference samples */
        if (x > 0) {
            int avail = (y + bh * 2 > fh) ? fh - y : bh * 2;
            for (i = 0; i < avail && i < (int)sizeof(left_buf); i++)
                left_buf[i] = recon_frame[(y + i) * recon_stride + x - 1];
        }

        vcx_intra_predict(above, left_buf, pred, bw, tx_size, VCX_INTRA_DC);
    }

    /* Compute residual */
    for (j = 0; j < bh; j++) {
        for (i = 0; i < bw; i++) {
            residual[j * bw + i] = (int16_t)(
                src[(y + j) * src_stride + x + i] - pred[j * bw + i]);
        }
    }

    /* Forward transform + quantize for each tx_size x tx_size sub-block */
    /* Use contiguous temporary buffers since transforms assume stride==N */
    {
        int ty, tx_off;
        int16_t tb_res[32 * 32];
        int16_t tb_coeff[32 * 32];
        int16_t tb_qc[32 * 32];
        int16_t tb_dq[32 * 32];
        int16_t tb_inv[32 * 32];

        for (ty = 0; ty < bh; ty += tx_size) {
            for (tx_off = 0; tx_off < bw; tx_off += tx_size) {
                int sh = (ty + tx_size > bh) ? bh - ty : tx_size;
                int sw = (tx_off + tx_size > bw) ? bw - tx_off : tx_size;

                if (sw == tx_size && sh == tx_size) {
                    /* Copy residual sub-block to contiguous buffer */
                    for (j = 0; j < tx_size; j++)
                        memcpy(tb_res + j * tx_size,
                               residual + (ty + j) * bw + tx_off,
                               (size_t)(tx_size * sizeof(int16_t)));

                    vcx_transform_fwd(tb_res, tb_coeff,
                                      tx_size, tx_size, tx_size, VCX_TX_DCT2);

                    vcx_quant_fwd(tb_coeff, tb_qc, tb_dq,
                                  tx_size, tx_size, qp, 8);

                    /* Entropy code quantized coefficients via CABAC */
                    for (j = 0; j < tx_size; j++) {
                        for (i = 0; i < tx_size; i++) {
                            int16_t level = tb_qc[j * tx_size + i];
                            int abs_level = level < 0 ? -level : level;
                            vcx_cabac_encode_bin(cabac, abs_level > 0,
                                                 &ctx_states[VCX_CTX_SIG_FLAG]);
                            if (abs_level > 0) {
                                int k;
                                for (k = 0; k < abs_level - 1 && k < 4; k++)
                                    vcx_cabac_encode_bin(cabac, 1,
                                                         &ctx_states[VCX_CTX_ABS_LEVEL]);
                                if (abs_level <= 4)
                                    vcx_cabac_encode_bin(cabac, 0,
                                                         &ctx_states[VCX_CTX_ABS_LEVEL]);
                                vcx_cabac_encode_bypass(cabac, level < 0 ? 1 : 0);
                            }
                        }
                    }

                    /* Inverse transform for reconstruction */
                    vcx_transform_inv(tb_dq, tb_inv,
                                      tx_size, tx_size, tx_size, VCX_TX_DCT2);

                    /* Scatter back to inv_residual buffer */
                    for (j = 0; j < tx_size; j++)
                        memcpy(inv_residual + (ty + j) * bw + tx_off,
                               tb_inv + j * tx_size,
                               (size_t)(tx_size * sizeof(int16_t)));
                } else {
                    /* Partial block at frame boundary: zero residual */
                    for (j = 0; j < sh; j++)
                        for (i = 0; i < sw; i++)
                            inv_residual[(ty + j) * bw + tx_off + i] = 0;
                }
            }
        }
    }

    /* Reconstruct block */
    vcx_reconstruct_block(pred, bw, inv_residual, bw,
                          recon_blk, bw, bw, bh, 8);

    /* Copy reconstruction to frame buffer */
    for (j = 0; j < bh; j++) {
        memcpy(recon_frame + (y + j) * recon_stride + x,
               recon_blk + j * bw, (size_t)bw);
    }

    /* Compute distortion for the partition node */
    leaf->distortion = 0;
    for (j = 0; j < bh; j++) {
        for (i = 0; i < bw; i++) {
            int d = src[(y + j) * src_stride + x + i] - recon_blk[j * bw + i];
            leaf->distortion += (uint64_t)(d * d);
        }
    }

    (void)lambda;
}

/**
 * Recursively walk the partition tree and encode each leaf.
 */
static void encode_partition_tree(vcx_encoder *enc,
                                  vcx_partition_node *node,
                                  const uint8_t *src, int src_stride,
                                  uint8_t *recon_frame, int recon_stride,
                                  const vcx_frame *ref_frame,
                                  vcx_frame_type frame_type,
                                  int qp, double lambda,
                                  vcx_cabac_ctx *cabac,
                                  uint8_t *ctx_states)
{
    if (node->split == VCX_SPLIT_NONE) {
        encode_leaf_block(enc, node, src, src_stride,
                          recon_frame, recon_stride,
                          ref_frame, frame_type,
                          qp, lambda, cabac, ctx_states);
        return;
    }

    for (int i = 0; i < node->num_children; i++) {
        if (node->children[i]) {
            encode_partition_tree(enc, node->children[i],
                                 src, src_stride,
                                 recon_frame, recon_stride,
                                 ref_frame, frame_type,
                                 qp, lambda, cabac, ctx_states);
        }
    }
}

/* ---- Public API ---- */

void vcx_encoder_default_params(vcx_encoder_params *params)
{
    memset(params, 0, sizeof(*params));
    params->width        = 0;
    params->height       = 0;
    params->pixel_format = VCX_PIX_FMT_YUV420P;
    params->preset       = VCX_PRESET_MEDIUM;
    params->bitrate      = 0;
    params->crf          = 23;
    params->keyint       = 250;
    params->bframes      = 4;
    params->threads      = 0;
    params->fps_num      = 30;
    params->fps_den      = 1;
    params->adaptive_block  = 1;
    params->neural_intra    = 0;
    params->perceptual_opt  = 1;
}

vcx_encoder *vcx_encoder_open(const vcx_encoder_params *params)
{
    if (!params || params->width <= 0 || params->height <= 0)
        return NULL;

    vcx_encoder *enc = vcx_calloc(1, sizeof(*enc));
    if (!enc)
        return NULL;

    enc->params = *params;
    enc->frame_num = 0;
    enc->num_ref_frames = 0;

    /* Initialize rate control */
    vcx_rc_init(enc);

    /* Allocate working buffers */
    int ctu_pixels = VCX_MAX_CTU_SIZE * VCX_MAX_CTU_SIZE;
    enc->coeff_buf    = vcx_calloc(ctu_pixels, sizeof(int16_t));
    enc->residual_buf = vcx_calloc(ctu_pixels, sizeof(int16_t));
    enc->recon_buf    = vcx_calloc(ctu_pixels, sizeof(uint8_t));

    if (!enc->coeff_buf || !enc->residual_buf || !enc->recon_buf) {
        vcx_encoder_close(enc);
        return NULL;
    }

    return enc;
}

void vcx_encoder_close(vcx_encoder *encoder)
{
    if (!encoder)
        return;

    for (int i = 0; i < encoder->num_ref_frames; i++)
        vcx_frame_free(encoder->ref_frames[i]);

    vcx_free(encoder->coeff_buf);
    vcx_free(encoder->residual_buf);
    vcx_free(encoder->recon_buf);
    vcx_free(encoder);
}

vcx_error vcx_encoder_encode(vcx_encoder *encoder, const vcx_frame *frame, vcx_packet *pkt)
{
    if (!encoder || !frame || !pkt)
        return VCX_ERR_INVALID_PARAM;

    memset(pkt, 0, sizeof(*pkt));

    int fw = encoder->params.width;
    int fh = encoder->params.height;
    /* Use 64x64 CTU for practical encode speed; 128x128 reserved for future SIMD path */
    int ctu_size = 64;

    /* Determine frame type */
    vcx_frame_type type;
    if (encoder->frame_num == 0 ||
        encoder->frame_num % encoder->params.keyint == 0) {
        type = VCX_FRAME_I;
    } else {
        type = VCX_FRAME_P;
    }

    /* Get QP for this frame */
    int qp = (int)(vcx_rc_get_qp(encoder, type) + 0.5);
    if (qp < 0) qp = 0;
    if (qp > 51) qp = 51;
    double lambda = 0.85 * pow(2.0, (qp - 12.0) / 3.0);

    /* Allocate output buffer */
    uint8_t *out_buf = vcx_malloc(VCX_MAX_FRAME_BYTES);
    if (!out_buf) return VCX_ERR_ALLOC;
    memset(out_buf, 0, VCX_MAX_FRAME_BYTES);

    /* Initialize bitstream writer */
    vcx_bs bs;
    vcx_bs_init_write(&bs, out_buf, VCX_MAX_FRAME_BYTES);

    /* Write SPS + PPS for keyframes */
    if (type == VCX_FRAME_I) {
        write_sps(&bs, &encoder->params);
        write_pps(&bs, qp);
    }

    /* Write slice header */
    write_nal_header(&bs, type == VCX_FRAME_I ? VCX_NAL_IDR : VCX_NAL_TRAIL);
    vcx_bs_write_ue(&bs, (uint32_t)type);        /* slice_type */
    vcx_bs_write_ue(&bs, (uint32_t)qp);          /* slice_qp */
    vcx_bs_write_ue(&bs, (uint32_t)encoder->frame_num); /* poc */

    /* Initialize CABAC for slice data */
    size_t cabac_start = vcx_bs_bytes_written(&bs);
    uint8_t *cabac_buf = out_buf + cabac_start;
    size_t cabac_capacity = VCX_MAX_FRAME_BYTES - cabac_start;

    vcx_cabac_ctx cabac;
    vcx_cabac_init(&cabac, cabac_buf, cabac_capacity);

    uint8_t ctx_states[VCX_NUM_CTX_STATES];
    memset(ctx_states, 64, sizeof(ctx_states)); /* Initialize to p=0.5 */

    /* Allocate reconstruction frame */
    uint8_t *recon_y = vcx_calloc(fw * fh, 1);
    if (!recon_y) {
        vcx_free(out_buf);
        return VCX_ERR_ALLOC;
    }

    /* Get reference frame for inter */
    const vcx_frame *ref_frame = NULL;
    if (type != VCX_FRAME_I && encoder->num_ref_frames > 0) {
        ref_frame = encoder->ref_frames[0];
    }

    /* Source luma plane */
    const uint8_t *src_y = frame->planes[0];
    int src_stride = frame->stride[0];

    /* Encode CTU by CTU */
    int ctu_rows = (fh + ctu_size - 1) / ctu_size;
    int ctu_cols = (fw + ctu_size - 1) / ctu_size;

    for (int ctu_y = 0; ctu_y < ctu_rows; ctu_y++) {
        for (int ctu_x = 0; ctu_x < ctu_cols; ctu_x++) {
            int cx = ctu_x * ctu_size;
            int cy = ctu_y * ctu_size;

            /* Partition this CTU */
            vcx_partition_node *root = vcx_partition_alloc(cx, cy,
                                                          ctu_size, ctu_size, 0);
            if (!root) continue;

            vcx_partition_ctu(root, src_y, src_stride, fw, fh);

            /* Encode all leaf blocks */
            encode_partition_tree(encoder, root,
                                 src_y, src_stride,
                                 recon_y, fw,
                                 ref_frame, type,
                                 qp, lambda,
                                 &cabac, ctx_states);

            vcx_partition_free(root);
        }

        /* Apply deblocking filter at CTU row boundaries */
        int beta = derive_beta(qp);
        int tc = derive_tc(qp);
        if (beta > 0 && tc > 0) {
            int row_y = ctu_y * ctu_size;
            /* Horizontal edges at CTU row boundary */
            if (row_y > 0) {
                for (int x = 0; x < fw - 3; x += 4) {
                    vcx_deblock_edge_h(recon_y + row_y * fw + x, fw, beta, tc);
                }
            }
            /* Vertical edges at CTU column boundaries */
            for (int ci = 1; ci < ctu_cols; ci++) {
                int col_x = ci * ctu_size;
                if (col_x < fw && col_x >= 3) {
                    int y_start = row_y;
                    int y_end = row_y + ctu_size;
                    if (y_end > fh) y_end = fh;
                    for (int vy = y_start; vy < y_end - 3; vy += 4) {
                        vcx_deblock_edge_v(recon_y + vy * fw + col_x, fw, beta, tc);
                    }
                }
            }
        }
    }

    /* Finish CABAC */
    vcx_cabac_finish(&cabac);

    /* Compute total output size */
    size_t cabac_bytes = cabac.buf_pos;
    size_t total_bytes = cabac_start + cabac_bytes;

    /* Fill output packet */
    pkt->data = vcx_malloc(total_bytes);
    if (pkt->data) {
        memcpy(pkt->data, out_buf, total_bytes);
        pkt->size = total_bytes;
    } else {
        pkt->size = 0;
    }

    pkt->pts      = frame->pts;
    pkt->dts      = frame->pts;
    pkt->type     = type;
    pkt->keyframe = (type == VCX_FRAME_I);

    /* Update rate control */
    vcx_rc_update(encoder, (int64_t)(total_bytes * 8), type);

    /* Store reconstruction as reference frame */
    if (encoder->num_ref_frames >= VCX_MAX_REF_FRAMES) {
        /* Drop oldest reference */
        vcx_frame_free(encoder->ref_frames[VCX_MAX_REF_FRAMES - 1]);
        for (int i = VCX_MAX_REF_FRAMES - 1; i > 0; i--)
            encoder->ref_frames[i] = encoder->ref_frames[i - 1];
        encoder->num_ref_frames = VCX_MAX_REF_FRAMES;
    } else {
        for (int i = encoder->num_ref_frames; i > 0; i--)
            encoder->ref_frames[i] = encoder->ref_frames[i - 1];
        encoder->num_ref_frames++;
    }

    vcx_frame *recon_frame = vcx_frame_alloc(fw, fh, VCX_PIX_FMT_YUV420P);
    if (recon_frame) {
        for (int j = 0; j < fh; j++)
            memcpy(recon_frame->planes[0] + j * recon_frame->stride[0],
                   recon_y + j * fw, (size_t)fw);
        encoder->ref_frames[0] = recon_frame;
    }

    vcx_free(recon_y);
    vcx_free(out_buf);

    encoder->frame_num++;
    return VCX_OK;
}

vcx_error vcx_encoder_flush(vcx_encoder *encoder, vcx_packet *pkt)
{
    if (!encoder || !pkt)
        return VCX_ERR_INVALID_PARAM;

    memset(pkt, 0, sizeof(*pkt));
    return VCX_OK;
}
