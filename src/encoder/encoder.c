/**
 * VideoCodex - Main encoder pipeline
 *
 * Encodes frames: partition CTUs -> predict -> residual -> transform ->
 * quantize -> entropy code -> reconstruct.
 *
 * Bitstream syntax per CTU node (recursive):
 *   [if can_split] split_flag  (1 bypass bin)
 *   [if split && depth<2] split_type (3 bypass bins, 0-4)
 *   [if split] recurse into children
 *   [if leaf]:
 *     [P-frame]  is_intra     (1 CABAC ctx bin)
 *     [intra]    intra_mode   (7 bypass bins, unsigned 0-96)
 *     [inter]    skip_flag    (1 CABAC ctx bin)
 *     [inter !skip] ciip_flag (1 bypass bin)
 *     [inter !skip] mv_x/mv_y (signed: 1 sign + 7 abs bypass bins each)
 *     [if pps.perceptual_qp] delta_qp (signed: 1 sign + 4 abs bypass bins)
 *     [if !skip] per-TB VVC-style structured coefficient coding:
 *         coded_block_flag + last_pos + CG-based sig/gt1/par/gt3/remainder/sign
 */

#include "vcx_internal.h"
#include <math.h>

#define VCX_MAX_FRAME_BYTES (4 * 1024 * 1024)

/* CABAC context indices: coeff coding [0..58], mode signaling [59..60] */
#define VCX_CTX_INTRA_FLAG  (VCX_COEFF_NUM_CTX)       /* 59 */
#define VCX_CTX_SKIP_FLAG   (VCX_COEFF_NUM_CTX + 1)   /* 60 */
#define VCX_NUM_CTX_TOTAL   (VCX_COEFF_NUM_CTX + 2)   /* 61 */

/* ---- CABAC bypass helpers ---- */

static void cabac_write_fixed(vcx_cabac_ctx *c, int val, int bits)
{
    for (int i = bits - 1; i >= 0; i--)
        vcx_cabac_encode_bypass(c, (val >> i) & 1);
}

static void cabac_write_signed(vcx_cabac_ctx *c, int val, int abs_bits)
{
    vcx_cabac_encode_bypass(c, val < 0 ? 1 : 0);
    int abs_val = val < 0 ? -val : val;
    cabac_write_fixed(c, abs_val, abs_bits);
}

/* ---- Deblocking thresholds ---- */

static int derive_beta(int qp)
{
    if (qp < 16) return 0;
    return (qp - 12) * 2;
}

static int derive_tc(int qp)
{
    if (qp < 16) return 0;
    return (qp - 12);
}

/* ---- NAL / SPS / PPS writing ---- */

static void write_nal_header(vcx_bs *bs, vcx_nal_type type)
{
    vcx_bs_write_bits(bs, 0x000001, 24);
    vcx_bs_write_bits(bs, (uint32_t)type, 6);
    vcx_bs_write_bits(bs, 0, 2);
}

static void write_sps(vcx_bs *bs, const vcx_encoder_params *p)
{
    write_nal_header(bs, VCX_NAL_SPS);
    vcx_bs_write_ue(bs, 0);
    vcx_bs_write_ue(bs, (uint32_t)p->width);
    vcx_bs_write_ue(bs, (uint32_t)p->height);
    vcx_bs_write_bits(bs, 8, 4);
    vcx_bs_write_bits(bs, 8, 4);
    vcx_bs_write_ue(bs, VCX_MAX_CTU_SIZE);
    vcx_bs_write_ue(bs, VCX_MIN_CU_SIZE);
    vcx_bs_write_ue(bs, VCX_MAX_TU_SIZE);
    vcx_bs_write_ue(bs, (uint32_t)p->fps_num);
    vcx_bs_write_ue(bs, (uint32_t)p->fps_den);
}

static void write_pps(vcx_bs *bs, int init_qp,
                       int nn_filter_en, int perceptual_qp_en)
{
    write_nal_header(bs, VCX_NAL_PPS);
    vcx_bs_write_ue(bs, 0);
    vcx_bs_write_ue(bs, 0);
    vcx_bs_write_se(bs, init_qp - 26);
    vcx_bs_write_bits(bs, 1, 1);                           /* deblock_enabled */
    vcx_bs_write_bits(bs, 1, 1);                           /* sao_enabled */
    vcx_bs_write_bits(bs, 0, 1);                           /* alf_enabled */
    vcx_bs_write_bits(bs, nn_filter_en ? 1 : 0, 1);       /* nn_filter_enabled */
    vcx_bs_write_bits(bs, perceptual_qp_en ? 1 : 0, 1);   /* perceptual_qp_enabled */
}

/* ---- Mode signaling ---- */

static void signal_block_mode(vcx_cabac_ctx *cabac, uint8_t *ctx_states,
                               const vcx_partition_node *leaf,
                               int frame_type, int use_skip,
                               int is_ciip, vcx_mv mv)
{
    /* P-frame: signal intra vs inter */
    if (frame_type != VCX_FRAME_I)
        vcx_cabac_encode_bin(cabac, leaf->is_intra,
                             &ctx_states[VCX_CTX_INTRA_FLAG]);

    if (leaf->is_intra) {
        /* Intra mode (7 bits, 0-96) */
        cabac_write_fixed(cabac, leaf->intra_mode, 7);
    } else {
        /* Skip flag */
        vcx_cabac_encode_bin(cabac, use_skip,
                             &ctx_states[VCX_CTX_SKIP_FLAG]);
        if (!use_skip) {
            /* CIIP flag + motion vector */
            vcx_cabac_encode_bypass(cabac, is_ciip ? 1 : 0);
            cabac_write_signed(cabac, mv.x, 7);
            cabac_write_signed(cabac, mv.y, 7);
        }
    }
}

/* Coefficient encoding uses vcx_coeff_encode() from coeff_coding.c */

/* ---- Leaf block encoding ---- */

static void encode_leaf_block(vcx_encoder *enc,
                               vcx_partition_node *leaf,
                               const uint8_t *src, int src_stride,
                               uint8_t *recon_frame, int recon_stride,
                               const vcx_frame *ref_frame,
                               vcx_frame_type frame_type,
                               int qp, double lambda,
                               vcx_cabac_ctx *cabac,
                               uint8_t *ctx_states,
                               int perceptual_qp_en)
{
    int x = leaf->x, y = leaf->y;
    int fw = enc->params.width, fh = enc->params.height;
    int bw = (x + leaf->width  > fw) ? fw - x : leaf->width;
    int bh = (y + leaf->height > fh) ? fh - y : leaf->height;
    if (bw <= 0 || bh <= 0) return;

    /* Transform size: power-of-2 fitting in block */
    int tx_size = bw < bh ? bw : bh;
    if (tx_size > VCX_MAX_TU_SIZE) tx_size = VCX_MAX_TU_SIZE;
    if (tx_size >= 32)      tx_size = 32;
    else if (tx_size >= 16) tx_size = 16;
    else if (tx_size >= 8)  tx_size = 8;
    else                    tx_size = 4;

    uint8_t  pred[64 * 64];
    int16_t  residual[64 * 64];
    int16_t  inv_residual[64 * 64];
    uint8_t  recon_blk[64 * 64];
    memset(pred, 128, sizeof(pred));
    memset(residual, 0, sizeof(residual));
    memset(inv_residual, 0, sizeof(inv_residual));
    leaf->qp = qp;

    /* Build intra reference samples */
    uint8_t above[128 + 1], left_buf[128 + 1];
    memset(above, 128, sizeof(above));
    memset(left_buf, 128, sizeof(left_buf));
    if (y > 0) {
        int avail = (x + bw * 2 > fw) ? fw - x : bw * 2;
        if (avail > 0)
            memcpy(above, recon_frame + (y - 1) * recon_stride + x,
                   (size_t)(avail > (int)sizeof(above)
                            ? (int)sizeof(above) : avail));
    }
    if (x > 0) {
        int avail = (y + bh * 2 > fh) ? fh - y : bh * 2;
        for (int i = 0; i < avail && i < (int)sizeof(left_buf); i++)
            left_buf[i] = recon_frame[(y + i) * recon_stride + x - 1];
    }

    /* ---- Mode decision ---- */
    int use_skip = 0, is_ciip = 0;
    vcx_mv mv = {0, 0};

    if (frame_type != VCX_FRAME_I && ref_frame && ref_frame->planes[0]) {
        /* P-frame: evaluate inter and intra via RDO */
        mv = vcx_me_diamond(
            src + y * src_stride + x, src_stride,
            ref_frame->planes[0], ref_frame->stride[0],
            bw, bh, ref_frame->width, ref_frame->height, 32);

        double inter_cost;
        int skip = vcx_mode_decide_inter(
            src + y * src_stride + x, src_stride,
            ref_frame->planes[0], ref_frame->stride[0],
            bw, bh, ref_frame->width, ref_frame->height,
            mv, qp, lambda, 8, enc->params.perceptual_opt, &inter_cost);

        double intra_cost;
        int best_intra = vcx_mode_decide_intra(
            src + y * src_stride + x, src_stride,
            above, left_buf, tx_size, qp, lambda, 8,
            enc->params.perceptual_opt, &intra_cost);

        if (intra_cost < inter_cost) {
            leaf->is_intra = 1;
            leaf->intra_mode = best_intra;
            leaf->rd_cost = intra_cost;
            vcx_intra_predict(above, left_buf, pred, bw, tx_size, best_intra);
        } else {
            leaf->is_intra = 0;
            leaf->mv = mv;
            leaf->ref_idx = 0;
            leaf->rd_cost = inter_cost;
            use_skip = skip;
            vcx_inter_compensate(ref_frame->planes[0], ref_frame->stride[0],
                                 pred, bw, bw, bh, mv,
                                 ref_frame->width, ref_frame->height);
        }
    } else {
        /* I-frame: RDO intra mode selection */
        double intra_cost;
        int best_mode = vcx_mode_decide_intra(
            src + y * src_stride + x, src_stride,
            above, left_buf, tx_size, qp, lambda, 8,
            enc->params.perceptual_opt, &intra_cost);
        leaf->is_intra = 1;
        leaf->intra_mode = best_mode;
        leaf->rd_cost = intra_cost;
        vcx_intra_predict(above, left_buf, pred, bw, tx_size, best_mode);
    }

    /* NN intra candidate (4x4 and 8x8 intra blocks) */
    if (leaf->is_intra && enc->params.neural_intra &&
        (tx_size == 4 || tx_size == 8)) {
        vcx_nn_intra_model nn_model;
        vcx_nn_intra_init(&nn_model);
        double nn_cost = vcx_nn_intra_cost(
            src + y * src_stride + x, src_stride,
            above, left_buf, tx_size, &nn_model);
        if (nn_cost < leaf->rd_cost) {
            leaf->intra_mode = VCX_INTRA_NEURAL;
            leaf->rd_cost = nn_cost;
            vcx_nn_intra_predict(above, left_buf, pred, bw, tx_size, &nn_model);
        }
    }

    /* CIIP candidate for P-frames */
    if (frame_type != VCX_FRAME_I && ref_frame && ref_frame->planes[0] &&
        vcx_ciip_allowed(bw, bh, 0)) {
        double ciip_cost = vcx_ciip_rd_cost(
            src + y * src_stride + x, src_stride,
            ref_frame->planes[0], ref_frame->stride[0],
            above, left_buf, bw, bh,
            mv, ref_frame->width, ref_frame->height);
        if (ciip_cost < leaf->rd_cost) {
            leaf->is_intra = 0;
            leaf->mv = mv;
            leaf->rd_cost = ciip_cost;
            use_skip = 0;
            is_ciip = 1;
            vcx_ciip_predict(ref_frame->planes[0], ref_frame->stride[0],
                             above, left_buf, pred, bw, bw, bh,
                             mv, ref_frame->width, ref_frame->height);
        }
    }

    /* ---- Signal mode to bitstream ---- */
    signal_block_mode(cabac, ctx_states, leaf, frame_type,
                      use_skip, is_ciip, mv);

    /* Perceptual delta QP */
    int adjusted_qp = qp;
    if (perceptual_qp_en) {
        int delta = vcx_perceptual_delta_qp(
            src + y * src_stride + x, src_stride, bw, bh, qp);
        cabac_write_signed(cabac, delta, 4);
        adjusted_qp = qp + delta;
        if (adjusted_qp < 0) adjusted_qp = 0;
        if (adjusted_qp > 51) adjusted_qp = 51;
    }

    if (use_skip) {
        /* Skip: use prediction directly, no residual */
        for (int j = 0; j < bh; j++)
            memcpy(recon_blk + j * bw, pred + j * bw, (size_t)bw);
    } else {
        /* Compute residual */
        for (int j = 0; j < bh; j++)
            for (int i = 0; i < bw; i++)
                residual[j * bw + i] = (int16_t)(
                    src[(y + j) * src_stride + x + i] - pred[j * bw + i]);

        /* Transform + quantize + entropy code each sub-block */
        int16_t tb_res[32 * 32], tb_coeff[32 * 32];
        int16_t tb_qc[32 * 32], tb_dq[32 * 32], tb_inv[32 * 32];
        double adj_lambda = 0.85 * pow(2.0, (adjusted_qp - 12.0) / 3.0);

        for (int ty = 0; ty < bh; ty += tx_size) {
            for (int tx_off = 0; tx_off < bw; tx_off += tx_size) {
                int sh = (ty + tx_size > bh) ? bh - ty : tx_size;
                int sw = (tx_off + tx_size > bw) ? bw - tx_off : tx_size;

                if (sw == tx_size && sh == tx_size) {
                    /* Copy residual sub-block */
                    for (int j = 0; j < tx_size; j++)
                        memcpy(tb_res + j * tx_size,
                               residual + (ty + j) * bw + tx_off,
                               (size_t)(tx_size * sizeof(int16_t)));

                    /* Forward DCT-2 */
                    vcx_transform_fwd(tb_res, tb_coeff,
                                      tx_size, tx_size, tx_size, VCX_TX_DCT2);

                    /* SBT for inter blocks */
                    if (!leaf->is_intra &&
                        vcx_sbt_allowed(tx_size, tx_size)) {
                        int sbt_mode = vcx_sbt_choose(
                            tb_res, tx_size, tx_size, adj_lambda);
                        if (sbt_mode != VCX_SBT_NONE)
                            vcx_sbt_apply(tb_res, tb_coeff,
                                          tx_size, tx_size, sbt_mode, 0);
                    }

                    /* LFNST forward (intra 4x4 or 8x8 blocks)
                     * Currently disabled: LFNST matrices are PRNG-generated
                     * placeholders, not trained transforms. Random matrices
                     * scatter rather than compact energy, destroying quality. */
                    int use_lfnst = 0;
                    if (use_lfnst) {
                        int set_idx = vcx_lfnst_set_from_mode(
                            leaf->intra_mode);
                        int16_t tb_lfnst[64];
                        if (tx_size == 4) {
                            vcx_lfnst_fwd_4x4(tb_coeff, tb_lfnst, set_idx, 0);
                            memcpy(tb_coeff, tb_lfnst, 8 * sizeof(int16_t));
                            memset(tb_coeff + 8, 0, 8 * sizeof(int16_t));
                        } else {
                            vcx_lfnst_fwd_8x8(tb_coeff, tb_lfnst, set_idx, 0);
                            memcpy(tb_coeff, tb_lfnst, 16 * sizeof(int16_t));
                            memset(tb_coeff + 16, 0, 48 * sizeof(int16_t));
                        }
                    }

                    /* Dependent quantization (Viterbi trellis) */
                    vcx_depquant_trellis(tb_coeff, tb_qc, tb_dq,
                                         tx_size, tx_size, adjusted_qp,
                                         adj_lambda, 8);

                    /* Entropy code coefficients (VVC-style structured) */
                    vcx_coeff_encode(cabac, tb_qc, tx_size, tx_size,
                                     ctx_states);

                    /* LFNST inverse (on dequantized coefficients) */
                    if (use_lfnst) {
                        int set_idx = vcx_lfnst_set_from_mode(
                            leaf->intra_mode);
                        int16_t tb_lfnst_inv[64];
                        if (tx_size == 4) {
                            vcx_lfnst_inv_4x4(tb_dq, tb_lfnst_inv,
                                              set_idx, 0);
                            memcpy(tb_dq, tb_lfnst_inv,
                                   16 * sizeof(int16_t));
                        } else {
                            vcx_lfnst_inv_8x8(tb_dq, tb_lfnst_inv,
                                              set_idx, 0);
                            memcpy(tb_dq, tb_lfnst_inv,
                                   64 * sizeof(int16_t));
                        }
                    }

                    /* Inverse DCT-2 */
                    vcx_transform_inv(tb_dq, tb_inv,
                                      tx_size, tx_size, tx_size, VCX_TX_DCT2);

                    /* Scatter to inv_residual */
                    for (int j = 0; j < tx_size; j++)
                        memcpy(inv_residual + (ty + j) * bw + tx_off,
                               tb_inv + j * tx_size,
                               (size_t)(tx_size * sizeof(int16_t)));
                } else {
                    /* Partial block at boundary: zero residual */
                    for (int j = 0; j < sh; j++)
                        for (int i = 0; i < sw; i++)
                            inv_residual[(ty + j) * bw + tx_off + i] = 0;
                }
            }
        }

        vcx_reconstruct_block(pred, bw, inv_residual, bw,
                              recon_blk, bw, bw, bh, 8);
    }

    /* Copy reconstruction to frame buffer */
    for (int j = 0; j < bh; j++)
        memcpy(recon_frame + (y + j) * recon_stride + x,
               recon_blk + j * bw, (size_t)bw);

    /* Distortion */
    leaf->distortion = 0;
    for (int j = 0; j < bh; j++)
        for (int i = 0; i < bw; i++) {
            int d = src[(y + j) * src_stride + x + i] - recon_blk[j * bw + i];
            leaf->distortion += (uint64_t)(d * d);
        }
}

/* ---- Partition tree traversal ---- */

static void encode_partition_tree(vcx_encoder *enc,
                                   vcx_partition_node *node,
                                   const uint8_t *src, int src_stride,
                                   uint8_t *recon_frame, int recon_stride,
                                   const vcx_frame *ref_frame,
                                   vcx_frame_type frame_type,
                                   int qp, double lambda,
                                   vcx_cabac_ctx *cabac,
                                   uint8_t *ctx_states,
                                   int perceptual_qp_en)
{
    int w = node->width, h = node->height;

    /* Signal partition structure in bitstream */
    int can_split = (w >= VCX_MIN_CU_SIZE && h >= VCX_MIN_CU_SIZE &&
                     node->depth < VCX_PARTITION_MAX_DEPTH);
    if (can_split) {
        vcx_cabac_encode_bypass(cabac,
                                node->split != VCX_SPLIT_NONE ? 1 : 0);
        if (node->split != VCX_SPLIT_NONE && node->depth < 2) {
            /* Split type: 0=QUAD,1=HORZ,2=VERT,3=HORZ_TRI,4=VERT_TRI */
            cabac_write_fixed(cabac, (int)node->split - 1, 3);
        }
    }

    if (node->split == VCX_SPLIT_NONE) {
        encode_leaf_block(enc, node, src, src_stride,
                          recon_frame, recon_stride,
                          ref_frame, frame_type,
                          qp, lambda, cabac, ctx_states,
                          perceptual_qp_en);
        return;
    }

    for (int i = 0; i < node->num_children; i++) {
        if (node->children[i]) {
            encode_partition_tree(enc, node->children[i],
                                 src, src_stride,
                                 recon_frame, recon_stride,
                                 ref_frame, frame_type,
                                 qp, lambda, cabac, ctx_states,
                                 perceptual_qp_en);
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
    if (!enc) return NULL;

    enc->params = *params;
    enc->frame_num = 0;
    enc->num_ref_frames = 0;

    vcx_rc_init(enc);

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
    if (!encoder) return;

    for (int i = 0; i < encoder->num_ref_frames; i++)
        vcx_frame_free(encoder->ref_frames[i]);

    vcx_free(encoder->coeff_buf);
    vcx_free(encoder->residual_buf);
    vcx_free(encoder->recon_buf);
    vcx_free(encoder);
}

vcx_error vcx_encoder_encode(vcx_encoder *encoder,
                              const vcx_frame *frame,
                              vcx_packet *pkt)
{
    if (!encoder || !frame || !pkt)
        return VCX_ERR_INVALID_PARAM;

    memset(pkt, 0, sizeof(*pkt));

    int fw = encoder->params.width;
    int fh = encoder->params.height;
    int ctu_size = 64;
    int nn_filter_en = encoder->params.neural_intra; /* disabled by default; untrained weights hurt quality */
    int perceptual_qp_en = encoder->params.perceptual_opt;

    /* Frame type */
    vcx_frame_type type;
    if (encoder->frame_num == 0 ||
        encoder->frame_num % encoder->params.keyint == 0)
        type = VCX_FRAME_I;
    else
        type = VCX_FRAME_P;

    /* QP and lambda */
    int qp = (int)(vcx_rc_get_qp(encoder, type) + 0.5);
    if (qp < 0) qp = 0;
    if (qp > 51) qp = 51;
    double lambda = 0.85 * pow(2.0, (qp - 12.0) / 3.0);

    /* Output buffer */
    uint8_t *out_buf = vcx_malloc(VCX_MAX_FRAME_BYTES);
    if (!out_buf) return VCX_ERR_ALLOC;
    memset(out_buf, 0, VCX_MAX_FRAME_BYTES);

    vcx_bs bs;
    vcx_bs_init_write(&bs, out_buf, VCX_MAX_FRAME_BYTES);

    /* SPS + PPS for keyframes */
    if (type == VCX_FRAME_I) {
        write_sps(&bs, &encoder->params);
        write_pps(&bs, qp, nn_filter_en, perceptual_qp_en);
    }

    /* Slice header */
    write_nal_header(&bs, type == VCX_FRAME_I ? VCX_NAL_IDR : VCX_NAL_TRAIL);
    vcx_bs_write_ue(&bs, (uint32_t)type);
    vcx_bs_write_ue(&bs, (uint32_t)qp);
    vcx_bs_write_ue(&bs, (uint32_t)encoder->frame_num);

    /* CABAC init */
    size_t cabac_start = vcx_bs_bytes_written(&bs);
    uint8_t *cabac_buf = out_buf + cabac_start;
    size_t cabac_capacity = VCX_MAX_FRAME_BYTES - cabac_start;

    vcx_cabac_ctx cabac;
    vcx_cabac_init(&cabac, cabac_buf, cabac_capacity);

    uint8_t ctx_states[VCX_NUM_CTX_TOTAL];
    memset(ctx_states, 64, sizeof(ctx_states));

    /* Reconstruction buffer */
    uint8_t *recon_y = vcx_calloc(fw * fh, 1);
    if (!recon_y) {
        vcx_free(out_buf);
        return VCX_ERR_ALLOC;
    }

    /* Reference frame */
    const vcx_frame *ref_frame = NULL;
    if (type != VCX_FRAME_I && encoder->num_ref_frames > 0)
        ref_frame = encoder->ref_frames[0];

    const uint8_t *src_y = frame->planes[0];
    int src_stride = frame->stride[0];

    /* ---- Encode CTUs ---- */
    int ctu_rows = (fh + ctu_size - 1) / ctu_size;
    int ctu_cols = (fw + ctu_size - 1) / ctu_size;

    for (int ctu_y = 0; ctu_y < ctu_rows; ctu_y++) {
        for (int ctu_x = 0; ctu_x < ctu_cols; ctu_x++) {
            int cx = ctu_x * ctu_size;
            int cy = ctu_y * ctu_size;

            vcx_partition_node *root = vcx_partition_alloc(
                cx, cy, ctu_size, ctu_size, 0);
            if (!root) continue;

            vcx_partition_ctu(root, src_y, src_stride, fw, fh);

            encode_partition_tree(encoder, root,
                                 src_y, src_stride,
                                 recon_y, fw,
                                 ref_frame, type,
                                 qp, lambda,
                                 &cabac, ctx_states,
                                 perceptual_qp_en);

            vcx_partition_free(root);
        }

        /* Deblocking at CTU row boundaries */
        int beta = derive_beta(qp);
        int tc = derive_tc(qp);
        if (beta > 0 && tc > 0) {
            int row_y = ctu_y * ctu_size;
            if (row_y > 0) {
                for (int x = 0; x < fw - 3; x += 4)
                    vcx_deblock_edge_h(recon_y + row_y * fw + x, fw,
                                       beta, tc);
            }
            for (int ci = 1; ci < ctu_cols; ci++) {
                int col_x = ci * ctu_size;
                if (col_x < fw && col_x >= 3) {
                    int y_start = row_y;
                    int y_end = row_y + ctu_size;
                    if (y_end > fh) y_end = fh;
                    for (int vy = y_start; vy < y_end - 3; vy += 4)
                        vcx_deblock_edge_v(recon_y + vy * fw + col_x,
                                           fw, beta, tc);
                }
            }
        }
    }

    /* NN in-loop filter (deterministic, applied in both encoder and decoder) */
    if (nn_filter_en) {
        vcx_nn_filter_model nn_filt;
        vcx_nn_filter_init(&nn_filt);
        uint8_t *nn_out = vcx_malloc(fw * fh);
        if (nn_out) {
            vcx_nn_filter_apply(recon_y, nn_out, fw, fw, fh, &nn_filt);
            memcpy(recon_y, nn_out, (size_t)(fw * fh));
            vcx_free(nn_out);
        }
    }

    /* Finish CABAC */
    vcx_cabac_finish(&cabac);

    /* Output packet */
    size_t cabac_bytes = cabac.buf_pos;
    size_t total_bytes = cabac_start + cabac_bytes;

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

    vcx_rc_update(encoder, (int64_t)(total_bytes * 8), type);

    /* Film grain estimation (encoder-side only, no bitstream effect) */
    if (encoder->params.perceptual_opt) {
        vcx_grain_params grain_p;
        vcx_grain_init_default(&grain_p);
        vcx_grain_estimate(src_y, recon_y, fw, fw, fh, &grain_p);
    }

    /* Store reconstruction as reference */
    if (encoder->num_ref_frames >= VCX_MAX_REF_FRAMES) {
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
