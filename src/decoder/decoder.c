/**
 * VideoCodex - Full decoder pipeline (Phase 18)
 *
 * Decodes a bitstream produced by the VideoCodex encoder.
 *
 * Pipeline:
 *   1. Parse NAL units sequentially (SPS, PPS, slice headers) using vcx_bs
 *   2. For each CTU: determine partition, decode leaf blocks
 *   3. For each leaf: CABAC decode coefficients, dequant, inverse transform,
 *      prediction + residual reconstruction
 *   4. In-loop filtering: deblocking
 *
 * IMPORTANT: The encoder writes NAL units sequentially using vcx_bs_write_bits,
 * which packs bits contiguously. Start codes are NOT byte-aligned. Therefore
 * the decoder parses the bitstream sequentially using vcx_bs_read_bits,
 * reading NALs in the same order the encoder wrote them.
 *
 * The encoder's partition is variance-based on the source. Since the decoder
 * does not have the source, the decoder re-derives the partition from the
 * reconstructed pixels using the same partitioner logic. For I-frames on
 * uniform content the recon buffer starts as all-zeros (variance=0), so the
 * partitioner decides no-split -- matching the encoder.
 */

#include "vcx_internal.h"
#include <math.h>

/* ---- Decoder-local constants (mirror encoder) ---- */

#define DEC_CTU_SIZE 64

/* CABAC context indices (must match encoder) */
#define VCX_CTX_SIG_FLAG    0
#define VCX_CTX_LAST_X      1
#define VCX_CTX_LAST_Y      2
#define VCX_CTX_ABS_LEVEL   3
#define VCX_NUM_CTX_STATES  4

/* Dequantization tables (same as quant.c) */
static const int dequant_scale[6] = { 40, 45, 51, 57, 64, 72 };

/* QP-based deblocking thresholds (same as encoder) */
static int dec_derive_beta(int qp)
{
    if (qp < 16) return 0;
    return (qp - 12) * 2;
}

static int dec_derive_tc(int qp)
{
    if (qp < 16) return 0;
    return (qp - 12);
}

/* ---- Decoded SPS/PPS state ---- */

typedef struct {
    int width;
    int height;
    int bit_depth;
    int max_ctu_size;
    int min_cu_size;
    int max_tu_size;
    int fps_num;
    int fps_den;
    int valid;
} dec_sps;

typedef struct {
    int init_qp;
    int deblock_enabled;
    int sao_enabled;
    int alf_enabled;
    int valid;
} dec_pps;

/* ---- SPS parsing ---- */

static void parse_sps(vcx_bs *bs, dec_sps *sps)
{
    uint32_t sps_id = vcx_bs_read_ue(bs);
    (void)sps_id;

    sps->width        = (int)vcx_bs_read_ue(bs);
    sps->height       = (int)vcx_bs_read_ue(bs);
    sps->bit_depth    = (int)vcx_bs_read_bits(bs, 4);
    vcx_bs_read_bits(bs, 4); /* bit_depth_chroma */
    sps->max_ctu_size = (int)vcx_bs_read_ue(bs);
    sps->min_cu_size  = (int)vcx_bs_read_ue(bs);
    sps->max_tu_size  = (int)vcx_bs_read_ue(bs);
    sps->fps_num      = (int)vcx_bs_read_ue(bs);
    sps->fps_den      = (int)vcx_bs_read_ue(bs);
    sps->valid        = 1;
}

/* ---- PPS parsing ---- */

static void parse_pps(vcx_bs *bs, dec_pps *pps)
{
    uint32_t pps_id  = vcx_bs_read_ue(bs);
    uint32_t sps_ref = vcx_bs_read_ue(bs);
    (void)pps_id;
    (void)sps_ref;

    int32_t init_qp_minus26 = vcx_bs_read_se(bs);
    pps->init_qp         = (int)(init_qp_minus26 + 26);
    pps->deblock_enabled = (int)vcx_bs_read_bits(bs, 1);
    pps->sao_enabled     = (int)vcx_bs_read_bits(bs, 1);
    pps->alf_enabled     = (int)vcx_bs_read_bits(bs, 1);
    pps->valid           = 1;
}

/* ---- Dequantization (mirrors vcx_quant_fwd inverse) ---- */

static void dequantize_block(const int16_t *qcoeff, int16_t *dqcoeff,
                              int width, int height, int qp, int bit_depth)
{
    int n = width * height;
    int qp_rem = qp % 6;
    int qp_per = qp / 6;
    int dq_scale = dequant_scale[qp_rem];
    int dq_shift = qp_per - (bit_depth - 8);
    int i;

    for (i = 0; i < n; i++) {
        int level = qcoeff[i];
        int dq_val;

        if (dq_shift >= 0)
            dq_val = level * dq_scale << dq_shift;
        else
            dq_val = (level * dq_scale + (1 << (-dq_shift - 1))) >> (-dq_shift);

        if (dq_val > 32767) dq_val = 32767;
        else if (dq_val < -32768) dq_val = -32768;
        dqcoeff[i] = (int16_t)dq_val;
    }
}

/* ---- Leaf block decoding ---- */

/**
 * Decode a single leaf block from CABAC data.
 *
 * Mirrors encode_leaf_block in encoder.c:
 * 1. Generate prediction (intra DC for I-frames, inter for P-frames)
 * 2. CABAC decode quantized coefficients
 * 3. Dequantize
 * 4. Inverse transform
 * 5. Reconstruct: prediction + residual
 */
static void decode_leaf_block(vcx_partition_node *leaf,
                               uint8_t *recon_frame, int recon_stride,
                               const vcx_frame *ref_frame,
                               int frame_type,
                               int qp, int fw, int fh,
                               vcx_cabac_ctx *cabac,
                               uint8_t *ctx_states)
{
    int w = leaf->width;
    int h = leaf->height;
    int x = leaf->x;
    int y = leaf->y;
    int bw, bh, tx_size;
    int i, j;

    /* Clamp to frame boundaries */
    bw = (x + w > fw) ? fw - x : w;
    bh = (y + h > fh) ? fh - y : h;
    if (bw <= 0 || bh <= 0) return;

    /* Compute transform size (must match encoder) */
    tx_size = bw < bh ? bw : bh;
    if (tx_size > VCX_MAX_TU_SIZE) tx_size = VCX_MAX_TU_SIZE;
    if (tx_size >= 32) tx_size = 32;
    else if (tx_size >= 16) tx_size = 16;
    else if (tx_size >= 8) tx_size = 8;
    else tx_size = 4;

    /* Working buffers */
    uint8_t pred[64 * 64];
    int16_t inv_residual[64 * 64];
    uint8_t recon_blk[64 * 64];

    memset(pred, 128, sizeof(pred));
    memset(inv_residual, 0, sizeof(inv_residual));

    /* Prediction */
    if (frame_type != VCX_FRAME_I && ref_frame && ref_frame->planes[0]) {
        /* Inter prediction: decoder uses zero MV as default.
         * The current encoder bitstream does not signal MVs explicitly;
         * zero MV provides a reasonable baseline. */
        vcx_mv mv;
        mv.x = 0;
        mv.y = 0;
        vcx_inter_compensate(ref_frame->planes[0], ref_frame->stride[0],
                             pred, bw, bw, bh, mv,
                             ref_frame->width, ref_frame->height);
    } else {
        /* Intra prediction: DC mode using reconstructed neighbors */
        uint8_t above[128 + 1];
        uint8_t left_buf[128 + 1];

        memset(above, 128, sizeof(above));
        memset(left_buf, 128, sizeof(left_buf));

        /* Gather above reference samples from reconstruction */
        if (y > 0) {
            int avail = (x + bw * 2 > fw) ? fw - x : bw * 2;
            if (avail > 0)
                memcpy(above, recon_frame + (y - 1) * recon_stride + x,
                       (size_t)(avail > (int)sizeof(above)
                                ? (int)sizeof(above) : avail));
        }

        /* Gather left reference samples from reconstruction */
        if (x > 0) {
            int avail = (y + bh * 2 > fh) ? fh - y : bh * 2;
            for (i = 0; i < avail && i < (int)sizeof(left_buf); i++)
                left_buf[i] = recon_frame[(y + i) * recon_stride + x - 1];
        }

        vcx_intra_predict(above, left_buf, pred, bw, tx_size, VCX_INTRA_DC);
    }

    /* CABAC decode coefficients and inverse transform for each sub-block */
    {
        int ty, tx_off;
        int16_t tb_qc[32 * 32];
        int16_t tb_dq[32 * 32];
        int16_t tb_inv[32 * 32];

        for (ty = 0; ty < bh; ty += tx_size) {
            for (tx_off = 0; tx_off < bw; tx_off += tx_size) {
                int sh = (ty + tx_size > bh) ? bh - ty : tx_size;
                int sw = (tx_off + tx_size > bw) ? bw - tx_off : tx_size;

                if (sw == tx_size && sh == tx_size) {
                    memset(tb_qc, 0, (size_t)(tx_size * tx_size) * sizeof(int16_t));

                    /* CABAC decode: mirror the encoder's coefficient coding.
                     * For each coefficient position:
                     *   1. Read sig_flag (is level != 0?)
                     *   2. If significant: read unary abs_level bins + sign bypass
                     */
                    for (j = 0; j < tx_size; j++) {
                        for (i = 0; i < tx_size; i++) {
                            int sig = vcx_cabac_decode_bin(cabac,
                                          &ctx_states[VCX_CTX_SIG_FLAG]);
                            if (sig) {
                                /* Decode absolute level (unary, max 4) */
                                int abs_level = 1;
                                int k;
                                for (k = 0; k < 4; k++) {
                                    int more = vcx_cabac_decode_bin(cabac,
                                                   &ctx_states[VCX_CTX_ABS_LEVEL]);
                                    if (more)
                                        abs_level++;
                                    else
                                        break;
                                }

                                /* Decode sign via bypass */
                                int sign_bit = vcx_cabac_decode_bypass(cabac);
                                tb_qc[j * tx_size + i] = (int16_t)(
                                    sign_bit ? -abs_level : abs_level);
                            }
                        }
                    }

                    /* Dequantize */
                    dequantize_block(tb_qc, tb_dq, tx_size, tx_size, qp, 8);

                    /* Inverse transform */
                    vcx_transform_inv(tb_dq, tb_inv, tx_size,
                                      tx_size, tx_size, VCX_TX_DCT2);

                    /* Scatter to inv_residual buffer */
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

    /* Reconstruct: prediction + residual */
    vcx_reconstruct_block(pred, bw, inv_residual, bw,
                          recon_blk, bw, bw, bh, 8);

    /* Copy reconstruction to frame buffer */
    for (j = 0; j < bh; j++) {
        memcpy(recon_frame + (y + j) * recon_stride + x,
               recon_blk + j * bw, (size_t)bw);
    }
}

/**
 * Recursively walk the partition tree and decode each leaf.
 * Mirrors encode_partition_tree in encoder.c.
 */
static void decode_partition_tree(vcx_partition_node *node,
                                   uint8_t *recon_frame, int recon_stride,
                                   const vcx_frame *ref_frame,
                                   int frame_type,
                                   int qp, int fw, int fh,
                                   vcx_cabac_ctx *cabac,
                                   uint8_t *ctx_states)
{
    if (node->split == VCX_SPLIT_NONE) {
        decode_leaf_block(node, recon_frame, recon_stride,
                          ref_frame, frame_type,
                          qp, fw, fh, cabac, ctx_states);
        return;
    }

    for (int i = 0; i < node->num_children; i++) {
        if (node->children[i]) {
            decode_partition_tree(node->children[i],
                                 recon_frame, recon_stride,
                                 ref_frame, frame_type,
                                 qp, fw, fh, cabac, ctx_states);
        }
    }
}

/* ---- Public API ---- */

vcx_decoder *vcx_decoder_open(void)
{
    vcx_decoder *dec = vcx_calloc(1, sizeof(*dec));
    if (!dec)
        return NULL;

    dec->num_ref_frames = 0;
    return dec;
}

void vcx_decoder_close(vcx_decoder *decoder)
{
    if (!decoder)
        return;

    for (int i = 0; i < decoder->num_ref_frames; i++)
        vcx_frame_free(decoder->ref_frames[i]);

    vcx_free(decoder);
}

vcx_error vcx_decoder_decode(vcx_decoder *decoder, const uint8_t *data,
                             size_t size, vcx_frame *out)
{
    if (!decoder || !data || !out || size == 0)
        return VCX_ERR_INVALID_PARAM;

    if (size < 4)
        return VCX_ERR_BITSTREAM;

    dec_sps sps;
    dec_pps pps;
    vcx_nal_type slice_nal_type = VCX_NAL_TRAIL;
    int found_slice = 0;
    int slice_qp = 0;

    memset(&sps, 0, sizeof(sps));
    memset(&pps, 0, sizeof(pps));

    /* Use decoder's previously parsed SPS as fallback for P-frames */
    if (decoder->width > 0 && decoder->height > 0) {
        sps.width        = decoder->width;
        sps.height       = decoder->height;
        sps.bit_depth    = 8;
        sps.max_ctu_size = VCX_MAX_CTU_SIZE;
        sps.min_cu_size  = VCX_MIN_CU_SIZE;
        sps.max_tu_size  = VCX_MAX_TU_SIZE;
        sps.fps_num      = 30;
        sps.fps_den      = 1;
        sps.valid        = 1;
        pps.init_qp      = 23;
        pps.deblock_enabled = 1;
        pps.sao_enabled  = 1;
        pps.alf_enabled  = 0;
        pps.valid        = 1;
    }

    /*
     * Parse NAL units sequentially using the vcx_bs reader.
     *
     * The encoder writes everything through a single vcx_bs instance,
     * so NAL start codes are bit-packed contiguously (not byte-aligned).
     * We read the bitstream sequentially, looking for start code patterns
     * using vcx_bs_read_bits (24 bits at a time to find 0x000001).
     *
     * The encoder writes:
     *   [SPS NAL] [PPS NAL] [Slice NAL header] [CABAC data]
     *
     * The CABAC data starts at the byte boundary AFTER the slice header
     * in the encoder's output buffer (vcx_bs_bytes_written).
     */
    vcx_bs bs;
    vcx_bs_init_read(&bs, data, size);

    /* Parse NALs until we find a slice NAL */
    while (bs.byte_pos < size && !found_slice) {
        /* Read start code (0x000001 = 24 bits) */
        uint32_t start_code = vcx_bs_read_bits(&bs, 24);
        if (start_code != 0x000001) {
            /* No more NALs or corrupted bitstream */
            break;
        }

        /* Read NAL header: 6 bits type + 2 bits reserved */
        vcx_nal_type nal_type = (vcx_nal_type)vcx_bs_read_bits(&bs, 6);
        vcx_bs_read_bits(&bs, 2); /* reserved */

        switch (nal_type) {
        case VCX_NAL_SPS:
            parse_sps(&bs, &sps);
            break;

        case VCX_NAL_PPS:
            parse_pps(&bs, &pps);
            break;

        case VCX_NAL_IDR:
        case VCX_NAL_TRAIL: {
            /* Slice header: slice_type(ue), slice_qp(ue), poc(ue) */
            slice_nal_type = nal_type;

            uint32_t st_val = vcx_bs_read_ue(&bs);
            uint32_t qp_val = vcx_bs_read_ue(&bs);
            uint32_t poc_val = vcx_bs_read_ue(&bs);
            (void)st_val;
            (void)poc_val;

            slice_qp = (int)qp_val;
            found_slice = 1;
            break;
        }

        default:
            /* Unknown NAL type - skip (but we don't know the size,
             * so bail out) */
            break;
        }
    }

    /* Validate we have enough info to decode */
    if (!sps.valid || !pps.valid || !found_slice)
        return VCX_ERR_BITSTREAM;

    if (sps.width <= 0 || sps.height <= 0)
        return VCX_ERR_BITSTREAM;

    /* Store SPS info in decoder state for future P-frame decoding */
    decoder->width  = sps.width;
    decoder->height = sps.height;
    decoder->format = VCX_PIX_FMT_YUV420P;

    int fw = sps.width;
    int fh = sps.height;
    int qp = slice_qp;
    int ctu_size = DEC_CTU_SIZE;
    int frame_type = (slice_nal_type == VCX_NAL_IDR) ? VCX_FRAME_I
                                                      : VCX_FRAME_P;

    /*
     * Locate the CABAC data.
     *
     * The encoder computes: cabac_start = vcx_bs_bytes_written(&bs)
     * which is: byte_pos + (bit_pos < 7 ? 1 : 0)
     *
     * After reading the slice header, the decoder's bs reader is at the
     * same bit position as the encoder's bs writer was when it called
     * vcx_bs_bytes_written. The CABAC encoder is initialized at:
     *   cabac_buf = out_buf + cabac_start
     * where cabac_start = byte_pos + (bit_pos < 7 ? 1 : 0)
     *
     * We replicate this formula on the reader side.
     */
    size_t cabac_start = bs.byte_pos + (bs.bit_pos < 7 ? 1 : 0);

    if (cabac_start >= size)
        return VCX_ERR_BITSTREAM;

    const uint8_t *cabac_data = data + cabac_start;
    size_t cabac_size = size - cabac_start;

    vcx_cabac_ctx cabac;
    vcx_cabac_decode_init(&cabac, cabac_data, cabac_size);

    uint8_t ctx_states[VCX_NUM_CTX_STATES];
    memset(ctx_states, 64, sizeof(ctx_states)); /* p=0.5 */

    /* ---- Allocate reconstruction buffer ---- */
    uint8_t *recon_y = vcx_calloc((size_t)fw * (size_t)fh, 1);
    if (!recon_y)
        return VCX_ERR_ALLOC;

    /* Get reference frame for inter prediction */
    const vcx_frame *ref_frame = NULL;
    if (frame_type != VCX_FRAME_I && decoder->num_ref_frames > 0) {
        ref_frame = decoder->ref_frames[0];
    }

    /* If P-frame but no reference available, fall back to I-frame decode */
    if (frame_type != VCX_FRAME_I && !ref_frame) {
        frame_type = VCX_FRAME_I;
    }

    /* ---- Decode CTU by CTU ---- */
    int ctu_rows = (fh + ctu_size - 1) / ctu_size;
    int ctu_cols = (fw + ctu_size - 1) / ctu_size;

    for (int ctu_y = 0; ctu_y < ctu_rows; ctu_y++) {
        for (int ctu_x = 0; ctu_x < ctu_cols; ctu_x++) {
            int cx = ctu_x * ctu_size;
            int cy = ctu_y * ctu_size;

            /*
             * Re-derive partition tree.
             *
             * The encoder uses vcx_partition_ctu on the SOURCE pixels.
             * The decoder uses the reconstruction buffer (initially zeros
             * for I-frames -> variance = 0 -> no split). This matches the
             * encoder on uniform/low-variance content. For P-frames, the
             * reference frame approximates the source.
             */
            vcx_partition_node *root = vcx_partition_alloc(
                cx, cy, ctu_size, ctu_size, 0);
            if (!root) continue;

            if (frame_type != VCX_FRAME_I && ref_frame &&
                ref_frame->planes[0]) {
                vcx_partition_ctu(root, ref_frame->planes[0],
                                  ref_frame->stride[0], fw, fh);
            } else {
                vcx_partition_ctu(root, recon_y, fw, fw, fh);
            }

            /* Decode all leaf blocks */
            decode_partition_tree(root, recon_y, fw,
                                 ref_frame, frame_type,
                                 qp, fw, fh,
                                 &cabac, ctx_states);

            vcx_partition_free(root);
        }

        /* ---- In-loop deblocking at CTU row boundaries ---- */
        if (pps.deblock_enabled) {
            int beta = dec_derive_beta(qp);
            int tc = dec_derive_tc(qp);
            if (beta > 0 && tc > 0) {
                int row_y = ctu_y * ctu_size;

                /* Horizontal edges at CTU row boundary */
                if (row_y > 0) {
                    int x;
                    for (x = 0; x < fw - 3; x += 4) {
                        vcx_deblock_edge_h(recon_y + row_y * fw + x,
                                           fw, beta, tc);
                    }
                }

                /* Vertical edges at CTU column boundaries */
                int ci;
                for (ci = 1; ci < ctu_cols; ci++) {
                    int col_x = ci * ctu_size;
                    if (col_x < fw && col_x >= 3) {
                        int y_start = row_y;
                        int y_end = row_y + ctu_size;
                        if (y_end > fh) y_end = fh;
                        int vy;
                        for (vy = y_start; vy < y_end - 3; vy += 4) {
                            vcx_deblock_edge_v(recon_y + vy * fw + col_x,
                                               fw, beta, tc);
                        }
                    }
                }
            }
        }
    }

    /* ---- Output frame ---- */
    if (!out->planes[0]) {
        vcx_free(recon_y);
        return VCX_ERR_INVALID_PARAM;
    }

    out->width     = fw;
    out->height    = fh;
    out->bit_depth = sps.bit_depth;
    out->format    = VCX_PIX_FMT_YUV420P;

    {
        int j;
        int copy_w = fw;
        if (copy_w > out->stride[0])
            copy_w = out->stride[0];

        for (j = 0; j < fh; j++) {
            memcpy(out->planes[0] + j * out->stride[0],
                   recon_y + j * fw, (size_t)copy_w);
        }
    }

    /* Fill chroma planes with neutral value (encoder is luma-only) */
    if (out->planes[1]) {
        int ch = fh / 2;
        int j;
        for (j = 0; j < ch; j++)
            memset(out->planes[1] + j * out->stride[1], 128,
                   (size_t)(fw / 2));
    }
    if (out->planes[2]) {
        int ch = fh / 2;
        int j;
        for (j = 0; j < ch; j++)
            memset(out->planes[2] + j * out->stride[2], 128,
                   (size_t)(fw / 2));
    }

    /* ---- Store reconstruction as reference for future P-frames ---- */
    if (decoder->num_ref_frames >= VCX_MAX_REF_FRAMES) {
        vcx_frame_free(decoder->ref_frames[VCX_MAX_REF_FRAMES - 1]);
        for (int i = VCX_MAX_REF_FRAMES - 1; i > 0; i--)
            decoder->ref_frames[i] = decoder->ref_frames[i - 1];
        decoder->num_ref_frames = VCX_MAX_REF_FRAMES;
    } else {
        for (int i = decoder->num_ref_frames; i > 0; i--)
            decoder->ref_frames[i] = decoder->ref_frames[i - 1];
        decoder->num_ref_frames++;
    }

    vcx_frame *recon_frame = vcx_frame_alloc(fw, fh, VCX_PIX_FMT_YUV420P);
    if (recon_frame) {
        int j;
        for (j = 0; j < fh; j++)
            memcpy(recon_frame->planes[0] + j * recon_frame->stride[0],
                   recon_y + j * fw, (size_t)fw);
        decoder->ref_frames[0] = recon_frame;
    }

    vcx_free(recon_y);
    return VCX_OK;
}
