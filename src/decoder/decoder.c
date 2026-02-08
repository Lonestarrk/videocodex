/**
 * VideoCodex - Full decoder pipeline
 *
 * Decodes bitstreams produced by the VideoCodex encoder.
 *
 * Pipeline per leaf block:
 *   1. Parse mode info from CABAC (intra_mode / skip / MV / CIIP)
 *   2. Generate prediction (intra, inter, NN intra, or CIIP)
 *   3. If not skip: CABAC decode coefficients, depquant dequant,
 *      LFNST inverse, inverse DCT-2
 *   4. Reconstruct: prediction + residual
 *
 * Frame-level post-processing:
 *   - Deblocking filter
 *   - NN in-loop filter (if PPS flag set)
 *
 * Bitstream syntax per CTU node (recursive, must match encoder):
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
 *     [if !skip] per-TB VVC-style structured coefficient coding
 */

#include "vcx_internal.h"
#include <math.h>

#define DEC_CTU_SIZE 64

/* CABAC context indices (must match encoder) */
#define VCX_CTX_INTRA_FLAG  (VCX_COEFF_NUM_CTX)       /* 59 */
#define VCX_CTX_SKIP_FLAG   (VCX_COEFF_NUM_CTX + 1)   /* 60 */
#define VCX_NUM_CTX_TOTAL   (VCX_COEFF_NUM_CTX + 2)   /* 61 */

/* ---- CABAC bypass helpers ---- */

static int cabac_read_fixed(vcx_cabac_ctx *c, int bits)
{
    int val = 0;
    for (int i = bits - 1; i >= 0; i--) {
        int bit = vcx_cabac_decode_bypass(c);
        val |= (bit << i);
    }
    return val;
}

static int cabac_read_signed(vcx_cabac_ctx *c, int abs_bits)
{
    int sign = vcx_cabac_decode_bypass(c);
    int abs_val = cabac_read_fixed(c, abs_bits);
    return sign ? -abs_val : abs_val;
}

/* ---- Depquant state-dependent dequantization ---- */

#define DEPQUANT_NUM_STATES 4

static const int depquant_state_trans[DEPQUANT_NUM_STATES][2] = {
    { 0, 2 }, { 2, 0 }, { 1, 3 }, { 3, 1 }
};

static const int depquant_state_quant[DEPQUANT_NUM_STATES] = { 0, 0, 1, 1 };

static const int dequant_scale[6] = { 40, 45, 51, 57, 64, 72 };

/**
 * Compute dequantized value for one coefficient given the depquant state.
 * Q0 (quantizer=0): level * step
 * Q1 (quantizer=1): level * step + step/2
 */
static int depquant_dequant_one(int level, int quantizer,
                                 int dq_scale, int dq_shift)
{
    int abs_level = (level < 0) ? -level : level;
    int sign = (level < 0) ? -1 : (level > 0) ? 1 : 0;
    int dq_val;

    if (abs_level == 0) return 0;

    if (dq_shift >= 0)
        dq_val = abs_level * dq_scale << dq_shift;
    else
        dq_val = (abs_level * dq_scale + (1 << (-dq_shift - 1))) >> (-dq_shift);

    if (quantizer == 1) {
        int half_step;
        if (dq_shift >= 0)
            half_step = (dq_scale << dq_shift) / 2;
        else {
            half_step = (dq_scale / 2 + (1 << (-dq_shift - 1))) >> (-dq_shift);
            if (half_step < 1) half_step = 1;
        }
        dq_val += half_step;
    }

    dq_val = sign * dq_val;
    if (dq_val > 32767) dq_val = 32767;
    else if (dq_val < -32768) dq_val = -32768;
    return dq_val;
}

/**
 * Dequantize a block using dependent quantization state machine.
 * Processes coefficients in raster order, matching the encoder's
 * depquant_trellis output ordering.
 */
static void depquant_dequantize(const int16_t *qcoeff, int16_t *dqcoeff,
                                 int width, int height, int qp, int bit_depth)
{
    int n = width * height;
    int qp_rem = qp % 6;
    int qp_per = qp / 6;
    int dq_scale_val = dequant_scale[qp_rem];
    int dq_shift = qp_per - (bit_depth - 8);
    int state = 0;

    for (int i = 0; i < n; i++) {
        int level = qcoeff[i];
        int quantizer = depquant_state_quant[state];
        dqcoeff[i] = (int16_t)depquant_dequant_one(
            level, quantizer, dq_scale_val, dq_shift);

        int abs_level = level < 0 ? -level : level;
        int parity = abs_level & 1;
        state = depquant_state_trans[state][parity];
    }
}

/* ---- Deblocking thresholds ---- */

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

/* ---- SPS / PPS state ---- */

typedef struct {
    int width, height, bit_depth;
    int max_ctu_size, min_cu_size, max_tu_size;
    int fps_num, fps_den;
    int valid;
} dec_sps;

typedef struct {
    int init_qp;
    int deblock_enabled;
    int sao_enabled;
    int alf_enabled;
    int nn_filter_enabled;
    int perceptual_qp_enabled;
    int valid;
} dec_pps;

/* ---- SPS / PPS parsing ---- */

static void parse_sps(vcx_bs *bs, dec_sps *sps)
{
    vcx_bs_read_ue(bs); /* sps_id */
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

static void parse_pps(vcx_bs *bs, dec_pps *pps)
{
    vcx_bs_read_ue(bs); /* pps_id */
    vcx_bs_read_ue(bs); /* sps_id ref */

    int32_t init_qp_minus26 = vcx_bs_read_se(bs);
    pps->init_qp              = (int)(init_qp_minus26 + 26);
    pps->deblock_enabled      = (int)vcx_bs_read_bits(bs, 1);
    pps->sao_enabled          = (int)vcx_bs_read_bits(bs, 1);
    pps->alf_enabled          = (int)vcx_bs_read_bits(bs, 1);
    pps->nn_filter_enabled    = (int)vcx_bs_read_bits(bs, 1);
    pps->perceptual_qp_enabled = (int)vcx_bs_read_bits(bs, 1);
    pps->valid                = 1;
}

/* Coefficient decoding uses vcx_coeff_decode() from coeff_coding.c */

/* ---- Mode parsing ---- */

typedef struct {
    int is_intra;
    int intra_mode;
    int use_skip;
    int is_ciip;
    vcx_mv mv;
} dec_block_mode;

static void parse_block_mode(vcx_cabac_ctx *cabac, uint8_t *ctx_states,
                              int frame_type, dec_block_mode *mode)
{
    mode->is_intra = 1;
    mode->intra_mode = VCX_INTRA_DC;
    mode->use_skip = 0;
    mode->is_ciip = 0;
    mode->mv.x = 0;
    mode->mv.y = 0;

    /* P-frame: read intra flag */
    if (frame_type != VCX_FRAME_I)
        mode->is_intra = vcx_cabac_decode_bin(cabac,
                              &ctx_states[VCX_CTX_INTRA_FLAG]);

    if (mode->is_intra) {
        mode->intra_mode = cabac_read_fixed(cabac, 7);
    } else {
        mode->use_skip = vcx_cabac_decode_bin(cabac,
                              &ctx_states[VCX_CTX_SKIP_FLAG]);
        if (!mode->use_skip) {
            mode->is_ciip = vcx_cabac_decode_bypass(cabac);
            mode->mv.x = (int16_t)cabac_read_signed(cabac, 7);
            mode->mv.y = (int16_t)cabac_read_signed(cabac, 7);
        }
    }
}

/* ---- Prediction generation ---- */

static void generate_prediction(const dec_block_mode *mode,
                                  uint8_t *pred, int bw, int bh,
                                  int tx_size,
                                  const uint8_t *above,
                                  const uint8_t *left_buf,
                                  const vcx_frame *ref_frame,
                                  int fw, int fh)
{
    if (mode->is_intra) {
        if (mode->intra_mode == VCX_INTRA_NEURAL &&
            (tx_size == 4 || tx_size == 8)) {
            /* NN intra prediction */
            vcx_nn_intra_model nn_model;
            vcx_nn_intra_init(&nn_model);
            vcx_nn_intra_predict(above, left_buf, pred, bw,
                                 tx_size, &nn_model);
        } else {
            vcx_intra_predict(above, left_buf, pred, bw,
                              tx_size, mode->intra_mode);
        }
    } else if (mode->is_ciip && ref_frame && ref_frame->planes[0]) {
        vcx_ciip_predict(ref_frame->planes[0], ref_frame->stride[0],
                         above, left_buf, pred, bw, bw, bh,
                         mode->mv, ref_frame->width, ref_frame->height);
    } else if (ref_frame && ref_frame->planes[0]) {
        vcx_inter_compensate(ref_frame->planes[0], ref_frame->stride[0],
                             pred, bw, bw, bh, mode->mv,
                             ref_frame->width, ref_frame->height);
    }
}

/* ---- Leaf block decoding ---- */

static void decode_leaf_block(vcx_partition_node *leaf,
                               uint8_t *recon_frame, int recon_stride,
                               const vcx_frame *ref_frame,
                               int frame_type,
                               int qp, int fw, int fh,
                               vcx_cabac_ctx *cabac,
                               uint8_t *ctx_states,
                               int perceptual_qp_en)
{
    int x = leaf->x, y = leaf->y;
    int bw = (x + leaf->width  > fw) ? fw - x : leaf->width;
    int bh = (y + leaf->height > fh) ? fh - y : leaf->height;
    if (bw <= 0 || bh <= 0) return;

    /* Transform size (must match encoder) */
    int tx_size = bw < bh ? bw : bh;
    if (tx_size > VCX_MAX_TU_SIZE) tx_size = VCX_MAX_TU_SIZE;
    if (tx_size >= 32)      tx_size = 32;
    else if (tx_size >= 16) tx_size = 16;
    else if (tx_size >= 8)  tx_size = 8;
    else                    tx_size = 4;

    uint8_t pred[64 * 64];
    int16_t inv_residual[64 * 64];
    uint8_t recon_blk[64 * 64];
    memset(pred, 128, sizeof(pred));
    memset(inv_residual, 0, sizeof(inv_residual));

    /* Build intra reference samples from reconstruction */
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

    /* ---- Parse mode from bitstream ---- */
    dec_block_mode mode;
    parse_block_mode(cabac, ctx_states, frame_type, &mode);

    /* Parse perceptual delta QP */
    int adjusted_qp = qp;
    if (perceptual_qp_en) {
        int delta = cabac_read_signed(cabac, 4);
        adjusted_qp = qp + delta;
        if (adjusted_qp < 0) adjusted_qp = 0;
        if (adjusted_qp > 51) adjusted_qp = 51;
    }

    /* ---- Generate prediction ---- */
    generate_prediction(&mode, pred, bw, bh, tx_size,
                        above, left_buf, ref_frame, fw, fh);

    if (mode.use_skip) {
        /* Skip: prediction only */
        for (int j = 0; j < bh; j++)
            memcpy(recon_blk + j * bw, pred + j * bw, (size_t)bw);
    } else {
        /* Decode residual: coefficients + dequant + inverse transform */
        int16_t tb_qc[32 * 32], tb_dq[32 * 32], tb_inv[32 * 32];

        for (int ty = 0; ty < bh; ty += tx_size) {
            for (int tx_off = 0; tx_off < bw; tx_off += tx_size) {
                int sh = (ty + tx_size > bh) ? bh - ty : tx_size;
                int sw = (tx_off + tx_size > bw) ? bw - tx_off : tx_size;

                if (sw == tx_size && sh == tx_size) {
                    memset(tb_qc, 0,
                           (size_t)(tx_size * tx_size) * sizeof(int16_t));

                    /* CABAC decode coefficients (VVC-style structured) */
                    vcx_coeff_decode(cabac, tb_qc, tx_size, tx_size,
                                     ctx_states);

                    /* Dependent dequantization (state machine) */
                    depquant_dequantize(tb_qc, tb_dq,
                                        tx_size, tx_size, adjusted_qp, 8);

                    /* LFNST inverse (disabled: matrices are PRNG placeholders) */
                    int use_lfnst = 0;
                    if (use_lfnst) {
                        int set_idx = vcx_lfnst_set_from_mode(
                            mode.intra_mode);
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
                    vcx_transform_inv(tb_dq, tb_inv, tx_size,
                                      tx_size, tx_size, VCX_TX_DCT2);

                    for (int j = 0; j < tx_size; j++)
                        memcpy(inv_residual + (ty + j) * bw + tx_off,
                               tb_inv + j * tx_size,
                               (size_t)(tx_size * sizeof(int16_t)));
                } else {
                    for (int j = 0; j < sh; j++)
                        for (int i = 0; i < sw; i++)
                            inv_residual[(ty + j) * bw + tx_off + i] = 0;
                }
            }
        }

        vcx_reconstruct_block(pred, bw, inv_residual, bw,
                              recon_blk, bw, bw, bh, 8);
    }

    /* Copy to frame buffer */
    for (int j = 0; j < bh; j++)
        memcpy(recon_frame + (y + j) * recon_stride + x,
               recon_blk + j * bw, (size_t)bw);
}

/* ---- Partition tree: read structure from bitstream + decode leaves ---- */

static void decode_partition_tree(vcx_partition_node *node,
                                   uint8_t *recon_frame, int recon_stride,
                                   const vcx_frame *ref_frame,
                                   int frame_type,
                                   int qp, int fw, int fh,
                                   vcx_cabac_ctx *cabac,
                                   uint8_t *ctx_states,
                                   int perceptual_qp_en)
{
    int w = node->width, h = node->height;
    int x = node->x, y = node->y;

    /* Read partition structure from bitstream (must match encoder) */
    int can_split = (w >= VCX_MIN_CU_SIZE && h >= VCX_MIN_CU_SIZE &&
                     node->depth < VCX_PARTITION_MAX_DEPTH);
    int is_split = 0;
    if (can_split)
        is_split = vcx_cabac_decode_bypass(cabac);

    if (!is_split) {
        node->split = VCX_SPLIT_NONE;
        node->num_children = 0;
        decode_leaf_block(node, recon_frame, recon_stride,
                          ref_frame, frame_type,
                          qp, fw, fh, cabac, ctx_states,
                          perceptual_qp_en);
        return;
    }

    /* Read split type */
    vcx_split_type split;
    if (node->depth < 2) {
        int type_idx = cabac_read_fixed(cabac, 3);
        split = (vcx_split_type)(type_idx + 1);
    } else {
        split = VCX_SPLIT_QUAD;
    }
    node->split = split;

    /* Compute child geometry (must match partition.c) */
    int cp[4][4] = {{0}};
    int nc = 0;

    switch (split) {
    case VCX_SPLIT_QUAD: {
        int hw = w / 2, hh = h / 2;
        cp[0][0]=x;    cp[0][1]=y;    cp[0][2]=hw; cp[0][3]=hh;
        cp[1][0]=x+hw; cp[1][1]=y;    cp[1][2]=hw; cp[1][3]=hh;
        cp[2][0]=x;    cp[2][1]=y+hh; cp[2][2]=hw; cp[2][3]=hh;
        cp[3][0]=x+hw; cp[3][1]=y+hh; cp[3][2]=hw; cp[3][3]=hh;
        nc = 4;
        break;
    }
    case VCX_SPLIT_HORZ: {
        int hh = h / 2;
        cp[0][0]=x; cp[0][1]=y;    cp[0][2]=w; cp[0][3]=hh;
        cp[1][0]=x; cp[1][1]=y+hh; cp[1][2]=w; cp[1][3]=hh;
        nc = 2;
        break;
    }
    case VCX_SPLIT_VERT: {
        int hw = w / 2;
        cp[0][0]=x;    cp[0][1]=y; cp[0][2]=hw; cp[0][3]=h;
        cp[1][0]=x+hw; cp[1][1]=y; cp[1][2]=hw; cp[1][3]=h;
        nc = 2;
        break;
    }
    case VCX_SPLIT_HORZ_TRI: {
        int q = h / 4, hh = h / 2;
        cp[0][0]=x; cp[0][1]=y;        cp[0][2]=w; cp[0][3]=q;
        cp[1][0]=x; cp[1][1]=y+q;      cp[1][2]=w; cp[1][3]=hh;
        cp[2][0]=x; cp[2][1]=y+q+hh;   cp[2][2]=w; cp[2][3]=q;
        nc = 3;
        break;
    }
    case VCX_SPLIT_VERT_TRI: {
        int q = w / 4, hw = w / 2;
        cp[0][0]=x;        cp[0][1]=y; cp[0][2]=q;  cp[0][3]=h;
        cp[1][0]=x+q;      cp[1][1]=y; cp[1][2]=hw; cp[1][3]=h;
        cp[2][0]=x+q+hw;   cp[2][1]=y; cp[2][2]=q;  cp[2][3]=h;
        nc = 3;
        break;
    }
    default:
        nc = 0;
        break;
    }

    node->num_children = nc;
    for (int i = 0; i < nc; i++) {
        node->children[i] = vcx_partition_alloc(
            cp[i][0], cp[i][1], cp[i][2], cp[i][3], node->depth + 1);
        if (node->children[i]) {
            decode_partition_tree(node->children[i],
                                 recon_frame, recon_stride,
                                 ref_frame, frame_type,
                                 qp, fw, fh, cabac, ctx_states,
                                 perceptual_qp_en);
        }
    }
}

/* ---- Public API ---- */

vcx_decoder *vcx_decoder_open(void)
{
    vcx_decoder *dec = vcx_calloc(1, sizeof(*dec));
    if (!dec) return NULL;
    dec->num_ref_frames = 0;
    return dec;
}

void vcx_decoder_close(vcx_decoder *decoder)
{
    if (!decoder) return;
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

    /* Fallback from previous I-frame */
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
        pps.deblock_enabled      = 1;
        pps.sao_enabled          = 1;
        pps.alf_enabled          = 0;
        pps.nn_filter_enabled    = decoder->nn_filter_enabled;
        pps.perceptual_qp_enabled = decoder->perceptual_qp_enabled;
        pps.valid                = 1;
    }

    /* Parse NAL units sequentially */
    vcx_bs bs;
    vcx_bs_init_read(&bs, data, size);

    while (bs.byte_pos < size && !found_slice) {
        uint32_t start_code = vcx_bs_read_bits(&bs, 24);
        if (start_code != 0x000001)
            break;

        vcx_nal_type nal_type = (vcx_nal_type)vcx_bs_read_bits(&bs, 6);
        vcx_bs_read_bits(&bs, 2);

        switch (nal_type) {
        case VCX_NAL_SPS:
            parse_sps(&bs, &sps);
            break;
        case VCX_NAL_PPS:
            parse_pps(&bs, &pps);
            break;
        case VCX_NAL_IDR:
        case VCX_NAL_TRAIL: {
            slice_nal_type = nal_type;
            vcx_bs_read_ue(&bs); /* slice_type */
            slice_qp = (int)vcx_bs_read_ue(&bs);
            vcx_bs_read_ue(&bs); /* poc */
            found_slice = 1;
            break;
        }
        default:
            break;
        }
    }

    if (!sps.valid || !pps.valid || !found_slice)
        return VCX_ERR_BITSTREAM;
    if (sps.width <= 0 || sps.height <= 0)
        return VCX_ERR_BITSTREAM;

    /* Store SPS/PPS info for future P-frames */
    decoder->width  = sps.width;
    decoder->height = sps.height;
    decoder->format = VCX_PIX_FMT_YUV420P;
    decoder->nn_filter_enabled    = pps.nn_filter_enabled;
    decoder->perceptual_qp_enabled = pps.perceptual_qp_enabled;

    int fw = sps.width;
    int fh = sps.height;
    int qp = slice_qp;
    int ctu_size = DEC_CTU_SIZE;
    int frame_type = (slice_nal_type == VCX_NAL_IDR) ? VCX_FRAME_I
                                                      : VCX_FRAME_P;

    /* Locate CABAC data (same formula as encoder) */
    size_t cabac_start = bs.byte_pos + (bs.bit_pos < 7 ? 1 : 0);
    if (cabac_start >= size)
        return VCX_ERR_BITSTREAM;

    vcx_cabac_ctx cabac;
    vcx_cabac_decode_init(&cabac, data + cabac_start, size - cabac_start);

    uint8_t ctx_states[VCX_NUM_CTX_TOTAL];
    memset(ctx_states, 64, sizeof(ctx_states));

    /* Reconstruction buffer */
    uint8_t *recon_y = vcx_calloc((size_t)fw * (size_t)fh, 1);
    if (!recon_y) return VCX_ERR_ALLOC;

    /* Reference frame */
    const vcx_frame *ref_frame = NULL;
    if (frame_type != VCX_FRAME_I && decoder->num_ref_frames > 0)
        ref_frame = decoder->ref_frames[0];
    if (frame_type != VCX_FRAME_I && !ref_frame)
        frame_type = VCX_FRAME_I;

    /* ---- Decode CTUs ---- */
    int ctu_rows = (fh + ctu_size - 1) / ctu_size;
    int ctu_cols = (fw + ctu_size - 1) / ctu_size;

    for (int ctu_y = 0; ctu_y < ctu_rows; ctu_y++) {
        for (int ctu_x = 0; ctu_x < ctu_cols; ctu_x++) {
            int cx = ctu_x * ctu_size;
            int cy = ctu_y * ctu_size;

            vcx_partition_node *root = vcx_partition_alloc(
                cx, cy, ctu_size, ctu_size, 0);
            if (!root) continue;

            /* Partition structure is read from bitstream */
            decode_partition_tree(root, recon_y, fw,
                                 ref_frame, frame_type,
                                 qp, fw, fh,
                                 &cabac, ctx_states,
                                 pps.perceptual_qp_enabled);

            vcx_partition_free(root);
        }

        /* Deblocking */
        if (pps.deblock_enabled) {
            int beta = dec_derive_beta(qp);
            int tc = dec_derive_tc(qp);
            if (beta > 0 && tc > 0) {
                int row_y = ctu_y * ctu_size;
                if (row_y > 0) {
                    for (int x = 0; x < fw - 3; x += 4)
                        vcx_deblock_edge_h(recon_y + row_y * fw + x,
                                           fw, beta, tc);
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
    }

    /* NN in-loop filter (must match encoder for reference matching) */
    if (pps.nn_filter_enabled) {
        vcx_nn_filter_model nn_filt;
        vcx_nn_filter_init(&nn_filt);
        uint8_t *nn_out = vcx_malloc(fw * fh);
        if (nn_out) {
            vcx_nn_filter_apply(recon_y, nn_out, fw, fw, fh, &nn_filt);
            memcpy(recon_y, nn_out, (size_t)(fw * fh));
            vcx_free(nn_out);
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
        int copy_w = fw;
        if (copy_w > out->stride[0])
            copy_w = out->stride[0];
        for (int j = 0; j < fh; j++)
            memcpy(out->planes[0] + j * out->stride[0],
                   recon_y + j * fw, (size_t)copy_w);
    }

    /* Fill chroma with neutral (luma-only encoder) */
    if (out->planes[1]) {
        int ch = fh / 2;
        for (int j = 0; j < ch; j++)
            memset(out->planes[1] + j * out->stride[1], 128,
                   (size_t)(fw / 2));
    }
    if (out->planes[2]) {
        int ch = fh / 2;
        for (int j = 0; j < ch; j++)
            memset(out->planes[2] + j * out->stride[2], 128,
                   (size_t)(fw / 2));
    }

    /* ---- Store as reference ---- */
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
        for (int j = 0; j < fh; j++)
            memcpy(recon_frame->planes[0] + j * recon_frame->stride[0],
                   recon_y + j * fw, (size_t)fw);
        decoder->ref_frames[0] = recon_frame;
    }

    vcx_free(recon_y);
    return VCX_OK;
}
