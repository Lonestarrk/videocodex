/**
 * VideoCodex - Full RDO mode decision (Phase 6)
 *
 * Implements Lagrangian rate-distortion optimization for intra and inter
 * mode selection.  For intra, a two-stage process is used:
 *   1. SATD pre-screen all candidate modes to find the 8 best angular modes
 *   2. Full transform + quantize + reconstruct RDO on DC, Planar, and those 8
 *
 * For inter, the function compares:
 *   - Inter with residual coding (transform + quant)
 *   - Skip mode (motion-compensated prediction only, zero residual)
 * and returns the cheaper option.
 *
 * SATD (Sum of Absolute Transform Differences) uses a 4x4 Hadamard transform
 * applied to the prediction residual.  It is much cheaper than a full
 * transform-quant-reconstruct cycle while correlating well with actual
 * coded cost, making it the standard fast metric in modern video encoders.
 */

#include "vcx_internal.h"

/* ---- SATD helpers ---- */

/**
 * 4x4 Hadamard transform of a difference block.
 * Returns sum of absolute values of all 16 coefficients.
 */
static uint32_t hadamard4x4(const int16_t *diff, int stride)
{
    int16_t m[4][4], d[4][4];
    uint32_t satd = 0;
    int i, j;

    /* Horizontal transform */
    for (i = 0; i < 4; i++) {
        int a0 = diff[i * stride + 0] + diff[i * stride + 3];
        int a1 = diff[i * stride + 1] + diff[i * stride + 2];
        int a2 = diff[i * stride + 1] - diff[i * stride + 2];
        int a3 = diff[i * stride + 0] - diff[i * stride + 3];
        m[i][0] = (int16_t)(a0 + a1);
        m[i][1] = (int16_t)(a3 + a2);
        m[i][2] = (int16_t)(a0 - a1);
        m[i][3] = (int16_t)(a3 - a2);
    }

    /* Vertical transform */
    for (j = 0; j < 4; j++) {
        int a0 = m[0][j] + m[3][j];
        int a1 = m[1][j] + m[2][j];
        int a2 = m[1][j] - m[2][j];
        int a3 = m[0][j] - m[3][j];
        d[0][j] = (int16_t)(a0 + a1);
        d[1][j] = (int16_t)(a3 + a2);
        d[2][j] = (int16_t)(a0 - a1);
        d[3][j] = (int16_t)(a3 - a2);
    }

    /* Sum absolute values */
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            satd += (uint32_t)(d[i][j] < 0 ? -d[i][j] : d[i][j]);

    return satd;
}

/**
 * Compute SATD between a source block and a prediction block.
 * The block is decomposed into 4x4 sub-blocks; SATD of each sub-block
 * is summed to give the total SATD for the block.
 */
static uint32_t compute_satd(const uint8_t *src, int src_stride,
                              const uint8_t *pred, int pred_stride,
                              int width, int height)
{
    int16_t diff[4 * 4];
    uint32_t total = 0;
    int by, bx, j, i;

    for (by = 0; by < height; by += 4) {
        for (bx = 0; bx < width; bx += 4) {
            int sh = (by + 4 > height) ? height - by : 4;
            int sw = (bx + 4 > width)  ? width  - bx : 4;

            /* Build 4x4 difference; pad with zero if partial */
            for (j = 0; j < 4; j++) {
                for (i = 0; i < 4; i++) {
                    if (j < sh && i < sw) {
                        diff[j * 4 + i] = (int16_t)(
                            src[(by + j) * src_stride + bx + i] -
                            pred[(by + j) * pred_stride + bx + i]);
                    } else {
                        diff[j * 4 + i] = 0;
                    }
                }
            }

            total += hadamard4x4(diff, 4);
        }
    }

    return total;
}

/* ---- Bit-cost estimation helpers ---- */

/**
 * Rough estimate of bits needed to encode a coefficient block after
 * quantization. Counts the number of non-zero quantized coefficients
 * and assumes a simple cost model.  This avoids running the real CABAC
 * engine during RDO candidate testing.
 */
static int estimate_coeff_bits(const int16_t *qcoeff, int n)
{
    int bits = 0;
    int i;
    for (i = 0; i < n; i++) {
        int abs_level = qcoeff[i] < 0 ? -qcoeff[i] : qcoeff[i];
        if (abs_level > 0) {
            bits += 3;                   /* sig_flag + sign bit + min level */
            bits += (abs_level - 1) * 2; /* unary-coded remainder */
        } else {
            bits += 1;                   /* sig_flag = 0 */
        }
    }
    return bits;
}

/**
 * Estimate the number of bits to signal an intra prediction mode.
 * DC and Planar are the most probable modes (MPM) and need fewer bits.
 */
static int estimate_intra_mode_bits(int mode)
{
    if (mode == VCX_INTRA_DC || mode == VCX_INTRA_PLANAR)
        return 2;   /* Short MPM code */
    return 6;        /* Longer fixed-length code for angular modes */
}

/* ---- Full-RDO evaluation of a single intra candidate ---- */

/**
 * Evaluate the RD cost of one intra mode candidate.
 *
 * Steps:
 *   1. Predict with the given mode
 *   2. Compute residual
 *   3. Forward transform (DCT-II, stride == width)
 *   4. Quantize / dequantize
 *   5. Inverse transform
 *   6. Reconstruct (pred + dequant_residual)
 *   7. Compute SSE-based distortion + estimated bits -> RD cost
 */
static double eval_intra_rdo(const uint8_t *src, int src_stride,
                              const uint8_t *above, const uint8_t *left,
                              int size, int mode, int qp, double lambda,
                              int bit_depth, int perceptual)
{
    int n = size * size;
    int j, i;

    /* Stack buffers for small blocks; heap for large */
    uint8_t  pred_s[32 * 32];
    int16_t  res_s[32 * 32];
    int16_t  coeff_s[32 * 32];
    int16_t  qcoeff_s[32 * 32];
    int16_t  dqcoeff_s[32 * 32];
    int16_t  inv_s[32 * 32];
    uint8_t  recon_s[32 * 32];

    uint8_t  *pred    = pred_s;
    int16_t  *res     = res_s;
    int16_t  *coeff   = coeff_s;
    int16_t  *qcoeff  = qcoeff_s;
    int16_t  *dqcoeff = dqcoeff_s;
    int16_t  *inv     = inv_s;
    uint8_t  *recon   = recon_s;

    int heap = 0;

    if (n > 32 * 32) {
        pred    = (uint8_t  *)vcx_calloc((size_t)n, sizeof(uint8_t));
        res     = (int16_t  *)vcx_calloc((size_t)n, sizeof(int16_t));
        coeff   = (int16_t  *)vcx_calloc((size_t)n, sizeof(int16_t));
        qcoeff  = (int16_t  *)vcx_calloc((size_t)n, sizeof(int16_t));
        dqcoeff = (int16_t  *)vcx_calloc((size_t)n, sizeof(int16_t));
        inv     = (int16_t  *)vcx_calloc((size_t)n, sizeof(int16_t));
        recon   = (uint8_t  *)vcx_calloc((size_t)n, sizeof(uint8_t));
        if (!pred || !res || !coeff || !qcoeff || !dqcoeff || !inv || !recon) {
            vcx_free(pred); vcx_free(res); vcx_free(coeff);
            vcx_free(qcoeff); vcx_free(dqcoeff); vcx_free(inv);
            vcx_free(recon);
            return 1e30;
        }
        heap = 1;
    }

    /* 1. Predict */
    vcx_intra_predict(above, left, pred, size, size, mode);

    /* 2. Residual (stride == size since buffers are contiguous) */
    for (j = 0; j < size; j++)
        for (i = 0; i < size; i++)
            res[j * size + i] = (int16_t)(
                src[j * src_stride + i] - pred[j * size + i]);

    /* 3. Forward transform (stride must equal width for contiguous buffer) */
    vcx_transform_fwd(res, coeff, size, size, size, VCX_TX_DCT2);

    /* 4. Quantize / dequantize */
    vcx_quant_fwd(coeff, qcoeff, dqcoeff, size, size, qp, bit_depth);

    /* 5. Inverse transform */
    vcx_transform_inv(dqcoeff, inv, size, size, size, VCX_TX_DCT2);

    /* 6. Reconstruct */
    vcx_reconstruct_block(pred, size, inv, size, recon, size,
                          size, size, bit_depth);

    /* 7. RD cost */
    int mode_bits  = estimate_intra_mode_bits(mode);
    int coeff_bits = estimate_coeff_bits(qcoeff, n);
    int total_bits = mode_bits + coeff_bits;

    double cost = vcx_rdo_cost(src, src_stride, recon, size,
                               size, size, total_bits, lambda, perceptual);

    if (heap) {
        vcx_free(pred); vcx_free(res); vcx_free(coeff);
        vcx_free(qcoeff); vcx_free(dqcoeff); vcx_free(inv);
        vcx_free(recon);
    }

    return cost;
}

/* ---- Public: intra mode decision ---- */

/**
 * Decide the best intra prediction mode for a square block of the given
 * size.  Two-stage process:
 *
 *   Stage 1 (SATD pre-screen):
 *     Evaluate DC, Planar, and all 93 angular modes with SATD.
 *     Keep the 8 angular modes with the lowest SATD.
 *
 *   Stage 2 (full RDO):
 *     Run full transform-quant-reconstruct RDO on DC, Planar, and the 8
 *     angular survivors.  Return the mode with the lowest RD cost.
 *
 * Parameters:
 *   src        - pointer to the top-left of the original source block
 *   src_stride - row stride of the source plane
 *   above      - above reference samples (2*size + 1 valid entries)
 *   left       - left reference samples  (2*size + 1 valid entries)
 *   size       - block size (must be power-of-2, 4..32)
 *   qp         - quantization parameter
 *   lambda     - Lagrangian multiplier
 *   bit_depth  - sample bit depth (typically 8)
 *   perceptual - non-zero to enable perceptual weighting in RDO
 *   out_cost   - if non-NULL, receives the RD cost of the chosen mode
 *
 * Returns the best intra mode index.
 */
int vcx_mode_decide_intra(const uint8_t *src, int src_stride,
                           const uint8_t *above, const uint8_t *left,
                           int size, int qp, double lambda,
                           int bit_depth, int perceptual,
                           double *out_cost)
{
    /* Number of angular survivors from SATD pre-screen */
    #define SATD_KEEP 8

    uint8_t pred_buf[64 * 64];
    uint32_t satd_cost[VCX_INTRA_NUM_ANGULAR];
    int angular_idx[VCX_INTRA_NUM_ANGULAR]; /* indices sorted by SATD */
    int pred_size;
    int i, j;

    /* Clamp prediction size to the block size */
    pred_size = size;
    if (pred_size > 64) pred_size = 64;

    /* ---- Stage 1: SATD pre-screen angular modes ---- */

    for (i = 0; i < VCX_INTRA_NUM_ANGULAR; i++) {
        int mode = VCX_INTRA_ANGULAR_BASE + i;
        vcx_intra_predict(above, left, pred_buf, pred_size, pred_size, mode);
        satd_cost[i] = compute_satd(src, src_stride,
                                     pred_buf, pred_size,
                                     pred_size, pred_size);
        angular_idx[i] = i;
    }

    /* Partial sort: find the SATD_KEEP smallest by simple selection */
    for (i = 0; i < SATD_KEEP && i < VCX_INTRA_NUM_ANGULAR; i++) {
        int min_j = i;
        for (j = i + 1; j < VCX_INTRA_NUM_ANGULAR; j++) {
            if (satd_cost[angular_idx[j]] < satd_cost[angular_idx[min_j]])
                min_j = j;
        }
        if (min_j != i) {
            int tmp = angular_idx[i];
            angular_idx[i] = angular_idx[min_j];
            angular_idx[min_j] = tmp;
        }
    }

    /* ---- Stage 2: full RDO on DC, Planar, and 8 best angular ---- */

    double best_cost = 1e30;
    int    best_mode = VCX_INTRA_DC;

    /* Evaluate DC */
    {
        double c = eval_intra_rdo(src, src_stride, above, left,
                                  size, VCX_INTRA_DC, qp, lambda,
                                  bit_depth, perceptual);
        if (c < best_cost) {
            best_cost = c;
            best_mode = VCX_INTRA_DC;
        }
    }

    /* Evaluate Planar */
    {
        double c = eval_intra_rdo(src, src_stride, above, left,
                                  size, VCX_INTRA_PLANAR, qp, lambda,
                                  bit_depth, perceptual);
        if (c < best_cost) {
            best_cost = c;
            best_mode = VCX_INTRA_PLANAR;
        }
    }

    /* Evaluate 8 best angular modes */
    for (i = 0; i < SATD_KEEP && i < VCX_INTRA_NUM_ANGULAR; i++) {
        int mode = VCX_INTRA_ANGULAR_BASE + angular_idx[i];
        double c = eval_intra_rdo(src, src_stride, above, left,
                                  size, mode, qp, lambda,
                                  bit_depth, perceptual);
        if (c < best_cost) {
            best_cost = c;
            best_mode = mode;
        }
    }

    if (out_cost)
        *out_cost = best_cost;

    return best_mode;

    #undef SATD_KEEP
}

/* ---- Public: inter mode decision ---- */

/**
 * Decide the best inter mode for a block by comparing:
 *   1. Inter with residual (motion-compensated prediction + coded residual)
 *   2. Skip mode (motion-compensated prediction only, zero bits for residual)
 *
 * The motion vector is obtained from the caller (already computed by the
 * motion estimation module).  This function evaluates the two options
 * and returns whether skip mode should be used.
 *
 * Parameters:
 *   src        - pointer to the top-left of the original source block
 *   src_stride - row stride of the source plane
 *   ref        - reference frame luma plane
 *   ref_stride - reference frame row stride
 *   width      - block width
 *   height     - block height
 *   ref_width  - reference frame width
 *   ref_height - reference frame height
 *   mv         - motion vector (quarter-pel precision, from vcx_me_diamond)
 *   qp         - quantization parameter
 *   lambda     - Lagrangian multiplier
 *   bit_depth  - sample bit depth (typically 8)
 *   perceptual - non-zero to enable perceptual weighting in RDO
 *   out_cost   - if non-NULL, receives the RD cost of the chosen mode
 *
 * Returns non-zero if skip mode is chosen, zero if inter with residual.
 */
int vcx_mode_decide_inter(const uint8_t *src, int src_stride,
                           const uint8_t *ref, int ref_stride,
                           int width, int height,
                           int ref_width, int ref_height,
                           vcx_mv mv, int qp, double lambda,
                           int bit_depth, int perceptual,
                           double *out_cost)
{
    int n = width * height;
    int j, i;

    /* Allocate working buffers */
    uint8_t *pred    = (uint8_t *)vcx_calloc((size_t)n, sizeof(uint8_t));
    int16_t *res     = (int16_t *)vcx_calloc((size_t)n, sizeof(int16_t));
    int16_t *coeff   = (int16_t *)vcx_calloc((size_t)n, sizeof(int16_t));
    int16_t *qcoeff  = (int16_t *)vcx_calloc((size_t)n, sizeof(int16_t));
    int16_t *dqcoeff = (int16_t *)vcx_calloc((size_t)n, sizeof(int16_t));
    int16_t *inv     = (int16_t *)vcx_calloc((size_t)n, sizeof(int16_t));
    uint8_t *recon   = (uint8_t *)vcx_calloc((size_t)n, sizeof(uint8_t));

    if (!pred || !res || !coeff || !qcoeff || !dqcoeff || !inv || !recon) {
        vcx_free(pred); vcx_free(res); vcx_free(coeff);
        vcx_free(qcoeff); vcx_free(dqcoeff); vcx_free(inv);
        vcx_free(recon);
        if (out_cost) *out_cost = 1e30;
        return 0;
    }

    /* Motion compensate */
    vcx_inter_compensate(ref, ref_stride, pred, width,
                         width, height, mv, ref_width, ref_height);

    /* ---- Option 1: Skip mode (pred only, ~1 bit for the skip flag) ---- */

    int skip_bits = 1; /* skip_flag = 1 */
    double skip_cost = vcx_rdo_cost(src, src_stride, pred, width,
                                     width, height, skip_bits, lambda,
                                     perceptual);

    /* ---- Option 2: Inter with residual ---- */

    /* Compute residual */
    for (j = 0; j < height; j++)
        for (i = 0; i < width; i++)
            res[j * width + i] = (int16_t)(
                src[j * src_stride + i] - pred[j * width + i]);

    /* Transform sub-blocks (use square sub-blocks that fit in the block) */
    int tx_size = width < height ? width : height;
    if (tx_size > VCX_MAX_TU_SIZE) tx_size = VCX_MAX_TU_SIZE;
    /* Round down to power of 2 */
    if (tx_size >= 32)      tx_size = 32;
    else if (tx_size >= 16) tx_size = 16;
    else if (tx_size >= 8)  tx_size = 8;
    else                    tx_size = 4;

    int total_coeff_bits = 0;

    for (int ty = 0; ty < height; ty += tx_size) {
        for (int tx = 0; tx < width; tx += tx_size) {
            int sh = (ty + tx_size > height) ? height - ty : tx_size;
            int sw = (tx + tx_size > width)  ? width  - tx : tx_size;

            if (sw == tx_size && sh == tx_size) {
                /* Contiguous sub-block buffers for transform */
                int16_t tb_res[32 * 32];
                int16_t tb_coeff[32 * 32];
                int16_t tb_qc[32 * 32];
                int16_t tb_dq[32 * 32];
                int16_t tb_inv[32 * 32];

                /* Copy residual sub-block to contiguous buffer */
                for (j = 0; j < tx_size; j++)
                    memcpy(tb_res + j * tx_size,
                           res + (ty + j) * width + tx,
                           (size_t)(tx_size * sizeof(int16_t)));

                vcx_transform_fwd(tb_res, tb_coeff,
                                  tx_size, tx_size, tx_size, VCX_TX_DCT2);

                vcx_quant_fwd(tb_coeff, tb_qc, tb_dq,
                              tx_size, tx_size, qp, bit_depth);

                total_coeff_bits += estimate_coeff_bits(tb_qc,
                                                        tx_size * tx_size);

                vcx_transform_inv(tb_dq, tb_inv,
                                  tx_size, tx_size, tx_size, VCX_TX_DCT2);

                /* Scatter back */
                for (j = 0; j < tx_size; j++)
                    memcpy(inv + (ty + j) * width + tx,
                           tb_inv + j * tx_size,
                           (size_t)(tx_size * sizeof(int16_t)));
            } else {
                /* Partial sub-block at boundary: zero residual */
                for (j = 0; j < sh; j++)
                    for (i = 0; i < sw; i++)
                        inv[(ty + j) * width + tx + i] = 0;
            }
        }
    }

    /* Reconstruct */
    vcx_reconstruct_block(pred, width, inv, width, recon, width,
                          width, height, bit_depth);

    /* 1 bit for skip_flag=0 + MV bits (~10) + coefficient bits */
    int inter_bits = 1 + 10 + total_coeff_bits;
    double inter_cost = vcx_rdo_cost(src, src_stride, recon, width,
                                      width, height, inter_bits, lambda,
                                      perceptual);

    /* Choose the cheaper option */
    int use_skip;
    double chosen_cost;

    if (skip_cost <= inter_cost) {
        use_skip = 1;
        chosen_cost = skip_cost;
    } else {
        use_skip = 0;
        chosen_cost = inter_cost;
    }

    if (out_cost)
        *out_cost = chosen_cost;

    vcx_free(pred); vcx_free(res); vcx_free(coeff);
    vcx_free(qcoeff); vcx_free(dqcoeff); vcx_free(inv);
    vcx_free(recon);

    return use_skip;
}
