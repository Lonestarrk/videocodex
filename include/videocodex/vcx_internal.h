/**
 * VideoCodex internal definitions
 * Not part of the public API
 */
#ifndef VCX_INTERNAL_H
#define VCX_INTERNAL_H

#include "vcx.h"
#include <stdlib.h>
#include <string.h>

/* ---- Block partitioning ----
 *
 * VideoCodex uses a recursive quad-tree + binary-tree (QTBT) partitioning
 * scheme with block sizes from 128x128 down to 4x4. This goes beyond H.265's
 * CTU approach by allowing ternary splits and asymmetric partitions guided
 * by content analysis.
 */

#define VCX_MAX_CTU_SIZE   128
#define VCX_MIN_CU_SIZE    4
#define VCX_MAX_TU_SIZE    64
#define VCX_MIN_TU_SIZE    4
#define VCX_MAX_REF_FRAMES 16

typedef enum {
    VCX_SPLIT_NONE,       /* No split - leaf node */
    VCX_SPLIT_QUAD,       /* Quad-tree split (4 equal quadrants) */
    VCX_SPLIT_HORZ,       /* Binary horizontal split */
    VCX_SPLIT_VERT,       /* Binary vertical split */
    VCX_SPLIT_HORZ_TRI,   /* Ternary horizontal split (1:2:1) */
    VCX_SPLIT_VERT_TRI,   /* Ternary vertical split (1:2:1) */
} vcx_split_type;

typedef struct {
    int x, y;
    int width, height;
    int depth;
    vcx_split_type split;
} vcx_block;

/* ---- Transform ----
 *
 * Primary transform: DCT-II with sizes 4, 8, 16, 32, 64
 * Secondary transform: Low-frequency non-separable transform (LFNST)
 * Also supports DST-VII for small intra blocks
 */

typedef enum {
    VCX_TX_DCT2,
    VCX_TX_DST7,
    VCX_TX_DCT8,
} vcx_transform_type;

/* ---- Intra prediction ----
 *
 * 95 angular modes (vs H.265's 35)
 * + planar, DC, and neural-network assisted modes
 */

#define VCX_INTRA_PLANAR       0
#define VCX_INTRA_DC           1
#define VCX_INTRA_ANGULAR_BASE 2
#define VCX_INTRA_NUM_ANGULAR  93
#define VCX_INTRA_NEURAL       96
#define VCX_INTRA_NUM_MODES    97

/* ---- Motion estimation ---- */

typedef struct {
    int16_t x;
    int16_t y;
} vcx_mv;

typedef struct {
    vcx_mv  mv[2];          /* Motion vectors (L0, L1) */
    int     ref_idx[2];     /* Reference frame indices */
    int     bi_pred;        /* Bi-prediction flag */
} vcx_motion_info;

/* ---- Entropy coding ----
 *
 * Context-adaptive binary arithmetic coding (CABAC) with
 * multi-hypothesis context modeling for improved compression.
 */

typedef struct {
    uint32_t low;
    uint32_t range;
    int      bits_left;
    uint8_t *buffer;
    size_t   buf_size;
    size_t   buf_pos;
} vcx_cabac_ctx;

/* ---- Partition tree ----
 *
 * Recursive QTBT+TT partition tree node. Each node represents a coding block
 * that is either a leaf (SPLIT_NONE) or is split into 2-4 children.
 * The partitioner uses variance-based heuristics to decide splits.
 */

#define VCX_PARTITION_MAX_DEPTH 6

typedef struct vcx_partition_node {
    int x, y;               /* Position in frame */
    int width, height;      /* Block dimensions */
    int depth;              /* Recursion depth */
    vcx_split_type split;   /* How this node is split */
    int num_children;
    struct vcx_partition_node *children[4]; /* Up to 4 sub-nodes */

    /* Coding results (filled during encode) */
    int      intra_mode;
    vcx_mv   mv;
    int      ref_idx;
    double   rd_cost;
    int      bits;
    uint64_t distortion;
    int      qp;
    int      is_intra;
} vcx_partition_node;

/* Partition functions */
vcx_partition_node *vcx_partition_alloc(int x, int y, int w, int h, int depth);
void vcx_partition_free(vcx_partition_node *node);
void vcx_partition_ctu(vcx_partition_node *root, const uint8_t *src, int src_stride,
                       int frame_width, int frame_height);

/* ---- Encoder state ---- */

struct vcx_encoder {
    vcx_encoder_params params;
    int                frame_num;
    vcx_frame         *ref_frames[VCX_MAX_REF_FRAMES];
    int                num_ref_frames;
    vcx_cabac_ctx      cabac;

    /* Rate control */
    double             lambda;
    double             qp;
    int64_t            bits_used;
    int64_t            target_bits;

    /* Working buffers */
    int16_t           *coeff_buf;
    int16_t           *residual_buf;
    uint8_t           *recon_buf;
};

/* ---- Decoder state ---- */

struct vcx_decoder {
    int                width;
    int                height;
    vcx_pixel_format   format;
    vcx_frame         *ref_frames[VCX_MAX_REF_FRAMES];
    int                num_ref_frames;
    vcx_cabac_ctx      cabac;
    int                nn_filter_enabled;
    int                perceptual_qp_enabled;
};

/* ---- Transform function declarations ---- */

/* DCT-II transforms */
void vcx_dct2_4x4_fwd(const int16_t *src, int16_t *dst, int src_stride);
void vcx_dct2_4x4_inv(const int16_t *src, int16_t *dst, int dst_stride);
void vcx_dct2_8x8_fwd(const int16_t *src, int16_t *dst, int src_stride);
void vcx_dct2_8x8_inv(const int16_t *src, int16_t *dst, int dst_stride);
void vcx_dct2_16x16_fwd(const int16_t *src, int16_t *dst, int src_stride);
void vcx_dct2_16x16_inv(const int16_t *src, int16_t *dst, int dst_stride);
void vcx_dct2_32x32_fwd(const int16_t *src, int16_t *dst, int src_stride);
void vcx_dct2_32x32_inv(const int16_t *src, int16_t *dst, int dst_stride);

/* DST-VII transforms */
void vcx_dst7_4x4_fwd(const int16_t *src, int16_t *dst, int src_stride);
void vcx_dst7_4x4_inv(const int16_t *src, int16_t *dst, int dst_stride);

/* DCT-VIII transforms */
void vcx_dct8_4x4_fwd(const int16_t *src, int16_t *dst, int src_stride);
void vcx_dct8_4x4_inv(const int16_t *src, int16_t *dst, int dst_stride);

/* Generic transform dispatch */
void vcx_transform_fwd(const int16_t *src, int16_t *dst, int src_stride,
                       int width, int height, vcx_transform_type type);
void vcx_transform_inv(const int16_t *src, int16_t *dst, int dst_stride,
                       int width, int height, vcx_transform_type type);

/* ---- LFNST (Low-Frequency Non-Separable Transform) ---- */

void vcx_lfnst_fwd_4x4(const int16_t *coeff, int16_t *out,
                        int set_idx, int matrix_idx);
void vcx_lfnst_inv_4x4(const int16_t *coeff, int16_t *out,
                        int set_idx, int matrix_idx);
void vcx_lfnst_fwd_8x8(const int16_t *coeff, int16_t *out,
                        int set_idx, int matrix_idx);
void vcx_lfnst_inv_8x8(const int16_t *coeff, int16_t *out,
                        int set_idx, int matrix_idx);
int  vcx_lfnst_set_from_mode(int intra_mode);

/* ---- Quantization ---- */

void vcx_quant_fwd(const int16_t *coeff, int16_t *qcoeff, int16_t *dqcoeff,
                   int width, int height, int qp, int bit_depth);

/* Dependent quantization with Viterbi trellis search */
void vcx_depquant_trellis(const int16_t *coeff, int16_t *qcoeff, int16_t *dqcoeff,
                          int width, int height, int qp, double lambda, int bit_depth);

/* ---- Intra prediction ---- */

void vcx_intra_predict(const uint8_t *above, const uint8_t *left,
                       uint8_t *dst, int stride, int size, int mode);

/* ---- Motion estimation ---- */

vcx_mv vcx_me_diamond(const uint8_t *src, int src_stride,
                      const uint8_t *ref, int ref_stride,
                      int width, int height,
                      int ref_width, int ref_height,
                      int search_range);

/* ---- Bitstream ---- */

typedef struct {
    uint8_t *buf;
    size_t   capacity;
    size_t   byte_pos;
    int      bit_pos;
} vcx_bs;

void     vcx_bs_init_write(vcx_bs *bs, uint8_t *buf, size_t capacity);
void     vcx_bs_write_bits(vcx_bs *bs, uint32_t value, int num_bits);
void     vcx_bs_write_ue(vcx_bs *bs, uint32_t value);
void     vcx_bs_write_se(vcx_bs *bs, int32_t value);
size_t   vcx_bs_bytes_written(const vcx_bs *bs);

void     vcx_bs_init_read(vcx_bs *bs, const uint8_t *buf, size_t size);
uint32_t vcx_bs_read_bits(vcx_bs *bs, int num_bits);
uint32_t vcx_bs_read_ue(vcx_bs *bs);
int32_t  vcx_bs_read_se(vcx_bs *bs);

/* ---- CABAC ---- */

void vcx_cabac_init(vcx_cabac_ctx *ctx, uint8_t *buffer, size_t buf_size);
void vcx_cabac_encode_bin(vcx_cabac_ctx *ctx, int bin, uint8_t *state);
void vcx_cabac_encode_bypass(vcx_cabac_ctx *ctx, int bin);
void vcx_cabac_finish(vcx_cabac_ctx *ctx);

/* CABAC decoder */
void vcx_cabac_decode_init(vcx_cabac_ctx *ctx, const uint8_t *buffer, size_t size);
int  vcx_cabac_decode_bin(vcx_cabac_ctx *ctx, uint8_t *state);
int  vcx_cabac_decode_bypass(vcx_cabac_ctx *ctx);

/* Multi-hypothesis probability estimation */
typedef struct {
    uint16_t prob_fast;   /* Fast adaptation (window ~16) */
    uint16_t prob_slow;   /* Slow adaptation (window ~256) */
} vcx_cabac_mh_state;

void     vcx_cabac_mh_init(vcx_cabac_mh_state *st);
void     vcx_cabac_mh_update(vcx_cabac_mh_state *st, int bin);
uint16_t vcx_cabac_mh_get_prob(const vcx_cabac_mh_state *st);

/* ---- Transform coefficient coding ---- */

#define VCX_COEFF_NUM_CTX 59  /* Total context states for coeff coding */

void vcx_coeff_encode(vcx_cabac_ctx *cabac, const int16_t *coeff,
                       int width, int height, uint8_t *ctx_states);
void vcx_coeff_decode(vcx_cabac_ctx *cabac, int16_t *coeff,
                       int width, int height, uint8_t *ctx_states);

/* ---- Rate control ---- */

void   vcx_rc_init(vcx_encoder *enc);
double vcx_rc_get_qp(vcx_encoder *enc, vcx_frame_type type);
void   vcx_rc_update(vcx_encoder *enc, int64_t frame_bits, vcx_frame_type type);

/* ---- RDO ---- */

double vcx_rdo_cost(const uint8_t *orig, int orig_stride,
                    const uint8_t *recon, int recon_stride,
                    int width, int height,
                    int bits, double lambda, int perceptual);

/* ---- Deblocking ---- */

void vcx_deblock_edge_h(uint8_t *pix, int stride, int beta, int tc);
void vcx_deblock_edge_v(uint8_t *pix, int stride, int beta, int tc);

/* Enhanced deblocking (Phase 16) */

/* Boundary strength derivation: returns BS 0, 1, or 2 */
int vcx_deblock_derive_bs(int mode_p, int mode_q, vcx_mv mv_p, vcx_mv mv_q,
                           int has_coeff);

/* QP-based threshold computation (VVC-style lookup tables) */
int vcx_deblock_beta(int qp);
int vcx_deblock_tc(int qp);

/* 7-tap strong filter for CU boundaries >= 32 samples */
void vcx_deblock_strong_7tap(uint8_t *p, uint8_t *q, int stride, int beta, int tc);

/* Filter decision and application for an edge */
void vcx_deblock_filter_edge(uint8_t *img, int stride, int bs, int qp,
                              int block_size, int is_vertical);

/* ---- NAL unit types ---- */

typedef enum {
    VCX_NAL_TRAIL = 0,
    VCX_NAL_IDR   = 1,
    VCX_NAL_SPS   = 2,
    VCX_NAL_PPS   = 3,
    VCX_NAL_SEI   = 4,
    VCX_NAL_FILLER= 5,
} vcx_nal_type;

/* ---- Reconstruction ---- */

void vcx_reconstruct_block(const uint8_t *pred, int pred_stride,
                           const int16_t *residual, int res_stride,
                           uint8_t *recon, int recon_stride,
                           int width, int height, int bit_depth);

/* ---- Inter prediction ---- */

void vcx_inter_compensate(const uint8_t *ref, int ref_stride,
                          uint8_t *dst, int dst_stride,
                          int width, int height,
                          vcx_mv mv, int ref_width, int ref_height);

/* ---- Affine motion compensation ---- */

#define VCX_AFFINE_SUBBLOCK_SIZE 4

typedef struct {
    vcx_mv cp[3];    /* Control points: top-left, top-right, bottom-left */
    int num_cp;       /* 2 for 4-param, 3 for 6-param */
} vcx_affine_mv;

void vcx_affine_compensate(const uint8_t *ref, int ref_stride,
                            uint8_t *dst, int dst_stride,
                            int width, int height,
                            const vcx_affine_mv *amv,
                            int ref_width, int ref_height);

vcx_mv vcx_affine_derive_mv(const vcx_affine_mv *amv, int sub_x, int sub_y,
                              int block_width, int block_height);

int vcx_affine_merge_candidates(const vcx_affine_mv *neighbors, int num_neighbors,
                                vcx_affine_mv *candidates, int max_candidates);

/* ---- Adaptive Loop Filter (ALF) ---- */

#define VCX_ALF_NUM_CLASSES 25
#define VCX_ALF_NUM_COEFF_LUMA 13
#define VCX_ALF_NUM_COEFF_CHROMA 7
#define VCX_ALF_MAX_FILTERS 25

typedef struct {
    int16_t coeff[VCX_ALF_MAX_FILTERS][VCX_ALF_NUM_COEFF_LUMA];
    int16_t clip[VCX_ALF_MAX_FILTERS][VCX_ALF_NUM_COEFF_LUMA];
    int     class_to_filter[VCX_ALF_NUM_CLASSES];
    int     num_filters;
    int     enabled_luma;
    int     enabled_chroma;
    int16_t chroma_coeff[VCX_ALF_NUM_COEFF_CHROMA];
    int16_t chroma_clip[VCX_ALF_NUM_COEFF_CHROMA];
} vcx_alf_params;

void vcx_alf_classify(const uint8_t *recon, int stride, int width, int height,
                      uint8_t *class_map);
void vcx_alf_filter(const uint8_t *src, uint8_t *dst, int stride, int width, int height,
                    const vcx_alf_params *params, const uint8_t *class_map);
void vcx_alf_derive(const uint8_t *orig, int orig_stride,
                    const uint8_t *recon, int recon_stride,
                    int width, int height,
                    const uint8_t *class_map,
                    vcx_alf_params *params);

/* ---- Bi-Directional Optical Flow (BDOF) ---- */

void vcx_bdof_refine(const uint8_t *pred_l0, const uint8_t *pred_l1,
                     uint8_t *output, int stride, int width, int height);

/* ---- Decoder-side Motion Vector Refinement (DMVR) ---- */

vcx_mv vcx_dmvr_refine(const uint8_t *ref_l0, int stride_l0,
                        const uint8_t *ref_l1, int stride_l1,
                        vcx_mv mv_l0, vcx_mv mv_l1,
                        int width, int height);

/* ---- Cross-Component Linear Model (CCLM) ---- */

typedef enum {
    VCX_CCLM_LM,     /* Uses both above and left boundary samples */
    VCX_CCLM_LM_L,   /* Uses only left boundary samples */
    VCX_CCLM_LM_T,   /* Uses only above boundary samples */
} vcx_cclm_mode;

void vcx_cclm_derive(const uint8_t *luma_above, const uint8_t *luma_left,
                      const uint8_t *chroma_above, const uint8_t *chroma_left,
                      int size, int *alpha, int *beta);

void vcx_cclm_derive_mode(const uint8_t *luma_above, const uint8_t *luma_left,
                           const uint8_t *chroma_above, const uint8_t *chroma_left,
                           int size, int mode, int *alpha, int *beta);

void vcx_cclm_predict(const uint8_t *luma_recon, uint8_t *chroma_pred,
                       int stride, int width, int height,
                       int alpha, int beta);

/* ---- Geometric Partition Mode (GPM) ---- */

#define VCX_GPM_NUM_ANGLES  8
#define VCX_GPM_NUM_OFFSETS 8

void vcx_gpm_compute_mask(int angle_idx, int offset_idx,
                           uint8_t *mask, int width, int height);

void vcx_gpm_predict(const uint8_t *pred0, const uint8_t *pred1,
                      uint8_t *output, const uint8_t *mask,
                      int stride, int width, int height);

/* ---- Film Grain Synthesis ---- */

#define VCX_GRAIN_MAX_AR_COEFFS    24
#define VCX_GRAIN_MAX_INTERVALS    16

typedef struct {
    int upper_bound;
    int scale_numer;
    int scale_denom;
} vcx_grain_intensity_interval;

typedef struct {
    int      grain_strength;
    int      ar_order;
    uint32_t noise_seed;
    int16_t  ar_coefficients[VCX_GRAIN_MAX_AR_COEFFS];
    int      num_intensity_intervals;
    vcx_grain_intensity_interval intensity_intervals[VCX_GRAIN_MAX_INTERVALS];
} vcx_grain_params;

void vcx_grain_init_default(vcx_grain_params *params);

void vcx_grain_estimate(const uint8_t *orig, const uint8_t *filtered,
                         int stride, int width, int height,
                         vcx_grain_params *params);

void vcx_grain_synthesize(uint8_t *recon, int stride, int width, int height,
                           const vcx_grain_params *params, uint32_t seed);

/* ---- Mode decision (full RDO) ---- */

int vcx_mode_decide_intra(const uint8_t *src, int src_stride,
                           const uint8_t *above, const uint8_t *left,
                           int size, int qp, double lambda,
                           int bit_depth, int perceptual,
                           double *out_cost);

int vcx_mode_decide_inter(const uint8_t *src, int src_stride,
                           const uint8_t *ref, int ref_stride,
                           int width, int height,
                           int ref_width, int ref_height,
                           vcx_mv mv, int qp, double lambda,
                           int bit_depth, int perceptual,
                           double *out_cost);

/* ---- MIP (Matrix-Based Intra Prediction) ---- */

int vcx_mip_num_modes(int width, int height);

void vcx_mip_predict(const uint8_t *above, const uint8_t *left,
                      uint8_t *pred, int width, int height, int mode);

/* ---- Perceptual Optimization ---- */

int vcx_perceptual_delta_qp(const uint8_t *src, int stride,
                              int width, int height, int base_qp);

int vcx_temporal_qp_offset(int temporal_layer, int max_layers);

double vcx_ssim_block(const uint8_t *orig, int orig_stride,
                       const uint8_t *recon, int recon_stride,
                       int width, int height);

/* ---- Intra Block Copy (IBC) ---- */

uint32_t vcx_ibc_hash_4x4(const uint8_t *src, int stride);

int vcx_ibc_build_hash_table(const uint8_t *recon, int stride,
                               int width, int height,
                               uint32_t *hash_keys, int16_t *hash_x, int16_t *hash_y,
                               int max_entries);

int vcx_ibc_search(const uint8_t *src, int src_stride,
                    const uint8_t *recon, int recon_stride,
                    int width, int height,
                    int recon_width, int recon_height,
                    int *out_bv_x, int *out_bv_y);

/* ---- Palette Mode ---- */

int vcx_palette_build(const uint8_t *src, int stride,
                       int width, int height,
                       uint8_t *palette, int max_palette_size);

void vcx_palette_encode(const uint8_t *src, int stride,
                          int width, int height,
                          const uint8_t *palette, int palette_size,
                          uint8_t *index_map);

void vcx_palette_reconstruct(const uint8_t *palette, const uint8_t *index_map,
                               uint8_t *dst, int stride,
                               int width, int height);

int vcx_palette_distortion(const uint8_t *src, int stride,
                             int width, int height,
                             const uint8_t *palette, int palette_size,
                             const uint8_t *index_map);

/* ---- TIMD (Template-based Intra Mode Derivation) ---- */

int vcx_timd_satd_4x4(const uint8_t *src, const uint8_t *pred, int stride);

int vcx_timd_derive_mode(const uint8_t *recon, int stride,
                          int x, int y, int width, int height,
                          int frame_width, int frame_height);

int vcx_timd_refine_mode(const uint8_t *recon, int stride,
                          int x, int y, int width, int height,
                          int frame_width, int frame_height, int coarse_mode);

/* ---- Subblock Transform (SBT) ---- */

#define VCX_SBT_NONE          0
#define VCX_SBT_HALF_HORZ     1
#define VCX_SBT_HALF_VERT     2
#define VCX_SBT_QUARTER_HORZ  3
#define VCX_SBT_QUARTER_VERT  4

int  vcx_sbt_allowed(int width, int height);
void vcx_sbt_get_region(int sbt, int width, int height, int pos_flag,
                         int *sub_x, int *sub_y, int *sub_w, int *sub_h);
void vcx_sbt_apply(const int16_t *residual, int16_t *coeff,
                    int width, int height, int sbt, int pos_flag);
int  vcx_sbt_choose(const int16_t *residual, int width, int height, double lambda);

/* ---- Intra Sub-Partitions (ISP) ---- */

#define VCX_ISP_NONE  0
#define VCX_ISP_HORZ  1
#define VCX_ISP_VERT  2

int    vcx_isp_allowed(int width, int height, int intra_mode);
int    vcx_isp_num_parts(int isp_mode, int width, int height);
void   vcx_isp_get_subpart(int isp_mode, int part_idx, int num_parts,
                            int width, int height,
                            int *sub_x, int *sub_y, int *sub_w, int *sub_h);
void   vcx_isp_encode_block(const uint8_t *src, int src_stride,
                              uint8_t *recon, int recon_stride,
                              int width, int height,
                              int intra_mode, int isp_mode);
double vcx_isp_rd_cost(const uint8_t *src, int src_stride,
                        int width, int height,
                        int intra_mode, int isp_mode);

/* ---- LMCS (Luma Mapping with Chroma Scaling) ---- */

typedef struct {
    int num_pieces;
    int input_pivot[17];
    int mapped_pivot[17];
    uint8_t fwd_lut[256];
    uint8_t inv_lut[256];
    int chroma_scale_coeff[16];
} vcx_lmcs_params;

void vcx_lmcs_init_default(vcx_lmcs_params *p);
void vcx_lmcs_build_lut(vcx_lmcs_params *p);
void vcx_lmcs_fwd_map(const uint8_t *src, uint8_t *dst,
                       int stride, int width, int height,
                       const vcx_lmcs_params *p);
void vcx_lmcs_inv_map(const uint8_t *src, uint8_t *dst,
                       int stride, int width, int height,
                       const vcx_lmcs_params *p);
void vcx_lmcs_scale_chroma(int16_t *chroma_res, int width, int height,
                             int luma_avg, const vcx_lmcs_params *p);
void vcx_lmcs_derive(const uint8_t *src, int stride,
                      int width, int height, vcx_lmcs_params *p);

/* ---- CIIP (Combined Inter-Intra Prediction) ---- */

int    vcx_ciip_allowed(int width, int height, int is_bi_pred);
void   vcx_ciip_weight(int width, int height, uint8_t *weight_map);
void   vcx_ciip_blend(const uint8_t *inter_pred, const uint8_t *intra_pred,
                       uint8_t *output, int stride, int width, int height,
                       const uint8_t *weight_map);
void   vcx_ciip_predict(const uint8_t *ref, int ref_stride,
                          const uint8_t *above, const uint8_t *left,
                          uint8_t *output, int stride, int width, int height,
                          vcx_mv mv, int ref_width, int ref_height);
double vcx_ciip_rd_cost(const uint8_t *src, int src_stride,
                         const uint8_t *ref, int ref_stride,
                         const uint8_t *above, const uint8_t *left,
                         int width, int height,
                         vcx_mv mv, int ref_width, int ref_height);

/* ---- BCW (Bi-prediction with CU-level Weights) ---- */

#define VCX_BCW_NUM_WEIGHTS 5

int  vcx_bcw_allowed(int width, int height);
void vcx_bcw_get_weights(int bcw_idx, int *w0, int *w1);
void vcx_bcw_blend(const uint8_t *pred_l0, const uint8_t *pred_l1,
                    uint8_t *output, int stride, int width, int height,
                    int bcw_idx);
int  vcx_bcw_choose(const uint8_t *src, int src_stride,
                     const uint8_t *pred_l0, const uint8_t *pred_l1,
                     int stride, int width, int height);
void vcx_bcw_predict(const uint8_t *ref_l0, int ref_l0_stride,
                      const uint8_t *ref_l1, int ref_l1_stride,
                      uint8_t *output, int stride, int width, int height,
                      vcx_mv mv_l0, vcx_mv mv_l1,
                      int ref_width, int ref_height, int bcw_idx);

/* ---- NN In-Loop Filter ---- */

#define VCX_NN_FILTER_CHANNELS 8
#define VCX_NN_FILTER_KERNEL   3

typedef struct {
    int16_t weights[VCX_NN_FILTER_CHANNELS][VCX_NN_FILTER_KERNEL][VCX_NN_FILTER_KERNEL];
    int16_t bias[VCX_NN_FILTER_CHANNELS];
} vcx_nn_conv_layer;

typedef struct {
    vcx_nn_conv_layer conv1;
    vcx_nn_conv_layer conv2;
    vcx_nn_conv_layer conv3;
} vcx_nn_filter_model;

void   vcx_nn_filter_init(vcx_nn_filter_model *model);
void   vcx_nn_filter_apply(const uint8_t *input, uint8_t *output,
                            int stride, int width, int height,
                            const vcx_nn_filter_model *model);
double vcx_nn_filter_quality(const uint8_t *orig, const uint8_t *filtered,
                              const uint8_t *unfiltered, int stride,
                              int width, int height);

/* ---- NN Intra Prediction ---- */

#define VCX_NN_INTRA_HIDDEN     32
#define VCX_NN_INTRA_MAX_INPUT  32
#define VCX_NN_INTRA_MAX_OUTPUT 64

typedef struct {
    int16_t w1[VCX_NN_INTRA_HIDDEN][VCX_NN_INTRA_MAX_INPUT];
    int16_t b1[VCX_NN_INTRA_HIDDEN];
    int16_t w2[VCX_NN_INTRA_MAX_OUTPUT][VCX_NN_INTRA_HIDDEN];
    int16_t b2[VCX_NN_INTRA_MAX_OUTPUT];
} vcx_nn_intra_model;

void   vcx_nn_intra_init(vcx_nn_intra_model *model);
void   vcx_nn_intra_predict(const uint8_t *above, const uint8_t *left,
                              uint8_t *dst, int stride, int size,
                              const vcx_nn_intra_model *model);
double vcx_nn_intra_cost(const uint8_t *src, int src_stride,
                          const uint8_t *above, const uint8_t *left,
                          int size, const vcx_nn_intra_model *model);
int    vcx_nn_intra_decide(const uint8_t *src, int src_stride,
                            const uint8_t *above, const uint8_t *left,
                            int size, const vcx_nn_intra_model *model,
                            double *nn_cost);

/* ---- NVRC (Neural Video Representation Compression) ---- */

#define VCX_NVRC_HIDDEN          16
#define VCX_NVRC_FOURIER_FEATURES 8

typedef struct {
    float freq[VCX_NVRC_FOURIER_FEATURES];
    float w1[VCX_NVRC_HIDDEN][VCX_NVRC_FOURIER_FEATURES * 4];
    float b1[VCX_NVRC_HIDDEN];
    float w2[VCX_NVRC_HIDDEN][VCX_NVRC_HIDDEN];
    float b2[VCX_NVRC_HIDDEN];
    float w3[VCX_NVRC_HIDDEN];
    float b3;
} vcx_nvrc_model;

void   vcx_nvrc_init(vcx_nvrc_model *model);
float  vcx_nvrc_infer(const vcx_nvrc_model *model, float x, float y);
void   vcx_nvrc_render(const vcx_nvrc_model *model, uint8_t *dst,
                        int stride, int width, int height);
void   vcx_nvrc_fit(vcx_nvrc_model *model, const uint8_t *src,
                     int stride, int width, int height, int iterations);
double vcx_nvrc_psnr(const vcx_nvrc_model *model, const uint8_t *src,
                      int stride, int width, int height);

/* ---- Neural Wrapping ---- */

#define VCX_NW_LUT_SIZE        256
#define VCX_NW_NUM_CTRL_POINTS 8

typedef struct {
    float ctrl_input[VCX_NW_NUM_CTRL_POINTS];
    float ctrl_output[VCX_NW_NUM_CTRL_POINTS];
    uint8_t fwd_lut[VCX_NW_LUT_SIZE];
    uint8_t inv_lut[VCX_NW_LUT_SIZE];
    float spatial_sigma;
    float contrast_gain;
} vcx_neural_wrap;

void   vcx_nw_init_default(vcx_neural_wrap *nw);
void   vcx_nw_build_lut(vcx_neural_wrap *nw);
void   vcx_nw_forward(const uint8_t *src, uint8_t *dst, int stride,
                       int width, int height, const vcx_neural_wrap *nw);
void   vcx_nw_inverse(const uint8_t *src, uint8_t *dst, int stride,
                       int width, int height, const vcx_neural_wrap *nw);
void   vcx_nw_adapt(vcx_neural_wrap *nw, const uint8_t *src, int stride,
                     int width, int height);
double vcx_nw_perceptual_distortion(const uint8_t *orig, const uint8_t *recon,
                                     int stride, int width, int height,
                                     const vcx_neural_wrap *nw);

/* ---- Diffusion-based Compression ---- */

#define VCX_DIFF_MAX_STEPS   20
#define VCX_DIFF_NOISE_SCALE 50

typedef struct {
    int      num_steps;
    float    noise_schedule[VCX_DIFF_MAX_STEPS];
    float    step_size;
    uint32_t seed;
} vcx_diffusion_params;

void   vcx_diff_init(vcx_diffusion_params *params);
void   vcx_diff_encode(const uint8_t *src, int stride, int width, int height,
                        uint8_t *seed_data, int *seed_size,
                        const vcx_diffusion_params *params);
void   vcx_diff_decode(const uint8_t *seed_data, int seed_w, int seed_h,
                        uint8_t *output, int stride, int width, int height,
                        const vcx_diffusion_params *params);
double vcx_diff_quality(const uint8_t *orig, const uint8_t *recon,
                         int stride, int width, int height);

/* ---- Memory helpers ---- */

static inline void *vcx_malloc(size_t size)
{
    return malloc(size);
}

static inline void *vcx_calloc(size_t count, size_t size)
{
    return calloc(count, size);
}

static inline void vcx_free(void *ptr)
{
    free(ptr);
}

#endif /* VCX_INTERNAL_H */
