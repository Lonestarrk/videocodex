#include "vcx_internal.h"

/**
 * Deblocking filter
 *
 * Applied at block boundaries to reduce blocking artifacts.
 * Boundary strength (BS) is derived from coding mode and QP differences.
 * Longer tap filters (up to 7-tap) are used for larger block sizes.
 *
 * Phase 16: Enhanced deblocking with long tap filters.
 *   - Boundary strength derivation from coding modes, MVs, and coefficients
 *   - VVC-style QP-based beta/tc threshold lookup tables
 *   - 7-tap strong filter for CU boundaries >= 32 samples
 *   - Filter decision function that selects 4-tap vs 7-tap
 */

static int clip3(int lo, int hi, int val)
{
    if (val < lo) return lo;
    if (val > hi) return hi;
    return val;
}

/* --------------------------------------------------------------------- */
/*  Existing 4-tap deblocking filters                                    */
/* --------------------------------------------------------------------- */

void vcx_deblock_edge_h(uint8_t *pix, int stride, int beta, int tc)
{
    for (int i = 0; i < 4; i++) {
        int p2 = pix[-3 * stride + i];
        int p1 = pix[-2 * stride + i];
        int p0 = pix[-1 * stride + i];
        int q0 = pix[0 * stride + i];
        int q1 = pix[1 * stride + i];
        int q2 = pix[2 * stride + i];

        int dp = abs(p2 - 2 * p1 + p0);
        int dq = abs(q2 - 2 * q1 + q0);
        int d  = dp + dq;

        if (d < beta) {
            int delta = clip3(-tc, tc, (4 * (q0 - p0) + p1 - q1 + 4) >> 3);
            pix[-1 * stride + i] = (uint8_t)clip3(0, 255, p0 + delta);
            pix[0 * stride + i]  = (uint8_t)clip3(0, 255, q0 - delta);
        }
    }
}

void vcx_deblock_edge_v(uint8_t *pix, int stride, int beta, int tc)
{
    for (int i = 0; i < 4; i++) {
        int p2 = pix[i * stride - 3];
        int p1 = pix[i * stride - 2];
        int p0 = pix[i * stride - 1];
        int q0 = pix[i * stride + 0];
        int q1 = pix[i * stride + 1];
        int q2 = pix[i * stride + 2];

        int dp = abs(p2 - 2 * p1 + p0);
        int dq = abs(q2 - 2 * q1 + q0);
        int d  = dp + dq;

        if (d < beta) {
            int delta = clip3(-tc, tc, (4 * (q0 - p0) + p1 - q1 + 4) >> 3);
            pix[i * stride - 1] = (uint8_t)clip3(0, 255, p0 + delta);
            pix[i * stride + 0] = (uint8_t)clip3(0, 255, q0 - delta);
        }
    }
}

/* --------------------------------------------------------------------- */
/*  Boundary strength derivation                                         */
/* --------------------------------------------------------------------- */

int vcx_deblock_derive_bs(int mode_p, int mode_q, vcx_mv mv_p, vcx_mv mv_q,
                           int has_coeff)
{
    /* BS=2: either block has non-zero transform coefficients */
    if (has_coeff)
        return 2;

    /* BS=1: different prediction modes or MV difference >= 1 full pel */
    if (mode_p != mode_q)
        return 1;

    int mv_dx = abs(mv_p.x - mv_q.x);
    int mv_dy = abs(mv_p.y - mv_q.y);
    /* Quarter-pel MVs: threshold of 4 = 1 full pixel */
    if (mv_dx >= 4 || mv_dy >= 4)
        return 1;

    /* BS=0: same mode, similar MVs, no coefficients */
    return 0;
}

/* --------------------------------------------------------------------- */
/*  QP-based threshold tables (VVC-style)                                */
/* --------------------------------------------------------------------- */

/*
 * Beta table indexed by QP (0..51).
 * Values derived from VVC specification Table 8-18.
 */
static const int beta_table[52] = {
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,    /* QP  0- 9 */
     0,  0,  0,  0,  0,  0,  6,  7,  8,  9,    /* QP 10-19 */
    10, 11, 12, 13, 14, 15, 16, 17, 18, 20,    /* QP 20-29 */
    22, 24, 26, 28, 30, 32, 34, 36, 38, 40,    /* QP 30-39 */
    42, 44, 46, 48, 50, 52, 54, 56, 58, 60,    /* QP 40-49 */
    62, 64                                       /* QP 50-51 */
};

/*
 * Tc (threshold clipping) table indexed by QP (0..51).
 * Values derived from VVC specification Table 8-18.
 */
static const int tc_table[52] = {
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,    /* QP  0- 9 */
     0,  0,  0,  0,  0,  0,  0,  0,  1,  1,    /* QP 10-19 */
     1,  1,  1,  1,  1,  1,  1,  2,  2,  2,    /* QP 20-29 */
     2,  3,  3,  3,  3,  4,  4,  4,  5,  5,    /* QP 30-39 */
     6,  6,  7,  8,  9, 10, 11, 13, 14, 16,    /* QP 40-49 */
    18, 20                                       /* QP 50-51 */
};

int vcx_deblock_beta(int qp)
{
    int idx = clip3(0, 51, qp);
    return beta_table[idx];
}

int vcx_deblock_tc(int qp)
{
    int idx = clip3(0, 51, qp);
    return tc_table[idx];
}

/* --------------------------------------------------------------------- */
/*  7-tap strong deblocking filter                                       */
/* --------------------------------------------------------------------- */

/**
 * 7-tap strong deblocking filter for large block boundaries (>= 32 samples).
 *
 * Modifies p[0..2] and q[0..2] using all 7 samples p[0..3] and q[0..3].
 * The p pointer points to p0; samples at negative offsets are p1, p2, p3.
 * The q pointer points to q0; samples at positive offsets are q1, q2, q3.
 *
 * stride: offset between consecutive samples (1 for vertical edge, row stride
 *         for horizontal edge).
 */
void vcx_deblock_strong_7tap(uint8_t *p, uint8_t *q, int stride, int beta, int tc)
{
    int p0 = p[0];
    int p1 = p[-1 * stride];
    int p2 = p[-2 * stride];
    int p3 = p[-3 * stride];
    int q0 = q[0];
    int q1 = q[1 * stride];
    int q2 = q[2 * stride];
    int q3 = q[3 * stride];

    /* Check strong filter condition: gradient on both sides is small */
    int dp = abs(p2 - 2 * p1 + p0);
    int dq = abs(q2 - 2 * q1 + q0);
    int d  = dp + dq;

    if (d >= beta)
        return;

    /* Strong filter condition check */
    int dp3 = abs(p3 - p0);
    int dq3 = abs(q3 - q0);
    if (dp3 + dq3 >= beta)
        return;

    if (abs(p0 - q0) >= (5 * tc + 1) >> 1)
        return;

    int tc7 = 7 * tc;

    /* 7-tap filtering for p-side: p0, p1, p2 are modified */
    int new_p0 = clip3(0, 255, (p3 + 2 * p2 + 2 * p1 + 2 * p0 + q0 + 4) >> 3);
    int new_p1 = clip3(0, 255, (p3 + p2 + p1 + p0 + 2) >> 2);
    int new_p2 = clip3(0, 255, (2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3);

    /* 7-tap filtering for q-side: q0, q1, q2 are modified */
    int new_q0 = clip3(0, 255, (p0 + 2 * q0 + 2 * q1 + 2 * q2 + q3 + 4) >> 3);
    int new_q1 = clip3(0, 255, (q0 + q1 + q2 + q3 + 2) >> 2);
    int new_q2 = clip3(0, 255, (p0 + q0 + q1 + 3 * q2 + 2 * q3 + 4) >> 3);

    /* Clip changes to tc range */
    (void)tc7;
    p[0]             = (uint8_t)clip3(p0 - tc, p0 + tc, new_p0);
    p[-1 * stride]   = (uint8_t)clip3(p1 - tc, p1 + tc, new_p1);
    p[-2 * stride]   = (uint8_t)clip3(p2 - tc, p2 + tc, new_p2);
    q[0]             = (uint8_t)clip3(q0 - tc, q0 + tc, new_q0);
    q[1 * stride]    = (uint8_t)clip3(q1 - tc, q1 + tc, new_q1);
    q[2 * stride]    = (uint8_t)clip3(q2 - tc, q2 + tc, new_q2);
}

/* --------------------------------------------------------------------- */
/*  Filter decision and application                                      */
/* --------------------------------------------------------------------- */

/**
 * Apply the deblocking filter to a single edge in the image.
 *
 * img:         pointer to the pixel at the boundary (first sample on the
 *              q-side for vertical edges, first sample on the q-row for
 *              horizontal edges).
 * stride:      row stride of the image.
 * bs:          boundary strength (0 = no filter, 1 = normal, 2 = strong).
 * qp:          quantization parameter (0..51).
 * block_size:  the size (in pixels) of the smaller CU side at this edge.
 * is_vertical: 1 for vertical edge, 0 for horizontal edge.
 *
 * For block_size >= 32 and bs == 2, the 7-tap strong filter is applied.
 * Otherwise, the existing 4-tap normal filter is used.
 */
void vcx_deblock_filter_edge(uint8_t *img, int stride, int bs, int qp,
                              int block_size, int is_vertical)
{
    if (bs == 0)
        return;

    int beta = vcx_deblock_beta(qp);
    int tc   = vcx_deblock_tc(qp);

    /* Scale tc by boundary strength */
    if (bs == 2)
        tc = tc * 2;

    if (tc == 0 && beta == 0)
        return;

    /* Use strong 7-tap filter for large blocks with BS=2 */
    if (bs == 2 && block_size >= 32) {
        if (is_vertical) {
            /* Vertical edge: p samples are to the left, q to the right */
            for (int i = 0; i < 4; i++) {
                uint8_t *p_ptr = img + i * stride - 1; /* p0 */
                uint8_t *q_ptr = img + i * stride;     /* q0 */
                vcx_deblock_strong_7tap(p_ptr, q_ptr, 1, beta, tc);
            }
        } else {
            /* Horizontal edge: p samples are above, q below */
            for (int i = 0; i < 4; i++) {
                uint8_t *p_ptr = img - stride + i;  /* p0 */
                uint8_t *q_ptr = img + i;            /* q0 */
                vcx_deblock_strong_7tap(p_ptr, q_ptr, stride, beta, tc);
            }
        }
    } else {
        /* Use existing 4-tap normal filter */
        if (is_vertical) {
            vcx_deblock_edge_v(img, stride, beta, tc);
        } else {
            vcx_deblock_edge_h(img, stride, beta, tc);
        }
    }
}
