/**
 * VideoCodex Transform Coefficient Coding for CABAC
 *
 * VVC-style structured coefficient coding processes transform coefficients
 * in 4x4 sub-blocks (coding groups, CGs) in reverse diagonal scan order.
 *
 * Coding order per block:
 *   1. last_sig_coeff_x / last_sig_coeff_y  (position of last non-zero coeff)
 *   2. For each 4x4 CG from last to first:
 *      a. coded_sub_block_flag  - whether the CG has any non-zero coefficients
 *      b. sig_coeff_flag        - per-position significance
 *      c. abs_level_gtx_flag[0] - greater-than-1 flag
 *      d. par_level_flag        - parity of absolute level
 *      e. abs_level_gtx_flag[1] - greater-than-3 flag
 *      f. abs_remainder         - remaining level via Golomb-Rice (bypass bins)
 *      g. sign bits             - bypass coded
 */

#include "vcx_internal.h"

/* ----------------------------------------------------------------
 * Context offset table indices for coefficient coding.
 * Each syntax element uses a range of context state entries from
 * the caller-provided ctx_states[] array.
 * ---------------------------------------------------------------- */
#define CTX_CODED_BLK     0   /* coded_block_flag:         1 state  */
#define CTX_LAST_X        1   /* last_sig_coeff_x prefix: 18 states */
#define CTX_LAST_Y       19   /* last_sig_coeff_y prefix: 18 states */
#define CTX_CODED_SUB    37   /* coded_sub_block_flag:     4 states */
#define CTX_SIG_COEFF    41   /* sig_coeff_flag:           6 states */
#define CTX_GT1          47   /* abs_level_gtx_flag[0]:    4 states */
#define CTX_PAR          51   /* par_level_flag:           4 states */
#define CTX_GT3          55   /* abs_level_gtx_flag[1]:    4 states */
#define VCX_COEFF_NUM_CTX 59  /* total context states needed        */

/* ----------------------------------------------------------------
 * Diagonal scan order for a 4x4 sub-block
 *
 *  Index:   0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15
 *  (x,y): (0,0)(1,0)(0,1)(2,0)(1,1)(0,2)(3,0)(2,1)
 *          (1,2)(0,3)(3,1)(2,2)(1,3)(3,2)(2,3)(3,3)
 * ---------------------------------------------------------------- */
static const int diag_scan4x4_x[16] = {
    0, 1, 0, 2, 1, 0, 3, 2, 1, 0, 3, 2, 1, 3, 2, 3
};
static const int diag_scan4x4_y[16] = {
    0, 0, 1, 0, 1, 2, 0, 1, 2, 3, 1, 2, 3, 2, 3, 3
};

/* ----------------------------------------------------------------
 * CG (coding group) diagonal scan order
 *
 * For a block of CG_W x CG_H coding groups we traverse in reverse
 * diagonal order. We support up to 16x16 CGs (64x64 pixel block).
 * The scan table is built at runtime in build_cg_scan().
 * ---------------------------------------------------------------- */
#define MAX_CG_COUNT 256   /* 16x16 CGs max */

static int build_cg_scan(int cg_w, int cg_h, int *scan_x, int *scan_y)
{
    int count = 0;
    int max_diag = cg_w + cg_h - 2;
    int d;

    for (d = 0; d <= max_diag; d++) {
        int x = (d < cg_w) ? d : cg_w - 1;
        int y = d - x;
        while (x >= 0 && y < cg_h) {
            scan_x[count] = x;
            scan_y[count] = y;
            count++;
            x--;
            y++;
        }
    }
    return count;
}

/* ----------------------------------------------------------------
 * Encode / decode a truncated-unary prefix of value val in [0, max)
 * using context-coded bins.
 * ---------------------------------------------------------------- */
static void encode_last_prefix(vcx_cabac_ctx *cabac, int val, int max_val,
                                uint8_t *ctx_states, int ctx_offset)
{
    int i;
    for (i = 0; i < val && i < max_val; i++) {
        int ctx_idx = (i < 3) ? i : 3;
        vcx_cabac_encode_bin(cabac, 1, &ctx_states[ctx_offset + ctx_idx]);
    }
    if (val < max_val) {
        int ctx_idx = (val < 3) ? val : 3;
        vcx_cabac_encode_bin(cabac, 0, &ctx_states[ctx_offset + ctx_idx]);
    }
}

static int decode_last_prefix(vcx_cabac_ctx *cabac, int max_val,
                               uint8_t *ctx_states, int ctx_offset)
{
    int val = 0;
    while (val < max_val) {
        int ctx_idx = (val < 3) ? val : 3;
        int bin = vcx_cabac_decode_bin(cabac, &ctx_states[ctx_offset + ctx_idx]);
        if (!bin)
            break;
        val++;
    }
    return val;
}

/* ----------------------------------------------------------------
 * Encode / decode a suffix in EG0 (Exp-Golomb order 0) using
 * bypass bins.  Used when the last-position prefix equals its
 * maximum and the actual coordinate still has remaining bits.
 *
 * For simplicity, the suffix is coded as fixed-length when the
 * prefix reaches its maximum, using ceil(log2(dim)) bypass bits.
 * ---------------------------------------------------------------- */
static int bits_for_dim(int dim)
{
    int b = 0;
    int v = dim - 1;
    while (v > 0) {
        b++;
        v >>= 1;
    }
    return b;
}

static void encode_last_suffix(vcx_cabac_ctx *cabac, int val, int prefix_max, int dim)
{
    if (prefix_max >= dim - 1)
        return; /* no suffix needed */
    /* If the prefix signalled the maximum, code the exact position in bypass */
    int remaining = val - prefix_max;
    int num_bits  = bits_for_dim(dim - prefix_max);
    int i;
    (void)remaining;
    (void)num_bits;

    /* Code the full value directly in fixed-length bypass bins */
    num_bits = bits_for_dim(dim);
    if (num_bits == 0) num_bits = 1;
    for (i = num_bits - 1; i >= 0; i--) {
        vcx_cabac_encode_bypass(cabac, (val >> i) & 1);
    }
}

static int decode_last_suffix(vcx_cabac_ctx *cabac, int prefix_val, int prefix_max, int dim)
{
    if (prefix_max >= dim - 1)
        return prefix_val; /* no suffix */

    int num_bits = bits_for_dim(dim);
    if (num_bits == 0) num_bits = 1;
    int val = 0;
    int i;
    for (i = num_bits - 1; i >= 0; i--) {
        val |= vcx_cabac_decode_bypass(cabac) << i;
    }
    return val;
}

/* ----------------------------------------------------------------
 * Golomb-Rice coding for abs_remainder
 * Rice parameter k is fixed to 1 for simplicity.
 * Encode: prefix = val >> k  (unary with bypass bins)
 *         suffix = val & ((1<<k)-1)  (k bypass bins)
 * ---------------------------------------------------------------- */
static void encode_golomb_rice(vcx_cabac_ctx *cabac, int val)
{
    int k = 1;
    int prefix = val >> k;
    int suffix = val & ((1 << k) - 1);
    int i;

    /* Cap the unary prefix to prevent runaway on very large values */
    int max_prefix = 15;
    if (prefix >= max_prefix) {
        /* Encode escape: max_prefix ones (no trailing 0 - the decoder
         * exits after reading max_prefix ones without consuming a 0).
         * Then Exp-Golomb of remainder.
         * escape_val encodes the full residual including suffix bits,
         * so we do NOT write separate suffix bits after this. */
        for (i = 0; i < max_prefix; i++)
            vcx_cabac_encode_bypass(cabac, 1);

        int escape_val = val - (max_prefix << k);
        int len = 0;
        int tmp = escape_val;
        while (tmp > 0) { len++; tmp >>= 1; }
        if (len == 0) len = 1;
        for (i = 0; i < len - 1 && i < 20; i++)
            vcx_cabac_encode_bypass(cabac, 1);
        vcx_cabac_encode_bypass(cabac, 0);
        for (i = len - 1; i >= 0; i--)
            vcx_cabac_encode_bypass(cabac, (escape_val >> i) & 1);
        return;
    }

    /* Normal: unary prefix + suffix */
    for (i = 0; i < prefix; i++)
        vcx_cabac_encode_bypass(cabac, 1);
    vcx_cabac_encode_bypass(cabac, 0);

    /* Suffix bits */
    for (i = k - 1; i >= 0; i--)
        vcx_cabac_encode_bypass(cabac, (suffix >> i) & 1);
}

static int decode_golomb_rice(vcx_cabac_ctx *cabac)
{
    int k = 1;
    int max_prefix = 15;
    int prefix = 0;
    int i;

    while (prefix < max_prefix) {
        if (vcx_cabac_decode_bypass(cabac) == 0)
            break;
        prefix++;
    }

    if (prefix == max_prefix) {
        /* Escape code: read length in unary, then value.
         * escape_val encodes the full residual (no separate suffix). */
        int len = 1;
        while (len < 21) {
            if (vcx_cabac_decode_bypass(cabac) == 0)
                break;
            len++;
        }
        int escape_val = 0;
        for (i = len - 1; i >= 0; i--)
            escape_val |= vcx_cabac_decode_bypass(cabac) << i;

        return (max_prefix << k) + escape_val;
    }

    /* Read suffix bits */
    int suffix = 0;
    for (i = k - 1; i >= 0; i--)
        suffix |= vcx_cabac_decode_bypass(cabac) << i;

    return (prefix << k) + suffix;
}

/* ----------------------------------------------------------------
 * Context index helpers
 * ---------------------------------------------------------------- */

/* Context index for sig_coeff_flag based on position in CG */
static int sig_ctx_idx(int scan_pos, int cg_idx, int num_cgs)
{
    /* Position in sub-block (0-15) and whether it is the DC CG */
    int is_dc_cg = (cg_idx == num_cgs - 1) ? 1 : 0;
    int local_idx;
    if (scan_pos == 0 && is_dc_cg)
        local_idx = 0;
    else if (scan_pos < 4)
        local_idx = 1;
    else if (scan_pos < 8)
        local_idx = 2;
    else if (scan_pos < 12)
        local_idx = 3;
    else
        local_idx = 4;

    /* Offset by DC/AC group */
    if (is_dc_cg)
        return local_idx;
    return (local_idx < 5) ? local_idx + 1 : 5;
}

/* Context index for gt1/par/gt3 based on position in CG */
static int level_ctx_idx(int scan_pos)
{
    if (scan_pos < 4)  return 0;
    if (scan_pos < 8)  return 1;
    if (scan_pos < 12) return 2;
    return 3;
}

/* Context index for coded_sub_block_flag */
static int csb_ctx_idx(int cg_x, int cg_y, int cg_w, int cg_h,
                        const int *coded_cgs, int num_cgs,
                        const int *cg_scan_x, const int *cg_scan_y)
{
    /* Check right and below CG neighbors */
    int right = 0, below = 0;
    int i;
    (void)num_cgs;

    if (cg_x + 1 < cg_w) {
        /* Find the coded_cgs entry for (cg_x+1, cg_y) */
        for (i = 0; i < cg_w * cg_h; i++) {
            if (cg_scan_x[i] == cg_x + 1 && cg_scan_y[i] == cg_y) {
                right = coded_cgs[i];
                break;
            }
        }
    }
    if (cg_y + 1 < cg_h) {
        for (i = 0; i < cg_w * cg_h; i++) {
            if (cg_scan_x[i] == cg_x && cg_scan_y[i] == cg_y + 1) {
                below = coded_cgs[i];
                break;
            }
        }
    }

    if (right && below) return 3;
    if (right || below) return 2;
    return 1;
}

/* ================================================================
 * Encoder
 * ================================================================ */

void vcx_coeff_encode(vcx_cabac_ctx *cabac, const int16_t *coeff,
                       int width, int height, uint8_t *ctx_states)
{
    int num_coeff = width * height;
    int cg_w = (width  + 3) >> 2;  /* number of 4x4 CGs horizontally */
    int cg_h = (height + 3) >> 2;  /* number of 4x4 CGs vertically */
    int num_cgs = cg_w * cg_h;

    /* Build CG scan order (diagonal) */
    int cg_scan_x[MAX_CG_COUNT];
    int cg_scan_y[MAX_CG_COUNT];
    int cg_count = build_cg_scan(cg_w, cg_h, cg_scan_x, cg_scan_y);
    (void)cg_count;

    /* Collect absolute levels and signs in scan order */
    /* We traverse in CG diagonal scan order, within each CG in 4x4 diagonal scan */
    int abs_levels[4096];  /* max 64x64 */
    int signs[4096];
    int scan_to_raster[4096];
    int total_scan = 0;
    int c, s;

    for (c = 0; c < num_cgs; c++) {
        int cg_x0 = cg_scan_x[c] * 4;
        int cg_y0 = cg_scan_y[c] * 4;
        for (s = 0; s < 16; s++) {
            int lx = diag_scan4x4_x[s];
            int ly = diag_scan4x4_y[s];
            int px = cg_x0 + lx;
            int py = cg_y0 + ly;
            int idx;
            if (px < width && py < height) {
                idx = py * width + px;
                int val = coeff[idx];
                abs_levels[total_scan] = (val < 0) ? -val : val;
                signs[total_scan] = (val < 0) ? 1 : 0;
            } else {
                abs_levels[total_scan] = 0;
                signs[total_scan] = 0;
            }
            scan_to_raster[total_scan] = (c * 16) + s;
            total_scan++;
        }
    }
    (void)scan_to_raster;
    (void)num_coeff;

    /* Find last non-zero coefficient in scan order */
    int last_scan_pos = -1;
    for (s = total_scan - 1; s >= 0; s--) {
        if (abs_levels[s] != 0) {
            last_scan_pos = s;
            break;
        }
    }

    /* coded_block_flag: 1 if block has any non-zero coefficients, 0 otherwise */
    vcx_cabac_encode_bin(cabac, last_scan_pos >= 0 ? 1 : 0,
                          &ctx_states[CTX_CODED_BLK]);
    if (last_scan_pos < 0)
        return;  /* All-zero block */

    /* Compute the (x, y) position of the last significant coefficient */
    int last_cg   = last_scan_pos / 16;
    int last_local = last_scan_pos % 16;
    int last_x = cg_scan_x[last_cg] * 4 + diag_scan4x4_x[last_local];
    int last_y = cg_scan_y[last_cg] * 4 + diag_scan4x4_y[last_local];

    /* Encode last_sig_coeff_x */
    int prefix_max_x = (width  < 4) ? width  - 1 : 3;
    int prefix_max_y = (height < 4) ? height - 1 : 3;

    if (width <= 4) {
        encode_last_prefix(cabac, last_x, prefix_max_x, ctx_states, CTX_LAST_X);
    } else {
        int prefix_x = (last_x < prefix_max_x) ? last_x : prefix_max_x;
        encode_last_prefix(cabac, prefix_x, prefix_max_x, ctx_states, CTX_LAST_X);
        if (prefix_x == prefix_max_x) {
            encode_last_suffix(cabac, last_x, prefix_max_x, width);
        }
    }

    /* Encode last_sig_coeff_y */
    if (height <= 4) {
        encode_last_prefix(cabac, last_y, prefix_max_y, ctx_states, CTX_LAST_Y);
    } else {
        int prefix_y = (last_y < prefix_max_y) ? last_y : prefix_max_y;
        encode_last_prefix(cabac, prefix_y, prefix_max_y, ctx_states, CTX_LAST_Y);
        if (prefix_y == prefix_max_y) {
            encode_last_suffix(cabac, last_y, prefix_max_y, height);
        }
    }

    /* Mark which CGs are coded (have at least one non-zero coeff) */
    int coded_cgs[MAX_CG_COUNT];
    memset(coded_cgs, 0, sizeof(int) * (size_t)num_cgs);
    for (s = 0; s <= last_scan_pos; s++) {
        if (abs_levels[s] != 0)
            coded_cgs[s / 16] = 1;
    }
    if (num_cgs > 1) coded_cgs[0] = 1;  /* CG0 is always implied coded */

    /* -- Encode CGs in reverse scan order (from last_cg down to 0) -- */
    for (c = last_cg; c >= 0; c--) {
        int base = c * 16;

        /* coded_sub_block_flag (skip for first and last CG) */
        if (c != last_cg && c != 0) {
            int csb_ctx = csb_ctx_idx(cg_scan_x[c], cg_scan_y[c],
                                       cg_w, cg_h, coded_cgs, num_cgs,
                                       cg_scan_x, cg_scan_y);
            vcx_cabac_encode_bin(cabac, coded_cgs[c],
                                  &ctx_states[CTX_CODED_SUB + csb_ctx]);
        }

        if (!coded_cgs[c])
            continue;

        /* Determine the last position in this CG */
        int last_in_cg = 15;
        if (c == last_cg)
            last_in_cg = last_local;

        /* --- sig_coeff_flag --- */
        for (s = last_in_cg; s >= 0; s--) {
            int is_last_pos = (c == last_cg && s == last_local);
            if (is_last_pos) {
                /* Last significant position: implicitly 1, do not code */
                continue;
            }
            int ctx_id = sig_ctx_idx(s, c, num_cgs);
            int sig_val = abs_levels[base + s] != 0 ? 1 : 0;
            vcx_cabac_encode_bin(cabac, sig_val,
                                  &ctx_states[CTX_SIG_COEFF + ctx_id]);
        }
        /* --- abs_level_gtx_flag[0] (greater-than-1) --- */
        for (s = last_in_cg; s >= 0; s--) {
            if (abs_levels[base + s] == 0)
                continue;
            int gt1 = (abs_levels[base + s] > 1) ? 1 : 0;
            int ctx_id = level_ctx_idx(s);
            vcx_cabac_encode_bin(cabac, gt1, &ctx_states[CTX_GT1 + ctx_id]);
        }
        /* --- par_level_flag --- */
        for (s = last_in_cg; s >= 0; s--) {
            if (abs_levels[base + s] <= 1)
                continue;
            int par = (abs_levels[base + s] - 2) & 1;
            int ctx_id = level_ctx_idx(s);
            vcx_cabac_encode_bin(cabac, par, &ctx_states[CTX_PAR + ctx_id]);
        }
        /* --- abs_level_gtx_flag[1] (greater-than-3) --- */
        for (s = last_in_cg; s >= 0; s--) {
            if (abs_levels[base + s] <= 1)
                continue;
            int gt3 = (abs_levels[base + s] > 3) ? 1 : 0;
            int ctx_id = level_ctx_idx(s);
            vcx_cabac_encode_bin(cabac, gt3, &ctx_states[CTX_GT3 + ctx_id]);
        }
        /* --- abs_remainder (Golomb-Rice coded, bypass bins) --- */
        for (s = last_in_cg; s >= 0; s--) {
            if (abs_levels[base + s] <= 3)
                continue;
            int remainder = abs_levels[base + s] - 4;
            encode_golomb_rice(cabac, remainder);
        }
        /* --- sign bits (bypass coded) --- */
        for (s = last_in_cg; s >= 0; s--) {
            if (abs_levels[base + s] == 0)
                continue;
            vcx_cabac_encode_bypass(cabac, signs[base + s]);
        }
    }
}

/* ================================================================
 * Decoder
 * ================================================================ */

void vcx_coeff_decode(vcx_cabac_ctx *cabac, int16_t *coeff,
                       int width, int height, uint8_t *ctx_states)
{
    int num_coeff = width * height;
    int cg_w = (width  + 3) >> 2;
    int cg_h = (height + 3) >> 2;
    int num_cgs = cg_w * cg_h;

    /* Build CG scan order */
    int cg_scan_x[MAX_CG_COUNT];
    int cg_scan_y[MAX_CG_COUNT];
    int cg_count = build_cg_scan(cg_w, cg_h, cg_scan_x, cg_scan_y);
    (void)cg_count;

    /* Zero out the output */
    memset(coeff, 0, sizeof(int16_t) * (size_t)num_coeff);

    /* coded_block_flag: 0 = all-zero block */
    int coded = vcx_cabac_decode_bin(cabac, &ctx_states[CTX_CODED_BLK]);
    if (!coded)
        return;

    /* Decode last_sig_coeff_x */
    int prefix_max_x = (width  < 4) ? width  - 1 : 3;
    int prefix_max_y = (height < 4) ? height - 1 : 3;

    int last_x, last_y;

    if (width <= 4) {
        last_x = decode_last_prefix(cabac, prefix_max_x, ctx_states, CTX_LAST_X);
    } else {
        int prefix_x = decode_last_prefix(cabac, prefix_max_x, ctx_states, CTX_LAST_X);
        if (prefix_x == prefix_max_x) {
            last_x = decode_last_suffix(cabac, prefix_x, prefix_max_x, width);
        } else {
            last_x = prefix_x;
        }
    }

    /* Decode last_sig_coeff_y */
    if (height <= 4) {
        last_y = decode_last_prefix(cabac, prefix_max_y, ctx_states, CTX_LAST_Y);
    } else {
        int prefix_y = decode_last_prefix(cabac, prefix_max_y, ctx_states, CTX_LAST_Y);
        if (prefix_y == prefix_max_y) {
            last_y = decode_last_suffix(cabac, prefix_y, prefix_max_y, height);
        } else {
            last_y = prefix_y;
        }
    }

    /* Clamp to block bounds */
    if (last_x >= width)  last_x = width  - 1;
    if (last_y >= height) last_y = height - 1;

    /* Find which CG and local position corresponds to (last_x, last_y) */
    int last_cg = -1;
    int last_local = -1;
    {
        int target_cg_x = last_x >> 2;
        int target_cg_y = last_y >> 2;
        int target_lx   = last_x & 3;
        int target_ly   = last_y & 3;
        int c2;

        for (c2 = 0; c2 < num_cgs; c2++) {
            if (cg_scan_x[c2] == target_cg_x && cg_scan_y[c2] == target_cg_y) {
                last_cg = c2;
                break;
            }
        }
        if (last_cg < 0) last_cg = 0;

        /* Find the local scan position for (target_lx, target_ly) */
        for (c2 = 0; c2 < 16; c2++) {
            if (diag_scan4x4_x[c2] == target_lx && diag_scan4x4_y[c2] == target_ly) {
                last_local = c2;
                break;
            }
        }
        if (last_local < 0) last_local = 0;
    }

    /* Normal decode path */
    int coded_cgs[MAX_CG_COUNT];
    memset(coded_cgs, 0, sizeof(int) * (size_t)num_cgs);
    coded_cgs[last_cg] = 1;  /* The CG containing the last position is always coded */
    if (num_cgs > 1) coded_cgs[0] = 1;  /* CG 0 (DC) is always coded if more than one CG */

    /* Decode CGs in reverse scan order */
    int c;
    for (c = last_cg; c >= 0; c--) {
        /* coded_sub_block_flag */
        if (c != last_cg && c != 0) {
            int csb_ctx = csb_ctx_idx(cg_scan_x[c], cg_scan_y[c],
                                       cg_w, cg_h, coded_cgs, num_cgs,
                                       cg_scan_x, cg_scan_y);
            coded_cgs[c] = vcx_cabac_decode_bin(cabac,
                                                 &ctx_states[CTX_CODED_SUB + csb_ctx]);
        }

        if (!coded_cgs[c])
            continue;

        int last_in_cg = 15;
        if (c == last_cg)
            last_in_cg = last_local;

        int abs_levels_cg[16];
        int signs_cg[16];
        int s;
        memset(abs_levels_cg, 0, sizeof(abs_levels_cg));
        memset(signs_cg, 0, sizeof(signs_cg));

        /* --- sig_coeff_flag --- */
        for (s = last_in_cg; s >= 0; s--) {
            int is_last_pos = (c == last_cg && s == last_local);
            if (is_last_pos) {
                abs_levels_cg[s] = 1;  /* At least 1 */
                continue;
            }
            int ctx_id = sig_ctx_idx(s, c, num_cgs);
            int sig = vcx_cabac_decode_bin(cabac, &ctx_states[CTX_SIG_COEFF + ctx_id]);
            if (sig)
                abs_levels_cg[s] = 1;  /* At least 1 */
        }
        /* --- abs_level_gtx_flag[0] (greater-than-1) --- */
        for (s = last_in_cg; s >= 0; s--) {
            if (abs_levels_cg[s] == 0)
                continue;
            int ctx_id = level_ctx_idx(s);
            int gt1 = vcx_cabac_decode_bin(cabac, &ctx_states[CTX_GT1 + ctx_id]);
            if (gt1)
                abs_levels_cg[s] = 2;  /* At least 2 */
        }
        /* --- par_level_flag --- */
        for (s = last_in_cg; s >= 0; s--) {
            if (abs_levels_cg[s] <= 1)
                continue;
            int ctx_id = level_ctx_idx(s);
            int par = vcx_cabac_decode_bin(cabac, &ctx_states[CTX_PAR + ctx_id]);
            abs_levels_cg[s] = 2 + par;  /* 2 or 3 */
        }
        /* --- abs_level_gtx_flag[1] (greater-than-3) --- */
        for (s = last_in_cg; s >= 0; s--) {
            if (abs_levels_cg[s] <= 1)
                continue;
            int ctx_id = level_ctx_idx(s);
            int gt3 = vcx_cabac_decode_bin(cabac, &ctx_states[CTX_GT3 + ctx_id]);
            if (gt3)
                abs_levels_cg[s] |= 0x100;  /* mark for remainder decoding */
        }
        /* --- abs_remainder --- */
        for (s = last_in_cg; s >= 0; s--) {
            if (!(abs_levels_cg[s] & 0x100))
                continue;
            int par = (abs_levels_cg[s] & 1); /* parity bit */
            (void)par;
            int remainder = decode_golomb_rice(cabac);
            abs_levels_cg[s] = 4 + remainder;
        }
        /* --- sign bits --- */
        for (s = last_in_cg; s >= 0; s--) {
            if (abs_levels_cg[s] == 0)
                continue;
            signs_cg[s] = vcx_cabac_decode_bypass(cabac);
        }

        /* Write decoded coefficients to output */
        for (s = 0; s <= last_in_cg; s++) {
            if (abs_levels_cg[s] == 0)
                continue;
            int px = cg_scan_x[c] * 4 + diag_scan4x4_x[s];
            int py = cg_scan_y[c] * 4 + diag_scan4x4_y[s];
            if (px < width && py < height) {
                int16_t val = (int16_t)abs_levels_cg[s];
                if (signs_cg[s]) val = (int16_t)(-val);
                coeff[py * width + px] = val;
            }
        }
    }
}
