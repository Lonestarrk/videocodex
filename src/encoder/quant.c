/**
 * VideoCodex - VVC-style quantization
 *
 * qstep = 2^((QP - 4) / 6)
 * Quantization scale factors for QP % 6 (fixed-point)
 *
 * Dependent quantization (depquant):
 *   Uses a 4-state machine with two quantizers (Q0 and Q1).
 *   Q0 reconstructs at even multiples of the step size.
 *   Q1 reconstructs at odd multiples of the step size (offset by half step).
 *   A Viterbi trellis search processes coefficients in reverse scan order
 *   to find the quantization path minimizing total rate-distortion cost.
 */

#include "vcx_internal.h"
#include <math.h>
#include <limits.h>

static const int quant_scale[6]   = { 26214, 23302, 20560, 18396, 16384, 14564 };
static const int dequant_scale[6] = { 40, 45, 51, 57, 64, 72 };

void vcx_quant_fwd(const int16_t *coeff, int16_t *qcoeff, int16_t *dqcoeff,
                   int width, int height, int qp, int bit_depth)
{
    int n = width * height;
    int qp_rem = qp % 6;
    int qp_per = qp / 6;

    int q_scale = quant_scale[qp_rem];
    int dq_scale = dequant_scale[qp_rem];

    int q_shift = 15 + qp_per - (bit_depth - 8);
    int q_offset;
    int dq_shift;
    int i;

    if (q_shift < 0) q_shift = 0;
    q_offset = (1 << q_shift) / 3;

    dq_shift = qp_per - (bit_depth - 8);

    for (i = 0; i < n; i++) {
        int c = coeff[i];
        int sign = (c < 0) ? -1 : 1;
        int abs_c = (c < 0) ? -c : c;
        int level = (abs_c * q_scale + q_offset) >> q_shift;
        int dq_val;

        qcoeff[i] = (int16_t)(sign * level);

        if (dq_shift >= 0)
            dq_val = qcoeff[i] * dq_scale << dq_shift;
        else
            dq_val = (qcoeff[i] * dq_scale + (1 << (-dq_shift - 1))) >> (-dq_shift);

        /* Clamp to int16_t range */
        if (dq_val > 32767) dq_val = 32767;
        else if (dq_val < -32768) dq_val = -32768;
        dqcoeff[i] = (int16_t)dq_val;
    }
}

/* ========================================================================
 * Dependent Quantization - Viterbi Trellis Search
 * ========================================================================
 *
 * The depquant state machine has 4 states (0..3). Each state maps to one of
 * two quantizers:
 *   - States 0, 1 use quantizer Q0 (even reconstruction: level * step)
 *   - States 2, 3 use quantizer Q1 (odd reconstruction: level * step + step/2)
 *
 * State transitions depend on the parity (even/odd) of the absolute level
 * chosen at the current coefficient position:
 *
 *   Current state | Even level -> Next state | Odd level -> Next state
 *   -------------------------------------------------------------------
 *        0        |       0                  |       2
 *        1        |       2                  |       0
 *        2        |       1                  |       3
 *        3        |       3                  |       1
 *
 * The trellis is processed in reverse scan order (last coefficient first).
 * The initial state is 0.
 */

#define DEPQUANT_NUM_STATES 4
#define DEPQUANT_MAX_COEFFS 4096  /* 64x64 maximum TU size */

/* State transition table: next_state[current_state][parity]
 * parity 0 = even level, parity 1 = odd level */
static const int depquant_state_trans[DEPQUANT_NUM_STATES][2] = {
    { 0, 2 },   /* state 0: even->0, odd->2 */
    { 2, 0 },   /* state 1: even->2, odd->0 */
    { 1, 3 },   /* state 2: even->1, odd->3 */
    { 3, 1 },   /* state 3: even->3, odd->1 */
};

/* Which quantizer does each state use? 0=Q0 (even), 1=Q1 (odd offset) */
static const int depquant_state_quant[DEPQUANT_NUM_STATES] = { 0, 0, 1, 1 };

/* Trellis node for Viterbi search */
typedef struct {
    double cost;                    /* Accumulated RD cost up to this point */
    int    level;                   /* Quantized level chosen at this position */
    int    prev_state;              /* Previous state in the optimal path */
} depquant_trellis_node;

/**
 * Compute dequantized value for a given level, quantizer type, and QP parameters.
 * Q0: reconstructs at even multiples -> level * step_size
 * Q1: reconstructs at odd multiples  -> level * step_size + step_size / 2  (sign-aware)
 *
 * Returns the dequantized value, clamped to int16_t range [-32768, 32767].
 */
static int depquant_dequant(int level, int quantizer, int dq_scale, int dq_shift)
{
    int dq_val;
    int abs_level = (level < 0) ? -level : level;
    int sign = (level < 0) ? -1 : (level > 0) ? 1 : 0;

    if (abs_level == 0) return 0;

    if (dq_shift >= 0) {
        dq_val = abs_level * dq_scale << dq_shift;
    } else {
        dq_val = (abs_level * dq_scale + (1 << (-dq_shift - 1))) >> (-dq_shift);
    }

    /* For Q1, add half-step offset */
    if (quantizer == 1) {
        int half_step;
        if (dq_shift >= 0) {
            half_step = (dq_scale << dq_shift) / 2;
        } else {
            half_step = (dq_scale / 2 + (1 << (-dq_shift - 1))) >> (-dq_shift);
            if (half_step < 1) half_step = 1;
        }
        dq_val += half_step;
    }

    dq_val = sign * dq_val;

    /* Clamp to int16_t range */
    if (dq_val > 32767) dq_val = 32767;
    else if (dq_val < -32768) dq_val = -32768;

    return dq_val;
}

/**
 * Estimate the number of bits to code a given quantized level.
 * Uses a simple model: 0 costs 1 bit (coded block flag / sig_coeff_flag = 0),
 * non-zero costs approx 1 + 2*log2(|level|+1) bits (sig flag + abs_level coding).
 */
static double depquant_estimate_bits(int level)
{
    int abs_level = (level < 0) ? -level : level;
    if (abs_level == 0)
        return 1.0;
    return 1.0 + 1.0 + 2.0 * log2((double)abs_level + 1.0);
}

/**
 * Compute the optimal quantization level by inverting the dequantization formula.
 * Returns the level whose dequantized value is closest to abs_c.
 * This is used to find the right neighborhood for the trellis candidate search,
 * especially when the standard quantization formula and dequantization formula
 * produce mismatched results (e.g., due to int16_t clamping).
 */
static int depquant_optimal_level(int abs_c, int quantizer, int dq_scale, int dq_shift)
{
    int step;
    int half_step_offset = 0;
    int level;

    /* Compute the effective step size of the dequantizer */
    if (dq_shift >= 0) {
        step = dq_scale << dq_shift;
    } else {
        /* For negative dq_shift, this is approximate; step may be < 1 */
        step = (dq_scale + (1 << (-dq_shift - 1))) >> (-dq_shift);
    }

    if (step <= 0) step = 1;

    /* For Q1, the dequantized value is level*step + half_step, so we
     * need to adjust the target */
    if (quantizer == 1) {
        if (dq_shift >= 0) {
            half_step_offset = (dq_scale << dq_shift) / 2;
        } else {
            half_step_offset = (dq_scale / 2 + (1 << (-dq_shift - 1))) >> (-dq_shift);
            if (half_step_offset < 1) half_step_offset = 1;
        }
    }

    /* level = round((abs_c - half_step_offset) / step) */
    if (abs_c <= half_step_offset)
        return 0;

    level = (abs_c - half_step_offset + step / 2) / step;
    if (level < 0) level = 0;

    return level;
}

void vcx_depquant_trellis(const int16_t *coeff, int16_t *qcoeff, int16_t *dqcoeff,
                          int width, int height, int qp, double lambda, int bit_depth)
{
    int n = width * height;
    int qp_rem = qp % 6;
    int qp_per = qp / 6;
    int dq_scale = dequant_scale[qp_rem];
    int dq_shift;
    int i, s;

    /*
     * Trellis storage: (n+1) columns x DEPQUANT_NUM_STATES rows.
     * Column i stores the state of the trellis *entering* coefficient i.
     * Column n stores the terminal state (after the last coefficient).
     *
     * At column i with state s:
     *   - cost: accumulated RD cost for the best path reaching state s at column i
     *   - level: the quantized level chosen at position i (valid for columns 0..n-1)
     *   - prev_state: the state at column i-1 that leads here
     */
    depquant_trellis_node *trellis;
    int *path_level;
    int *path_state;

    if (n <= 0 || n > DEPQUANT_MAX_COEFFS) {
        return;
    }

    dq_shift = qp_per - (bit_depth - 8);

    trellis = (depquant_trellis_node *)vcx_calloc(
        (size_t)(n + 1) * DEPQUANT_NUM_STATES, sizeof(depquant_trellis_node));
    path_level = (int *)vcx_calloc((size_t)n, sizeof(int));
    path_state = (int *)vcx_calloc((size_t)(n + 1), sizeof(int));

    if (!trellis || !path_level || !path_state) {
        vcx_quant_fwd(coeff, qcoeff, dqcoeff, width, height, qp, bit_depth);
        vcx_free(trellis);
        vcx_free(path_level);
        vcx_free(path_state);
        return;
    }

    #define TNODE(col, st) trellis[(col) * DEPQUANT_NUM_STATES + (st)]

    /* ----------------------------------------------------------------
     * Initialize column 0: the initial state is 0 (cost 0), all other
     * states are unreachable (cost infinity).
     * ---------------------------------------------------------------- */
    for (s = 0; s < DEPQUANT_NUM_STATES; s++) {
        TNODE(0, s).cost = 1e30;
        TNODE(0, s).level = 0;
        TNODE(0, s).prev_state = -1;
    }
    TNODE(0, 0).cost = 0.0;  /* start in state 0 */

    /* ----------------------------------------------------------------
     * Forward pass: process coefficients 0 .. n-1.
     *
     * At position i, for each incoming state s (column i), try candidate
     * levels. The quantizer is determined by s. The chosen level's parity
     * determines the outgoing state at column i+1:
     *   outgoing_state = depquant_state_trans[s][parity(level)]
     *
     * We accumulate cost at column i+1 for the outgoing state.
     * ---------------------------------------------------------------- */
    for (i = 0; i < n; i++) {
        int c = coeff[i];
        int sign = (c < 0) ? -1 : 1;
        int abs_c = (c < 0) ? -c : c;

        /* Initialize all states at column i+1 to infinity */
        for (s = 0; s < DEPQUANT_NUM_STATES; s++) {
            TNODE(i + 1, s).cost = 1e30;
            TNODE(i + 1, s).level = 0;
            TNODE(i + 1, s).prev_state = -1;
        }

        /* For each reachable incoming state s at column i */
        for (s = 0; s < DEPQUANT_NUM_STATES; s++) {
            double incoming_cost = TNODE(i, s).cost;
            int quantizer = depquant_state_quant[s];
            int opt_level;
            int candidates[8];
            int num_candidates = 0;
            int ci;

            if (incoming_cost >= 1e29) continue;  /* unreachable */

            /* Compute the dequant-aware optimal level for this quantizer.
             * This inverts the dequant formula to find the level whose
             * dequantized value is closest to abs_c, avoiding the issue
             * where the standard quant formula produces a level whose
             * dequant value overflows int16_t. */
            opt_level = depquant_optimal_level(abs_c, quantizer, dq_scale, dq_shift);

            /* Build candidate list: 0, opt-1, opt, opt+1, and also 1
             * to ensure we always try the smallest non-zero level. */
            candidates[num_candidates++] = 0;
            if (opt_level > 1) candidates[num_candidates++] = opt_level - 1;
            if (opt_level > 0) candidates[num_candidates++] = opt_level;
            candidates[num_candidates++] = opt_level + 1;
            /* Always try level 1 if not already included */
            if (opt_level != 1 && opt_level != 0)
                candidates[num_candidates++] = 1;
            /* Also try level 2 if opt_level is far from it */
            if (opt_level > 3)
                candidates[num_candidates++] = 2;

            for (ci = 0; ci < num_candidates; ci++) {
                int try_level = candidates[ci];
                int parity, next_state;
                int signed_level;
                int dq_val;
                double dist, bits, cost;

                parity = try_level & 1;
                next_state = depquant_state_trans[s][parity];
                signed_level = sign * try_level;

                if (try_level == 0) {
                    signed_level = 0;
                    dq_val = 0;
                } else {
                    dq_val = depquant_dequant(signed_level, quantizer, dq_scale, dq_shift);
                }

                dist = (double)(c - dq_val) * (double)(c - dq_val);
                bits = depquant_estimate_bits(try_level);
                cost = incoming_cost + dist + lambda * bits;

                if (cost < TNODE(i + 1, next_state).cost) {
                    TNODE(i + 1, next_state).cost = cost;
                    TNODE(i + 1, next_state).level = signed_level;
                    TNODE(i + 1, next_state).prev_state = s;
                }
            }
        }
    }

    /* ----------------------------------------------------------------
     * Find the best terminal state at column n.
     * ---------------------------------------------------------------- */
    {
        double best_final_cost = 1e30;
        int best_final_state = 0;

        for (s = 0; s < DEPQUANT_NUM_STATES; s++) {
            if (TNODE(n, s).cost < best_final_cost) {
                best_final_cost = TNODE(n, s).cost;
                best_final_state = s;
            }
        }

        /* Backtrack from column n to column 0 to recover the path.
         * At column i+1, prev_state tells us the state at column i,
         * and level tells us the level chosen at position i. */
        path_state[n] = best_final_state;
        for (i = n; i >= 1; i--) {
            int st = path_state[i];
            path_level[i - 1] = TNODE(i, st).level;
            path_state[i - 1] = TNODE(i, st).prev_state;
            if (path_state[i - 1] < 0) path_state[i - 1] = 0; /* safety */
        }
    }

    /* ----------------------------------------------------------------
     * Write out the quantized and dequantized coefficients.
     * path_state[i] is the state entering position i, which determines
     * the quantizer used at position i.
     * ---------------------------------------------------------------- */
    for (i = 0; i < n; i++) {
        int level = path_level[i];
        int state = path_state[i];
        int quantizer = depquant_state_quant[state];
        int dq_val;

        qcoeff[i] = (int16_t)level;

        if (level == 0) {
            dq_val = 0;
        } else {
            dq_val = depquant_dequant(level, quantizer, dq_scale, dq_shift);
        }

        /* Clamp to int16_t range */
        if (dq_val > 32767) dq_val = 32767;
        else if (dq_val < -32768) dq_val = -32768;
        dqcoeff[i] = (int16_t)dq_val;
    }

    #undef TNODE

    vcx_free(trellis);
    vcx_free(path_level);
    vcx_free(path_state);
}
