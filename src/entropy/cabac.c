/**
 * CABAC (Context-Adaptive Binary Arithmetic Coding)
 *
 * VideoCodex extends CABAC with:
 *   - Multi-hypothesis context modeling: uses 2 context models and
 *     selects the one with lower entropy, reducing mispredict penalty
 *   - Wider context windows for better correlation capture
 *   - Dependent quantization integration for joint rate-distortion
 *
 * Implementation based on the standard E1/E2/E3 arithmetic coding model:
 *   - Range maintained in [256..510] via renormalization
 *   - 10-bit coding window: WHOLE=1024, HALF=512, QUARTER=256
 *   - Bit-level output with outstanding-bits carry propagation
 *   - Byte-aligned output compatible with byte-aligned decoder input
 */

#include "vcx_internal.h"

/* ================================================================
 * Encoder
 *
 * The encoder maintains:
 *   - enc_low: the lower bound of the coding interval [0..1024)
 *   - ctx->range: the interval width [256..510]
 *   - enc_bits_outstanding: deferred E3 bits
 *   - enc_bit_buf / enc_bit_count: accumulate bits into bytes
 *
 * The coding interval is [enc_low, enc_low + range).
 * After LPS coding, enc_low can temporarily reach ~1020.
 * Renormalization outputs bits and restores range >= 256.
 *
 * E1/E2/E3 scaling with HALF=512, QUARTER=256:
 *   E1: enc_low + range <= HALF  => output 0, scale lower half
 *   E2: enc_low >= HALF          => output 1, scale upper half
 *   E3: straddle (neither E1 nor E2) => outstanding++, scale middle
 * ================================================================ */

static int      enc_bits_outstanding;
static uint32_t enc_low;
static uint8_t  enc_bit_buf;
static int      enc_bit_count;

#define ARI_HALF  512
#define ARI_QTR   256

static void enc_emit_byte(vcx_cabac_ctx *ctx, uint8_t b)
{
    if (ctx->buf_pos < ctx->buf_size)
        ctx->buffer[ctx->buf_pos++] = b;
}

static void enc_put_bit(vcx_cabac_ctx *ctx, int bit)
{
    enc_bit_buf = (uint8_t)((enc_bit_buf << 1) | (bit & 1));
    enc_bit_count++;
    if (enc_bit_count == 8) {
        enc_emit_byte(ctx, enc_bit_buf);
        enc_bit_buf = 0;
        enc_bit_count = 0;
    }
}

static void enc_bit_plus_follow(vcx_cabac_ctx *ctx, int bit)
{
    enc_put_bit(ctx, bit);
    while (enc_bits_outstanding > 0) {
        enc_put_bit(ctx, !bit);
        enc_bits_outstanding--;
    }
}

void vcx_cabac_init(vcx_cabac_ctx *ctx, uint8_t *buffer, size_t buf_size)
{
    ctx->low       = 0;
    ctx->range     = 510;
    ctx->bits_left = 0;
    ctx->buffer    = buffer;
    ctx->buf_size  = buf_size;
    ctx->buf_pos   = 0;

    enc_bits_outstanding = 0;
    enc_low              = 0;
    enc_bit_buf          = 0;
    enc_bit_count        = 0;
}

static void enc_renorm(vcx_cabac_ctx *ctx)
{
    while (ctx->range < 256) {
        if (enc_low + ctx->range <= ARI_HALF) {
            /* E1: interval entirely in lower half */
            enc_bit_plus_follow(ctx, 0);
        } else if (enc_low >= ARI_HALF) {
            /* E2: interval entirely in upper half */
            enc_bit_plus_follow(ctx, 1);
            enc_low -= ARI_HALF;
        } else {
            /* E3: interval straddles the midpoint */
            enc_bits_outstanding++;
            enc_low -= ARI_QTR;
        }
        enc_low    <<= 1;
        ctx->range <<= 1;
    }
}

void vcx_cabac_encode_bin(vcx_cabac_ctx *ctx, int bin, uint8_t *state)
{
    uint32_t lps_range = (ctx->range >> 6) * (*state >> 1);
    if (lps_range < 2) lps_range = 2;
    ctx->range -= lps_range;

    if (bin != (*state & 1)) {
        /* LPS (least probable symbol) */
        enc_low   += ctx->range;
        ctx->range = lps_range;
        if (*state < 124)
            *state += 2;
    } else {
        /* MPS (most probable symbol) */
        if (*state > 2)
            *state -= 2;
    }

    enc_renorm(ctx);
}

void vcx_cabac_encode_bypass(vcx_cabac_ctx *ctx, int bin)
{
    /*
     * Bypass coding: equiprobable bin (50/50).
     *
     * Temporarily halve range to force one renormalization step.
     * The renorm will double range back to its original value and
     * output exactly one bit (plus any outstanding E3 bits).
     *
     * Before renorm: range' = range/2, which is [128..255] (< 256).
     * enc_low is updated: if bin=1, add range' to enc_low.
     * Then renorm doubles both low and range, outputting a bit.
     * After renorm: range = 2*range' = original range.
     */
    uint32_t half_range = ctx->range >> 1;

    if (bin)
        enc_low += half_range;

    ctx->range = half_range;   /* forces one renorm iteration */
    enc_renorm(ctx);           /* doubles range back, outputs one bit */
}

void vcx_cabac_finish(vcx_cabac_ctx *ctx)
{
    /*
     * Flush the interval. Output enough bits to uniquely identify
     * a value within [enc_low, enc_low + range).
     *
     * We force range down to 1 by repeated halving (same trick as
     * bypass), causing renorm to output one bit per halving. After
     * ~10 halvings, the interval is narrowed to a single point and
     * the decoder can unambiguously recover all coded bins.
     */
    int i;
    for (i = 0; i < 10; i++) {
        ctx->range >>= 1;
        if (ctx->range < 1) ctx->range = 1;
        enc_renorm(ctx);
    }

    /* Pad the last byte */
    while (enc_bit_count > 0 && enc_bit_count < 8) {
        enc_put_bit(ctx, 0);
    }
}

/* ================================================================
 * Decoder
 *
 * Mirrors the encoder. Reads bits from the packed byte stream and
 * maintains the interval state. The decoder's `dec_value` is the
 * offset of the coded value within the current interval, loaded
 * by reading bits from the bitstream.
 *
 * The decoder loads 10 bits initially (matching the 10-bit WHOLE=1024
 * range) and reads one bit per renorm step.
 * ================================================================ */

static uint8_t  dec_byte_buf;
static int      dec_bits_remaining;
static uint32_t dec_value;

static int dec_read_bit(vcx_cabac_ctx *ctx)
{
    if (dec_bits_remaining == 0) {
        if (ctx->buf_pos < ctx->buf_size)
            dec_byte_buf = ctx->buffer[ctx->buf_pos++];
        else
            dec_byte_buf = 0;
        dec_bits_remaining = 8;
    }
    dec_bits_remaining--;
    return (dec_byte_buf >> dec_bits_remaining) & 1;
}

void vcx_cabac_decode_init(vcx_cabac_ctx *ctx, const uint8_t *buffer, size_t size)
{
    int i;

    ctx->range     = 510;
    ctx->buffer    = (uint8_t *)(uintptr_t)buffer;
    ctx->buf_size  = size;
    ctx->buf_pos   = 0;

    dec_byte_buf       = 0;
    dec_bits_remaining = 0;

    /* Load initial coded value: 10 bits (matches WHOLE=1024) */
    dec_value = 0;
    for (i = 0; i < 10; i++) {
        dec_value = (dec_value << 1) | (uint32_t)dec_read_bit(ctx);
    }
    ctx->low = 0;
}

static void dec_renorm(vcx_cabac_ctx *ctx)
{
    while (ctx->range < 256) {
        ctx->range <<= 1;
        dec_value = (dec_value << 1) | (uint32_t)dec_read_bit(ctx);
    }
}

int vcx_cabac_decode_bin(vcx_cabac_ctx *ctx, uint8_t *state)
{
    uint32_t lps_range = (ctx->range >> 6) * (*state >> 1);
    int bin;

    if (lps_range < 2) lps_range = 2;
    ctx->range -= lps_range;

    if (dec_value < ctx->range) {
        /* MPS */
        bin = (*state & 1);
        if (*state > 2)
            *state -= 2;
    } else {
        /* LPS */
        bin = 1 - (*state & 1);
        dec_value  -= ctx->range;
        ctx->range  = lps_range;
        if (*state < 124)
            *state += 2;
    }

    dec_renorm(ctx);
    return bin;
}

int vcx_cabac_decode_bypass(vcx_cabac_ctx *ctx)
{
    int bin;

    dec_value = (dec_value << 1) | (uint32_t)dec_read_bit(ctx);

    if (dec_value < ctx->range) {
        bin = 0;
    } else {
        dec_value -= ctx->range;
        bin = 1;
    }

    return bin;
}

/* ----------------------------------------------------------------
 * Multi-hypothesis probability estimation
 *
 * Maintains two probability estimators with different adaptation
 * speeds and blends them for a more robust probability estimate.
 * Probabilities are stored as 15-bit fixed-point values where
 * 0x4000 (16384) represents 50%.
 * ---------------------------------------------------------------- */

#define MH_PROB_HALF  16384  /* 0x4000 = 50% in 15-bit fixed point */
#define MH_SHIFT_FAST 4     /* Window ~16: adapt by prob/16 per bin */
#define MH_SHIFT_SLOW 8     /* Window ~256: adapt by prob/256 per bin */

void vcx_cabac_mh_init(vcx_cabac_mh_state *st)
{
    st->prob_fast = MH_PROB_HALF;
    st->prob_slow = MH_PROB_HALF;
}

void vcx_cabac_mh_update(vcx_cabac_mh_state *st, int bin)
{
    if (bin) {
        st->prob_fast += (uint16_t)((0x7FFF - st->prob_fast) >> MH_SHIFT_FAST);
        st->prob_slow += (uint16_t)((0x7FFF - st->prob_slow) >> MH_SHIFT_SLOW);
    } else {
        st->prob_fast -= (uint16_t)(st->prob_fast >> MH_SHIFT_FAST);
        st->prob_slow -= (uint16_t)(st->prob_slow >> MH_SHIFT_SLOW);
    }
}

uint16_t vcx_cabac_mh_get_prob(const vcx_cabac_mh_state *st)
{
    return (uint16_t)(((uint32_t)st->prob_fast + (uint32_t)st->prob_slow) >> 1);
}
