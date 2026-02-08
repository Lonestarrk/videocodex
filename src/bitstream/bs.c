#include "vcx_internal.h"

/**
 * Bitstream writer/reader for NAL unit construction and parsing
 */

void vcx_bs_init_write(vcx_bs *bs, uint8_t *buf, size_t capacity)
{
    bs->buf      = buf;
    bs->capacity = capacity;
    bs->byte_pos = 0;
    bs->bit_pos  = 7;
    if (capacity > 0)
        bs->buf[0] = 0;
}

void vcx_bs_write_bits(vcx_bs *bs, uint32_t value, int num_bits)
{
    for (int i = num_bits - 1; i >= 0; i--) {
        if (bs->byte_pos >= bs->capacity)
            return;

        bs->buf[bs->byte_pos] |= ((value >> i) & 1) << bs->bit_pos;
        bs->bit_pos--;

        if (bs->bit_pos < 0) {
            bs->byte_pos++;
            bs->bit_pos = 7;
            if (bs->byte_pos < bs->capacity)
                bs->buf[bs->byte_pos] = 0;
        }
    }
}

void vcx_bs_write_ue(vcx_bs *bs, uint32_t value)
{
    /* Exp-Golomb unsigned encoding */
    uint32_t val = value + 1;
    int bits = 0;
    uint32_t tmp = val;
    while (tmp > 0) {
        bits++;
        tmp >>= 1;
    }

    /* Write (bits-1) zeros followed by val in (bits) bits */
    for (int i = 0; i < bits - 1; i++)
        vcx_bs_write_bits(bs, 0, 1);
    vcx_bs_write_bits(bs, val, bits);
}

void vcx_bs_write_se(vcx_bs *bs, int32_t value)
{
    /* Exp-Golomb signed: map to unsigned */
    uint32_t mapped = (value > 0) ? (uint32_t)(2 * value - 1)
                                  : (uint32_t)(-2 * value);
    vcx_bs_write_ue(bs, mapped);
}

size_t vcx_bs_bytes_written(const vcx_bs *bs)
{
    return bs->byte_pos + (bs->bit_pos < 7 ? 1 : 0);
}

/* ---- Reader ---- */

void vcx_bs_init_read(vcx_bs *bs, const uint8_t *buf, size_t size)
{
    bs->buf      = (uint8_t *)buf;
    bs->capacity = size;
    bs->byte_pos = 0;
    bs->bit_pos  = 7;
}

uint32_t vcx_bs_read_bits(vcx_bs *bs, int num_bits)
{
    uint32_t value = 0;
    for (int i = 0; i < num_bits; i++) {
        if (bs->byte_pos >= bs->capacity)
            return value;

        value <<= 1;
        value |= (bs->buf[bs->byte_pos] >> bs->bit_pos) & 1;
        bs->bit_pos--;

        if (bs->bit_pos < 0) {
            bs->byte_pos++;
            bs->bit_pos = 7;
        }
    }
    return value;
}

uint32_t vcx_bs_read_ue(vcx_bs *bs)
{
    int leading_zeros = 0;
    while (vcx_bs_read_bits(bs, 1) == 0 && leading_zeros < 32)
        leading_zeros++;
    uint32_t val = (1u << leading_zeros) - 1 + vcx_bs_read_bits(bs, leading_zeros);
    return val;
}

int32_t vcx_bs_read_se(vcx_bs *bs)
{
    uint32_t val = vcx_bs_read_ue(bs);
    return (val & 1) ? (int32_t)((val + 1) / 2) : -(int32_t)(val / 2);
}
