/**
 * VideoCodex - Intra Block Copy (IBC) for screen content coding
 *
 * IBC searches within the already-reconstructed area of the current picture
 * for a matching block, producing a "block vector" (BV) that points from the
 * current block position to the matching region. This is highly effective for
 * screen content (text, UI elements, repeated patterns) because exact or
 * near-exact copies are common.
 *
 * The implementation uses a two-stage approach:
 *   1. Hash-based search: CRC32-based hashes of every 4x4 sub-block in the
 *      reconstructed region are stored in a hash table. For each 4x4 sub-block
 *      of the source, we look up hash matches to find candidate positions.
 *   2. Full-block SAD verification: candidate positions from hash matches are
 *      verified with a full Sum of Absolute Differences (SAD) computation over
 *      the entire source block to find the best match.
 *
 * Block vector constraints:
 *   - The BV must point to fully reconstructed samples (no overlap with the
 *     current block being encoded).
 *   - Expressed as (bv_x, bv_y) displacement from the current block origin.
 */

#include "vcx_internal.h"
#include <limits.h>

/* ------------------------------------------------------------------ */
/*  CRC32 lookup table                                                */
/*                                                                    */
/*  Standard CRC32 (IEEE 802.3) polynomial: 0xEDB88320 (bit-reversed */
/*  form of 0x04C11DB7). Pre-computed for byte-at-a-time processing.  */
/* ------------------------------------------------------------------ */

static uint32_t crc32_table[256];
static int      crc32_table_initialized = 0;

static void crc32_init_table(void)
{
    if (crc32_table_initialized)
        return;

    for (int i = 0; i < 256; i++) {
        uint32_t crc = (uint32_t)i;
        for (int j = 0; j < 8; j++) {
            if (crc & 1)
                crc = (crc >> 1) ^ 0xEDB88320U;
            else
                crc = crc >> 1;
        }
        crc32_table[i] = crc;
    }
    crc32_table_initialized = 1;
}

/* ------------------------------------------------------------------ */
/*  vcx_ibc_hash_4x4                                                  */
/*                                                                    */
/*  Computes a CRC32-based hash of a 4x4 block of pixels. The hash   */
/*  is used as a key for fast candidate lookup in the hash table.     */
/*  Identical 4x4 blocks will always produce the same hash value.     */
/* ------------------------------------------------------------------ */

uint32_t vcx_ibc_hash_4x4(const uint8_t *src, int stride)
{
    crc32_init_table();

    uint32_t crc = 0xFFFFFFFFU;

    for (int y = 0; y < 4; y++) {
        for (int x = 0; x < 4; x++) {
            uint8_t byte = src[y * stride + x];
            crc = crc32_table[(crc ^ byte) & 0xFF] ^ (crc >> 8);
        }
    }

    return crc ^ 0xFFFFFFFFU;
}

/* ------------------------------------------------------------------ */
/*  vcx_ibc_build_hash_table                                          */
/*                                                                    */
/*  Scans the reconstructed region and hashes every aligned 4x4 block.*/
/*  Each entry stores the hash key and the (x, y) position of the     */
/*  4x4 block's top-left corner within the reconstructed region.      */
/*                                                                    */
/*  Returns the number of entries stored (may be less than the total  */
/*  number of 4x4 blocks if max_entries is reached).                  */
/* ------------------------------------------------------------------ */

int vcx_ibc_build_hash_table(const uint8_t *recon, int stride,
                              int width, int height,
                              uint32_t *hash_keys, int16_t *hash_x, int16_t *hash_y,
                              int max_entries)
{
    if (!recon || !hash_keys || !hash_x || !hash_y)
        return 0;
    if (width < 4 || height < 4 || max_entries <= 0)
        return 0;

    int count = 0;

    /* Iterate over all 4x4-aligned positions in the reconstructed region */
    for (int y = 0; y <= height - 4; y += 4) {
        for (int x = 0; x <= width - 4; x += 4) {
            if (count >= max_entries)
                return count;

            hash_keys[count] = vcx_ibc_hash_4x4(recon + y * stride + x, stride);
            hash_x[count]    = (int16_t)x;
            hash_y[count]    = (int16_t)y;
            count++;
        }
    }

    return count;
}

/* ------------------------------------------------------------------ */
/*  Internal: compute SAD between two blocks                          */
/* ------------------------------------------------------------------ */

static int ibc_sad(const uint8_t *blk1, int stride1,
                   const uint8_t *blk2, int stride2,
                   int width, int height)
{
    int sad = 0;
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int diff = (int)blk1[y * stride1 + x] - (int)blk2[y * stride2 + x];
            sad += (diff < 0) ? -diff : diff;
        }
    }
    return sad;
}

/* ------------------------------------------------------------------ */
/*  Internal: check if a block vector is valid                        */
/*                                                                    */
/*  The reference block at (ref_x, ref_y) must not overlap with the   */
/*  source block at (src_x, src_y), and must lie entirely within the  */
/*  reconstructed region bounds.                                      */
/* ------------------------------------------------------------------ */

static int ibc_bv_valid(int ref_x, int ref_y, int src_x, int src_y,
                        int bw, int bh, int recon_w, int recon_h)
{
    /* Reference block must be within the reconstructed region */
    if (ref_x < 0 || ref_y < 0)
        return 0;
    if (ref_x + bw > recon_w || ref_y + bh > recon_h)
        return 0;

    /* Reference block must not overlap with the source block.
     * Two rectangles do NOT overlap when one is entirely to the left, right,
     * above, or below the other. */
    int overlap = !(ref_x + bw <= src_x || src_x + bw <= ref_x ||
                    ref_y + bh <= src_y || src_y + bh <= ref_y);
    if (overlap)
        return 0;

    return 1;
}

/* ------------------------------------------------------------------ */
/*  vcx_ibc_search                                                    */
/*                                                                    */
/*  Two-stage IBC search:                                             */
/*  1. Build a hash table of all 4x4 blocks in the reconstructed     */
/*     region.                                                        */
/*  2. For the first 4x4 sub-block of the source, find all hash      */
/*     matches in the table.                                          */
/*  3. For each candidate, compute full-block SAD and keep the best.  */
/*                                                                    */
/*  The source block is assumed to be located at position              */
/*  (recon_width, 0) conceptually -- i.e., just past the right edge   */
/*  of the reconstructed region. In practice the caller ensures the   */
/*  source block does not overlap the recon region.                   */
/*                                                                    */
/*  Returns the SAD of the best match, or INT_MAX if none found.      */
/* ------------------------------------------------------------------ */

int vcx_ibc_search(const uint8_t *src, int src_stride,
                   const uint8_t *recon, int recon_stride,
                   int width, int height,
                   int recon_width, int recon_height,
                   int *out_bv_x, int *out_bv_y)
{
    if (!src || !recon || !out_bv_x || !out_bv_y)
        return INT_MAX;
    if (width < 4 || height < 4)
        return INT_MAX;
    if (recon_width < 4 || recon_height < 4)
        return INT_MAX;

    *out_bv_x = 0;
    *out_bv_y = 0;

    /* Compute the hash of the first 4x4 sub-block of the source */
    uint32_t src_hash = vcx_ibc_hash_4x4(src, src_stride);

    /*
     * Build hash table for the reconstructed region.
     * Maximum entries: one per 4x4 block in the recon area.
     */
    int max_4x4 = (recon_width / 4) * (recon_height / 4);
    if (max_4x4 <= 0)
        return INT_MAX;

    /* Allocate hash table arrays */
    uint32_t *hash_keys = (uint32_t *)vcx_malloc(max_4x4 * sizeof(uint32_t));
    int16_t  *hash_hx   = (int16_t  *)vcx_malloc(max_4x4 * sizeof(int16_t));
    int16_t  *hash_hy   = (int16_t  *)vcx_malloc(max_4x4 * sizeof(int16_t));

    if (!hash_keys || !hash_hx || !hash_hy) {
        vcx_free(hash_keys);
        vcx_free(hash_hx);
        vcx_free(hash_hy);
        return INT_MAX;
    }

    int num_entries = vcx_ibc_build_hash_table(recon, recon_stride,
                                                recon_width, recon_height,
                                                hash_keys, hash_hx, hash_hy,
                                                max_4x4);

    /*
     * Source block position: we treat it as being at the top-left of the
     * area just after the reconstructed region. The caller is responsible
     * for ensuring the source does not overlap the recon buffer. For the
     * purpose of BV computation, we place the source conceptually at
     * (recon_width, 0). The block vector is then:
     *   bv_x = ref_x - src_x = ref_x - recon_width
     *   bv_y = ref_y - src_y = ref_y - 0 = ref_y
     *
     * But since the source and recon are separate buffers provided by the
     * caller, we only need to ensure the reference block fits within the
     * recon region and does not overlap the source position.
     */
    int src_x = recon_width;   /* conceptual source position */
    int src_y = 0;

    int best_sad = INT_MAX;
    int best_bv_x = 0;
    int best_bv_y = 0;

    /* Stage 1: hash-based candidate search */
    for (int i = 0; i < num_entries; i++) {
        if (hash_keys[i] != src_hash)
            continue;

        /* This 4x4 block matches -- check if a full block starting here fits */
        int ref_x = hash_hx[i];
        int ref_y = hash_hy[i];

        /* The reference block must fit in the recon region */
        if (ref_x + width > recon_width || ref_y + height > recon_height)
            continue;

        /* Validate the block vector (no overlap with source position) */
        if (!ibc_bv_valid(ref_x, ref_y, src_x, src_y, width, height,
                          recon_width, recon_height))
            continue;

        /* Full-block SAD verification */
        int sad = ibc_sad(src, src_stride,
                          recon + ref_y * recon_stride + ref_x, recon_stride,
                          width, height);

        if (sad < best_sad) {
            best_sad  = sad;
            best_bv_x = ref_x - src_x;
            best_bv_y = ref_y - src_y;
        }
    }

    /* Stage 2: if no hash match found, do a brute-force search over
     * all valid positions (limited to keep complexity reasonable) */
    if (best_sad == INT_MAX) {
        for (int ry = 0; ry <= recon_height - height; ry += 4) {
            for (int rx = 0; rx <= recon_width - width; rx += 4) {
                if (!ibc_bv_valid(rx, ry, src_x, src_y, width, height,
                                  recon_width, recon_height))
                    continue;

                int sad = ibc_sad(src, src_stride,
                                  recon + ry * recon_stride + rx, recon_stride,
                                  width, height);

                if (sad < best_sad) {
                    best_sad  = sad;
                    best_bv_x = rx - src_x;
                    best_bv_y = ry - src_y;
                }
            }
        }
    }

    vcx_free(hash_keys);
    vcx_free(hash_hx);
    vcx_free(hash_hy);

    if (best_sad < INT_MAX) {
        *out_bv_x = best_bv_x;
        *out_bv_y = best_bv_y;
    }

    return best_sad;
}
