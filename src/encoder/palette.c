/**
 * VideoCodex - Palette Mode for screen content coding
 *
 * Palette mode represents a coding block as an index map into a small palette
 * of representative colors. This is highly effective for screen content where
 * blocks often contain a small number of distinct pixel values (e.g., text
 * rendered in a few colors, UI elements with flat shading).
 *
 * The palette is constructed by:
 *   1. Building a histogram of all pixel values in the block.
 *   2. Selecting the most frequent values as palette entries.
 *   3. Merging similar values (within a threshold of 4) to avoid
 *      near-duplicate entries and keep the palette compact.
 *   4. Sorting the final palette in ascending order.
 *
 * Each pixel in the block is then mapped to its nearest palette entry,
 * producing an index map. The index map and palette together can reconstruct
 * the block. For blocks with few distinct colors, this representation is
 * lossless; for others, the quantization to nearest palette entries
 * introduces controlled distortion.
 *
 * Maximum palette size is typically 31 (matching VVC specification).
 */

#include "vcx_internal.h"
#include <limits.h>

/* ------------------------------------------------------------------ */
/*  Internal: simple insertion sort for small arrays                   */
/* ------------------------------------------------------------------ */

static void palette_sort(uint8_t *arr, int n)
{
    for (int i = 1; i < n; i++) {
        uint8_t key = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j] > key) {
            arr[j + 1] = arr[j];
            j--;
        }
        arr[j + 1] = key;
    }
}

/* ------------------------------------------------------------------ */
/*  vcx_palette_build                                                  */
/*                                                                    */
/*  Builds a palette from the pixel values in a block. The algorithm: */
/*    1. Count the frequency of each pixel value (0..255).            */
/*    2. Pick the top-N most frequent values as initial palette.      */
/*    3. Merge entries that are within a threshold of 4: keep the     */
/*       more frequent value and discard the other.                   */
/*    4. Sort the resulting palette in ascending order.               */
/*                                                                    */
/*  Returns the actual palette size (at most max_palette_size).       */
/* ------------------------------------------------------------------ */

int vcx_palette_build(const uint8_t *src, int stride,
                      int width, int height,
                      uint8_t *palette, int max_palette_size)
{
    if (!src || !palette || width <= 0 || height <= 0 || max_palette_size <= 0)
        return 0;

    /* Step 1: build histogram of all 256 possible pixel values */
    int histogram[256];
    memset(histogram, 0, sizeof(histogram));

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            histogram[src[y * stride + x]]++;
        }
    }

    /* Step 2: find the top-N most frequent values.
     * We extract values one at a time, zeroing them after selection,
     * to avoid sorting a 256-element array. */
    int candidate_count = 0;
    uint8_t candidates[256];
    int     cand_freq[256];

    /* Collect all non-zero histogram entries */
    int num_distinct = 0;
    uint8_t distinct_vals[256];
    int     distinct_freq[256];

    for (int i = 0; i < 256; i++) {
        if (histogram[i] > 0) {
            distinct_vals[num_distinct]  = (uint8_t)i;
            distinct_freq[num_distinct] = histogram[i];
            num_distinct++;
        }
    }

    /* Sort distinct values by frequency (descending) using selection sort */
    for (int i = 0; i < num_distinct - 1; i++) {
        int max_idx = i;
        for (int j = i + 1; j < num_distinct; j++) {
            if (distinct_freq[j] > distinct_freq[max_idx])
                max_idx = j;
        }
        if (max_idx != i) {
            /* Swap frequency */
            int tmp_f = distinct_freq[i];
            distinct_freq[i] = distinct_freq[max_idx];
            distinct_freq[max_idx] = tmp_f;
            /* Swap value */
            uint8_t tmp_v = distinct_vals[i];
            distinct_vals[i] = distinct_vals[max_idx];
            distinct_vals[max_idx] = tmp_v;
        }
    }

    /* Take up to 2x max_palette_size candidates (we will merge later) */
    int num_candidates = num_distinct;
    if (num_candidates > max_palette_size * 2)
        num_candidates = max_palette_size * 2;

    for (int i = 0; i < num_candidates; i++) {
        candidates[i] = distinct_vals[i];
        cand_freq[i]  = distinct_freq[i];
    }
    candidate_count = num_candidates;

    /* Step 3: merge similar candidates (within threshold of 4).
     * For each pair of candidates, if |a - b| <= 4, discard the
     * less frequent one. Iterate until no more merges are possible. */
    int merged = 1;
    while (merged) {
        merged = 0;
        for (int i = 0; i < candidate_count; i++) {
            if (cand_freq[i] < 0)
                continue;  /* already removed */
            for (int j = i + 1; j < candidate_count; j++) {
                if (cand_freq[j] < 0)
                    continue;
                int diff = (int)candidates[i] - (int)candidates[j];
                if (diff < 0) diff = -diff;
                if (diff <= 4) {
                    /* Merge: keep the more frequent one */
                    if (cand_freq[i] >= cand_freq[j]) {
                        cand_freq[j] = -1;  /* mark as removed */
                    } else {
                        cand_freq[i] = -1;
                    }
                    merged = 1;
                }
            }
        }
    }

    /* Compact the candidate list */
    int palette_size = 0;
    for (int i = 0; i < candidate_count && palette_size < max_palette_size; i++) {
        if (cand_freq[i] >= 0) {
            palette[palette_size++] = candidates[i];
        }
    }

    /* Step 4: sort palette in ascending order */
    palette_sort(palette, palette_size);

    return palette_size;
}

/* ------------------------------------------------------------------ */
/*  vcx_palette_encode                                                 */
/*                                                                    */
/*  Maps each pixel in the source block to the index of its nearest   */
/*  palette entry. The output index_map has width * height entries,   */
/*  each in the range [0, palette_size - 1].                          */
/* ------------------------------------------------------------------ */

void vcx_palette_encode(const uint8_t *src, int stride,
                        int width, int height,
                        const uint8_t *palette, int palette_size,
                        uint8_t *index_map)
{
    if (!src || !palette || !index_map || palette_size <= 0)
        return;

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int pixel = src[y * stride + x];
            int best_idx = 0;
            int best_dist = INT_MAX;

            for (int p = 0; p < palette_size; p++) {
                int dist = pixel - (int)palette[p];
                if (dist < 0) dist = -dist;
                if (dist < best_dist) {
                    best_dist = dist;
                    best_idx  = p;
                }
            }

            index_map[y * width + x] = (uint8_t)best_idx;
        }
    }
}

/* ------------------------------------------------------------------ */
/*  vcx_palette_reconstruct                                            */
/*                                                                    */
/*  Reconstructs a block from a palette and an index map. Each index  */
/*  is looked up in the palette to produce the output pixel value.    */
/* ------------------------------------------------------------------ */

void vcx_palette_reconstruct(const uint8_t *palette, const uint8_t *index_map,
                              uint8_t *dst, int stride,
                              int width, int height)
{
    if (!palette || !index_map || !dst)
        return;

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            uint8_t idx = index_map[y * width + x];
            dst[y * stride + x] = palette[idx];
        }
    }
}

/* ------------------------------------------------------------------ */
/*  vcx_palette_distortion                                             */
/*                                                                    */
/*  Computes the Sum of Squared Differences (SSD) between the         */
/*  original source block and the palette-reconstructed version.      */
/*  This is used for RD cost estimation of palette mode.              */
/* ------------------------------------------------------------------ */

int vcx_palette_distortion(const uint8_t *src, int stride,
                           int width, int height,
                           const uint8_t *palette, int palette_size,
                           const uint8_t *index_map)
{
    if (!src || !palette || !index_map)
        return INT_MAX;

    (void)palette_size;

    int ssd = 0;

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int orig  = src[y * stride + x];
            int recon = palette[index_map[y * width + x]];
            int diff  = orig - recon;
            ssd += diff * diff;
        }
    }

    return ssd;
}
