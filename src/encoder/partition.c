/**
 * VideoCodex QTBT+TT recursive block partitioning engine
 *
 * Uses a variance-based cost heuristic to decide how to partition each CTU.
 * Supports quad-tree, binary horizontal/vertical, and ternary horizontal/vertical
 * splits. Full RDO replaces this heuristic in later phases.
 */

#include "vcx_internal.h"

/* ---- Helpers ---- */

/**
 * Compute the variance of an 8-bit source block, clamped to frame boundaries.
 * Pixels outside the frame are treated as having the same value as the nearest
 * in-frame pixel (effectively clamped), but for simplicity we only iterate
 * over the valid region.
 */
static double compute_variance(const uint8_t *src, int src_stride,
                               int x, int y, int w, int h,
                               int frame_w, int frame_h)
{
    int cw, ch;
    int i, j;
    double sum = 0.0;
    double sum_sq = 0.0;
    double n, mean, var;

    /* Clamp block to frame boundaries */
    cw = w;
    ch = h;
    if (x + cw > frame_w)
        cw = frame_w - x;
    if (y + ch > frame_h)
        ch = frame_h - y;

    if (cw <= 0 || ch <= 0)
        return 0.0;

    for (j = 0; j < ch; j++) {
        const uint8_t *row = src + (y + j) * src_stride + x;
        for (i = 0; i < cw; i++) {
            double val = (double)row[i];
            sum += val;
            sum_sq += val * val;
        }
    }

    n = (double)(cw * ch);
    mean = sum / n;
    var = (sum_sq / n) - (mean * mean);
    if (var < 0.0)
        var = 0.0;

    return var;
}

/**
 * Free all children of a node (used when discarding a candidate split).
 */
static void free_children(vcx_partition_node *node)
{
    int i;
    for (i = 0; i < node->num_children; i++) {
        if (node->children[i]) {
            vcx_partition_free(node->children[i]);
            node->children[i] = NULL;
        }
    }
    node->num_children = 0;
}

/**
 * Compute total rd_cost of all children.
 */
static double children_cost(vcx_partition_node *node)
{
    double total = 0.0;
    int i;
    for (i = 0; i < node->num_children; i++) {
        total += node->children[i]->rd_cost;
    }
    return total;
}

/* Forward declaration */
static void recursive_partition(vcx_partition_node *node,
                                const uint8_t *src, int src_stride,
                                int frame_w, int frame_h);

/**
 * Try a candidate split. Creates children, recurses on each, computes the
 * total cost. If this is better than *best_cost, copies children into
 * best_children and updates *best_cost and *best_split. Otherwise frees
 * the candidate children.
 *
 * child_params is an array of {x, y, w, h} tuples.
 * n_children is the count (2, 3, or 4).
 */
static void try_split(vcx_partition_node *node,
                      const uint8_t *src, int src_stride,
                      int frame_w, int frame_h,
                      vcx_split_type split_type,
                      int child_params[][4], int n_children,
                      double *best_cost,
                      vcx_split_type *best_split,
                      vcx_partition_node *best_children[4],
                      int *best_n_children)
{
    vcx_partition_node *cands[4] = {NULL, NULL, NULL, NULL};
    double total;
    int i;

    /* Allocate and recurse on each candidate child */
    for (i = 0; i < n_children; i++) {
        cands[i] = vcx_partition_alloc(child_params[i][0],
                                       child_params[i][1],
                                       child_params[i][2],
                                       child_params[i][3],
                                       node->depth + 1);
        if (!cands[i]) {
            /* Allocation failed - clean up and bail */
            int k;
            for (k = 0; k < i; k++)
                vcx_partition_free(cands[k]);
            return;
        }
        recursive_partition(cands[i], src, src_stride, frame_w, frame_h);
    }

    /* Sum up cost */
    total = 0.0;
    for (i = 0; i < n_children; i++)
        total += cands[i]->rd_cost;

    if (total < *best_cost) {
        /* This split is better - free old best children and adopt these */
        for (i = 0; i < *best_n_children; i++) {
            if (best_children[i]) {
                vcx_partition_free(best_children[i]);
                best_children[i] = NULL;
            }
        }

        *best_cost = total;
        *best_split = split_type;
        *best_n_children = n_children;
        for (i = 0; i < n_children; i++)
            best_children[i] = cands[i];
        for (i = n_children; i < 4; i++)
            best_children[i] = NULL;
    } else {
        /* This split is worse - free candidates */
        for (i = 0; i < n_children; i++)
            vcx_partition_free(cands[i]);
    }
}

/**
 * Recursively partition a block. This is the core of the QTBT+TT engine.
 */
static void recursive_partition(vcx_partition_node *node,
                                const uint8_t *src, int src_stride,
                                int frame_w, int frame_h)
{
    double var, no_split_cost, best_cost;
    vcx_split_type best_split;
    vcx_partition_node *best_children[4] = {NULL, NULL, NULL, NULL};
    int best_n_children = 0;
    int w = node->width;
    int h = node->height;
    int x = node->x;
    int y = node->y;
    int i;

    /* Base case: too small to split further, or max depth reached */
    if (w < VCX_MIN_CU_SIZE || h < VCX_MIN_CU_SIZE ||
        node->depth >= VCX_PARTITION_MAX_DEPTH) {
        node->split = VCX_SPLIT_NONE;
        node->num_children = 0;
        var = compute_variance(src, src_stride, x, y, w, h, frame_w, frame_h);
        node->rd_cost = var * (double)(w * h);
        return;
    }

    /* Compute no-split cost */
    var = compute_variance(src, src_stride, x, y, w, h, frame_w, frame_h);
    no_split_cost = var * (double)(w * h);

    best_cost = no_split_cost;
    best_split = VCX_SPLIT_NONE;

    /* Early termination: if block is nearly uniform or very small, don't split */
    if (var < 4.0 || (w <= 8 && h <= 8) || node->depth >= 3) {
        node->split = VCX_SPLIT_NONE;
        node->num_children = 0;
        node->rd_cost = no_split_cost;
        return;
    }

    /* At depth 2+, only try quad split to keep complexity manageable */
    if (node->depth >= 2) {
        if (w >= 2 * VCX_MIN_CU_SIZE && h >= 2 * VCX_MIN_CU_SIZE) {
            int hw = w / 2;
            int hh = h / 2;
            int cp[4][4] = {
                {x,      y,      hw, hh},
                {x + hw, y,      hw, hh},
                {x,      y + hh, hw, hh},
                {x + hw, y + hh, hw, hh}
            };
            try_split(node, src, src_stride, frame_w, frame_h,
                      VCX_SPLIT_QUAD, cp, 4,
                      &best_cost, &best_split, best_children, &best_n_children);
        }

        node->split = best_split;
        node->rd_cost = best_cost;
        if (best_split == VCX_SPLIT_NONE) {
            for (i = 0; i < best_n_children; i++)
                if (best_children[i]) vcx_partition_free(best_children[i]);
            node->num_children = 0;
        } else {
            node->num_children = best_n_children;
            for (i = 0; i < best_n_children; i++)
                node->children[i] = best_children[i];
            for (i = best_n_children; i < 4; i++)
                node->children[i] = NULL;
        }
        return;
    }

    /* ---- Try quad split ---- */
    if (w >= 2 * VCX_MIN_CU_SIZE && h >= 2 * VCX_MIN_CU_SIZE) {
        int hw = w / 2;
        int hh = h / 2;
        int cp[4][4] = {
            {x,      y,      hw, hh},
            {x + hw, y,      hw, hh},
            {x,      y + hh, hw, hh},
            {x + hw, y + hh, hw, hh}
        };
        try_split(node, src, src_stride, frame_w, frame_h,
                  VCX_SPLIT_QUAD, cp, 4,
                  &best_cost, &best_split, best_children, &best_n_children);
    }

    /* ---- Try binary horizontal split ---- */
    if (h >= 2 * VCX_MIN_CU_SIZE) {
        int hh = h / 2;
        int cp[4][4] = {
            {x, y,      w, hh},
            {x, y + hh, w, hh},
            {0, 0, 0, 0},
            {0, 0, 0, 0}
        };
        try_split(node, src, src_stride, frame_w, frame_h,
                  VCX_SPLIT_HORZ, cp, 2,
                  &best_cost, &best_split, best_children, &best_n_children);
    }

    /* ---- Try binary vertical split ---- */
    if (w >= 2 * VCX_MIN_CU_SIZE) {
        int hw = w / 2;
        int cp[4][4] = {
            {x,      y, hw, h},
            {x + hw, y, hw, h},
            {0, 0, 0, 0},
            {0, 0, 0, 0}
        };
        try_split(node, src, src_stride, frame_w, frame_h,
                  VCX_SPLIT_VERT, cp, 2,
                  &best_cost, &best_split, best_children, &best_n_children);
    }

    /* ---- Try ternary horizontal split (1:2:1) ---- */
    if (h >= 4 * VCX_MIN_CU_SIZE) {
        int q  = h / 4;
        int hh = h / 2;
        int cp[4][4] = {
            {x, y,          w, q},
            {x, y + q,      w, hh},
            {x, y + q + hh, w, q},
            {0, 0, 0, 0}
        };
        try_split(node, src, src_stride, frame_w, frame_h,
                  VCX_SPLIT_HORZ_TRI, cp, 3,
                  &best_cost, &best_split, best_children, &best_n_children);
    }

    /* ---- Try ternary vertical split (1:2:1) ---- */
    if (w >= 4 * VCX_MIN_CU_SIZE) {
        int q  = w / 4;
        int hw = w / 2;
        int cp[4][4] = {
            {x,          y, q,  h},
            {x + q,      y, hw, h},
            {x + q + hw, y, q,  h},
            {0, 0, 0, 0}
        };
        try_split(node, src, src_stride, frame_w, frame_h,
                  VCX_SPLIT_VERT_TRI, cp, 3,
                  &best_cost, &best_split, best_children, &best_n_children);
    }

    /* ---- Apply best decision ---- */
    node->split = best_split;
    node->rd_cost = best_cost;

    if (best_split == VCX_SPLIT_NONE) {
        /* No split won - free any leftover children (should be none) */
        for (i = 0; i < best_n_children; i++) {
            if (best_children[i])
                vcx_partition_free(best_children[i]);
        }
        node->num_children = 0;
    } else {
        /* Assign winning children to the node */
        node->num_children = best_n_children;
        for (i = 0; i < best_n_children; i++)
            node->children[i] = best_children[i];
        for (i = best_n_children; i < 4; i++)
            node->children[i] = NULL;
    }
}

/* ---- Public API ---- */

vcx_partition_node *vcx_partition_alloc(int x, int y, int w, int h, int depth)
{
    vcx_partition_node *node = (vcx_partition_node *)vcx_calloc(1, sizeof(vcx_partition_node));
    if (!node)
        return NULL;

    node->x = x;
    node->y = y;
    node->width = w;
    node->height = h;
    node->depth = depth;
    node->split = VCX_SPLIT_NONE;
    node->num_children = 0;
    node->rd_cost = 0.0;

    return node;
}

void vcx_partition_free(vcx_partition_node *node)
{
    int i;
    if (!node)
        return;

    for (i = 0; i < node->num_children; i++) {
        vcx_partition_free(node->children[i]);
        node->children[i] = NULL;
    }
    node->num_children = 0;

    vcx_free(node);
}

void vcx_partition_ctu(vcx_partition_node *root, const uint8_t *src, int src_stride,
                       int frame_width, int frame_height)
{
    if (!root || !src)
        return;

    recursive_partition(root, src, src_stride, frame_width, frame_height);
}
