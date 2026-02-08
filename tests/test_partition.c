/**
 * Partition engine tests
 *
 * Tests the QTBT+TT recursive block partitioner:
 * - Allocation and deallocation of partition nodes
 * - Uniform blocks should not split (or split very little)
 * - High-contrast blocks should produce splits
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include "vcx_internal.h"

/* ---- Test 1: alloc / free ---- */

static int test_alloc_free(void)
{
    vcx_partition_node *node;

    printf("Test: partition alloc/free... ");

    node = vcx_partition_alloc(0, 0, 64, 64, 0);
    assert(node != NULL);
    assert(node->x == 0);
    assert(node->y == 0);
    assert(node->width == 64);
    assert(node->height == 64);
    assert(node->depth == 0);
    assert(node->split == VCX_SPLIT_NONE);
    assert(node->num_children == 0);

    vcx_partition_free(node);

    printf("PASS\n");
    return 0;
}

/* ---- Test 2: uniform block should not split (or few splits) ---- */

static int count_leaves(const vcx_partition_node *node)
{
    int i, total;
    if (node->num_children == 0)
        return 1;
    total = 0;
    for (i = 0; i < node->num_children; i++)
        total += count_leaves(node->children[i]);
    return total;
}

static int test_uniform_block(void)
{
    uint8_t *buf;
    vcx_partition_node *root;
    int leaves;

    printf("Test: uniform 64x64 block partition... ");

    /* Allocate a 64x64 buffer filled with constant value 128 */
    buf = (uint8_t *)malloc(64 * 64);
    assert(buf != NULL);
    memset(buf, 128, 64 * 64);

    root = vcx_partition_alloc(0, 0, 64, 64, 0);
    assert(root != NULL);

    vcx_partition_ctu(root, buf, 64, 64, 64);

    /* Uniform block should not be split at all: variance = 0 everywhere */
    leaves = count_leaves(root);
    assert(root->split == VCX_SPLIT_NONE);
    assert(leaves == 1);

    vcx_partition_free(root);
    free(buf);

    printf("PASS (leaves=%d)\n", leaves);
    return 0;
}

/* ---- Test 3: half-black half-white should split ---- */

static int test_split_block(void)
{
    uint8_t *buf;
    vcx_partition_node *root;
    int leaves;
    int j;

    printf("Test: half-black/half-white 64x64 partition... ");

    buf = (uint8_t *)malloc(64 * 64);
    assert(buf != NULL);

    /* Top half = black (0), bottom half = white (255) */
    for (j = 0; j < 32; j++)
        memset(buf + j * 64, 0, 64);
    for (j = 32; j < 64; j++)
        memset(buf + j * 64, 255, 64);

    root = vcx_partition_alloc(0, 0, 64, 64, 0);
    assert(root != NULL);

    vcx_partition_ctu(root, buf, 64, 64, 64);

    /* The partitioner should definitely split: high variance at full block */
    leaves = count_leaves(root);
    assert(root->split != VCX_SPLIT_NONE);
    assert(leaves >= 2);

    vcx_partition_free(root);
    free(buf);

    printf("PASS (split=%d, leaves=%d)\n", (int)root->split, leaves);
    return 0;
}

/* ---- Test 4: partition at frame boundary ---- */

static int test_boundary_block(void)
{
    uint8_t *buf;
    vcx_partition_node *root;

    printf("Test: 64x64 block at frame boundary (frame=48x48)... ");

    /* Frame is only 48x48 but block is 64x64 starting at (0,0).
     * Allocate enough memory for the src pointer arithmetic to work.
     * The partitioner should handle clamping gracefully. */
    buf = (uint8_t *)malloc(64 * 64);
    assert(buf != NULL);
    memset(buf, 100, 64 * 64);

    root = vcx_partition_alloc(0, 0, 64, 64, 0);
    assert(root != NULL);

    vcx_partition_ctu(root, buf, 64, 48, 48);

    /* Should not crash. Uniform content within frame portion -> no split */
    assert(root->split == VCX_SPLIT_NONE);

    vcx_partition_free(root);
    free(buf);

    printf("PASS\n");
    return 0;
}

/* ---- Test 5: deep recursion with small blocks ---- */

static int max_depth(const vcx_partition_node *node)
{
    int i, d, md;
    if (node->num_children == 0)
        return node->depth;
    md = node->depth;
    for (i = 0; i < node->num_children; i++) {
        d = max_depth(node->children[i]);
        if (d > md) md = d;
    }
    return md;
}

static int test_max_depth(void)
{
    uint8_t *buf;
    vcx_partition_node *root;
    int depth;
    int i;

    printf("Test: max depth limit enforcement... ");

    /* Create a noisy 128x128 block that would want to split a lot */
    buf = (uint8_t *)malloc(128 * 128);
    assert(buf != NULL);
    for (i = 0; i < 128 * 128; i++)
        buf[i] = (uint8_t)((i * 37 + 13) % 256);

    root = vcx_partition_alloc(0, 0, 128, 128, 0);
    assert(root != NULL);

    vcx_partition_ctu(root, buf, 128, 128, 128);

    depth = max_depth(root);
    assert(depth <= VCX_PARTITION_MAX_DEPTH);

    vcx_partition_free(root);
    free(buf);

    printf("PASS (max depth reached: %d)\n", depth);
    return 0;
}

/* ---- Main ---- */

int main(void)
{
    int failures = 0;

    failures += test_alloc_free();
    failures += test_uniform_block();
    failures += test_split_block();
    failures += test_boundary_block();
    failures += test_max_depth();

    if (failures == 0) {
        printf("\nAll partition tests passed.\n");
    } else {
        printf("\n%d partition test(s) FAILED.\n", failures);
    }

    return failures;
}
