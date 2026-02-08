# VideoCodex Full Encoder Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a functional video encoder that produces valid compressed bitstreams, with compression tools that match or exceed VVC/H.266 class efficiency.

**Architecture:** Block-based hybrid codec with QTBT+TT partitioning (128x128 CTU), 97 intra modes, diamond+subpel motion estimation, DCT-II/DST-VII/DCT-VIII transforms with LFNST, CABAC entropy coding with dependent quantization, and ALF/deblocking/SAO in-loop filtering. The encoder pipeline processes CTU rows: partition → predict → transform → quantize → entropy code → reconstruct → filter.

**Tech Stack:** C11, CMake 3.20+, MSVC on Windows. No external dependencies.

---

## Phase 1: Fix Build & Missing Tests

### Task 1: Fix broken test references and get a clean build

**Files:**
- Create: `C:\Mashie\videocodex\tests\test_dct.c`
- Create: `C:\Mashie\videocodex\tests\test_encoder.c`
- Modify: `C:\Mashie\videocodex\CMakeLists.txt`

**Step 1: Create test_dct.c with a basic DCT round-trip test**

```c
#include <stdio.h>
#include <assert.h>
#include <string.h>
#include <stdlib.h>
#include "vcx.h"
#include "vcx_internal.h"

/* Declared in dct.c */
void vcx_dct2_4x4_fwd(const int16_t *src, int16_t *dst, int src_stride);
void vcx_dct2_4x4_inv(const int16_t *src, int16_t *dst, int dst_stride);
void vcx_dct2_8x8_fwd(const int16_t *src, int16_t *dst, int src_stride);
void vcx_dct2_8x8_inv(const int16_t *src, int16_t *dst, int dst_stride);

int main(void)
{
    printf("Test: 4x4 DCT-II round-trip... ");
    {
        int16_t src[4 * 4], coeff[4 * 4], recon[4 * 4];
        for (int i = 0; i < 16; i++)
            src[i] = (int16_t)(rand() % 256);

        vcx_dct2_4x4_fwd(src, coeff, 4);
        vcx_dct2_4x4_inv(coeff, recon, 4);

        for (int i = 0; i < 16; i++)
            assert(abs(src[i] - recon[i]) <= 2); /* allow small rounding error */
    }
    printf("PASS\n");

    printf("Test: 8x8 DCT-II round-trip... ");
    {
        int16_t src[8 * 8], coeff[8 * 8], recon[8 * 8];
        for (int i = 0; i < 64; i++)
            src[i] = (int16_t)(rand() % 256);

        vcx_dct2_8x8_fwd(src, coeff, 8);
        vcx_dct2_8x8_inv(coeff, recon, 8);

        for (int i = 0; i < 64; i++)
            assert(abs(src[i] - recon[i]) <= 2);
    }
    printf("PASS\n");

    printf("Test: 4x4 DC input... ");
    {
        int16_t src[16], coeff[16], recon[16];
        for (int i = 0; i < 16; i++)
            src[i] = 128;

        vcx_dct2_4x4_fwd(src, coeff, 4);
        /* DC should be in coeff[0], rest near zero */
        assert(coeff[0] != 0);
        for (int i = 1; i < 16; i++)
            assert(abs(coeff[i]) <= 1);

        vcx_dct2_4x4_inv(coeff, recon, 4);
        for (int i = 0; i < 16; i++)
            assert(abs(src[i] - recon[i]) <= 1);
    }
    printf("PASS\n");

    printf("All DCT tests passed.\n");
    return 0;
}
```

**Step 2: Create test_encoder.c with basic encoder open/close test**

```c
#include <stdio.h>
#include <assert.h>
#include "vcx.h"

int main(void)
{
    printf("Test: encoder default params... ");
    {
        vcx_encoder_params p;
        vcx_encoder_default_params(&p);
        assert(p.crf == 23);
        assert(p.preset == VCX_PRESET_MEDIUM);
        assert(p.keyint == 250);
        assert(p.bframes == 4);
    }
    printf("PASS\n");

    printf("Test: encoder open/close... ");
    {
        vcx_encoder_params p;
        vcx_encoder_default_params(&p);
        p.width = 64;
        p.height = 64;
        vcx_encoder *enc = vcx_encoder_open(&p);
        assert(enc != NULL);
        vcx_encoder_close(enc);
    }
    printf("PASS\n");

    printf("Test: encoder rejects invalid params... ");
    {
        vcx_encoder_params p;
        vcx_encoder_default_params(&p);
        p.width = 0;
        p.height = 0;
        vcx_encoder *enc = vcx_encoder_open(&p);
        assert(enc == NULL);
    }
    printf("PASS\n");

    printf("All encoder tests passed.\n");
    return 0;
}
```

**Step 3: Build and run all tests**

Run: `cmake -S C:\Mashie\videocodex -B C:\Mashie\videocodex\build && cmake --build C:\Mashie\videocodex\build --config Release`
Run: `ctest --test-dir C:\Mashie\videocodex\build -C Release --output-on-failure`
Expected: All 3 test executables build and pass.

**Step 4: Commit**

```bash
git add tests/test_dct.c tests/test_encoder.c
git commit -m "test: add DCT round-trip and encoder open/close tests"
```

---

## Phase 2: Quantization Module

### Task 2: Implement quantization and dequantization

Quantization is the core lossy step. We need scalar quantization with QP-driven step sizes matching VVC's formula, plus the infrastructure for dependent quantization later.

**Files:**
- Create: `C:\Mashie\videocodex\src\encoder\quant.c`
- Create: `C:\Mashie\videocodex\tests\test_quant.c`
- Modify: `C:\Mashie\videocodex\include\videocodex\vcx_internal.h` (add function declarations)
- Modify: `C:\Mashie\videocodex\src\CMakeLists.txt` (add quant.c)
- Modify: `C:\Mashie\videocodex\tests\CMakeLists.txt` (add test_quant)

**Step 1: Write test_quant.c**

```c
#include <stdio.h>
#include <assert.h>
#include <stdlib.h>
#include "vcx.h"
#include "vcx_internal.h"

void vcx_quant_fwd(const int16_t *coeff, int16_t *qcoeff, int16_t *dqcoeff,
                   int width, int height, int qp, int bit_depth);

int main(void)
{
    printf("Test: quantize zero block... ");
    {
        int16_t coeff[16] = {0};
        int16_t qcoeff[16], dqcoeff[16];
        vcx_quant_fwd(coeff, qcoeff, dqcoeff, 4, 4, 22, 8);
        for (int i = 0; i < 16; i++) {
            assert(qcoeff[i] == 0);
            assert(dqcoeff[i] == 0);
        }
    }
    printf("PASS\n");

    printf("Test: quantize DC coefficient... ");
    {
        int16_t coeff[16] = {0};
        int16_t qcoeff[16], dqcoeff[16];
        coeff[0] = 1000;
        vcx_quant_fwd(coeff, qcoeff, dqcoeff, 4, 4, 22, 8);
        assert(qcoeff[0] != 0);
        assert(abs(dqcoeff[0] - 1000) < coeff[0] / 2);
    }
    printf("PASS\n");

    printf("Test: higher QP reduces coefficients more... ");
    {
        int16_t coeff[16];
        int16_t qcoeff_lo[16], dqcoeff_lo[16];
        int16_t qcoeff_hi[16], dqcoeff_hi[16];
        for (int i = 0; i < 16; i++) coeff[i] = (int16_t)(100 + i * 10);

        vcx_quant_fwd(coeff, qcoeff_lo, dqcoeff_lo, 4, 4, 10, 8);
        vcx_quant_fwd(coeff, qcoeff_hi, dqcoeff_hi, 4, 4, 40, 8);

        int nonzero_lo = 0, nonzero_hi = 0;
        for (int i = 0; i < 16; i++) {
            if (qcoeff_lo[i] != 0) nonzero_lo++;
            if (qcoeff_hi[i] != 0) nonzero_hi++;
        }
        assert(nonzero_lo >= nonzero_hi);
    }
    printf("PASS\n");

    printf("All quantization tests passed.\n");
    return 0;
}
```

**Step 2: Implement quant.c**

```c
#include "vcx_internal.h"
#include <math.h>

/*
 * Quantization step size derived from QP using VVC formula:
 *   qstep = 2^((QP - 4) / 6)
 *
 * Forward:  qcoeff[i] = sign(coeff[i]) * floor(|coeff[i]| * quant_scale + offset) >> shift
 * Inverse:  dqcoeff[i] = qcoeff[i] * dequant_scale << shift
 */

/* Quantization scale factors for QP % 6 (fixed-point, 15-bit precision) */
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

    /* Shift for quantization: accounts for transform normalization + QP period */
    int q_shift = 15 + qp_per - (bit_depth - 8);
    int q_offset = (1 << q_shift) / 3; /* dead zone offset: 1/3 for inter, 1/6 for intra */

    /* Shift for dequantization */
    int dq_shift = qp_per - (bit_depth - 8);

    for (int i = 0; i < n; i++) {
        int c = coeff[i];
        int sign = (c < 0) ? -1 : 1;
        int abs_c = (c < 0) ? -c : c;

        int level = (abs_c * q_scale + q_offset) >> q_shift;
        qcoeff[i] = (int16_t)(sign * level);

        /* Dequantize immediately for reconstruction */
        if (dq_shift >= 0)
            dqcoeff[i] = (int16_t)(qcoeff[i] * dq_scale << dq_shift);
        else
            dqcoeff[i] = (int16_t)((qcoeff[i] * dq_scale + (1 << (-dq_shift - 1))) >> (-dq_shift));
    }
}
```

**Step 3: Add quant.c to build and add test**

In `src/CMakeLists.txt`, add `encoder/quant.c` to VCX_ENCODER_SOURCES.
In `tests/CMakeLists.txt`, add test_quant target.

**Step 4: Build and run tests**

**Step 5: Commit**

```bash
git add src/encoder/quant.c tests/test_quant.c include/videocodex/vcx_internal.h src/CMakeLists.txt tests/CMakeLists.txt
git commit -m "feat: add quantization/dequantization with VVC-style QP scaling"
```

---

## Phase 3: Extended Transforms (DST-VII, DCT-VIII, 16x16, 32x32)

### Task 3: Add DST-VII and DCT-VIII kernels + larger block sizes

**Files:**
- Modify: `C:\Mashie\videocodex\src\transform\dct.c`
- Modify: `C:\Mashie\videocodex\tests\test_dct.c`
- Modify: `C:\Mashie\videocodex\include\videocodex\vcx_internal.h`

**Step 1: Add 16x16 DCT-II and generic NxN transform dispatch**

Add a generic `vcx_transform_fwd()` and `vcx_transform_inv()` that dispatches by size and type. Add 4-point DST-VII and DCT-VIII kernel matrices. Add 16x16 DCT-II matrix.

The kernel matrices for DST-VII 4x4:
```
{ 29, 55, 74, 84}
{ 74, 74,  0,-74}
{ 84,-29,-74, 55}
{ 55,-84, 74,-29}
```

DCT-VIII 4x4:
```
{ 84, 74, 55, 29}
{ 74,  0,-74,-74}
{ 55,-74,-29, 84}
{ 29,-74, 84,-55}
```

**Step 2: Add tests for DST-VII and DCT-VIII round-trips**

**Step 3: Build, test, commit**

---

## Phase 4: Block Partitioning Engine

### Task 4: Implement recursive QTBT+TT partitioning

This is the structural backbone of the encoder. The partitioner recursively splits CTUs and evaluates RD cost at each level.

**Files:**
- Create: `C:\Mashie\videocodex\src\encoder\partition.c`
- Create: `C:\Mashie\videocodex\tests\test_partition.c`
- Modify: `C:\Mashie\videocodex\include\videocodex\vcx_internal.h`
- Modify: `C:\Mashie\videocodex\src\CMakeLists.txt`
- Modify: `C:\Mashie\videocodex\tests\CMakeLists.txt`

**Step 1: Define partition tree data structure in vcx_internal.h**

```c
/* Partition tree node */
typedef struct vcx_partition_node {
    int x, y;               /* Position in frame */
    int width, height;      /* Block dimensions */
    int depth;              /* Recursion depth */
    vcx_split_type split;   /* How this node is split */
    int num_children;
    struct vcx_partition_node *children[4]; /* Up to 4 sub-nodes */

    /* Coding results (filled during RDO) */
    int      intra_mode;
    vcx_mv   mv;
    int      ref_idx;
    double   rd_cost;
    int      bits;
    uint64_t distortion;
    int      qp;
} vcx_partition_node;
```

**Step 2: Implement partition.c with recursive split evaluation**

Core function: `vcx_partition_ctu()` that takes a 128x128 CTU and returns an optimal partition tree.

Algorithm:
1. Evaluate cost of no-split (encode block as-is)
2. If block >= 8x8, try quad split: recurse on 4 children, sum costs
3. If block >= 8 in both dims, try horizontal BT split
4. If block >= 8 in both dims, try vertical BT split
5. If block >= 16 in the split dimension, try horizontal TT split
6. If block >= 16 in the split dimension, try vertical TT split
7. Pick the split with lowest total RD cost

For the initial implementation, use variance-based cost estimation instead of full RDO (fast mode). Full RDO integration comes in Phase 6.

**Step 3: Write test that partitions a 64x64 block with known content**

- Uniform block → should choose no-split
- Block with a horizontal edge → should choose horizontal split
- Block with complex content → should choose quad split

**Step 4: Build, test, commit**

---

## Phase 5: Encoding Pipeline Integration

### Task 5: Wire the full encoder pipeline

This is the critical task that connects all components into a working encoder that produces actual bitstream output.

**Files:**
- Modify: `C:\Mashie\videocodex\src\encoder\encoder.c` (major rewrite)
- Modify: `C:\Mashie\videocodex\include\videocodex\vcx_internal.h`
- Modify: `C:\Mashie\videocodex\src\encoder\intra.c` (add reconstruction)
- Create: `C:\Mashie\videocodex\src\encoder\inter.c`
- Create: `C:\Mashie\videocodex\src\encoder\reconstruct.c`
- Modify: `C:\Mashie\videocodex\src\CMakeLists.txt`

**Step 1: Define NAL unit types and bitstream syntax**

```c
/* NAL unit types for VideoCodex */
typedef enum {
    VCX_NAL_TRAIL     = 0,  /* Trailing picture (non-keyframe) */
    VCX_NAL_IDR       = 1,  /* Instantaneous Decoder Refresh (keyframe) */
    VCX_NAL_SPS       = 2,  /* Sequence Parameter Set */
    VCX_NAL_PPS       = 3,  /* Picture Parameter Set */
    VCX_NAL_SEI       = 4,  /* Supplemental Enhancement Information */
    VCX_NAL_FILLER    = 5,  /* Filler data */
} vcx_nal_type;

typedef struct {
    int      width;
    int      height;
    int      bit_depth;
    vcx_pixel_format format;
    int      max_ctu_size;     /* 128 */
    int      min_cu_size;      /* 4 */
    int      max_transform_size; /* 64 */
    int      num_ref_frames;
    int      fps_num;
    int      fps_den;
} vcx_sps;

typedef struct {
    int      init_qp;
    int      cabac_init_flag;
    int      deblock_enabled;
    int      sao_enabled;
    int      alf_enabled;
} vcx_pps;
```

**Step 2: Implement SPS/PPS writing**

Write sequence/picture parameter sets at the start of the bitstream using the bitstream writer from bs.c.

**Step 3: Implement per-CTU encoding loop**

```
for each CTU row:
    for each CTU in row:
        1. partition_ctu() → get partition tree
        2. for each leaf node in partition tree:
            a. if intra: run intra prediction, compute residual
            b. if inter: run motion estimation, compute residual
            c. forward transform on residual
            d. quantize transform coefficients
            e. entropy code quantized coefficients via CABAC
            f. dequantize + inverse transform → reconstruction residual
            g. add prediction to get reconstruction
        3. apply deblocking filter to CTU boundaries
        4. apply SAO to CTU
```

**Step 4: Implement packet output**

Allocate output buffer in encoder, fill `vcx_packet` with actual encoded data after CABAC finish.

**Step 5: Implement reconstruct.c**

```c
/* Reconstruct a block: prediction + dequantized residual, clipped to pixel range */
void vcx_reconstruct_block(const uint8_t *pred, int pred_stride,
                           const int16_t *residual, int res_stride,
                           uint8_t *recon, int recon_stride,
                           int width, int height, int bit_depth);
```

**Step 6: Implement inter.c with basic inter prediction**

Use the existing diamond search from me.c. Add motion compensation (copy from reference frame with MV offset + interpolation).

**Step 7: Integrate rate control**

Call `vcx_rc_init()` at encoder open, `vcx_rc_get_qp()` per frame, `vcx_rc_update()` after each frame.

**Step 8: Write integration test**

Test: Create a 64x64 solid-color frame, encode it, verify packet.size > 0 and packet.data != NULL.

**Step 9: Build, test, commit**

---

## Phase 6: Full RDO Mode Decision

### Task 6: Replace variance-based partition decisions with full RDO

**Files:**
- Modify: `C:\Mashie\videocodex\src\encoder\partition.c`
- Modify: `C:\Mashie\videocodex\src\encoder\rdo.c`
- Create: `C:\Mashie\videocodex\src\encoder\mode_decision.c`
- Modify: `C:\Mashie\videocodex\src\CMakeLists.txt`

**Step 1: Implement full intra mode search**

For each candidate block, test all 97 intra modes:
1. Generate prediction for each mode using `vcx_intra_predict()`
2. Compute residual = source - prediction
3. Forward transform
4. Quantize
5. Compute RD cost = distortion + lambda * bits
6. Select mode with lowest RD cost

Fast path: test DC, planar, and 8 SATD-best angular modes first. Only evaluate remaining modes if the block is large enough to justify the search.

**Step 2: Implement inter mode decision**

For P/B frames:
1. Run diamond ME to get best MV
2. Generate inter prediction via motion compensation
3. Compute RD cost for skip mode (MV only, no residual)
4. Compute RD cost for inter with residual
5. Compare with best intra mode
6. Select best overall

**Step 3: Hook RDO into partitioner**

Replace the variance heuristic in partition.c with actual RDO evaluation using mode_decision functions.

**Step 4: Build, test, commit**

---

## Phase 7: Adaptive Loop Filter (ALF)

### Task 7: Implement ALF — the biggest single-tool compression gain

**Files:**
- Create: `C:\Mashie\videocodex\src\filter\alf.c`
- Create: `C:\Mashie\videocodex\tests\test_alf.c`
- Modify: `C:\Mashie\videocodex\include\videocodex\vcx_internal.h`
- Modify: `C:\Mashie\videocodex\src\CMakeLists.txt`
- Modify: `C:\Mashie\videocodex\tests\CMakeLists.txt`

**Step 1: Define ALF data structures**

```c
/* ALF classification: 25 classes = 5 activity levels x 5 directions */
#define VCX_ALF_NUM_CLASSES 25
#define VCX_ALF_NUM_COEFF_LUMA 13   /* 7x7 diamond: 12 unique + 1 center */
#define VCX_ALF_NUM_COEFF_CHROMA 7  /* 5x5 diamond: 6 unique + 1 center */
#define VCX_ALF_MAX_FILTERS 25

typedef struct {
    int16_t coeff[VCX_ALF_MAX_FILTERS][VCX_ALF_NUM_COEFF_LUMA];
    int16_t clip[VCX_ALF_MAX_FILTERS][VCX_ALF_NUM_COEFF_LUMA];
    int     class_to_filter[VCX_ALF_NUM_CLASSES]; /* maps class → filter index */
    int     num_filters;
    int     enabled_luma;
    int     enabled_chroma;
    int16_t chroma_coeff[VCX_ALF_NUM_COEFF_CHROMA];
    int16_t chroma_clip[VCX_ALF_NUM_COEFF_CHROMA];
} vcx_alf_params;
```

**Step 2: Implement classification**

For each 4x4 block, compute:
- Activity = quantized Laplacian (sum of |2*center - left - right| + |2*center - above - below|)
- Direction = compare H vs V vs D0 vs D1 gradients → 5 categories

**Step 3: Implement 7x7 diamond filter application**

Apply diamond-shaped Wiener filter with coefficient clipping. The diamond shape for 7x7 includes these relative offsets from center:
```
        (0,-3)
      (-1,-2)(0,-2)(1,-2)
    (-2,-1)(-1,-1)(0,-1)(1,-1)(2,-1)
  (-3,0)(-2,0)(-1,0)(0,0)(1,0)(2,0)(3,0)
    (-2,1)(-1,1)(0,1)(1,1)(2,1)
      (-1,2)(0,2)(1,2)
        (0,3)
```

**Step 4: Implement filter coefficient derivation**

Use Wiener-Hopf solution: R*h = p, where R is autocorrelation matrix of reconstructed samples and p is cross-correlation with original. Solve using Cholesky decomposition.

**Step 5: Test ALF on a known degraded image**

- Create a reconstructed image with blocking artifacts
- Run ALF with known filter coefficients
- Verify output is closer to original than input

**Step 6: Build, test, commit**

---

## Phase 8: Dependent Quantization

### Task 8: Implement dependent quantization (3-5% BD-rate gain)

**Files:**
- Modify: `C:\Mashie\videocodex\src\encoder\quant.c`
- Create: `C:\Mashie\videocodex\tests\test_depquant.c`
- Modify: `C:\Mashie\videocodex\include\videocodex\vcx_internal.h`
- Modify: `C:\Mashie\videocodex\tests\CMakeLists.txt`

**Step 1: Implement dual-quantizer state machine**

Two quantizers Q0 and Q1 with different reconstruction offsets:
- Q0: levels at even multiples of step size
- Q1: levels at odd multiples of step size

4-state machine with transitions based on parity of previous coefficient.

**Step 2: Implement Viterbi algorithm for optimal path**

Trellis search through all possible quantization decisions to find the path minimizing total RD cost. Process coefficients in reverse scan order.

```c
typedef struct {
    double  cost;
    int     level;
    int     state;
} vcx_trellis_node;

void vcx_depquant_trellis(const int16_t *coeff, int16_t *qcoeff, int16_t *dqcoeff,
                          int width, int height, int qp, double lambda, int bit_depth);
```

**Step 3: Test that dependent quantization reduces distortion at same rate**

Compare RD cost of standard quant vs dependent quant on same block.

**Step 4: Build, test, commit**

---

## Phase 9: CABAC Improvements

### Task 9: Add CABAC decoding + multi-hypothesis context modeling

**Files:**
- Modify: `C:\Mashie\videocodex\src\entropy\cabac.c`
- Create: `C:\Mashie\videocodex\tests\test_cabac.c`
- Modify: `C:\Mashie\videocodex\include\videocodex\vcx_internal.h`
- Modify: `C:\Mashie\videocodex\tests\CMakeLists.txt`

**Step 1: Add CABAC decoder functions**

```c
void vcx_cabac_decode_init(vcx_cabac_ctx *ctx, const uint8_t *buffer, size_t size);
int  vcx_cabac_decode_bin(vcx_cabac_ctx *ctx, uint8_t *state);
int  vcx_cabac_decode_bypass(vcx_cabac_ctx *ctx);
```

**Step 2: Add multi-hypothesis probability estimation**

Replace single-rate state machine with two parallel estimators (fast + slow adaptation) whose outputs are blended:
```c
typedef struct {
    uint16_t prob_fast;   /* Fast adaptation (window ~16) */
    uint16_t prob_slow;   /* Slow adaptation (window ~256) */
} vcx_cabac_state;
```

**Step 3: Test encode-decode round-trip**

Encode a known sequence of bins, decode, verify identical.

**Step 4: Build, test, commit**

---

## Phase 10: Coefficient Coding

### Task 10: Implement transform coefficient coding for CABAC

**Files:**
- Create: `C:\Mashie\videocodex\src\entropy\coeff_coding.c`
- Create: `C:\Mashie\videocodex\tests\test_coeff.c`
- Modify: `C:\Mashie\videocodex\src\CMakeLists.txt`
- Modify: `C:\Mashie\videocodex\tests\CMakeLists.txt`

**Step 1: Implement 4x4 sub-block coefficient coding**

Process in reverse diagonal scan order:
1. Code last-significant-coefficient position
2. For each 4x4 coding group (CG):
   a. Code coded_sub_block_flag
   b. Code significance flags (sig_coeff_flag)
   c. Code parity flags (par_level_flag)
   d. Code remaining absolute levels (rem_abs_gt1_flag, rem_abs_gt2_flag, abs_remainder)
   e. Code signs

**Step 2: Test coefficient coding round-trip**

Encode a block of coefficients, decode, verify identical.

**Step 3: Build, test, commit**

---

## Phase 11: Affine Motion Compensation

### Task 11: Add affine motion model (1.5-3% gain)

**Files:**
- Create: `C:\Mashie\videocodex\src\motion\affine.c`
- Create: `C:\Mashie\videocodex\tests\test_affine.c`
- Modify: `C:\Mashie\videocodex\include\videocodex\vcx_internal.h`
- Modify: `C:\Mashie\videocodex\src\CMakeLists.txt`
- Modify: `C:\Mashie\videocodex\tests\CMakeLists.txt`

**Step 1: Implement 4-parameter affine model**

Using 2 control points (top-left, top-right), derive per-4x4-sub-block MVs:
```
mv_x(x,y) = ((cp1_x - cp0_x) * x - (cp1_y - cp0_y) * y) / W + cp0_x
mv_y(x,y) = ((cp1_y - cp0_y) * x + (cp1_x - cp0_x) * y) / W + cp0_y
```

**Step 2: Implement 6-parameter affine model**

Add 3rd control point (bottom-left) for independent horizontal/vertical scaling.

**Step 3: Implement affine merge candidate derivation**

Derive control-point MVs from spatial neighbors.

**Step 4: Test affine motion compensation with known transforms**

Create a test where a reference block is rotated/scaled, verify affine MC produces correct prediction.

**Step 5: Build, test, commit**

---

## Phase 12: BDOF + DMVR (Decoder-Side Refinement)

### Task 12: Add bi-directional optical flow and decoder-side MV refinement

**Files:**
- Create: `C:\Mashie\videocodex\src\motion\bdof.c`
- Create: `C:\Mashie\videocodex\src\motion\dmvr.c`
- Modify: `C:\Mashie\videocodex\include\videocodex\vcx_internal.h`
- Modify: `C:\Mashie\videocodex\src\CMakeLists.txt`

**Step 1: Implement BDOF**

Per-4x4 sub-block, compute optical flow correction from L0/L1 gradients:
```c
void vcx_bdof_refine(const int16_t *pred_l0, const int16_t *pred_l1,
                     int16_t *output, int stride, int width, int height);
```

**Step 2: Implement DMVR**

Bilateral matching with [-2,+2] search window + parabolic sub-pel refinement:
```c
vcx_mv vcx_dmvr_refine(const uint8_t *ref_l0, int stride_l0,
                       const uint8_t *ref_l1, int stride_l1,
                       vcx_mv mv_l0, vcx_mv mv_l1,
                       int width, int height);
```

**Step 3: Test, commit**

---

## Phase 13: CCLM (Cross-Component Linear Model)

### Task 13: Add chroma prediction from luma

**Files:**
- Create: `C:\Mashie\videocodex\src\encoder\cclm.c`
- Modify: `C:\Mashie\videocodex\src\CMakeLists.txt`

**Step 1: Implement CCLM parameter derivation**

Derive alpha and beta from reconstructed luma/chroma boundary samples using min/max approach:
```c
void vcx_cclm_derive(const uint8_t *luma_above, const uint8_t *luma_left,
                     const uint8_t *chroma_above, const uint8_t *chroma_left,
                     int size, int *alpha, int *beta);
```

**Step 2: Implement three CCLM modes (LM, LM_L, LM_T)**

**Step 3: Test, commit**

---

## Phase 14: LFNST (Low-Frequency Non-Separable Transform)

### Task 14: Add secondary transform for intra blocks

**Files:**
- Create: `C:\Mashie\videocodex\src\transform\lfnst.c`
- Modify: `C:\Mashie\videocodex\src\CMakeLists.txt`

**Step 1: Implement 4x4 and 8x8 LFNST**

Pre-trained non-separable matrices applied to low-frequency coefficients after primary transform:
- 4x4 LFNST: 16→8 coefficient mapping (8x16 matrix)
- 8x8 LFNST: 48→16 coefficient mapping (16x48 matrix)

**Step 2: Implement transform set selection from intra mode**

4 transform sets, each with 2 matrices. Set selected by mapping table from intra prediction mode.

**Step 3: Test round-trip (fwd + inv), commit**

---

## Phase 15: Geometric Partition Mode (GPM)

### Task 15: Add non-rectangular partitioning for inter blocks

**Files:**
- Create: `C:\Mashie\videocodex\src\encoder\gpm.c`
- Modify: `C:\Mashie\videocodex\include\videocodex\vcx_internal.h`
- Modify: `C:\Mashie\videocodex\src\CMakeLists.txt`

**Step 1: Implement 64 geometric partition masks**

Pre-compute blending masks for 64 angle+offset combinations.

**Step 2: Implement GPM prediction**

Split block into two regions along a line, predict each with a separate uni-directional merge candidate, blend with mask.

**Step 3: Test, commit**

---

## Phase 16: Enhanced Deblocking (Long Tap Filters)

### Task 16: Upgrade deblocking with 7-tap filters for large blocks

**Files:**
- Modify: `C:\Mashie\videocodex\src\filter\deblock.c`

**Step 1: Add boundary strength derivation**

Derive BS from coding mode, reference frame, and MV differences.

**Step 2: Add 7-tap strong filter**

For CU boundaries >= 32 samples, use 7-tap filter instead of 4-tap.

**Step 3: Add QP-based threshold derivation**

Compute beta and tc from QP lookup tables.

**Step 4: Test, commit**

---

## Phase 17: Film Grain Synthesis

### Task 17: Add film grain estimation and synthesis

**Files:**
- Create: `C:\Mashie\videocodex\src\filter\grain.c`
- Create: `C:\Mashie\videocodex\include\videocodex\vcx_grain.h`
- Modify: `C:\Mashie\videocodex\src\CMakeLists.txt`

**Step 1: Implement grain detection/estimation at encoder**

Compute difference between source and temporally-filtered source. Model grain as autoregressive process with up to 24 AR coefficients.

**Step 2: Implement grain synthesis at decoder**

Generate pseudo-random grain patterns, apply AR filtering, modulate by pixel intensity, add to reconstructed frame.

**Step 3: Add grain parameters to bitstream**

**Step 4: Test, commit**

---

## Phase 18: Decoder Implementation

### Task 18: Implement the full decoder

**Files:**
- Modify: `C:\Mashie\videocodex\src\decoder\decoder.c`
- Modify: `C:\Mashie\videocodex\include\videocodex\vcx_internal.h`

**Step 1: Implement NAL unit parsing**

Parse SPS, PPS, and slice headers from bitstream.

**Step 2: Implement CTU decoding loop**

Mirror the encoder: for each CTU, decode partition tree, decode each leaf (entropy → dequant → inverse transform → reconstruct).

**Step 3: Implement in-loop filter application**

Apply deblocking, SAO, and ALF in sequence.

**Step 4: Integration test: encode → decode → compare PSNR**

Encode a test sequence, decode, verify PSNR is >= expected quality for the QP used.

**Step 5: Build, test, commit**

---

## Phase 19: CLI Tools and End-to-End Testing

### Task 19: Make vcxenc and vcxdec fully functional

**Files:**
- Modify: `C:\Mashie\videocodex\src\cli\vcxenc.c`
- Modify: `C:\Mashie\videocodex\src\cli\vcxdec.c`
- Create: `C:\Mashie\videocodex\tests\test_e2e.c`

**Step 1: Update vcxenc to handle actual packet output**

Write SPS+PPS at stream start, then NAL units per frame.

**Step 2: Update vcxdec to call decoder pipeline**

Read NAL units from file, decode, write raw YUV output.

**Step 3: End-to-end test**

Generate a synthetic YUV sequence → encode → decode → measure PSNR. Verify PSNR > 30 dB at CRF 23.

**Step 4: Commit**

---

## Phase 20: MIP (Matrix-Based Intra Prediction)

### Task 20: Add data-driven intra prediction

**Files:**
- Create: `C:\Mashie\videocodex\src\encoder\mip.c`
- Modify: `C:\Mashie\videocodex\src\CMakeLists.txt`

**Step 1: Implement MIP prediction pipeline**

1. Average boundary samples down to small input vector
2. Multiply by pre-trained matrix
3. Upsample to full block size

Use VVC's hardcoded MIP matrices (35 modes for 4x4, 19 for 8x8, 11 for larger).

**Step 2: Integrate into mode decision**

Add MIP modes to the intra mode search.

**Step 3: Test, commit**

---

## Phase 21: Perceptual Optimization

### Task 21: Add JND-based perceptual QP adaptation

**Files:**
- Create: `C:\Mashie\videocodex\src\encoder\perceptual.c`
- Modify: `C:\Mashie\videocodex\src\encoder\rc.c`
- Modify: `C:\Mashie\videocodex\src\CMakeLists.txt`

**Step 1: Implement per-CTU perceptual QP offset**

- Compute local luminance and texture masking
- Apply JND model: dark regions tolerate more distortion (Weber's law)
- Apply texture masking: high-variance regions tolerate more distortion
- Output: delta-QP per CTU

**Step 2: Implement TPL-inspired temporal complexity weighting**

- For reference frames (lower temporal layers), reduce QP
- For non-reference frames, increase QP
- Weight by propagation factor r0

**Step 3: Test, commit**

---

## Phase 22: Screen Content Tools (IBC + Palette)

### Task 22: Add Intra Block Copy and Palette mode

**Files:**
- Create: `C:\Mashie\videocodex\src\encoder\ibc.c`
- Create: `C:\Mashie\videocodex\src\encoder\palette.c`
- Modify: `C:\Mashie\videocodex\src\CMakeLists.txt`

**Step 1: Implement IBC with hash-based search**

Compute 4x4 block hashes over the reconstructed CTU buffer. For each CU, search for matching blocks via hash lookup.

**Step 2: Implement Palette mode**

Build palette from most frequent pixel values, code index map with run-length and copy-above modes.

**Step 3: Test on synthetic screen content, commit**

---

## Execution Order and Dependencies

```
Phase 1  (Fix Build)           ← no deps
Phase 2  (Quantization)        ← no deps
Phase 3  (Extended Transforms) ← no deps
Phase 4  (Partitioning)        ← no deps
Phase 5  (Pipeline)            ← Phases 1-4
Phase 6  (Full RDO)            ← Phase 5
Phase 7  (ALF)                 ← Phase 5
Phase 8  (Dependent Quant)     ← Phase 2
Phase 9  (CABAC Improvements)  ← Phase 5
Phase 10 (Coeff Coding)        ← Phase 9
Phase 11 (Affine Motion)       ← Phase 5
Phase 12 (BDOF + DMVR)         ← Phase 5
Phase 13 (CCLM)                ← Phase 5
Phase 14 (LFNST)               ← Phase 3
Phase 15 (GPM)                 ← Phase 5
Phase 16 (Enhanced Deblock)    ← Phase 5
Phase 17 (Film Grain)          ← Phase 5
Phase 18 (Decoder)             ← Phases 5-10
Phase 19 (CLI + E2E)           ← Phase 18
Phase 20 (MIP)                 ← Phase 6
Phase 21 (Perceptual)          ← Phase 6
Phase 22 (Screen Content)      ← Phase 6
```

Phases 1-4 can run in parallel. Phases 7-17 can run in parallel after Phase 5. Phases 20-22 can run in parallel after Phase 6.
