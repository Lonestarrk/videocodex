# VideoCodex Architecture

## Encoding Pipeline

```
Input Frame (YUV420P)
  |
  v
CTU Grid (64x64 blocks)
  |
  v
Partition (QTBT + ternary splits, RDO-driven)
  |
  v
For each leaf block:
  |-> Intra prediction (97 modes) or Inter prediction (diamond ME)
  |-> Mode decision (RDO: min distortion + lambda * rate)
  |-> Residual = source - prediction
  |-> Forward DCT-2 (per tx_size sub-block)
  |-> Dependent quantization (Viterbi trellis)
  |-> CABAC entropy coding (VVC-style coefficient coding)
  |-> Inverse quantization -> Inverse DCT-2
  |-> Reconstruct = prediction + inverse residual
  |
  v
In-loop filters (deblocking, ALF)
  |
  v
Reference frame storage
  |
  v
Bitstream output (NAL units: SPS + PPS + slice data)
```

## Key Constants

- `VCX_MAX_CTU_SIZE` = 64 (CTU is 64x64)
- `VCX_MIN_CU_SIZE` = 4 (smallest partition)
- `VCX_MAX_TU_SIZE` = 32 (largest transform)
- `VCX_PARTITION_MAX_DEPTH` = 3
- `VCX_COEFF_NUM_CTX` = 59 (coefficient coding contexts)
- `VCX_NUM_CTX_TOTAL` = 61 (coeff + intra_flag + skip_flag)

## Bitstream Syntax (per CTU, recursive)

```
[if can_split]  split_flag       (1 bypass bin)
[if split]      split_type       (3 bypass bins, depth<2 only)
[if split]      recurse children
[if leaf]:
  [P-frame]     is_intra         (1 CABAC ctx bin, CTX_INTRA_FLAG)
  [intra]       intra_mode       (7 bypass bins, unsigned 0-96)
  [inter]       skip_flag        (1 CABAC ctx bin, CTX_SKIP_FLAG)
  [inter !skip] ciip_flag        (1 bypass bin)
  [inter !skip] mv_x, mv_y      (signed: 1 sign + 7 abs bypass each)
  [perceptual]  delta_qp         (signed: 1 sign + 4 abs bypass)
  [!skip]       coefficient data (VVC-style: coded_block_flag + last_pos + CG-based)
```

## CABAC Model

- 10-bit arithmetic coding: HALF=512, QTR=256, WHOLE=1024
- E1/E2/E3 renormalization (bit-plus-follow)
- Encoder uses static `enc_low` separate from `ctx->low`
- Decoder uses static `dec_value`
- Context state: `(prob_index << 1) | mps_bit`, range [2..124]
- Bypass: double `enc_low`, add `range` if bin=1, output one bit. Range unchanged.
- Finish: halve range 10 times to flush interval

## Transform Rules

- Transforms use contiguous NxN buffers (stride = N)
- Copy residual into NxN temp buffer before transform, copy back after inverse
- Forward shifts: shift1 = log2(N) + bitDepth - 9, shift2 = log2(N) + 6
- Inverse shifts: shift1 = 7, shift2 = 12
- DST-7/DCT-8 only valid for 4x4 blocks
- Non-square sub-blocks must be padded to square before transform

## Coefficient Coding (VVC-style)

1. `coded_block_flag` (1 = has nonzero coefficients)
2. `last_pos_x`, `last_pos_y` (position of last nonzero in scan order)
3. CG-based coding (4x4 coefficient groups):
   - `coded_sub_block_flag` per CG
   - `sig_coeff_flag` per coefficient
   - `abs_level_gtx_flag[0]` (greater than 1)
   - `par_level_flag` (parity)
   - `abs_level_gtx_flag[1]` (greater than 3)
   - `abs_remainder` (Golomb-Rice, bypass)
   - `sign` (bypass)
4. CG0 is always implied coded when num_cgs > 1

## Encoder/Decoder Symmetry

Every syntax element written by the encoder MUST be read by the decoder
in exactly the same order. Key principle: if encoder writes N bins,
decoder must read exactly N bins. Any mismatch causes CABAC desync
that corrupts all subsequent data.

Partition structure, mode flags, coefficients, and filter flags must
all match between encoder.c and decoder.c.

## Feature Enable Flags

| Flag | Source | Default | Controls |
|------|--------|---------|----------|
| `perceptual_opt` | encoder params | 1 | Perceptual delta QP, ALF |
| `neural_intra` | encoder params | 0 | NN intra prediction, NN filter |
| `adaptive_block` | encoder params | 1 | RDO partition decisions |

Features with PRNG placeholder weights (NN filter, LFNST) are disabled
by default. Only enable when real trained weights are available.
