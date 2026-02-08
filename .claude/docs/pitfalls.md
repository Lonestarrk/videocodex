# Common Pitfalls

Hard-learned lessons from developing VideoCodex. Read this before making changes.

## 1. Encoder/Decoder Desync

**The #1 source of bugs.** If the encoder writes N bins, the decoder must read
exactly N bins in the same order. Any mismatch corrupts ALL subsequent data.

Checklist when modifying bitstream syntax:
- Update BOTH `encoder.c` and `decoder.c`
- Match partition structure signaling exactly
- Match coefficient coding context indices
- Match mode signaling (intra_mode, skip_flag, mv, delta_qp)
- Run `test_e2e` to verify round-trip

## 2. CABAC State Boundaries

- Context state must stay in range [2..124]. State 0 causes infinite loops
  (LPS range becomes 0, `while (range < 256)` never terminates)
- Bypass coding must NOT modify range — only `enc_low` changes
- Odd ranges lose precision if halved then doubled; use HEVC-style bypass
  (double `enc_low`, not halve range)

## 3. Transform Buffer Layout

- All transforms expect contiguous NxN buffers with stride = N
- The encoder's residual buffer has stride = block_width (bw)
- Must copy into temp NxN buffer before transform, copy back after inverse
- Getting this wrong causes subtle corruption that looks like quantization noise

## 4. LFNST and NN Features Use Placeholder Weights

- LFNST matrices: PRNG-generated, NOT trained NSST matrices
- NN filter weights: PRNG seed 0xDEADBEEF, random [-16, 16]
- NN intra weights: same PRNG approach
- These features DESTROY quality when enabled — they scatter energy randomly
- Keep disabled until real trained weights are available
- If enabling, must enable in BOTH encoder AND decoder

## 5. In-Loop Filter Decisions Must Be Decoder-Reproducible

- The encoder cannot make per-frame filter decisions based on the original source,
  because the decoder doesn't have the original source
- Filter enable/disable must be signaled in the bitstream (PPS or slice header)
- Quality-based conditional application causes desync

## 6. SBT Transform Size

- DST-7 and DCT-8 are only implemented for 4x4 blocks
- SBT creates rectangular sub-blocks; these MUST be padded to square (NxN)
  before applying the transform
- Forgetting to pad causes out-of-bounds access or wrong transform

## 7. Angular Prediction Orientation

- Modes 2-49 (angle < 90): vertical-ish, project from above reference
- Modes 50-94 (angle >= 90): horizontal-ish, project from left reference
- Horizontal modes must swap x/y roles in the prediction loop
- Use mirrored angle: `h_angle = 178 - angle`

## 8. Quantization Overflow

- `qcoeff * dq_scale << dq_shift` can overflow int16_t
- Always compute in int32_t and clamp to [-32768, 32767] before cast
- Large transform sizes (16x16, 32x32) need different shift values than 4x4/8x8

## 9. CG0 Convention

- When a transform block has multiple coefficient groups (num_cgs > 1),
  CG0 is always implied coded (VVC convention)
- Encoder must set `coded_cgs[0] = 1` to match decoder behavior
- Forgetting this causes context state divergence

## 10. Never Run Parallel Agents on the Same File

- Two agents editing `cabac.c` simultaneously caused hours of wasted work
- Changes conflicted silently, producing broken code
- Always serialize edits to the same file
