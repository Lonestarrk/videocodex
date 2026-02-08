# Debug Encoder/Decoder Desync

When `test_e2e` fails or decoded output is garbage, the encoder and decoder
are reading/writing different CABAC bins. This is the most common bug class.

## Symptoms

- Decoded frame is all gray or random noise
- CABAC decoder produces wrong values
- Context states diverge between encoder and decoder
- "Impossible" intra modes or MVs decoded

## Systematic Approach

### Step 1: Identify WHERE the desync starts

Add temporary printf logging to both encoder and decoder at each
syntax element boundary:

```c
// In encoder (encode_leaf_block):
printf("ENC block(%d,%d): mode=%d skip=%d\n", x, y, leaf->intra_mode, use_skip);

// In decoder (decode_leaf_block):
printf("DEC block(%d,%d): mode=%d skip=%d\n", x, y, mode.intra_mode, skip);
```

The first line where encoder and decoder disagree is the desync point.

### Step 2: Check common causes

1. **Partition mismatch**: Encoder and decoder must traverse the same partition
   tree. The partition structure is signaled in the bitstream — verify
   `encode_partition_tree()` and `decode_partition_tree()` write/read
   the same split_flag and split_type values.

2. **Missing or extra bins**: Count CABAC bins between encoder and decoder
   for the diverging block. A common cause is a conditional write without
   a matching conditional read (e.g., `if (perceptual_qp_en)` in encoder
   but not in decoder).

3. **Context index mismatch**: Encoder uses `CTX_SIG_COEFF + ctx_id` but
   decoder uses a different formula. Context indices MUST be identical.

4. **CG0 convention**: When num_cgs > 1, CG0 is always implied coded.
   Both encoder and decoder must agree on this.

### Step 3: Verify with minimal input

Use a small frame (64x64) with known content:
- Solid (128): simplest — mostly skip/zero coefficients
- Gradient: exercises all coefficient levels
- Edge: tests mode decision boundaries

### Step 4: Check CABAC state

If the issue is subtle, add range/low tracing:

```c
// After each bin:
printf("  range=%u low=%u\n", ctx->range, enc_low);  // encoder
printf("  range=%u val=%u\n", ctx->range, dec_value); // decoder
```

Range must match exactly. Low/value should be consistent (but use
different variable names due to the E1/E2/E3 model).

## Prevention

- Always modify encoder.c and decoder.c together
- Run test_e2e after ANY bitstream syntax change
- Never add conditional bins in encoder without matching decoder
