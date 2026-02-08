# Add a New Coding Tool

Steps to add a new VVC coding tool to VideoCodex.

## 1. Create the Source File

Add `src/encoder/<feature>.c` with the feature implementation.
Declare all public functions in `include/videocodex/vcx_internal.h`.

Follow the existing pattern:
- Include `vcx_internal.h`
- Use `vcx_malloc`/`vcx_calloc`/`vcx_free` for allocation
- Use Q7 fixed-point (128 = 1.0) for neural/learned features
- PRNG weights are placeholders — disable by default until trained

## 2. Wire Into Encoder

In `src/encoder/encoder.c`, add the feature to the appropriate pipeline stage:

- **Prediction modes**: Add as candidate in `encode_leaf_block()` after existing mode decision
- **Transform tools**: Add in the transform sub-block loop (after DCT-2, before quantization)
- **In-loop filters**: Add after deblocking loop in `vcx_encoder_encode()`
- **Frame-level**: Add in `vcx_encoder_encode()` before/after CTU encoding

## 3. Wire Into Decoder

**Critical**: Any syntax element written by the encoder must be read by the decoder.

Update `src/decoder/decoder.c` to match. The decoder must:
- Read the same CABAC bins in the same order
- Apply the same inverse operations
- Use the same enable flags from the bitstream

## 4. Add Enable Flag (if conditional)

If the feature can be toggled:
1. Add field to `vcx_encoder_params` in `vcx.h`
2. Set default in `vcx_encoder_default_params()`
3. Signal in PPS via `write_pps()`/`parse_pps()` if decoder needs to know
4. Guard encoder AND decoder code with the flag

## 5. Write Test

Create `tests/test_<feature>.c`:
- Test the feature in isolation (unit test)
- Verify round-trip if it affects the bitstream
- Add to `tests/CMakeLists.txt`

## 6. Verify

```bash
mingw32-make -C build -j4
ctest --test-dir build --output-on-failure -j4
build/tests/test_score.exe  # check score didn't regress
```

## Checklist

- [ ] Source file in `src/encoder/`
- [ ] Functions declared in `vcx_internal.h`
- [ ] Wired into encoder pipeline
- [ ] Matching decoder implementation
- [ ] Enable flag with sensible default
- [ ] Test file in `tests/`
- [ ] All 37 tests pass
- [ ] Benchmark score not regressed
