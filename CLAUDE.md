# Project Instructions

## Git
- Do NOT include "Co-Authored-By" lines in commit messages

## Build
- See `.claude/docs/build.md` for toolchain paths and commands
- Quick build: `mingw32-make -C build -j4`
- Quick test: `ctest --test-dir build --output-on-failure -j4`

## Knowledge
- `.claude/docs/architecture.md` — pipeline, bitstream syntax, CABAC model, constants
- `.claude/docs/build.md` — toolchain, build commands, adding files/tests
- `.claude/docs/pitfalls.md` — hard-learned bugs and rules (READ BEFORE CHANGING CODE)
- `.claude/docs/testing.md` — test suite, which tests to run for what

## Skills
- `.claude/commands/add-feature.md` — how to add a new VVC coding tool
- `.claude/commands/debug-desync.md` — how to debug encoder/decoder bitstream mismatch
- `.claude/commands/benchmark.md` — how to run and interpret benchmarks

## Critical Rules
1. Every CABAC bin written by encoder must be read by decoder in same order
2. Always modify encoder.c and decoder.c together for bitstream changes
3. Features with PRNG placeholder weights (NN filter, LFNST) stay disabled by default
4. Transforms use contiguous NxN buffers — copy in/out, never pass encoder's bw-stride buffer
5. Run test_e2e after any bitstream syntax change
6. Never run parallel agents editing the same file
