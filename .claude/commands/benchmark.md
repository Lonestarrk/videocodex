# Run Benchmarks

## Quick Score Check

```bash
C:/Mashie/videocodex/build/tests/test_score.exe
```

Produces:
- Per-pattern BPP and PSNR at QP=23
- R-D curve across QPs for gradient content
- Full pattern x QP matrix
- P-frame temporal coding efficiency
- Codec comparison (H.264, H.265, AV1, H.266 estimated)
- Overall composite score

**Current baseline score: ~277**

## Score Formula

```
efficiency = avg_psnr / avg_bpp        (dB per bit-per-pixel)
throughput = sqrt(enc_mpix_s * dec_mpix_s)  (geometric mean Mpix/s)
score = efficiency * log2(1 + throughput)
```

## What to Watch For

- **Score drop > 10%**: Something broke. Investigate.
- **Gradient PSNR < 25 dB**: Likely a transform or prediction bug.
- **BPP increase with no PSNR gain**: Entropy coding regression.
- **Speed drop > 50%**: Accidentally quadratic loop or unnecessary allocation.

## Full Benchmark

```bash
C:/Mashie/videocodex/build/tests/test_benchmark.exe
```

More detailed timing breakdown per module.

## External Codec Comparison

Requires FFmpeg at: `C:/ProgramData/ffmpeg/ffmpeg-8.0.1-essentials_build/bin/ffmpeg.exe`

The test_score benchmark automatically compares against H.264 (libx264),
H.265 (libx265), AV1 (libaom-av1), and estimated H.266 numbers derived
from H.265 with 10% BD-rate savings (JVET-T2002 all-intra config).
