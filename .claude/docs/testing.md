# Testing Guide

## Test Suite

37 test executables covering all modules. All must pass before committing.

### Running Tests

```bash
# All tests (parallel)
cd "C:\Mashie\videocodex\build" && "C:\Program Files\CMake\bin\ctest.exe" --output-on-failure -j4

# Single test
C:/Mashie/videocodex/build/tests/test_encoder.exe

# Benchmark with scoring
C:/Mashie/videocodex/build/tests/test_score.exe
```

### Test Categories

**Core pipeline:** test_frame, test_dct, test_quant, test_encoder, test_partition, test_pipeline
**Entropy:** test_cabac, test_coeff
**Filters:** test_alf, test_deblock, test_grain
**Prediction:** test_affine, test_bdof, test_cclm, test_gpm, test_mip, test_lfnst
**Advanced tools:** test_timd, test_sbt, test_isp, test_lmcs, test_ciip, test_bcw
**Neural:** test_nn_filter, test_nn_intra, test_nvrc, test_neural_wrap, test_diffusion
**Screen content:** test_ibc, test_palette
**Integration:** test_e2e, test_pipeline_features, test_benchmark, test_score
**Decoder:** test_decoder, test_depquant, test_perceptual

### Key Tests for Specific Changes

| Changed Area | Must-Run Tests |
|-------------|---------------|
| CABAC (cabac.c) | test_cabac, test_coeff, test_e2e |
| Coefficient coding | test_coeff, test_e2e |
| Encoder pipeline | test_encoder, test_pipeline, test_e2e |
| Decoder | test_decoder, test_e2e |
| Transforms | test_dct, test_pipeline |
| Quantization | test_quant, test_depquant |
| Intra prediction | test_encoder, test_pipeline, test_score |
| Any bitstream change | test_e2e (encoder/decoder round-trip) |

### Benchmark Score

`test_score` produces a composite quality metric:

```
score = efficiency * log2(1 + throughput)
  where efficiency = avg_psnr / avg_bpp
        throughput = sqrt(encode_mpix_s * decode_mpix_s)
```

Current baseline: **~277** (higher is better).
Any change that drops the score significantly indicates a regression.

### Writing New Tests

Pattern:
```c
#include <stdio.h>
#include "videocodex/vcx.h"
#include "videocodex/vcx_internal.h"

int main(void) {
    // Setup
    // Test logic
    // Verify with assertions
    printf("PASS: test description\n");
    return 0;  // 0 = pass, nonzero = fail
}
```

Return 0 for pass, nonzero for fail. Print "PASS" on success for CTest output.
