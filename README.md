# VideoCodex

A VVC/H.266-class video encoder and decoder written in C. Implements the full coding pipeline from block partitioning through entropy coding, with 30+ VVC coding tools.

## Features

**Core Pipeline**
- QTBT + ternary partitioning (quad, horizontal, vertical, tri-split)
- 97 intra prediction modes (planar, DC, 93 angular)
- Diamond search motion estimation with sub-pixel refinement
- DCT-II / DST-VII / DCT-VIII transforms (4x4 to 32x32)
- Dependent quantization (Viterbi trellis)
- 10-bit CABAC with VVC-style structured coefficient coding (59 context states)
- RDO mode decision (intra and inter)

**In-Loop Filters**
- Deblocking filter
- Adaptive Loop Filter (ALF)
- Sample Adaptive Offset (SAO)
- Film grain synthesis

**Advanced Coding Tools**
- Sub-block transform (SBT) with DST-7/DCT-8 selection
- Perceptual delta QP (JND-based luminance + texture masking)
- Combined inter-intra prediction (CIIP)
- Geometric partition mode (GPM)
- Affine motion compensation
- BDOF, DMVR
- Intra block copy and palette mode (screen content)
- LMCS (luma mapping with chroma scaling)
- MIP (matrix-based intra prediction)
- LFNST, ISP, TIMD, BCW

**Experimental**
- Neural network intra prediction (Q7 fixed-point CNN)
- Neural network in-loop filter
- Neural vector-residual coding (NVRC)
- Neural wrapping transform
- Diffusion-based compression

## Building

Requires CMake 3.20+ and a C11 compiler.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
```

On Windows with MinGW:

```bash
cmake -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
mingw32-make -C build -j4
```

## Usage

**Encode:**

```bash
vcxenc -i input.yuv -o output.vcx -w 1920 -h 1080 -q 23
```

If no input file is specified, a synthetic test pattern is generated.

**Decode:**

```bash
vcxdec -i output.vcx -o reconstructed.yuv
```

**Library API:**

```c
#include "videocodex/vcx.h"

// Encode
vcx_encoder_params params;
vcx_encoder_default_params(&params);
params.width = 1920;
params.height = 1080;
params.crf = 23;

vcx_encoder *enc = vcx_encoder_open(&params);
vcx_packet pkt;
vcx_encoder_encode(enc, frame, &pkt);
vcx_encoder_close(enc);

// Decode
vcx_decoder *dec = vcx_decoder_open();
vcx_frame *out = vcx_frame_alloc(1920, 1080, VCX_PIX_FMT_YUV420P);
vcx_decoder_decode(dec, pkt.data, pkt.size, out);
vcx_decoder_close(dec);
```

## Benchmark

128x128 test patterns, averaged across solid/gradient/natural/highfreq/edges at QP 15/23/32/42:

| Metric | Value |
|--------|-------|
| Avg BPP | 0.41 |
| Avg PSNR | 43.1 dB |
| BPP savings vs raw | 95.2% |
| Encode throughput | 1.1 Mpix/s |
| Decode throughput | 21 Mpix/s |

Comparison with production codecs (all-intra, via FFmpeg):

| vs Codec | BPP Savings |
|----------|------------|
| H.264 (libx264) | +66.7% |
| H.265 (libx265) | +88.2% |
| AV1 (libaom) | +59.6% |
| H.266 (estimated) | +86.9% |

Note: VCX achieves lower BPP at the cost of lower PSNR on some content types. The codec is optimized for compression ratio rather than perceptual quality at equivalent bitrates.

## Tests

37 test executables covering every module. Run with:

```bash
ctest --test-dir build --output-on-failure
```

## Project Structure

```
include/videocodex/    Public API (vcx.h, vcx_internal.h)
src/
  bitstream/           Bitstream reader/writer
  cli/                 vcxenc, vcxdec
  core/                Frame management, utilities
  decoder/             NAL parsing, CTU decode, reconstruction
  encoder/             Mode decision, prediction, quantization, RDO
  entropy/             CABAC, coefficient coding
  filter/              Deblocking, ALF, SAO, film grain, NN filter
  motion/              ME, affine, BDOF, DMVR
  transform/           DCT/DST, LFNST
tests/                 37 test executables
docs/plans/            Design documents
```

## License

All rights reserved.
