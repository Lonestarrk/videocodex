set(VCX_CORE_SOURCES
    core/frame.c
    core/common.c
    transform/dct.c
    transform/lfnst.c
    entropy/cabac.c
    entropy/coeff_coding.c
    motion/me.c
    motion/affine.c
    motion/bdof.c
    motion/dmvr.c
    filter/deblock.c
    filter/sao.c
    filter/alf.c
    filter/grain.c
    filter/nn_filter.c
    bitstream/bs.c
)

set(VCX_ENCODER_SOURCES
    encoder/encoder.c
    encoder/rdo.c
    encoder/rc.c
    encoder/intra.c
    encoder/quant.c
    encoder/partition.c
    encoder/reconstruct.c
    encoder/inter.c
    encoder/mode_decision.c
    encoder/cclm.c
    encoder/gpm.c
    encoder/mip.c
    encoder/perceptual.c
    encoder/ibc.c
    encoder/palette.c
    encoder/timd.c
    encoder/sbt.c
    encoder/isp.c
    encoder/lmcs.c
    encoder/ciip.c
    encoder/bcw.c
    encoder/nn_intra.c
    encoder/nvrc.c
    encoder/neural_wrap.c
    encoder/diffusion.c
)

set(VCX_DECODER_SOURCES
    decoder/decoder.c
)

# Core library (encoder + decoder)
add_library(videocodex STATIC
    ${VCX_CORE_SOURCES}
    ${VCX_ENCODER_SOURCES}
    ${VCX_DECODER_SOURCES}
)

target_include_directories(videocodex
    PUBLIC  ${CMAKE_SOURCE_DIR}/include
    PUBLIC  ${CMAKE_SOURCE_DIR}/include/videocodex
)

# Math library on Unix
if(UNIX)
    target_link_libraries(videocodex PRIVATE m)
endif()
