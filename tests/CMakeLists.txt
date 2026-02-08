add_executable(test_frame test_frame.c)
target_link_libraries(test_frame PRIVATE videocodex)
add_test(NAME test_frame COMMAND test_frame)

add_executable(test_dct test_dct.c)
target_link_libraries(test_dct PRIVATE videocodex)
add_test(NAME test_dct COMMAND test_dct)

add_executable(test_encoder test_encoder.c)
target_link_libraries(test_encoder PRIVATE videocodex)
add_test(NAME test_encoder COMMAND test_encoder)

add_executable(test_quant test_quant.c)
target_link_libraries(test_quant PRIVATE videocodex)
add_test(NAME test_quant COMMAND test_quant)

add_executable(test_partition test_partition.c)
target_link_libraries(test_partition PRIVATE videocodex)
add_test(NAME test_partition COMMAND test_partition)

add_executable(test_pipeline test_pipeline.c)
target_link_libraries(test_pipeline PRIVATE videocodex)
add_test(NAME test_pipeline COMMAND test_pipeline)

add_executable(test_alf test_alf.c)
target_link_libraries(test_alf PRIVATE videocodex)
add_test(NAME test_alf COMMAND test_alf)

add_executable(test_depquant test_depquant.c)
target_link_libraries(test_depquant PRIVATE videocodex)
add_test(NAME test_depquant COMMAND test_depquant)

add_executable(test_affine test_affine.c)
target_link_libraries(test_affine PRIVATE videocodex)
add_test(NAME test_affine COMMAND test_affine)

add_executable(test_cabac test_cabac.c)
target_link_libraries(test_cabac PRIVATE videocodex)
add_test(NAME test_cabac COMMAND test_cabac)

add_executable(test_coeff test_coeff.c)
target_link_libraries(test_coeff PRIVATE videocodex)
add_test(NAME test_coeff COMMAND test_coeff)

add_executable(test_cclm test_cclm.c)
target_link_libraries(test_cclm PRIVATE videocodex)
add_test(NAME test_cclm COMMAND test_cclm)

add_executable(test_bdof test_bdof.c)
target_link_libraries(test_bdof PRIVATE videocodex)
add_test(NAME test_bdof COMMAND test_bdof)

add_executable(test_lfnst test_lfnst.c)
target_link_libraries(test_lfnst PRIVATE videocodex)
add_test(NAME test_lfnst COMMAND test_lfnst)

add_executable(test_gpm test_gpm.c)
target_link_libraries(test_gpm PRIVATE videocodex)
add_test(NAME test_gpm COMMAND test_gpm)

add_executable(test_deblock test_deblock.c)
target_link_libraries(test_deblock PRIVATE videocodex)
add_test(NAME test_deblock COMMAND test_deblock)

add_executable(test_grain test_grain.c)
target_link_libraries(test_grain PRIVATE videocodex)
add_test(NAME test_grain COMMAND test_grain)

add_executable(test_decoder test_decoder.c)
target_link_libraries(test_decoder PRIVATE videocodex)
add_test(NAME test_decoder COMMAND test_decoder)

add_executable(test_mip test_mip.c)
target_link_libraries(test_mip PRIVATE videocodex)
add_test(NAME test_mip COMMAND test_mip)

add_executable(test_perceptual test_perceptual.c)
target_link_libraries(test_perceptual PRIVATE videocodex)
add_test(NAME test_perceptual COMMAND test_perceptual)

add_executable(test_ibc test_ibc.c)
target_link_libraries(test_ibc PRIVATE videocodex)
add_test(NAME test_ibc COMMAND test_ibc)

add_executable(test_palette test_palette.c)
target_link_libraries(test_palette PRIVATE videocodex)
add_test(NAME test_palette COMMAND test_palette)

add_executable(test_e2e test_e2e.c)
target_link_libraries(test_e2e PRIVATE videocodex)
add_test(NAME test_e2e COMMAND test_e2e)

add_executable(test_timd test_timd.c)
target_link_libraries(test_timd PRIVATE videocodex)
add_test(NAME test_timd COMMAND test_timd)

add_executable(test_sbt test_sbt.c)
target_link_libraries(test_sbt PRIVATE videocodex)
add_test(NAME test_sbt COMMAND test_sbt)

add_executable(test_isp test_isp.c)
target_link_libraries(test_isp PRIVATE videocodex)
add_test(NAME test_isp COMMAND test_isp)

add_executable(test_lmcs test_lmcs.c)
target_link_libraries(test_lmcs PRIVATE videocodex)
add_test(NAME test_lmcs COMMAND test_lmcs)

add_executable(test_ciip test_ciip.c)
target_link_libraries(test_ciip PRIVATE videocodex)
add_test(NAME test_ciip COMMAND test_ciip)

add_executable(test_bcw test_bcw.c)
target_link_libraries(test_bcw PRIVATE videocodex)
add_test(NAME test_bcw COMMAND test_bcw)

add_executable(test_nn_filter test_nn_filter.c)
target_link_libraries(test_nn_filter PRIVATE videocodex)
add_test(NAME test_nn_filter COMMAND test_nn_filter)

add_executable(test_nn_intra test_nn_intra.c)
target_link_libraries(test_nn_intra PRIVATE videocodex)
add_test(NAME test_nn_intra COMMAND test_nn_intra)

add_executable(test_nvrc test_nvrc.c)
target_link_libraries(test_nvrc PRIVATE videocodex)
add_test(NAME test_nvrc COMMAND test_nvrc)

add_executable(test_neural_wrap test_neural_wrap.c)
target_link_libraries(test_neural_wrap PRIVATE videocodex)
add_test(NAME test_neural_wrap COMMAND test_neural_wrap)

add_executable(test_diffusion test_diffusion.c)
target_link_libraries(test_diffusion PRIVATE videocodex)
add_test(NAME test_diffusion COMMAND test_diffusion)

add_executable(test_pipeline_features test_pipeline_features.c)
target_link_libraries(test_pipeline_features PRIVATE videocodex)
add_test(NAME test_pipeline_features COMMAND test_pipeline_features)

add_executable(test_benchmark test_benchmark.c)
target_link_libraries(test_benchmark PRIVATE videocodex)
add_test(NAME test_benchmark COMMAND test_benchmark)

add_executable(test_score test_score.c)
target_link_libraries(test_score PRIVATE videocodex)
add_test(NAME test_score COMMAND test_score)
