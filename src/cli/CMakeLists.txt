add_executable(vcxenc vcxenc.c)
target_link_libraries(vcxenc PRIVATE videocodex)

add_executable(vcxdec vcxdec.c)
target_link_libraries(vcxdec PRIVATE videocodex)
