cmake_minimum_required(VERSION 3.20)
project(videocodex
    VERSION 0.1.0
    LANGUAGES C
    DESCRIPTION "VideoCodex - Next-generation video codec"
)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Build options
option(VCX_BUILD_ENCODER "Build the encoder" ON)
option(VCX_BUILD_DECODER "Build the decoder" ON)
option(VCX_BUILD_CLI "Build command-line tools" ON)
option(VCX_BUILD_TESTS "Build tests" ON)
option(VCX_ENABLE_ASM "Enable assembly optimizations" ON)

# Detect architecture
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(VCX_ARCH_X86_64 ON)
    add_compile_definitions(VCX_ARCH_X86_64)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|ARM64")
    set(VCX_ARCH_ARM64 ON)
    add_compile_definitions(VCX_ARCH_ARM64)
endif()

# Compiler flags
if(MSVC)
    add_compile_options(/W4 /O2)
else()
    add_compile_options(-Wall -Wextra -O3 -march=native)
endif()

# Core codec library
add_subdirectory(src)

# CLI tools
if(VCX_BUILD_CLI)
    add_subdirectory(src/cli)
endif()

# Tests
if(VCX_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
