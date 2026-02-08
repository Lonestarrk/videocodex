# Build System

## Toolchain (Windows)

- CMake: `"C:\Program Files\CMake\bin\cmake.exe"`
- GCC: `C:/ProgramData/mingw64/mingw64/bin/gcc.exe` (MinGW-w64, GCC 15.2)
- Make: `C:/ProgramData/mingw64/mingw64/bin/mingw32-make.exe`

## Build Commands

```bash
# Configure (first time)
"C:\Program Files\CMake\bin\cmake.exe" -B build -G "MinGW Makefiles" \
  -DCMAKE_C_COMPILER="C:/ProgramData/mingw64/mingw64/bin/gcc.exe" \
  -DCMAKE_BUILD_TYPE=Release

# Build
"C:/ProgramData/mingw64/mingw64/bin/mingw32-make.exe" -C "C:\Mashie\videocodex\build" -j4

# Run all tests
cd "C:\Mashie\videocodex\build" && "C:\Program Files\CMake\bin\ctest.exe" --output-on-failure -j4

# Run single test
C:/Mashie/videocodex/build/tests/test_score.exe
```

## Build Targets

- `libvideocodex.a` — static library (all encoder/decoder/filter code)
- `vcxenc` — encoder CLI (`src/cli/vcxenc.c`)
- `vcxdec` — decoder CLI (`src/cli/vcxdec.c`)
- `test_*` — 37 test executables (in `tests/`)

## Adding a New Source File

1. Add the `.c` file to the appropriate `src/` subdirectory
2. It gets picked up automatically via `file(GLOB ...)` in root `CMakeLists.txt`
3. Declare functions in `include/videocodex/vcx_internal.h`

## Adding a New Test

1. Create `tests/test_foo.c` with `int main(void)`
2. Add to `tests/CMakeLists.txt`:
   ```cmake
   add_executable(test_foo test_foo.c)
   target_link_libraries(test_foo PRIVATE videocodex)
   add_test(NAME test_foo COMMAND test_foo)
   ```

## Windows Gotchas

- Use forward slashes in MinGW paths: `C:/path/to/file` not `C:\path\to\file`
- Don't quote paths in `system()` calls — double quotes cause silent failures
- Test executables are in `build/tests/`, not `build/`
- CRLF warnings from git are harmless
