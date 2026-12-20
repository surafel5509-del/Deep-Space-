# PROJECT LUMEN AI — Android native build.
# Compiles the same engine sources the desktop CLI uses (no forked maths) and
# links them into liblumen.so behind the JNI bridge.
cmake_minimum_required(VERSION 3.18)
project(lumen LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
# Link libc++ statically into liblumen.so. With the default on some NDK/AGP
# combinations the C++ runtime is resolved to libc++_shared.so, which is then
# missing from the APK: System.loadLibrary fails at the first native call and
# the app dies with no message. Static linkage removes that whole failure mode.
set(ANDROID_STL c++_static)
set(ENGINE ${CMAKE_CURRENT_SOURCE_DIR}/../../../../../core)

add_library(lumen SHARED
  lumen_jni.cpp
  ${ENGINE}/src/tensor.cpp
  ${ENGINE}/src/ops.cpp
  ${ENGINE}/src/layers.cpp
  ${ENGINE}/src/optim.cpp
  ${ENGINE}/src/tokenizer.cpp
  ${ENGINE}/src/dataset.cpp
  ${ENGINE}/src/serialize.cpp
  ${ENGINE}/src/quantize.cpp
  ${ENGINE}/src/trainer.cpp
  ${ENGINE}/src/bench.cpp
  ${ENGINE}/src/inference.cpp
  ${ENGINE}/src/cognition.cpp
  ${ENGINE}/src/parallel.cpp
  ${ENGINE}/src/gguf.cpp
  ${ENGINE}/src/llama.cpp
)

target_include_directories(lumen PRIVATE ${ENGINE}/include)

# -O2 rather than -O3: on ARM the extra unrolling buys <5% and costs build time
# and code size; -ffast-math stays off because it breaks the gradient checks.
target_compile_options(lumen PRIVATE -O2 -fno-finite-math-only -Wall)
target_link_libraries(lumen PRIVATE android log)
