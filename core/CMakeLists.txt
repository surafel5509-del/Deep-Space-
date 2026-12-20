cmake_minimum_required(VERSION 3.16)
project(lumen_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Note: -ffast-math is intentionally NOT enabled. It would let the compiler
# reassociate the reductions used by layer norm and attention, and flush
# denormals, which makes finite-difference gradient checks unreliable.
add_compile_options(-Wall -Wextra -Wno-unused-parameter)
if(CMAKE_BUILD_TYPE STREQUAL "Release")
  add_compile_options(-O2)
endif()

add_library(lumen STATIC
  src/tensor.cpp
  src/ops.cpp
  src/parallel.cpp
  src/gguf.cpp
  src/llama.cpp
  src/layers.cpp
  src/optim.cpp
  src/tokenizer.cpp
  src/dataset.cpp
  src/serialize.cpp
  src/quantize.cpp
  src/trainer.cpp
  src/bench.cpp
  src/inference.cpp
  src/cognition.cpp
)
target_include_directories(lumen PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(lumen_cli tools/lumen_cli.cpp)
target_link_libraries(lumen_cli PRIVATE lumen)

option(LUMEN_BUILD_TESTS "Build the engine test suite" ON)
if(LUMEN_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
