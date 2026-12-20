add_executable(lumen_tests
  test_main.cpp
  test_tensor.cpp
  test_gguf.cpp
  test_ops.cpp
  test_gradients.cpp
  test_tokenizer.cpp
  test_serialize.cpp
  test_quantize.cpp
  test_train.cpp
  test_model.cpp
  test_kv_cache.cpp
  test_cognition.cpp
)
target_link_libraries(lumen_tests PRIVATE lumen)
target_include_directories(lumen_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME lumen_tests COMMAND lumen_tests)
