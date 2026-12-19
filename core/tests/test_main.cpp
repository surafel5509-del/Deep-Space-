// PROJECT LUMEN AI — core/tests/test_main.cpp
#include <cstdio>
#include "test_framework.h"

int main(int argc, char** argv) {
  const char* filter = argc > 1 ? argv[1] : "";
  std::printf("LUMEN engine test suite\n\n");
  return testfw::run_all(filter);
}
