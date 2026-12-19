// PROJECT LUMEN AI — core/tests/test_framework.h
// ~120 lines instead of a dependency: the test binary must build offline on
// a phone with no package manager, and gtest is far larger than the code it
// would be testing.
#pragma once

#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace testfw {

struct TestCase {
  std::string name;
  std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
  static std::vector<TestCase> r;
  return r;
}
inline int& failures() {
  static int f = 0;
  return f;
}
inline int& checks() {
  static int c = 0;
  return c;
}
inline std::string& current() {
  static std::string s;
  return s;
}

struct Registrar {
  Registrar(const std::string& name, std::function<void()> fn) {
    registry().push_back({name, std::move(fn)});
  }
};

inline void report(bool ok, const char* expr, const char* file, int line, const std::string& extra) {
  ++checks();
  if (!ok) {
    ++failures();
    std::printf("    FAIL %s:%d  %s%s\n", file, line, expr, extra.empty() ? "" : ("  " + extra).c_str());
  }
}

inline int run_all(const char* filter) {
  int ran = 0;
  for (const TestCase& t : registry()) {
    if (filter && *filter && t.name.find(filter) == std::string::npos) continue;
    current() = t.name;
    const int before = failures();
    std::printf("[ RUN  ] %s\n", t.name.c_str());
    try {
      t.fn();
    } catch (const std::exception& e) {
      ++failures();
      std::printf("    FAIL uncaught exception: %s\n", e.what());
    }
    std::printf("[ %s ] %s\n", failures() == before ? " OK " : "FAIL", t.name.c_str());
    ++ran;
  }
  std::printf("\n%d tests | %d checks | %d failures\n", ran, checks(), failures());
  return failures() == 0 ? 0 : 1;
}

}  // namespace testfw

#define TEST(name)                                                    \
  static void name();                                                 \
  static ::testfw::Registrar registrar_##name(#name, name);           \
  static void name()

#define CHECK(cond) ::testfw::report((cond), #cond, __FILE__, __LINE__, "")
#define CHECK_MSG(cond, msg) ::testfw::report((cond), #cond, __FILE__, __LINE__, (msg))
#define CHECK_NEAR(a, b, tol)                                                              \
  ::testfw::report(std::fabs((a) - (b)) <= (tol), #a " ~= " #b, __FILE__, __LINE__,         \
                   std::string("got ") + std::to_string((double)(a)) + " vs " +            \
                       std::to_string((double)(b)) + " tol " + std::to_string((double)(tol)))
