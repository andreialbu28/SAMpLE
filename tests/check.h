#ifndef SAMPLE_TESTS_CHECK_H
#define SAMPLE_TESTS_CHECK_H
// Minimal assertion helpers (no test framework dependency).
#include <cmath>
#include <cstdlib>
#include <iostream>

static int g_failures = 0;
#define CHECK(cond) do { if (!(cond)) { ++g_failures; \
    std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK failed: " #cond "\n"; } } while (0)
#define CHECK_NEAR(a, b, tol) do { const double _a = (a), _b = (b); \
    if (!(std::abs(_a - _b) <= (tol))) { ++g_failures; std::cerr << __FILE__ << ":" << __LINE__ \
    << ": CHECK_NEAR failed: " #a " = " << _a << ", " #b " = " << _b << "\n"; } } while (0)
#define CHECK_THROWS(stmt) do { bool _t = false; try { stmt; } catch (...) { _t = true; } \
    if (!_t) { ++g_failures; std::cerr << __FILE__ << ":" << __LINE__ << ": expected exception: " #stmt "\n"; } } while (0)
#define TEST_RESULT() (g_failures == 0 ? (std::cout << "all checks passed\n", 0) \
    : (std::cerr << g_failures << " check(s) failed\n", 1))
#endif
