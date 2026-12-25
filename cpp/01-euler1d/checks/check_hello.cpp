/**
 * @file check_hello.cpp
 * @brief Checkpoint 0: verifies that the toolchain compiles and runs C++20.
 *
 * Prints the value of `__cplusplus` and returns exit code `0` if
 * `__cplusplus >= 202002L`, or `1` otherwise.
 */
#include <cstdio>

int main() {
    std::printf("__cplusplus = %ld\n", __cplusplus);
    return __cplusplus >= 202002L ? 0 : 1; // nonzero exit = checkpoint failed
}