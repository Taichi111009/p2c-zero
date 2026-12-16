#pragma once

#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>

// Single-evaluation runtime check that NEVER compiles away under -DNDEBUG.
#define P2C_CHECK(cond)                                                          \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n",                   \
                         __FILE__, __LINE__, #cond);                             \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

inline std::string p2c_test_tmp_path(const char* name) {
    return "/tmp/p2c_t" + std::to_string(static_cast<long>(::getpid())) + "_" + name;
}
