#pragma once

#include <chrono>
#include <utility>

namespace Profiling {

    /**
     * @brief Zero-overhead helper to measure execution time of a callable in milliseconds.
     * Inlined by the compiler at -O2/-O3 with identical performance to manual now() calls.
     *
     * @tparam Func Any callable object (lambda, function pointer, functor)
     * @param func The block of code to measure
     * @return double Elapsed time in milliseconds
     */
    template <typename Func>
    inline double measureMs(Func&& func) {
        auto start = std::chrono::high_resolution_clock::now();
        std::forward<Func>(func)();
        auto end = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(end - start).count();
    }

} // namespace Profiling
