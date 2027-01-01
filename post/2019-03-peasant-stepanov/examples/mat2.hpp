#pragma once

/**
 * @file mat2.hpp
 * @brief 2x2 matrices - compute Fibonacci in O(log n)
 *
 * The insight: [F(n+1)]   [1 1]^n   [1]
 *              [F(n)  ] = [1 0]   × [0]
 *
 * So power(mat2{1,1,1,0}, n) gives Fibonacci instantly!
 * This generalizes to ANY linear recurrence.
 */

#include <cstdint>

namespace peasant::examples {

struct mat2 {
    int64_t a, b, c, d;  // [[a,b],[c,d]]

    constexpr bool operator==(mat2 const&) const = default;

    // Matrix multiplication
    constexpr mat2 operator*(mat2 const& m) const {
        return {
            a * m.a + b * m.c,  a * m.b + b * m.d,
            c * m.a + d * m.c,  c * m.b + d * m.d
        };
    }
};

// What power() needs besides operator*
constexpr mat2 one(mat2)  { return {1, 0, 0, 1}; }  // Identity matrix

// The Fibonacci matrix
constexpr mat2 fib_matrix{1, 1, 1, 0};

// Extract F(n) from the result of power(fib_matrix, n)
constexpr int64_t fib_from_matrix(mat2 const& m) { return m.b; }

} // namespace peasant::examples
