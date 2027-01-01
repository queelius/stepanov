#pragma once

/**
 * @file tropical.hpp
 * @brief Tropical semiring - shortest paths via matrix power!
 *
 * In the tropical semiring:
 *   "addition" is min (or max)
 *   "multiplication" is +
 *
 * Mind-blowing fact: If A is an adjacency matrix with edge weights,
 * then A^n in tropical semiring gives n-hop shortest paths!
 *
 * power(A, n) computes shortest paths using at most n edges.
 * power(A, V-1) gives all-pairs shortest paths (Bellman-Ford via algebra).
 */

#include <cstddef>
#include <limits>
#include <algorithm>

namespace peasant::examples {

// A tropical number: "infinity" represents "no path"
struct tropical {
    double v;

    static constexpr double inf = std::numeric_limits<double>::infinity();

    constexpr tropical() : v(inf) {}
    constexpr tropical(double x) : v(x) {}

    constexpr bool operator==(tropical const&) const = default;

    // Tropical "addition" is min
    constexpr tropical operator+(tropical o) const {
        return tropical{std::min(v, o.v)};
    }

    // Tropical "multiplication" is +
    constexpr tropical operator*(tropical o) const {
        return tropical{v + o.v};
    }
};

// The two identities
constexpr tropical zero(tropical) { return tropical{tropical::inf}; }  // min identity
constexpr tropical one(tropical)  { return tropical{0.0}; }            // + identity

// A simple NxN tropical matrix for shortest paths
template<size_t N>
struct trop_matrix {
    tropical data[N][N];

    constexpr bool operator==(trop_matrix const&) const = default;

    // Tropical matrix multiplication: (A*B)[i][j] = min_k(A[i][k] + B[k][j])
    constexpr trop_matrix operator*(trop_matrix const& o) const {
        trop_matrix result;
        for (size_t i = 0; i < N; ++i) {
            for (size_t j = 0; j < N; ++j) {
                tropical sum = zero(tropical{});
                for (size_t k = 0; k < N; ++k) {
                    sum = sum + (data[i][k] * o.data[k][j]);
                }
                result.data[i][j] = sum;
            }
        }
        return result;
    }
};

// Identity tropical matrix
template<size_t N>
constexpr trop_matrix<N> trop_identity() {
    trop_matrix<N> result;
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            result.data[i][j] = (i == j) ? tropical{0} : tropical{};
        }
    }
    return result;
}

// What power() needs besides operator*
template<size_t N> constexpr trop_matrix<N> one(trop_matrix<N>)  { return trop_identity<N>(); }

} // namespace peasant::examples
