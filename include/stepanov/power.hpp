#pragma once

/**
 * @file power.hpp
 * @brief x^n in O(log n) multiplications, for anything you can multiply
 *
 * The Russian peasant algorithm: square x, halve n, and keep the squares
 * that n needs. It only regroups the product x * x * ... * x, so all it asks
 * is that * is associative and has an identity. Numbers, matrices, strings,
 * permutations and rotations all qualify.
 *
 * To use your own type, give it operator* and a function one(x), in the same
 * namespace as the type, that returns the identity:
 *
 *     struct mat2 { ... mat2 operator*(mat2 const&) const; };
 *     mat2 one(mat2 const&) { return {1, 0, 0, 1}; }
 *
 * one() receives a value because some identities depend on it, such as the
 * size of a matrix or a modulus chosen at run time.
 *
 * Reference: "From Mathematics to Generic Programming" by Stepanov & Rose
 */

#include <concepts>
#include <stdexcept>
#include <type_traits>

namespace stepanov {

/// The identity of multiplication for built-in numbers.
template<typename T>
    requires std::is_arithmetic_v<T>
constexpr T one(T) { return T{1}; }

/// A type with an associative * and its identity. The compiler checks that
/// both exist. That * is associative is a promise made by the type.
template<typename T>
concept monoid = std::copyable<T> && requires(T const& a) {
    { a * a } -> std::convertible_to<T>;
    { one(a) } -> std::convertible_to<T>;
};

/// x * x * ... * x, n times. power(x, 0) is one(x).
/// Throws std::invalid_argument if n is negative.
template<monoid T, std::integral N>
constexpr T power(T x, N n) {
    if (n < 0) throw std::invalid_argument("power: negative exponent");
    T result = one(x);
    for (; n > 0; n /= 2) {
        if (n % 2 != 0) result = result * x;
        if (n > 1) x = x * x;  // the square after the last bit is never needed
    }
    return result;
}

} // namespace stepanov
