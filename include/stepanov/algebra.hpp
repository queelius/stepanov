#pragma once

/**
 * @file algebra.hpp
 * @brief What polynomial, dual and integrate ask of their number type
 *
 * These concepts check that the operations exist. The laws (associativity,
 * distributivity and so on) are promises made by the type.
 */

#include <concepts>

namespace stepanov {

/// +, - and *, with 0 and 1. Integers and polynomials are rings.
template<typename T>
concept ring = std::equality_comparable<T> && requires(T a, T b) {
    T(0);
    T(1);
    { a + b } -> std::convertible_to<T>;
    { a - b } -> std::convertible_to<T>;
    { -a } -> std::convertible_to<T>;
    { a * b } -> std::convertible_to<T>;
};

/// A ring with division. Rationals and mod_int<p> for a prime p are fields.
template<typename T>
concept field = ring<T> && requires(T a, T b) {
    { a / b } -> std::convertible_to<T>;
};

/// A field with an order, such as double, rat<int> or dual<double>.
template<typename T>
concept ordered_field = field<T> && std::totally_ordered<T>;

} // namespace stepanov
