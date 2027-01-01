#pragma once

/**
 * @file rational.hpp
 * @brief Exact Rational Arithmetic
 *
 * A minimal implementation of rational numbers (fractions) that maintains
 * exact precision. Unlike floating-point, rationals never lose precision
 * through representation—1/3 stays exactly 1/3.
 *
 * Key design decisions:
 * - Always reduced to lowest terms (coprime numerator/denominator)
 * - Denominator always positive (sign carried by numerator)
 * - Zero uniquely represented as 0/1
 * - Common factors are divided out before multiplying, to keep numbers small
 * - If a result, or a step on the way to it, does not fit in T, the
 *   operation throws std::overflow_error
 *
 * The reduction uses Euclid's GCD algorithm.
 */

#include <concepts>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <iostream>
#include <utility>

namespace stepanov {

template<std::signed_integral T>
class rat {
    T num_;  // numerator (carries sign)
    T den_;  // denominator (always positive)

    // Arithmetic that throws where T would overflow
    static constexpr T add(T a, T b) {
        if (__builtin_add_overflow(a, b, &a)) throw std::overflow_error("rat: overflow");
        return a;
    }
    static constexpr T mul(T a, T b) {
        if (__builtin_mul_overflow(a, b, &a)) throw std::overflow_error("rat: overflow");
        return a;
    }

    // Euclid's algorithm, for b > 0. The result is positive.
    static constexpr T gcd(T a, T b) {
        while (b != 0) a = std::exchange(b, static_cast<T>(a % b));
        return a < 0 ? static_cast<T>(-a) : a;
    }

public:
    // Constructors
    constexpr rat() : num_(0), den_(1) {}
    constexpr rat(T n) : num_(n), den_(1) {}
    constexpr rat(T n, T d) {
        if (d == 0) throw std::domain_error("Division by zero");
        if (d < 0) { n = mul(n, -1); d = mul(d, -1); }
        T g = gcd(n, d);
        num_ = n / g;
        den_ = d / g;
    }

    // Accessors
    constexpr T numerator() const { return num_; }
    constexpr T denominator() const { return den_; }

    // Predicates
    constexpr bool is_zero() const { return num_ == 0; }
    constexpr bool is_integer() const { return den_ == 1; }
    constexpr bool is_positive() const { return num_ > 0; }
    constexpr bool is_negative() const { return num_ < 0; }

    // Conversion
    explicit constexpr operator double() const {
        return static_cast<double>(num_) / static_cast<double>(den_);
    }

    // Arithmetic operators
    constexpr rat operator-() const { return rat(mul(num_, -1), den_); }

    constexpr rat operator+(rat const& rhs) const {
        T g = gcd(den_, rhs.den_);
        T n = add(mul(num_, rhs.den_ / g), mul(rhs.num_, den_ / g));
        T h = gcd(n, g);  // the only factor that n can share with the denominator
        return rat(n / h, mul(den_ / g, rhs.den_ / h));
    }

    constexpr rat operator-(rat const& rhs) const { return *this + -rhs; }

    constexpr rat operator*(rat const& rhs) const {
        T g = gcd(num_, rhs.den_), h = gcd(rhs.num_, den_);
        return rat(mul(num_ / g, rhs.num_ / h), mul(den_ / h, rhs.den_ / g));
    }

    constexpr rat operator/(rat const& rhs) const { return *this * rhs.reciprocal(); }

    // Compound assignment
    constexpr rat& operator+=(rat const& rhs) { return *this = *this + rhs; }
    constexpr rat& operator-=(rat const& rhs) { return *this = *this - rhs; }
    constexpr rat& operator*=(rat const& rhs) { return *this = *this * rhs; }
    constexpr rat& operator/=(rat const& rhs) { return *this = *this / rhs; }

    // Comparison (exact, no floating-point!)
    constexpr bool operator==(rat const& rhs) const {
        return num_ == rhs.num_ && den_ == rhs.den_;
    }

    constexpr auto operator<=>(rat const& rhs) const {
        // a/b <=> c/d  iff  a*d <=> c*b (when b,d > 0)
        return static_cast<__int128>(num_) * rhs.den_ <=> static_cast<__int128>(rhs.num_) * den_;
    }

    // Reciprocal
    constexpr rat reciprocal() const {
        if (num_ == 0)
            throw std::domain_error("Reciprocal of zero");
        return rat(den_, num_);
    }

    // Mediant: (a/b) ⊕ (c/d) = (a+c)/(b+d)
    // Important in Stern-Brocot tree and Farey sequences
    friend constexpr rat mediant(rat const& lhs, rat const& rhs) {
        return rat(add(lhs.num_, rhs.num_), add(lhs.den_, rhs.den_));
    }
};

// Stream output
template<std::signed_integral T>
std::ostream& operator<<(std::ostream& os, rat<T> const& r) {
    os << r.numerator();
    if (r.denominator() != 1)
        os << "/" << r.denominator();
    return os;
}

// Absolute value
template<std::signed_integral T>
constexpr rat<T> abs(rat<T> const& r) {
    return r.is_negative() ? -r : r;
}

/// Lets power() from power.hpp raise a rational to a whole power.
template<std::signed_integral T>
constexpr rat<T> one(rat<T> const&) { return rat<T>(1); }

// Common type aliases
using rational = rat<int>;
using rational64 = rat<int64_t>;

} // namespace stepanov
