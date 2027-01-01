#pragma once

/**
 * @file dual.hpp
 * @brief Derivatives by arithmetic on dual numbers (forward mode)
 *
 * Usage:
 * @code
 * #include <stepanov/dual.hpp>
 *
 * // Compute f(x) = x^2 and its derivative at x = 3
 * auto x = stepanov::dual<double>::variable(3.0);
 * auto y = x * x;
 * // y.value() == 9.0, y.derivative() == 6.0
 *
 * // Or use the convenience function
 * auto [value, deriv] = stepanov::differentiate([](auto x) { return x*x; }, 3.0);
 * @endcode
 *
 * For higher-order derivatives:
 * @code
 * // Second derivative using dual2
 * auto result = stepanov::differentiate2([](auto x) { return sin(x); }, 1.0);
 * // result.value, result.first, result.second
 *
 * // Arbitrary order using jets
 * auto derivs = stepanov::derivatives<5>([](auto x) { return exp(x); }, 1.0);
 * // derivs[0] = e, derivs[1] = e, ..., derivs[5] = e
 * @endcode
 */

#include "algebra.hpp"
#include "power.hpp"

#include <array>
#include <cmath>
#include <functional>
#include <utility>
#include <vector>

namespace stepanov {

/**
 * Forward-mode automatic differentiation via dual numbers
 *
 * THIS MODULE TEACHES: Dual numbers (a + b*epsilon where epsilon^2 = 0) give us
 * automatic differentiation through operator overloading. Compute f(x) and f'(x)
 * simultaneously with no symbolic manipulation.
 *
 * Key insight: If we define arithmetic on dual numbers correctly,
 * computing f(dual(x, 1)) yields dual(f(x), f'(x)). The derivative
 * emerges from the algebra.
 *
 * C++ advantage: Zero runtime overhead - the dual number operations
 * inline completely, compiling to the same code as hand-written derivatives.
 */

/**
 * Dual number: represents a value and its derivative simultaneously.
 *
 * A dual number x + epsilon*y where epsilon^2 = 0.
 * When we evaluate f(a + epsilon) we get f(a) + epsilon*f'(a).
 *
 * @tparam T The underlying numeric type (must satisfy field concept)
 */
template<typename T>
    requires field<T>
class dual {
private:
    T value_;       // Function value
    T derivative_;  // Derivative value

public:
    using value_type = T;

    // Constructors
    constexpr dual() : value_(T(0)), derivative_(T(0)) {}

    constexpr explicit dual(T val, T deriv = T(0))
        : value_(val), derivative_(deriv) {}

    /**
     * Create a variable for differentiation (derivative = 1).
     * Use this for the variable you're differentiating with respect to.
     */
    static constexpr dual variable(T val, T seed = T(1)) {
        return dual(val, seed);
    }

    /**
     * Create a constant (derivative = 0).
     * Use this for parameters that don't vary.
     */
    static constexpr dual constant(T val) {
        return dual(val, T(0));
    }

    // Accessors
    constexpr T value() const { return value_; }
    constexpr T derivative() const { return derivative_; }

    // Arithmetic operations implementing the chain rule

    constexpr dual operator-() const {
        return dual(-value_, -derivative_);
    }

    constexpr dual operator+(const dual& other) const {
        return dual(value_ + other.value_, derivative_ + other.derivative_);
    }

    constexpr dual operator-(const dual& other) const {
        return dual(value_ - other.value_, derivative_ - other.derivative_);
    }

    constexpr dual operator*(const dual& other) const {
        // Product rule: (fg)' = f'g + fg'
        return dual(value_ * other.value_,
                   derivative_ * other.value_ + value_ * other.derivative_);
    }

    constexpr dual operator/(const dual& other) const {
        // Quotient rule: (f/g)' = (f'g - fg')/g^2
        T g_squared = other.value_ * other.value_;
        return dual(value_ / other.value_,
                   (derivative_ * other.value_ - value_ * other.derivative_) / g_squared);
    }

    // Compound assignments
    constexpr dual& operator+=(const dual& other) {
        value_ += other.value_;
        derivative_ += other.derivative_;
        return *this;
    }

    constexpr dual& operator-=(const dual& other) {
        value_ -= other.value_;
        derivative_ -= other.derivative_;
        return *this;
    }

    constexpr dual& operator*=(const dual& other) {
        derivative_ = derivative_ * other.value_ + value_ * other.derivative_;
        value_ *= other.value_;
        return *this;
    }

    constexpr dual& operator/=(const dual& other) {
        T g_squared = other.value_ * other.value_;
        derivative_ = (derivative_ * other.value_ - value_ * other.derivative_) / g_squared;
        value_ /= other.value_;
        return *this;
    }

    // Comparison (based on value only, derivative is tangent information)
    constexpr bool operator==(const dual& other) const {
        return value_ == other.value_;
    }

    constexpr bool operator!=(const dual& other) const {
        return value_ != other.value_;
    }

    constexpr bool operator<(const dual& other) const {
        return value_ < other.value_;
    }

    constexpr bool operator<=(const dual& other) const {
        return value_ <= other.value_;
    }

    constexpr bool operator>(const dual& other) const {
        return value_ > other.value_;
    }

    constexpr bool operator>=(const dual& other) const {
        return value_ >= other.value_;
    }

    // Mixed operations with scalars
    constexpr dual operator+(T scalar) const {
        return dual(value_ + scalar, derivative_);
    }

    constexpr dual operator-(T scalar) const {
        return dual(value_ - scalar, derivative_);
    }

    constexpr dual operator*(T scalar) const {
        return dual(value_ * scalar, derivative_ * scalar);
    }

    constexpr dual operator/(T scalar) const {
        return dual(value_ / scalar, derivative_ / scalar);
    }

    friend constexpr dual operator+(T scalar, const dual& d) {
        return d + scalar;
    }

    friend constexpr dual operator-(T scalar, const dual& d) {
        return dual(scalar - d.value_, -d.derivative_);
    }

    friend constexpr dual operator*(T scalar, const dual& d) {
        return d * scalar;
    }

    friend constexpr dual operator/(T scalar, const dual& d) {
        T d_squared = d.value_ * d.value_;
        return dual(scalar / d.value_, -scalar * d.derivative_ / d_squared);
    }
};

/// Lets power() from power.hpp raise a dual to a whole power.
template<typename T>
constexpr dual<T> one(const dual<T>&) { return dual<T>(T(1)); }

/**
 * Convenience function to compute f(x) and f'(x) in one call.
 *
 * @param f A function callable with dual<T>
 * @param x The point at which to evaluate
 * @return A pair (f(x), f'(x))
 */
template<typename F, typename T>
constexpr std::pair<T, T> differentiate(F&& f, T x) {
    auto result = f(dual<T>::variable(x));
    return {result.value(), result.derivative()};
}

/**
 * Mathematical functions for dual numbers
 *
 * Each function implements the chain rule automatically.
 * For f(g(x)), we have f(g(x))' = f'(g(x)) * g'(x).
 * The derivative part of the input carries g'(x), and we multiply
 * by f'(g(x)) to get the final derivative.
 *
 * ADL (Argument-Dependent Lookup) is used to support nested dual numbers.
 * This allows dual<dual<T>> to work correctly for second derivatives.
 */

/// True if x is exactly 0 and, when x is itself a dual, is 0 in every derivative.
template<typename T>
constexpr bool is_zero(const T& x) { return x == T(0); }

template<typename T>
constexpr bool is_zero(const dual<T>& x) { return is_zero(x.value()) && is_zero(x.derivative()); }

/// a * b, or 0 if a is exactly 0. A constant has derivative 0 even where the
/// slope b is infinite or undefined, such as the slope of sqrt at 0.
template<typename T>
constexpr T chain(const T& a, const T& b) { return is_zero(a) ? a : a * b; }

// =============================================================================
// Basic functions
// =============================================================================

template<typename T>
constexpr dual<T> sqrt(const dual<T>& x) {
    using std::sqrt;
    T sqrt_val = sqrt(x.value());
    // d/dx sqrt(x) = 1/(2*sqrt(x))
    return dual<T>(sqrt_val, chain(x.derivative(), T(1) / (T(2) * sqrt_val)));
}

template<typename T>
constexpr dual<T> cbrt(const dual<T>& x) {
    using std::cbrt;
    T cbrt_val = cbrt(x.value());
    // d/dx cbrt(x) = 1/(3*cbrt(x)^2)
    return dual<T>(cbrt_val, chain(x.derivative(), T(1) / (T(3) * cbrt_val * cbrt_val)));
}

template<typename T>
constexpr dual<T> abs(const dual<T>& x) {
    if (x.value() > T(0)) {
        return x;
    } else if (x.value() < T(0)) {
        return -x;
    } else {
        // Non-differentiable at 0, return 0 derivative as convention
        return dual<T>(T(0), T(0));
    }
}

// =============================================================================
// Exponential and logarithmic functions
// =============================================================================

template<typename T>
constexpr dual<T> exp(const dual<T>& x) {
    using std::exp;
    T exp_val = exp(x.value());
    // d/dx exp(x) = exp(x)
    return dual<T>(exp_val, x.derivative() * exp_val);
}

template<typename T>
constexpr dual<T> exp2(const dual<T>& x) {
    using std::exp2;
    using std::log;
    T exp2_val = exp2(x.value());
    // d/dx 2^x = 2^x * ln(2)
    return dual<T>(exp2_val, x.derivative() * exp2_val * log(T(2)));
}

template<typename T>
constexpr dual<T> expm1(const dual<T>& x) {
    using std::expm1;
    using std::exp;
    // d/dx (exp(x) - 1) = exp(x)
    return dual<T>(expm1(x.value()), x.derivative() * exp(x.value()));
}

template<typename T>
constexpr dual<T> log(const dual<T>& x) {
    using std::log;
    // d/dx ln(x) = 1/x
    return dual<T>(log(x.value()), x.derivative() / x.value());
}

template<typename T>
constexpr dual<T> log2(const dual<T>& x) {
    using std::log;
    using std::log2;
    // d/dx log2(x) = 1/(x * ln(2))
    return dual<T>(log2(x.value()), x.derivative() / (x.value() * log(T(2))));
}

template<typename T>
constexpr dual<T> log10(const dual<T>& x) {
    using std::log;
    using std::log10;
    // d/dx log10(x) = 1/(x * ln(10))
    return dual<T>(log10(x.value()), x.derivative() / (x.value() * log(T(10))));
}

template<typename T>
constexpr dual<T> log1p(const dual<T>& x) {
    using std::log1p;
    // d/dx ln(1+x) = 1/(1+x)
    return dual<T>(log1p(x.value()), x.derivative() / (T(1) + x.value()));
}

// =============================================================================
// Trigonometric functions
// =============================================================================

template<typename T>
constexpr dual<T> sin(const dual<T>& x) {
    using std::sin;
    using std::cos;
    // d/dx sin(x) = cos(x)
    return dual<T>(sin(x.value()), x.derivative() * cos(x.value()));
}

template<typename T>
constexpr dual<T> cos(const dual<T>& x) {
    using std::sin;
    using std::cos;
    // d/dx cos(x) = -sin(x)
    return dual<T>(cos(x.value()), -x.derivative() * sin(x.value()));
}

template<typename T>
constexpr dual<T> tan(const dual<T>& x) {
    using std::tan;
    T tan_val = tan(x.value());
    T sec_squared = T(1) + tan_val * tan_val;  // sec^2(x) = 1 + tan^2(x)
    // d/dx tan(x) = sec^2(x)
    return dual<T>(tan_val, x.derivative() * sec_squared);
}

// =============================================================================
// Inverse trigonometric functions
// =============================================================================

template<typename T>
constexpr dual<T> asin(const dual<T>& x) {
    using std::asin;
    using std::sqrt;
    // d/dx asin(x) = 1/sqrt(1 - x^2)
    return dual<T>(asin(x.value()),
                  chain(x.derivative(), T(1) / sqrt(T(1) - x.value() * x.value())));
}

template<typename T>
constexpr dual<T> acos(const dual<T>& x) {
    using std::acos;
    using std::sqrt;
    // d/dx acos(x) = -1/sqrt(1 - x^2)
    return dual<T>(acos(x.value()),
                  chain(-x.derivative(), T(1) / sqrt(T(1) - x.value() * x.value())));
}

template<typename T>
constexpr dual<T> atan(const dual<T>& x) {
    using std::atan;
    // d/dx atan(x) = 1/(1 + x^2)
    return dual<T>(atan(x.value()),
                  x.derivative() / (T(1) + x.value() * x.value()));
}

template<typename T>
constexpr dual<T> atan2(const dual<T>& y, const dual<T>& x) {
    using std::atan2;
    T denom = x.value() * x.value() + y.value() * y.value();
    // d/dy atan2(y,x) = x/(x^2 + y^2)
    // d/dx atan2(y,x) = -y/(x^2 + y^2)
    return dual<T>(atan2(y.value(), x.value()),
                  (y.derivative() * x.value() - y.value() * x.derivative()) / denom);
}

// =============================================================================
// Hyperbolic functions
// =============================================================================

template<typename T>
constexpr dual<T> sinh(const dual<T>& x) {
    using std::sinh;
    using std::cosh;
    // d/dx sinh(x) = cosh(x)
    return dual<T>(sinh(x.value()), x.derivative() * cosh(x.value()));
}

template<typename T>
constexpr dual<T> cosh(const dual<T>& x) {
    using std::sinh;
    using std::cosh;
    // d/dx cosh(x) = sinh(x)
    return dual<T>(cosh(x.value()), x.derivative() * sinh(x.value()));
}

template<typename T>
constexpr dual<T> tanh(const dual<T>& x) {
    using std::tanh;
    T tanh_val = tanh(x.value());
    // d/dx tanh(x) = sech^2(x) = 1 - tanh^2(x)
    return dual<T>(tanh_val, x.derivative() * (T(1) - tanh_val * tanh_val));
}

// =============================================================================
// Inverse hyperbolic functions
// =============================================================================

template<typename T>
constexpr dual<T> asinh(const dual<T>& x) {
    using std::asinh;
    using std::sqrt;
    // d/dx asinh(x) = 1/sqrt(x^2 + 1)
    return dual<T>(asinh(x.value()),
                  x.derivative() / sqrt(x.value() * x.value() + T(1)));
}

template<typename T>
constexpr dual<T> acosh(const dual<T>& x) {
    using std::acosh;
    using std::sqrt;
    // d/dx acosh(x) = 1/sqrt(x^2 - 1)
    return dual<T>(acosh(x.value()),
                  chain(x.derivative(), T(1) / sqrt(x.value() * x.value() - T(1))));
}

template<typename T>
constexpr dual<T> atanh(const dual<T>& x) {
    using std::atanh;
    // d/dx atanh(x) = 1/(1 - x^2)
    return dual<T>(atanh(x.value()),
                  x.derivative() / (T(1) - x.value() * x.value()));
}

// =============================================================================
// Power functions
// =============================================================================

template<typename T>
constexpr dual<T> pow(const dual<T>& base, const dual<T>& exponent) {
    using std::pow;
    using std::log;
    // For f(x) = base^exponent where both are dual:
    // f' = base' * exponent * base^(exponent-1) + exponent' * f * ln(base)
    // A constant exponent has no second term, so the base may be negative.
    T val = pow(base.value(), exponent.value());
    T slope = chain(exponent.value(), pow(base.value(), exponent.value() - T(1)));
    return dual<T>(val, chain(base.derivative(), slope) +
                        chain(exponent.derivative(), chain(val, log(base.value()))));
}

template<typename T>
constexpr dual<T> pow(const dual<T>& base, T exponent) {
    using std::pow;
    // f(x) = x^n, f'(x) = n * x^(n-1)
    T val = pow(base.value(), exponent);
    return dual<T>(val, chain(base.derivative(), chain(exponent, pow(base.value(), exponent - T(1)))));
}

template<typename T>
constexpr dual<T> pow(T base, const dual<T>& exponent) {
    using std::pow;
    using std::log;
    // f(x) = a^x, f'(x) = a^x * ln(a)
    T val = pow(base, exponent.value());
    return dual<T>(val, chain(exponent.derivative(), chain(val, log(base))));
}

// =============================================================================
// Special functions
// =============================================================================

template<typename T>
constexpr dual<T> hypot(const dual<T>& x, const dual<T>& y) {
    using std::hypot;
    T h = hypot(x.value(), y.value());
    if (h == T(0)) {
        return dual<T>(T(0), T(0));
    }
    // d/dx hypot(x,y) = x/hypot(x,y)
    // d/dy hypot(x,y) = y/hypot(x,y)
    return dual<T>(h, (x.value() * x.derivative() + y.value() * y.derivative()) / h);
}

template<typename T>
constexpr dual<T> erf(const dual<T>& x) {
    using std::erf;
    using std::exp;
    // d/dx erf(x) = 2/sqrt(pi) * exp(-x^2)
    constexpr T two_over_sqrt_pi = T(1.1283791670955126);  // 2/sqrt(pi)
    return dual<T>(erf(x.value()),
                  x.derivative() * two_over_sqrt_pi * exp(-x.value() * x.value()));
}

template<typename T>
constexpr dual<T> erfc(const dual<T>& x) {
    using std::erfc;
    using std::exp;
    // d/dx erfc(x) = -2/sqrt(pi) * exp(-x^2)
    constexpr T two_over_sqrt_pi = T(1.1283791670955126);
    return dual<T>(erfc(x.value()),
                  -x.derivative() * two_over_sqrt_pi * exp(-x.value() * x.value()));
}

/**
 * Higher-order derivatives via nested dual numbers and Taylor jets
 *
 * Two approaches for computing higher derivatives:
 *
 * 1. Nested dual numbers: dual<dual<T>> gives second derivatives
 *    - Simple but requires careful initialization
 *    - Each nesting level doubles the computation
 *
 * 2. Taylor jets: jet<T, N> stores first N Taylor coefficients
 *    - More efficient for many derivatives
 *    - Natural for truncated power series
 */

// =============================================================================
// Nested dual numbers for second derivatives
// =============================================================================

/**
 * Type alias for second-order dual numbers.
 * dual2<T> computes f(x), f'(x), and f''(x) simultaneously.
 */
template<typename T>
using dual2 = dual<dual<T>>;

/**
 * Create a second-order dual variable for computing second derivatives.
 *
 * Initialization: To compute f''(x), we set up:
 *   outer.value = inner dual for f, f'
 *   outer.derivative = inner dual tracking how f' changes
 *
 * @param val The point at which to evaluate
 * @return A properly initialized dual2 for second-order differentiation
 */
template<typename T>
constexpr dual2<T> make_dual2_variable(T val) {
    // Inner dual: value = x, derivative = 1 (we're differentiating wrt x)
    // Outer dual: value = inner dual, derivative = (1, 0) (how inner.value changes)
    return dual2<T>(
        dual<T>(val, T(1)),   // inner: x + epsilon
        dual<T>(T(1), T(0))   // d/dx of (x + epsilon) = 1 + 0*epsilon
    );
}

/**
 * Container for extracted derivatives from dual2.
 */
template<typename T>
struct second_order_result {
    T value;      // f(x)
    T first;      // f'(x)
    T second;     // f''(x)

    constexpr second_order_result(const dual2<T>& d)
        : value(d.value().value())
        , first(d.value().derivative())
        , second(d.derivative().derivative()) {}
};

/**
 * Compute f(x), f'(x), f''(x) in one pass.
 */
template<typename F, typename T>
constexpr second_order_result<T> differentiate2(F&& f, T x) {
    return second_order_result<T>(f(make_dual2_variable(x)));
}

// =============================================================================
// Taylor jets for arbitrary-order derivatives
// =============================================================================

/**
 * Taylor jet: stores coefficients of the Taylor series truncated at order N.
 *
 * If f(a + h) = c0 + c1*h + c2*h^2/2! + ... + cN*h^N/N! + O(h^(N+1))
 * then jet stores [c0, c1, c2, ..., cN] = [f(a), f'(a), f''(a), ..., f^(N)(a)]
 *
 * Arithmetic propagates these coefficients using Leibniz rules.
 *
 * @tparam T The underlying numeric type
 * @tparam N The maximum derivative order (N+1 coefficients stored)
 */
template<typename T, std::size_t N>
    requires field<T>
class jet {
private:
    std::array<T, N + 1> coeffs_;  // coeffs_[k] = f^(k)(a) / k!

public:
    using value_type = T;
    static constexpr std::size_t order = N;

    // Constructors
    constexpr jet() : coeffs_{} {
        coeffs_.fill(T(0));
    }

    constexpr explicit jet(T val) : coeffs_{} {
        coeffs_.fill(T(0));
        coeffs_[0] = val;
    }

    constexpr jet(std::initializer_list<T> init) : coeffs_{} {
        coeffs_.fill(T(0));
        std::size_t i = 0;
        for (auto it = init.begin(); it != init.end() && i <= N; ++it, ++i) {
            coeffs_[i] = *it;
        }
    }

    /**
     * Create a jet representing the variable x at point a.
     * The Taylor series of x around a is: a + h
     * So coefficients are [a, 1, 0, 0, ...]
     */
    static constexpr jet variable(T a) {
        jet j;
        j.coeffs_[0] = a;
        if constexpr (N >= 1) {
            j.coeffs_[1] = T(1);
        }
        return j;
    }

    /**
     * Create a jet representing a constant.
     * The Taylor series of c is just [c, 0, 0, ...]
     */
    static constexpr jet constant(T c) {
        jet j;
        j.coeffs_[0] = c;
        return j;
    }

    // Accessors
    constexpr T operator[](std::size_t k) const {
        return k <= N ? coeffs_[k] : T(0);
    }

    constexpr T& operator[](std::size_t k) {
        return coeffs_[k];
    }

    constexpr T value() const { return coeffs_[0]; }

    /**
     * Get the k-th derivative at the expansion point.
     * Note: coeffs_[k] stores f^(k)/k!, so we multiply by k!
     */
    constexpr T derivative(std::size_t k = 1) const {
        if (k > N) return T(0);
        T factorial = T(1);
        for (std::size_t i = 2; i <= k; ++i) {
            factorial *= T(i);
        }
        return coeffs_[k] * factorial;
    }

    // Arithmetic operations
    constexpr jet operator-() const {
        jet result;
        for (std::size_t i = 0; i <= N; ++i) {
            result.coeffs_[i] = -coeffs_[i];
        }
        return result;
    }

    constexpr jet operator+(const jet& other) const {
        jet result;
        for (std::size_t i = 0; i <= N; ++i) {
            result.coeffs_[i] = coeffs_[i] + other.coeffs_[i];
        }
        return result;
    }

    constexpr jet operator-(const jet& other) const {
        jet result;
        for (std::size_t i = 0; i <= N; ++i) {
            result.coeffs_[i] = coeffs_[i] - other.coeffs_[i];
        }
        return result;
    }

    constexpr jet operator*(const jet& other) const {
        // (f*g)^(n) = sum_{k=0}^{n} C(n,k) f^(k) g^(n-k)
        // But we store f^(k)/k!, so:
        // (fg)[n] = sum_{k=0}^{n} f[k] * g[n-k]
        jet result;
        for (std::size_t n = 0; n <= N; ++n) {
            T sum = T(0);
            for (std::size_t k = 0; k <= n; ++k) {
                sum += coeffs_[k] * other.coeffs_[n - k];
            }
            result.coeffs_[n] = sum;
        }
        return result;
    }

    constexpr jet operator/(const jet& other) const {
        // If h = f/g, then f = g*h
        // h[n] = (f[n] - sum_{k=0}^{n-1} g[n-k]*h[k]) / g[0]
        jet result;
        for (std::size_t n = 0; n <= N; ++n) {
            T sum = coeffs_[n];
            for (std::size_t k = 0; k < n; ++k) {
                sum -= other.coeffs_[n - k] * result.coeffs_[k];
            }
            result.coeffs_[n] = sum / other.coeffs_[0];
        }
        return result;
    }

    // Scalar operations
    constexpr jet operator+(T scalar) const {
        jet result = *this;
        result.coeffs_[0] += scalar;
        return result;
    }

    constexpr jet operator-(T scalar) const {
        jet result = *this;
        result.coeffs_[0] -= scalar;
        return result;
    }

    constexpr jet operator*(T scalar) const {
        jet result;
        for (std::size_t i = 0; i <= N; ++i) {
            result.coeffs_[i] = coeffs_[i] * scalar;
        }
        return result;
    }

    constexpr jet operator/(T scalar) const {
        jet result;
        for (std::size_t i = 0; i <= N; ++i) {
            result.coeffs_[i] = coeffs_[i] / scalar;
        }
        return result;
    }

    friend constexpr jet operator+(T scalar, const jet& j) { return j + scalar; }
    friend constexpr jet operator-(T scalar, const jet& j) { return jet(scalar) - j; }
    friend constexpr jet operator*(T scalar, const jet& j) { return j * scalar; }
    friend constexpr jet operator/(T scalar, const jet& j) { return jet(scalar) / j; }

    // Comparison
    constexpr bool operator==(const jet& other) const {
        return coeffs_[0] == other.coeffs_[0];
    }

    constexpr bool operator!=(const jet& other) const {
        return coeffs_[0] != other.coeffs_[0];
    }
};

/// Lets power() from power.hpp raise a jet to a whole power.
template<typename T, std::size_t N>
constexpr jet<T, N> one(const jet<T, N>&) { return jet<T, N>(T(1)); }

// =============================================================================
// Mathematical functions for jets
// =============================================================================

template<typename T, std::size_t N>
jet<T, N> exp(const jet<T, N>& x) {
    // exp(f)[n] = sum_{k=0}^{n-1} (n-k)/n * f[n-k] * exp(f)[k]
    // with exp(f)[0] = exp(f[0])
    jet<T, N> result;
    result[0] = std::exp(x[0]);
    for (std::size_t n = 1; n <= N; ++n) {
        T sum = T(0);
        for (std::size_t k = 0; k < n; ++k) {
            sum += T(n - k) * x[n - k] * result[k];
        }
        result[n] = sum / T(n);
    }
    return result;
}

template<typename T, std::size_t N>
jet<T, N> log(const jet<T, N>& x) {
    // log(f)[n] = (f[n] - sum_{k=1}^{n-1} k/n * log(f)[k] * f[n-k]) / f[0]
    jet<T, N> result;
    result[0] = std::log(x[0]);
    for (std::size_t n = 1; n <= N; ++n) {
        T sum = x[n];
        for (std::size_t k = 1; k < n; ++k) {
            sum -= T(k) / T(n) * result[k] * x[n - k];
        }
        result[n] = sum / x[0];
    }
    return result;
}

template<typename T, std::size_t N>
jet<T, N> sqrt(const jet<T, N>& x) {
    // If g = sqrt(f), then g² = f
    // (g*g)[n] = sum_{k=0}^n g[k]*g[n-k] = f[n]
    // 2*g[0]*g[n] + sum_{k=1}^{n-1} g[k]*g[n-k] = f[n]
    // g[n] = (f[n] - sum_{k=1}^{n-1} g[k]*g[n-k]) / (2*g[0])
    jet<T, N> result;
    result[0] = std::sqrt(x[0]);
    for (std::size_t n = 1; n <= N; ++n) {
        T sum = x[n];
        for (std::size_t k = 1; k < n; ++k) {
            sum -= result[k] * result[n - k];
        }
        result[n] = sum / (T(2) * result[0]);
    }
    return result;
}

template<typename T, std::size_t N>
jet<T, N> sin(const jet<T, N>& x);

template<typename T, std::size_t N>
jet<T, N> cos(const jet<T, N>& x);

template<typename T, std::size_t N>
jet<T, N> sin(const jet<T, N>& x) {
    // sin(f)[n] = sum_{k=0}^{n-1} (n-k)/n * f[n-k] * cos(f)[k]
    auto c = cos(x);
    jet<T, N> result;
    result[0] = std::sin(x[0]);
    for (std::size_t n = 1; n <= N; ++n) {
        T sum = T(0);
        for (std::size_t k = 0; k < n; ++k) {
            sum += T(n - k) * x[n - k] * c[k];
        }
        result[n] = sum / T(n);
    }
    return result;
}

template<typename T, std::size_t N>
jet<T, N> cos(const jet<T, N>& x) {
    // cos(f)[n] = -sum_{k=0}^{n-1} (n-k)/n * f[n-k] * sin(f)[k]
    jet<T, N> result;
    result[0] = std::cos(x[0]);

    // Pre-compute sin values iteratively
    jet<T, N> s;
    s[0] = std::sin(x[0]);

    for (std::size_t n = 1; n <= N; ++n) {
        // Update sin[n] using cos values computed so far
        T sin_sum = T(0);
        for (std::size_t k = 0; k < n; ++k) {
            sin_sum += T(n - k) * x[n - k] * result[k];
        }
        s[n] = sin_sum / T(n);

        // Compute cos[n] using sin values
        T cos_sum = T(0);
        for (std::size_t k = 0; k < n; ++k) {
            cos_sum += T(n - k) * x[n - k] * s[k];
        }
        result[n] = -cos_sum / T(n);
    }
    return result;
}

template<typename T, std::size_t N>
jet<T, N> pow(const jet<T, N>& base, T exponent) {
    // Whole powers by multiplication, which also works for f <= 0
    if (std::trunc(exponent) == exponent && std::abs(exponent) < T(1e9)) {
        auto p = power(base, static_cast<long>(std::abs(exponent)));
        return exponent < T(0) ? T(1) / p : p;
    }
    // f^a = exp(a * log(f))
    return exp(exponent * log(base));
}

/**
 * Compute derivatives up to order N at point x.
 */
template<std::size_t N, typename F, typename T>
std::array<T, N + 1> derivatives(F&& f, T x) {
    auto result = f(jet<T, N>::variable(x));
    std::array<T, N + 1> derivs;
    for (std::size_t k = 0; k <= N; ++k) {
        derivs[k] = result.derivative(k);
    }
    return derivs;
}

/**
 * Gradient, Jacobian, and Hessian computation using dual numbers
 *
 * THIS MODULE TEACHES: Computing multivariable derivatives with forward-mode AD.
 *
 * Forward mode computes one directional derivative per pass:
 * - Gradient of f: R^n -> R requires n passes
 * - Jacobian of f: R^n -> R^m requires n passes (m outputs per pass)
 * - Hessian of f: R^n -> R requires n^2 passes (using dual2)
 *
 * For f: R^n -> R where n is large, reverse mode would be more efficient.
 * But forward mode is simpler and sufficient for many applications.
 */

// =============================================================================
// Gradient computation
// =============================================================================

/**
 * Compute gradient of a scalar function using forward-mode AD.
 *
 * For f: R^n -> R, we need n forward passes, each computing one partial derivative.
 *
 * @param f Function taking vector<dual<T>> and returning dual<T>
 * @param x Point at which to compute gradient
 * @return Gradient vector [df/dx_0, df/dx_1, ..., df/dx_{n-1}]
 */
template<typename F, typename T>
std::vector<T> gradient(F&& f, const std::vector<T>& x) {
    std::vector<T> grad(x.size());

    for (std::size_t i = 0; i < x.size(); ++i) {
        // Create dual vector with derivative seed in direction i
        std::vector<dual<T>> x_dual(x.size());
        for (std::size_t j = 0; j < x.size(); ++j) {
            x_dual[j] = (i == j) ? dual<T>::variable(x[j])
                                 : dual<T>::constant(x[j]);
        }

        // Evaluate function and extract partial derivative
        auto result = f(x_dual);
        grad[i] = result.derivative();
    }

    return grad;
}

/**
 * Fixed-size gradient for compile-time known dimensions.
 */
template<std::size_t N, typename F, typename T>
std::array<T, N> gradient(F&& f, const std::array<T, N>& x) {
    std::array<T, N> grad;

    for (std::size_t i = 0; i < N; ++i) {
        std::array<dual<T>, N> x_dual;
        for (std::size_t j = 0; j < N; ++j) {
            x_dual[j] = (i == j) ? dual<T>::variable(x[j])
                                 : dual<T>::constant(x[j]);
        }

        auto result = f(x_dual);
        grad[i] = result.derivative();
    }

    return grad;
}

// =============================================================================
// Jacobian computation
// =============================================================================

/**
 * Compute Jacobian matrix of a vector function.
 *
 * For f: R^n -> R^m, the Jacobian J is an m x n matrix where J[i][j] = df_i/dx_j.
 *
 * Forward mode: n passes, each computing one column (all m derivatives wrt one variable).
 *
 * @param f Function taking vector<dual<T>> and returning vector<dual<T>>
 * @param x Point at which to compute Jacobian
 * @return Jacobian matrix J[i][j] = df_i/dx_j
 */
template<typename F, typename T>
std::vector<std::vector<T>> jacobian(F&& f, const std::vector<T>& x) {
    // First call to determine output dimension
    std::vector<dual<T>> x_test(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        x_test[i] = dual<T>::constant(x[i]);
    }
    auto y_test = f(x_test);
    std::size_t m = y_test.size();
    std::size_t n = x.size();

    std::vector<std::vector<T>> jac(m, std::vector<T>(n));

    for (std::size_t j = 0; j < n; ++j) {
        // Create dual vector with derivative seed in direction j
        std::vector<dual<T>> x_dual(n);
        for (std::size_t k = 0; k < n; ++k) {
            x_dual[k] = (j == k) ? dual<T>::variable(x[k])
                                 : dual<T>::constant(x[k]);
        }

        // Evaluate function
        auto y_dual = f(x_dual);

        // Extract j-th column of Jacobian
        for (std::size_t i = 0; i < m; ++i) {
            jac[i][j] = y_dual[i].derivative();
        }
    }

    return jac;
}

/**
 * Fixed-size Jacobian computation.
 */
template<std::size_t M, std::size_t N, typename F, typename T>
std::array<std::array<T, N>, M> jacobian(F&& f, const std::array<T, N>& x) {
    std::array<std::array<T, N>, M> jac;

    for (std::size_t j = 0; j < N; ++j) {
        std::array<dual<T>, N> x_dual;
        for (std::size_t k = 0; k < N; ++k) {
            x_dual[k] = (j == k) ? dual<T>::variable(x[k])
                                 : dual<T>::constant(x[k]);
        }

        auto y_dual = f(x_dual);

        for (std::size_t i = 0; i < M; ++i) {
            jac[i][j] = y_dual[i].derivative();
        }
    }

    return jac;
}

// =============================================================================
// Hessian computation
// =============================================================================

/**
 * Compute Hessian matrix (matrix of second partial derivatives).
 *
 * For f: R^n -> R, the Hessian H is an n x n matrix where H[i][j] = d^2f/dx_i dx_j.
 *
 * Uses dual2 (nested dual numbers) for second derivatives.
 *
 * @param f Function that works with dual2<T>
 * @param x Point at which to compute Hessian
 * @return Symmetric Hessian matrix
 */
template<typename F, typename T>
std::vector<std::vector<T>> hessian(F&& f, const std::vector<T>& x) {
    std::size_t n = x.size();
    std::vector<std::vector<T>> hess(n, std::vector<T>(n));

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            // Create dual2 vector with appropriate seeds
            // To compute d²f/dx_i dx_j:
            //   1. Differentiate wrt x_j (inner dual: x_j is variable)
            //   2. Differentiate that result wrt x_i (outer dual seeds x_i)
            std::vector<dual2<T>> x_dual2(n);

            for (std::size_t k = 0; k < n; ++k) {
                if (k == i && k == j) {
                    // Diagonal: d²f/dx_i² - both differentiations wrt same var
                    x_dual2[k] = dual2<T>(
                        dual<T>::variable(x[k]),
                        dual<T>::constant(T(1))
                    );
                } else if (k == j) {
                    // First differentiation wrt x_j: inner is variable
                    x_dual2[k] = dual2<T>(
                        dual<T>::variable(x[k]),
                        dual<T>::constant(T(0))
                    );
                } else if (k == i) {
                    // Second differentiation wrt x_i: seed outer derivative
                    x_dual2[k] = dual2<T>(
                        dual<T>::constant(x[k]),
                        dual<T>::constant(T(1))
                    );
                } else {
                    // Other variables: constant
                    x_dual2[k] = dual2<T>(
                        dual<T>::constant(x[k]),
                        dual<T>::constant(T(0))
                    );
                }
            }

            auto result = f(x_dual2);
            second_order_result<T> derivs(result);

            hess[i][j] = derivs.second;
            if (i != j) {
                hess[j][i] = derivs.second;  // Symmetric
            }
        }
    }

    return hess;
}

/**
 * Fixed-size Hessian computation.
 */
template<std::size_t N, typename F, typename T>
std::array<std::array<T, N>, N> hessian(F&& f, const std::array<T, N>& x) {
    std::array<std::array<T, N>, N> hess;

    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            // To compute d²f/dx_i dx_j:
            //   1. Differentiate wrt x_j (inner dual: x_j is variable)
            //   2. Differentiate that result wrt x_i (outer dual seeds x_i)
            std::array<dual2<T>, N> x_dual2;

            for (std::size_t k = 0; k < N; ++k) {
                if (k == i && k == j) {
                    // Diagonal: d²f/dx_i² - both differentiations wrt same var
                    x_dual2[k] = dual2<T>(
                        dual<T>::variable(x[k]),
                        dual<T>::constant(T(1))
                    );
                } else if (k == j) {
                    // First differentiation wrt x_j: inner is variable
                    x_dual2[k] = dual2<T>(
                        dual<T>::variable(x[k]),
                        dual<T>::constant(T(0))
                    );
                } else if (k == i) {
                    // Second differentiation wrt x_i: seed outer derivative
                    x_dual2[k] = dual2<T>(
                        dual<T>::constant(x[k]),
                        dual<T>::constant(T(1))
                    );
                } else {
                    x_dual2[k] = dual2<T>(
                        dual<T>::constant(x[k]),
                        dual<T>::constant(T(0))
                    );
                }
            }

            auto result = f(x_dual2);
            second_order_result<T> derivs(result);

            hess[i][j] = derivs.second;
            if (i != j) {
                hess[j][i] = derivs.second;
            }
        }
    }

    return hess;
}

// =============================================================================
// Directional derivatives
// =============================================================================

/**
 * Compute directional derivative of f at x in direction v.
 *
 * D_v f(x) = gradient(f, x) . v = sum_i (df/dx_i) * v_i
 *
 * Forward mode computes this in a single pass (seed derivative = v).
 */
template<typename F, typename T>
T directional_derivative(F&& f, const std::vector<T>& x, const std::vector<T>& v) {
    std::vector<dual<T>> x_dual(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        x_dual[i] = dual<T>(x[i], v[i]);  // Seed with direction v
    }

    auto result = f(x_dual);
    return result.derivative();
}

/**
 * Compute Jacobian-vector product: J(f, x) * v
 *
 * For f: R^n -> R^m and v in R^n, computes J*v in R^m.
 * Forward mode does this in a single pass.
 */
template<typename F, typename T>
std::vector<T> jacobian_vector_product(F&& f, const std::vector<T>& x, const std::vector<T>& v) {
    std::vector<dual<T>> x_dual(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        x_dual[i] = dual<T>(x[i], v[i]);
    }

    auto y_dual = f(x_dual);

    std::vector<T> result(y_dual.size());
    for (std::size_t i = 0; i < y_dual.size(); ++i) {
        result[i] = y_dual[i].derivative();
    }

    return result;
}

// =============================================================================
// Gradient norm and related utilities
// =============================================================================

/**
 * Compute L2 norm of gradient (useful for convergence tests).
 */
template<typename F, typename T>
T gradient_norm(F&& f, const std::vector<T>& x) {
    auto grad = gradient(std::forward<F>(f), x);
    T sum = T(0);
    for (const auto& g : grad) {
        sum += g * g;
    }
    return std::sqrt(sum);
}

/**
 * Check if gradient is approximately zero (stationary point).
 */
template<typename F, typename T>
bool is_stationary_point(F&& f, const std::vector<T>& x, T tolerance = T(1e-8)) {
    return gradient_norm(std::forward<F>(f), x) < tolerance;
}

/**
 * Evaluate function and compute gradient simultaneously.
 *
 * Returns pair (f(x), gradient(f, x)).
 * Slightly more efficient than computing them separately.
 */
template<typename F, typename T>
std::pair<T, std::vector<T>> value_and_gradient(F&& f, const std::vector<T>& x) {
    // First pass: get function value
    std::vector<dual<T>> x_const(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        x_const[i] = dual<T>::constant(x[i]);
    }
    T value = f(x_const).value();

    // Remaining passes: get gradient
    auto grad = gradient(std::forward<F>(f), x);

    return {value, grad};
}

} // namespace stepanov
