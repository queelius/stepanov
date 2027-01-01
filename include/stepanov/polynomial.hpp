#pragma once

/**
 * @file polynomial.hpp
 * @brief Sparse polynomials, their division and GCD, evaluation and roots
 *
 * Usage:
 * @code
 * #include <stepanov/polynomial.hpp>
 *
 * using namespace stepanov;
 *
 * // Create polynomials
 * auto p = polynomial<double>{1, -2, 1};  // 1 - 2x + x^2 = (x-1)^2
 * auto q = polynomial<double>::x() - 1.0; // x - 1
 *
 * // Arithmetic
 * auto sum = p + q;
 * auto prod = p * q;
 * auto [quot, rem] = divmod(p, q);
 *
 * // GCD (the key insight: same algorithm as for integers!)
 * // It needs exact coefficients, such as rat<int> from rational.hpp.
 * auto g = gcd(polynomial<rat<int>>{1, -2, 1}, polynomial<rat<int>>{-1, 1});  // x - 1
 *
 * // Evaluation
 * double val = evaluate(p, 2.0);  // p(2)
 *
 * // Calculus
 * auto dp = derivative(p);
 * auto roots = find_roots(p, -10.0, 10.0);
 * @endcode
 */

#include "algebra.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace stepanov {

/**
 * Sparse polynomial representation
 *
 * THIS MODULE TEACHES: Polynomials as algebraic objects.
 *
 * A polynomial is not just a sequence of coefficients - it's an element of a ring.
 * The same operations (+, -, *) work regardless of the coefficient type:
 * integers, rationals, modular arithmetic, or other polynomials.
 *
 * Sparse representation stores only non-zero terms, making it efficient for
 * polynomials like x^1000 + 1 (only 2 terms, not 1001 coefficients).
 */

/**
 * Sparse polynomial representation.
 *
 * Stores (degree, coefficient) pairs sorted by degree.
 * Zero coefficients are not stored.
 *
 * @tparam T Coefficient type (must satisfy ring concept)
 */
template<typename T>
    requires ring<T>
class polynomial {
public:
    using value_type = T;
    using degree_type = int;
    using term = std::pair<degree_type, value_type>;
    using container_type = std::vector<term>;
    using iterator = typename container_type::iterator;
    using const_iterator = typename container_type::const_iterator;

private:
    container_type terms_;

    // Keep terms sorted and remove zeros
    void normalize() {
        // Remove zero coefficients
        terms_.erase(
            std::remove_if(terms_.begin(), terms_.end(),
                          [](const term& t) { return t.second == T(0); }),
            terms_.end());
        // Sort by degree
        std::sort(terms_.begin(), terms_.end(),
                  [](const term& a, const term& b) { return a.first < b.first; });
    }

public:
    // Constructors
    polynomial() = default;

    /**
     * Create constant polynomial.
     */
    explicit polynomial(T constant) {
        if (constant != T(0)) {
            terms_.emplace_back(0, constant);
        }
    }

    /**
     * Create polynomial from dense coefficient array.
     * coeffs[i] is the coefficient of x^i.
     */
    explicit polynomial(std::initializer_list<T> coeffs) {
        degree_type deg = 0;
        for (const auto& c : coeffs) {
            if (c != T(0)) {
                terms_.emplace_back(deg, c);
            }
            ++deg;
        }
    }

    /**
     * Create polynomial from sparse terms.
     */
    polynomial(std::initializer_list<term> ts) : terms_(ts) {
        normalize();
    }

    /**
     * Create monomial: coefficient * x^degree.
     */
    static polynomial monomial(T coefficient, degree_type degree) {
        polynomial p;
        if (coefficient != T(0)) {
            p.terms_.emplace_back(degree, coefficient);
        }
        return p;
    }

    /**
     * Create the polynomial x (the variable itself).
     */
    static polynomial x() {
        return monomial(T(1), 1);
    }

    // Accessors

    /**
     * Degree of polynomial. Returns -1 for zero polynomial.
     */
    degree_type degree() const {
        return terms_.empty() ? -1 : terms_.back().first;
    }

    /**
     * Check if polynomial is zero.
     */
    bool is_zero() const {
        return terms_.empty();
    }

    /**
     * Check if polynomial is constant (degree <= 0).
     */
    bool is_constant() const {
        return terms_.empty() || (terms_.size() == 1 && terms_[0].first == 0);
    }

    /**
     * Get coefficient of x^d.
     */
    T coefficient(degree_type d) const {
        auto it = std::lower_bound(terms_.begin(), terms_.end(), d,
            [](const term& t, degree_type deg) { return t.first < deg; });
        return (it != terms_.end() && it->first == d) ? it->second : T(0);
    }

    /**
     * Get coefficient of x^d (alias for coefficient).
     */
    T operator[](degree_type d) const {
        return coefficient(d);
    }

    /**
     * Leading coefficient (coefficient of highest degree term).
     */
    T leading_coefficient() const {
        return terms_.empty() ? T(0) : terms_.back().second;
    }

    /**
     * Constant term (coefficient of x^0).
     */
    T constant_term() const {
        return coefficient(0);
    }

    /**
     * Number of non-zero terms.
     */
    std::size_t num_terms() const {
        return terms_.size();
    }

    // Iterators over non-zero terms
    const_iterator begin() const { return terms_.begin(); }
    const_iterator end() const { return terms_.end(); }
    iterator begin() { return terms_.begin(); }
    iterator end() { return terms_.end(); }

    // Evaluation operator (defined after evaluate() in evaluation.hpp)
    // Caller should use evaluate(p, x) function instead

    // Arithmetic operations

    polynomial operator-() const {
        polynomial result;
        result.terms_.reserve(terms_.size());
        for (const auto& [deg, coef] : terms_) {
            result.terms_.emplace_back(deg, -coef);
        }
        return result;
    }

    polynomial& operator+=(const polynomial& other) {
        *this = *this + other;
        return *this;
    }

    polynomial& operator-=(const polynomial& other) {
        *this = *this - other;
        return *this;
    }

    polynomial& operator*=(const polynomial& other) {
        *this = *this * other;
        return *this;
    }

    polynomial& operator*=(const T& scalar) {
        if (scalar == T(0)) {
            terms_.clear();
        } else {
            for (auto& [deg, coef] : terms_) {
                coef = coef * scalar;
            }
        }
        return *this;
    }

    // Comparison
    bool operator==(const polynomial& other) const {
        if (terms_.size() != other.terms_.size()) return false;
        for (std::size_t i = 0; i < terms_.size(); ++i) {
            if (terms_[i].first != other.terms_[i].first ||
                terms_[i].second != other.terms_[i].second) {
                return false;
            }
        }
        return true;
    }

    bool operator!=(const polynomial& other) const {
        return !(*this == other);
    }

    // Friend declarations for operations
    template<typename U>
    friend polynomial<U> operator+(const polynomial<U>& p, const polynomial<U>& q);

    template<typename U>
    friend polynomial<U> operator-(const polynomial<U>& p, const polynomial<U>& q);

    template<typename U>
    friend polynomial<U> operator*(const polynomial<U>& p, const polynomial<U>& q);

    template<typename U>
        requires field<U>
    friend std::pair<polynomial<U>, polynomial<U>> divmod(const polynomial<U>&, const polynomial<U>&);
};

// =============================================================================
// Arithmetic operations
// =============================================================================

template<typename T>
polynomial<T> operator+(const polynomial<T>& p, const polynomial<T>& q) {
    polynomial<T> result;
    auto& r = result.terms_;

    auto pi = p.begin(), pe = p.end();
    auto qi = q.begin(), qe = q.end();

    while (pi != pe && qi != qe) {
        if (pi->first < qi->first) {
            r.push_back(*pi++);
        } else if (qi->first < pi->first) {
            r.push_back(*qi++);
        } else {
            auto sum = pi->second + qi->second;
            if (sum != T(0)) {
                r.emplace_back(pi->first, sum);
            }
            ++pi; ++qi;
        }
    }

    r.insert(r.end(), pi, pe);
    r.insert(r.end(), qi, qe);

    return result;
}

template<typename T>
polynomial<T> operator-(const polynomial<T>& p, const polynomial<T>& q) {
    polynomial<T> result;
    auto& r = result.terms_;

    auto pi = p.begin(), pe = p.end();
    auto qi = q.begin(), qe = q.end();

    while (pi != pe && qi != qe) {
        if (pi->first < qi->first) {
            r.push_back(*pi++);
        } else if (qi->first < pi->first) {
            r.emplace_back(qi->first, -qi->second);
            ++qi;
        } else {
            auto diff = pi->second - qi->second;
            if (diff != T(0)) {
                r.emplace_back(pi->first, diff);
            }
            ++pi; ++qi;
        }
    }

    r.insert(r.end(), pi, pe);
    while (qi != qe) {
        r.emplace_back(qi->first, -qi->second);
        ++qi;
    }

    return result;
}

template<typename T>
polynomial<T> operator*(const polynomial<T>& p, const polynomial<T>& q) {
    if (p.is_zero() || q.is_zero()) {
        return polynomial<T>{};
    }

    // Use map to accumulate coefficients, then convert to sorted vector
    std::vector<std::pair<int, T>> temp;

    for (const auto& [deg_p, coef_p] : p) {
        for (const auto& [deg_q, coef_q] : q) {
            int new_deg = deg_p + deg_q;
            T new_coef = coef_p * coef_q;

            // Find or insert
            auto it = std::lower_bound(temp.begin(), temp.end(), new_deg,
                [](const auto& t, int d) { return t.first < d; });

            if (it != temp.end() && it->first == new_deg) {
                it->second = it->second + new_coef;
            } else {
                temp.insert(it, {new_deg, new_coef});
            }
        }
    }

    polynomial<T> result;
    for (const auto& [deg, coef] : temp) {
        if (coef != T(0)) {
            result.terms_.emplace_back(deg, coef);
        }
    }

    return result;
}

// Scalar operations

template<typename T>
polynomial<T> operator*(const T& scalar, const polynomial<T>& p) {
    polynomial<T> result = p;
    result *= scalar;
    return result;
}

template<typename T>
polynomial<T> operator*(const polynomial<T>& p, const T& scalar) {
    return scalar * p;
}

template<typename T>
    requires field<T>
polynomial<T> operator/(const polynomial<T>& p, const T& scalar) {
    polynomial<T> result = p;
    for (auto& [deg, coef] : result) {
        coef = coef / scalar;
    }
    return result;
}

/**
 * Polynomial division and GCD
 *
 * THIS MODULE TEACHES: Polynomials as a Euclidean domain.
 *
 * The key insight: the GCD algorithm that works for integers also works
 * for polynomials. Both are examples of Euclidean domains - algebraic
 * structures where division with remainder is always possible.
 *
 * For integers: norm(n) = |n|
 * For polynomials: norm(p) = degree(p)
 *
 * The generic algorithm: gcd(a, b) = gcd(b, a mod b)
 */

// =============================================================================
// Polynomial division
// =============================================================================

/**
 * Polynomial division with remainder.
 *
 * Given polynomials a and b (with b != 0), compute q and r such that:
 *   a = b * q + r   and   degree(r) < degree(b)
 *
 * This is the polynomial analog of integer division.
 *
 * @param dividend The polynomial to divide (a)
 * @param divisor The polynomial to divide by (b)
 * @return Pair (quotient, remainder)
 * @throws std::domain_error if divisor is zero
 */
template<typename T>
    requires field<T>
std::pair<polynomial<T>, polynomial<T>> divmod(
    const polynomial<T>& dividend,
    const polynomial<T>& divisor
) {
    if (divisor.is_zero()) {
        throw std::domain_error("Division by zero polynomial");
    }

    polynomial<T> quotient;
    polynomial<T> remainder = dividend;

    T divisor_lc = divisor.leading_coefficient();
    int divisor_deg = divisor.degree();
    polynomial<T> divisor_rest = divisor;
    divisor_rest.terms_.pop_back();

    while (remainder.degree() >= divisor_deg) {
        int deg_diff = remainder.degree() - divisor_deg;
        T coef = remainder.leading_coefficient() / divisor_lc;

        // Add term to quotient
        auto term = polynomial<T>::monomial(coef, deg_diff);
        quotient = quotient + term;

        // Subtract divisor * term from remainder. The leading terms cancel, so
        // drop that one by hand: rounding could leave a crumb of it forever.
        remainder.terms_.pop_back();
        remainder = remainder - divisor_rest * term;
    }

    return {quotient, remainder};
}

/**
 * Quotient of polynomial division.
 */
template<typename T>
    requires field<T>
polynomial<T> quotient(const polynomial<T>& a, const polynomial<T>& b) {
    return divmod(a, b).first;
}

/**
 * Remainder of polynomial division.
 */
template<typename T>
    requires field<T>
polynomial<T> remainder(const polynomial<T>& a, const polynomial<T>& b) {
    return divmod(a, b).second;
}

/**
 * Norm for Euclidean domain: degree of polynomial.
 * Returns -1 for zero polynomial.
 */
template<typename T>
int norm(const polynomial<T>& p) {
    return p.degree();
}

// Operator overloads for division

template<typename T>
    requires field<T>
polynomial<T> operator/(const polynomial<T>& a, const polynomial<T>& b) {
    return quotient(a, b);
}

template<typename T>
    requires field<T>
polynomial<T> operator%(const polynomial<T>& a, const polynomial<T>& b) {
    return remainder(a, b);
}

// =============================================================================
// Greatest Common Divisor
// =============================================================================

/// A field that does not round, such as rat<int> or mod_int<p>. Euclid's
/// algorithm stops at a remainder of exactly zero, and rounding hides it.
template<typename T>
concept exact_field = field<T> && !std::floating_point<T>;

/**
 * GCD of two polynomials using Euclidean algorithm.
 *
 * THIS IS THE KEY INSIGHT: The exact same algorithm works for integers
 * and polynomials because both are Euclidean domains.
 *
 * @return GCD (monic polynomial if coefficients are from a field)
 */
template<typename T>
    requires exact_field<T>
polynomial<T> gcd(polynomial<T> a, polynomial<T> b) {
    while (!b.is_zero()) {
        polynomial<T> r = remainder(a, b);
        a = b;
        b = r;
    }

    // Make monic (leading coefficient = 1) for canonical form
    if (!a.is_zero()) {
        a = a / a.leading_coefficient();
    }

    return a;
}

/**
 * Extended Euclidean algorithm for polynomials.
 *
 * Computes gcd(a, b) and coefficients s, t such that:
 *   gcd(a, b) = a * s + b * t
 *
 * This is Bezout's identity for polynomials.
 *
 * @return Tuple (gcd, s, t) where gcd = a*s + b*t
 */
template<typename T>
    requires exact_field<T>
std::tuple<polynomial<T>, polynomial<T>, polynomial<T>>
extended_gcd(polynomial<T> a, polynomial<T> b) {
    polynomial<T> old_r = a, r = b;
    polynomial<T> old_s{T(1)}, s{T(0)};
    polynomial<T> old_t{T(0)}, t{T(1)};

    while (!r.is_zero()) {
        auto [q, rem] = divmod(old_r, r);

        polynomial<T> new_r = rem;
        polynomial<T> new_s = old_s - q * s;
        polynomial<T> new_t = old_t - q * t;

        old_r = r; r = new_r;
        old_s = s; s = new_s;
        old_t = t; t = new_t;
    }

    // Make gcd monic
    if (!old_r.is_zero()) {
        T lc = old_r.leading_coefficient();
        old_r = old_r / lc;
        old_s = old_s / lc;
        old_t = old_t / lc;
    }

    return {old_r, old_s, old_t};
}

/**
 * LCM of two polynomials.
 *
 * lcm(a, b) = a * b / gcd(a, b)
 */
template<typename T>
    requires exact_field<T>
polynomial<T> lcm(const polynomial<T>& a, const polynomial<T>& b) {
    if (a.is_zero() || b.is_zero()) {
        return polynomial<T>{};
    }
    return a * (b / gcd(a, b));
}

// =============================================================================
// Divisibility testing
// =============================================================================

/**
 * Check if a divides b (i.e., b % a == 0).
 */
template<typename T>
    requires exact_field<T>
bool divides(const polynomial<T>& a, const polynomial<T>& b) {
    if (a.is_zero()) return b.is_zero();
    return remainder(b, a).is_zero();
}

/**
 * Check if polynomial is irreducible (cannot be factored).
 *
 * Note: This is a simple check for low-degree cases only.
 * General irreducibility testing is much more complex.
 */
template<typename T>
    requires field<T>
bool is_irreducible_simple(const polynomial<T>& p) {
    if (p.degree() <= 1) return true;
    if (p.degree() == 2 || p.degree() == 3) {
        // For degree 2 or 3, irreducible iff no roots
        // This requires root-finding which we'll defer to evaluation.hpp
        return true;  // Placeholder
    }
    return true;  // Placeholder for higher degrees
}

/**
 * Polynomial evaluation and root finding
 *
 * THIS MODULE TEACHES: Efficient polynomial evaluation.
 *
 * The naive approach to evaluate a_n*x^n + ... + a_1*x + a_0 uses O(n^2)
 * multiplications. Horner's method reduces this to O(n) by rewriting as:
 *   ((a_n*x + a_{n-1})*x + a_{n-2})*x + ... + a_0
 *
 * This is not just faster - it's also more numerically stable.
 */

// =============================================================================
// Evaluation
// =============================================================================

/**
 * Evaluate polynomial at a point using Horner's method.
 *
 * For dense polynomials, this is optimal: O(n) multiplications and additions.
 * For sparse polynomials, we use a modified approach that skips zero terms.
 *
 * @param p The polynomial to evaluate
 * @param x The point at which to evaluate
 * @return p(x)
 */
template<typename T>
T evaluate(const polynomial<T>& p, const T& x) {
    if (p.is_zero()) return T(0);

    // For sparse polynomials, iterate through terms
    // and accumulate: sum of coef * x^deg
    T result = T(0);
    T x_power = T(1);
    int current_deg = 0;

    for (const auto& [deg, coef] : p) {
        // Compute x^deg from current power
        while (current_deg < deg) {
            x_power = x_power * x;
            ++current_deg;
        }
        result = result + coef * x_power;
    }

    return result;
}

/**
 * Evaluate polynomial using Horner's method (dense evaluation).
 *
 * More efficient when the polynomial is dense or nearly dense.
 * Evaluates p(x) = a_n*x^n + ... + a_1*x + a_0 as:
 *   ((a_n*x + a_{n-1})*x + ... + a_1)*x + a_0
 */
template<typename T>
T evaluate_horner(const polynomial<T>& p, const T& x) {
    if (p.is_zero()) return T(0);

    int deg = p.degree();
    T result = p[deg];

    for (int i = deg - 1; i >= 0; --i) {
        result = result * x + p[i];
    }

    return result;
}

// Note: polynomial class should define operator() inline if desired.
// For now, use the evaluate() function directly.

/**
 * Evaluate polynomial at multiple points.
 *
 * @param p The polynomial
 * @param points Vector of points to evaluate at
 * @return Vector of p(point) for each point
 */
template<typename T>
std::vector<T> evaluate_many(const polynomial<T>& p, const std::vector<T>& points) {
    std::vector<T> results;
    results.reserve(points.size());
    for (const auto& x : points) {
        results.push_back(evaluate(p, x));
    }
    return results;
}

// =============================================================================
// Calculus operations
// =============================================================================

/**
 * Compute derivative of polynomial.
 *
 * d/dx (a_n*x^n) = n*a_n*x^(n-1)
 */
template<typename T>
polynomial<T> derivative(const polynomial<T>& p) {
    polynomial<T> result;

    for (const auto& [deg, coef] : p) {
        if (deg > 0) {
            // Use repeated addition to multiply by degree
            // This works for any ring, not just fields
            T new_coef = coef;
            for (int i = 1; i < deg; ++i) {
                new_coef = new_coef + coef;
            }
            result = result + polynomial<T>::monomial(new_coef, deg - 1);
        }
    }

    return result;
}

/**
 * Compute antiderivative (indefinite integral) of polynomial.
 *
 * integral (a_n*x^n) dx = a_n*x^(n+1)/(n+1) + C
 *
 * Requires field coefficients for division by (n+1).
 *
 * @param p The polynomial to integrate
 * @param constant The constant of integration (default 0)
 */
template<typename T>
    requires field<T>
polynomial<T> antiderivative(const polynomial<T>& p, T constant = T(0)) {
    polynomial<T> result{constant};

    for (const auto& [deg, coef] : p) {
        T divisor = T(deg + 1);
        result = result + polynomial<T>::monomial(coef / divisor, deg + 1);
    }

    return result;
}

/**
 * Definite integral from a to b.
 *
 * integral_a^b p(x) dx = F(b) - F(a) where F is antiderivative
 */
template<typename T>
    requires field<T>
T definite_integral(const polynomial<T>& p, T a, T b) {
    auto F = antiderivative(p);
    return evaluate(F, b) - evaluate(F, a);
}

// =============================================================================
// Root finding
// =============================================================================

/**
 * Find a root of polynomial using Newton-Raphson method.
 *
 * Newton's method: x_{n+1} = x_n - p(x_n) / p'(x_n)
 *
 * @param p The polynomial
 * @param initial_guess Starting point for iteration
 * @param tolerance Convergence threshold
 * @param max_iter Maximum iterations
 * @return Root if found, nullopt if not converged
 */
template<typename T>
    requires ordered_field<T>
std::optional<T> find_root_newton(
    const polynomial<T>& p,
    T initial_guess,
    T tolerance = T(1e-10),
    int max_iter = 100
) {
    auto dp = derivative(p);
    T x = initial_guess;

    for (int i = 0; i < max_iter; ++i) {
        T fx = evaluate(p, x);

        // Check convergence
        if (fx < tolerance && fx > -tolerance) {
            return x;
        }

        T fpx = evaluate(dp, x);

        // Check for zero derivative
        if (fpx < tolerance && fpx > -tolerance) {
            return std::nullopt;
        }

        T x_new = x - fx / fpx;

        // Check for convergence in x
        T diff = x_new - x;
        if (diff < tolerance && diff > -tolerance) {
            return x_new;
        }

        x = x_new;
    }

    return std::nullopt;
}

/**
 * Find all real roots in a given interval.
 *
 * Uses Newton's method with multiple starting points to find distinct roots.
 *
 * @param p The polynomial
 * @param lower Lower bound of search interval
 * @param upper Upper bound of search interval
 * @param num_samples Number of starting points
 * @return Vector of distinct roots found
 */
template<typename T>
    requires ordered_field<T>
std::vector<T> find_roots(
    const polynomial<T>& p,
    T lower,
    T upper,
    int num_samples = 20,
    T tolerance = T(1e-10)
) {
    std::vector<T> roots;
    T step = (upper - lower) / T(num_samples);

    for (int i = 0; i <= num_samples; ++i) {
        T initial = lower + T(i) * step;

        if (auto root = find_root_newton(p, initial, tolerance)) {
            // Check if root is in bounds and not a duplicate
            if (*root >= lower && *root <= upper) {
                bool is_new = true;
                for (const auto& r : roots) {
                    T diff = *root - r;
                    if (diff < tolerance * T(10) && diff > -tolerance * T(10)) {
                        is_new = false;
                        break;
                    }
                }
                if (is_new) {
                    roots.push_back(*root);
                }
            }
        }
    }

    std::sort(roots.begin(), roots.end());
    return roots;
}

/**
 * Find stationary points (where derivative = 0).
 */
template<typename T>
    requires ordered_field<T>
std::vector<T> stationary_points(const polynomial<T>& p, T lower, T upper) {
    return find_roots(derivative(p), lower, upper);
}

/**
 * Find inflection points (where second derivative = 0).
 */
template<typename T>
    requires ordered_field<T>
std::vector<T> inflection_points(const polynomial<T>& p, T lower, T upper) {
    return find_roots(derivative(derivative(p)), lower, upper);
}

// =============================================================================
// Synthetic division
// =============================================================================

/**
 * Divide polynomial by (x - c) using synthetic division.
 *
 * If p(c) = 0, then (x - c) is a factor and the remainder is 0.
 *
 * @param p The polynomial to divide
 * @param c The root to divide out
 * @return Pair (quotient, remainder) where p = (x-c)*quotient + remainder
 */
template<typename T>
    requires field<T>
std::pair<polynomial<T>, T> synthetic_division(const polynomial<T>& p, T c) {
    if (p.is_zero()) {
        return {polynomial<T>{}, T(0)};
    }

    int deg = p.degree();
    std::vector<T> coeffs(deg + 1, T(0));
    for (const auto& [d, coef] : p) {
        coeffs[d] = coef;
    }

    // Synthetic division
    std::vector<T> result(deg, T(0));
    T carry = coeffs[deg];

    for (int i = deg - 1; i >= 0; --i) {
        result[i] = carry;
        carry = coeffs[i] + carry * c;
    }

    // Build quotient polynomial
    polynomial<T> quotient;
    for (int i = 0; i < deg; ++i) {
        if (result[i] != T(0)) {
            quotient = quotient + polynomial<T>::monomial(result[i], i);
        }
    }

    return {quotient, carry};
}

/**
 * Factor out a known root, returning the deflated polynomial.
 */
template<typename T>
    requires field<T>
polynomial<T> deflate(const polynomial<T>& p, T root) {
    return synthetic_division(p, root).first;
}

} // namespace stepanov
