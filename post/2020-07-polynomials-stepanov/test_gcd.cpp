/**
 * @file test_gcd.cpp
 * @brief Tests for polynomial GCD and Euclidean domain operations
 *
 * THIS IS THE KEY INSIGHT: The same GCD algorithm works for integers and polynomials.
 */

#include <stepanov/polynomial.hpp>
#include <stepanov/rational.hpp>

#include <gtest/gtest.h>

using namespace stepanov;

using poly = polynomial<rat<long long>>;

// Helper to check if two polynomials are scalar multiples of each other
bool are_associates(const poly& p, const poly& q) {
    if (p.is_zero() && q.is_zero()) return true;
    if (p.is_zero() || q.is_zero()) return false;
    if (p.degree() != q.degree()) return false;

    // Check if q = c * p for some constant c
    return p * q.leading_coefficient() == q * p.leading_coefficient();
}

// =============================================================================
// GCD tests
// =============================================================================

TEST(GCDTest, CoprimePairLinear) {
    // gcd(x, x+1) = 1 (coprime)
    auto x = poly::x();
    auto x_plus_1 = x + poly{1};

    auto g = gcd(x, x_plus_1);

    EXPECT_EQ(g.degree(), 0);  // Constant (unit)
}

TEST(GCDTest, CommonLinearFactor) {
    // p = (x-1)(x+1) = x^2 - 1
    // q = (x-1)(x+2) = x^2 + x - 2
    // gcd = x - 1

    poly p{-1, 0, 1};     // x^2 - 1
    poly q{-2, 1, 1};     // x^2 + x - 2

    auto g = gcd(p, q);

    // g should be monic (x - 1), i.e., degree 1 with leading coef 1
    EXPECT_EQ(g.degree(), 1);
    EXPECT_EQ(g.leading_coefficient(), 1);
    // Check that g divides both p and q
    EXPECT_TRUE(remainder(p, g).is_zero());
    EXPECT_TRUE(remainder(q, g).is_zero());
}

TEST(GCDTest, PolynomialAndItsDerivative) {
    // p = (x-1)^2 = x^2 - 2x + 1
    // p' = 2x - 2 = 2(x-1)
    // gcd(p, p') = x - 1 (the repeated root)

    poly p{1, -2, 1};     // (x-1)^2
    auto dp = derivative(p);                   // 2x - 2

    auto g = gcd(p, dp);

    // g should be associate to (x-1)
    EXPECT_EQ(g.degree(), 1);
    EXPECT_TRUE(divides(g, p));
    EXPECT_TRUE(divides(g, dp));
}

TEST(GCDTest, GCDWithZero) {
    poly p{1, 2, 1};
    poly zero;

    auto g1 = gcd(p, zero);
    auto g2 = gcd(zero, p);

    // gcd(p, 0) = p (normalized)
    EXPECT_TRUE(are_associates(g1, p));
    EXPECT_TRUE(are_associates(g2, p));
}

TEST(GCDTest, IntegerAnalogy) {
    // Just like gcd(12, 18) = 6
    // gcd(x^3 - x, x^2 - 1) should give common factor (x-1)(x+1) = x^2-1... no wait
    // x^3 - x = x(x-1)(x+1)
    // x^2 - 1 = (x-1)(x+1)
    // gcd = x^2 - 1

    poly p{0, -1, 0, 1};  // x^3 - x
    poly q{-1, 0, 1};       // x^2 - 1

    auto g = gcd(p, q);

    EXPECT_EQ(g.degree(), 2);
    EXPECT_TRUE(divides(g, p));
    EXPECT_TRUE(divides(g, q));
}

// =============================================================================
// Extended GCD tests
// =============================================================================

TEST(ExtendedGCDTest, BezoutIdentity) {
    // Verify: gcd(a, b) = a*s + b*t

    poly a{-1, 0, 1};     // x^2 - 1
    poly b{-2, 1, 1};     // x^2 + x - 2

    auto [g, s, t] = extended_gcd(a, b);

    // Check Bezout identity
    auto sum = a * s + b * t;

    // g and sum should be equal (or associates)
    EXPECT_TRUE(are_associates(g, sum));
}

TEST(ExtendedGCDTest, CoprimePair) {
    // For coprime polynomials, gcd = 1 and we get Bezout coefficients

    auto x = poly::x();
    auto x_plus_1 = x + poly{1};

    auto [g, s, t] = extended_gcd(x, x_plus_1);

    EXPECT_EQ(g.degree(), 0);  // gcd = constant

    // Verify identity
    auto sum = x * s + x_plus_1 * t;
    EXPECT_TRUE(are_associates(g, sum));
}

// =============================================================================
// LCM tests
// =============================================================================

TEST(LCMTest, CommonFactor) {
    // p = (x-1)(x+1), q = (x-1)(x+2)
    // lcm = (x-1)(x+1)(x+2)

    poly p{-1, 0, 1};     // (x-1)(x+1)
    poly q{-2, 1, 1};     // (x-1)(x+2)

    auto l = lcm(p, q);

    // lcm should have degree 3: (x-1)(x+1)(x+2)
    EXPECT_EQ(l.degree(), 3);

    // Both p and q should divide lcm
    EXPECT_TRUE(divides(p, l));
    EXPECT_TRUE(divides(q, l));
}

TEST(LCMTest, RelationWithGCD) {
    // lcm(p, q) * gcd(p, q) = p * q (up to units)

    poly p{-1, 0, 1};     // x^2 - 1
    poly q{-2, 1, 1};     // x^2 + x - 2

    auto g = gcd(p, q);
    auto l = lcm(p, q);

    // l * g should be associate to p * q
    auto lg = l * g;
    auto pq = p * q;

    EXPECT_TRUE(are_associates(lg, pq));
}

// =============================================================================
// Divisibility tests
// =============================================================================

TEST(DivisibilityTest, ExactDivision) {
    poly p{-1, 0, 1};  // x^2 - 1
    poly q{-1, 1};       // x - 1

    EXPECT_TRUE(divides(q, p));  // (x-1) divides (x^2-1)
    EXPECT_FALSE(divides(p, q)); // (x^2-1) does not divide (x-1)
}

TEST(DivisibilityTest, SelfDivision) {
    poly p{1, 2, 3};
    EXPECT_TRUE(divides(p, p));
}

TEST(DivisibilityTest, ConstantDivision) {
    poly p{2, 4, 6};
    poly two{2};

    EXPECT_TRUE(divides(two, p));  // 2 divides all coefficients
}

// =============================================================================
// The fundamental insight: same algorithm as integers
// =============================================================================

TEST(InsightTest, EuclideanAlgorithmStructure) {
    // The GCD algorithm is:
    //   while b != 0: a, b = b, a % b
    //   return a
    //
    // This works because both integers and polynomials form Euclidean domains:
    // - Integers: norm(n) = |n|, and |a % b| < |b|
    // - Polynomials: norm(p) = degree(p), and degree(a % b) < degree(b)

    // Let's verify the degree decreases at each step
    poly a{1, 0, 0, 0, 1};  // x^4 + 1
    poly b{1, 0, 1};            // x^2 + 1

    int prev_deg = b.degree();
    poly r = remainder(a, b);

    while (!r.is_zero()) {
        // The key property: degree strictly decreases
        EXPECT_LT(r.degree(), prev_deg);

        prev_deg = r.degree();
        a = b;
        b = r;
        r = remainder(a, b);
    }
}

// =============================================================================
// Coefficients that round
// =============================================================================

// A double remainder can keep a crumb where the leading terms should cancel.
// Each division must still end, with a remainder of smaller degree.
TEST(RoundingTest, DivisionOfDoublesEnds) {
    using real = polynomial<double>;
    auto root = [](double r) { return real{-r, 1.0}; };
    real a = root(0.3) * root(-0.6) * root(-0.1) * root(0.5);
    real b = root(0.3) * root(0.9) * root(0.5);

    while (!b.is_zero()) {
        real r = remainder(a, b);
        ASSERT_LT(r.degree(), b.degree());
        a = b;
        b = r;
    }
}

// Euclid's algorithm needs exact division. Doubles round and integers truncate,
// so the compiler refuses both, and fractions find the shared roots.
template<typename T>
concept has_gcd = requires(polynomial<T> p) { gcd(p, p); };
static_assert(has_gcd<rat<int>> && !has_gcd<double> && !has_gcd<int>);

TEST(RoundingTest, FractionsFindSharedRoots) {
    auto root = [](long long tenths) { return poly{rat<long long>(-tenths, 10), 1}; };
    EXPECT_EQ(gcd(root(3) * root(-6) * root(-1) * root(5), root(3) * root(9) * root(5)),
              root(3) * root(5));
}
