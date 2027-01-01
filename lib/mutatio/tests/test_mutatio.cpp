#include <mutatio.hpp>

#include <gtest/gtest.h>

#include <cmath>

using namespace mutatio;

// ── Logarithmic ──────────────────────────────────────

TEST(Lg, MultiplicationBecomesAddition) {
    lgd a(2.0), b(3.0);
    auto product = a * b;
    EXPECT_NEAR(product.value(), 6.0, 1e-10);
}

TEST(Lg, DivisionBecomesSubtraction) {
    lgd a(6.0), b(2.0);
    EXPECT_NEAR((a / b).value(), 3.0, 1e-10);
}

TEST(Lg, PowerBecomesMultiplication) {
    lgd a(2.0);
    EXPECT_NEAR(a.pow(10).value(), 1024.0, 1e-6);
}

TEST(Lg, ExtremeRangeWithoutOverflow) {
    lgd tiny(1e-100), huge(1e100);
    EXPECT_NEAR((tiny * huge).value(), 1.0, 1e-10);
}

TEST(Lg, ChainOfSmallMultiplications) {
    lgd result(1.0);
    for (int i = 0; i < 1000; ++i)
        result = result * lgd(1.001);
    // Should not overflow or underflow
    EXPECT_TRUE(std::isfinite(result.log()));
}

// ── Odds Ratio ───────────────────────────────────────

TEST(OddsRatio, ProbabilityRoundTrip) {
    auto o = odds_ratio<double>::from_probability(0.75);
    EXPECT_NEAR(o.to_probability(), 0.75, 1e-10);
}

TEST(OddsRatio, EvenChancesGivesOdds1) {
    auto o = odds_ratio<double>::from_probability(0.5);
    EXPECT_NEAR(o.value(), 1.0, 1e-10);
}

TEST(OddsRatio, BayesianUpdateViaMultiplication) {
    auto prior = odds_ratio<double>::from_probability(0.1);
    auto lr = odds_ratio<double>(2.0);
    auto posterior = prior * lr;
    double expected = 0.2 / (0.2 + 0.9);
    EXPECT_NEAR(posterior.to_probability(), expected, 1e-10);
}

TEST(OddsRatio, InverseUpdateRecoversPrior) {
    auto prior = odds_ratio<double>::from_probability(0.1);
    auto lr = odds_ratio<double>(2.0);
    auto posterior = prior * lr;
    auto recovered = posterior / lr;
    EXPECT_NEAR(recovered.to_probability(), 0.1, 1e-10);
}

TEST(LogOdds, ZeroLogOddsAtEvenChances) {
    auto lo = log_odds<double>::from_probability(0.5);
    EXPECT_NEAR(lo.value(), 0.0, 1e-10);
}

// ── Stern-Brocot ─────────────────────────────────────

TEST(SternBrocot, ExactAddition) {
    stern_brocot<int> a(1, 2), b(1, 3);
    auto sum = a + b;
    EXPECT_EQ(sum.numerator(), 5);
    EXPECT_EQ(sum.denominator(), 6);
}

TEST(SternBrocot, ExactMultiplication) {
    stern_brocot<int> a(2, 3), b(3, 4);
    auto prod = a * b;
    EXPECT_EQ(prod.numerator(), 1);
    EXPECT_EQ(prod.denominator(), 2);
}

TEST(SternBrocot, PiApproximation) {
    auto pi = stern_brocot<int>::approximate(3.141592653589793, 1000);
    EXPECT_EQ(pi.numerator(), 355);
    EXPECT_EQ(pi.denominator(), 113);
}

TEST(SternBrocot, NegativeFractions) {
    stern_brocot<int> neg(-1, 2), pos(1, 3);
    auto sum = neg + pos;
    EXPECT_EQ(sum.numerator(), -1);
    EXPECT_EQ(sum.denominator(), 6);
}

// ── Tropical ─────────────────────────────────────────

TEST(TropicalMin, AdditionIsMin) {
    tropical_min<double> a(3.0), b(5.0);
    EXPECT_NEAR((a + b).value(), 3.0, 1e-10);
}

TEST(TropicalMin, MultiplicationIsPlus) {
    tropical_min<double> a(3.0), b(5.0);
    EXPECT_NEAR((a * b).value(), 8.0, 1e-10);
}

TEST(TropicalMin, IdentityElements) {
    tropical_min<double> a(7.0);
    EXPECT_NEAR((a + tropical_min<double>::zero()).value(), 7.0, 1e-10);
    EXPECT_NEAR((a * tropical_min<double>::one()).value(), 7.0, 1e-10);
}

TEST(TropicalMin, InfinityAbsorbsMultiplication) {
    auto inf = tropical_min<double>::zero();
    tropical_min<double> a(5.0);
    EXPECT_TRUE((inf * a).is_infinite());
}

TEST(TropicalMax, AdditionIsMax) {
    tropical_max<double> a(3.0), b(5.0);
    EXPECT_NEAR((a + b).value(), 5.0, 1e-10);
}

// ── Modular ──────────────────────────────────────────

TEST(Modular, Wrapping) {
    modular<int, 7> a(10);
    EXPECT_EQ(a.value(), 3);
}

TEST(Modular, Arithmetic) {
    modular<int, 7> a(3), b(5);
    EXPECT_EQ((a + b).value(), 1);
    EXPECT_EQ((a * b).value(), 1);
    EXPECT_EQ((b - a).value(), 2);
}

TEST(Modular, LargeValuesAreNotCut) {
    // The product needs more than int, and so does this sum.
    mod_prime a(100000);
    EXPECT_EQ((a * a).value(), 999999937);  // 10^10 mod (10^9 + 7)
    modular<int, 2147483647> b(2147483646);
    EXPECT_EQ((b + b).value(), 2147483645);
    modular<unsigned, 10> u(3), v(5);
    EXPECT_EQ((u - v).value(), 8u);
    EXPECT_EQ(u.inverse().value(), 7u);
    modular_dynamic<int> c(100000, 1000000007);
    EXPECT_EQ((c * c).value(), 999999937);
}

TEST(Modular, InverseModPrime) {
    modular<int, 31> x(5);
    auto inv = x.inverse();
    EXPECT_EQ((x * inv).value(), 1);
}

TEST(Modular, FermatsLittleTheorem) {
    modular<int, 31> a(3);
    EXPECT_EQ(a.pow(30).value(), 1);
}

TEST(Modular, NegativeWrapping) {
    modular<int, 7> neg(-3);
    EXPECT_EQ(neg.value(), 4);
}

// ── Quaternion ───────────────────────────────────────

TEST(Quaternion, ConjugateNegatesImaginary) {
    quaternion<double> q(1, 2, 3, 4);
    auto c = q.conjugate();
    EXPECT_NEAR(c.w(), 1.0, 1e-10);
    EXPECT_NEAR(c.x(), -2.0, 1e-10);
    EXPECT_NEAR(c.y(), -3.0, 1e-10);
    EXPECT_NEAR(c.z(), -4.0, 1e-10);
}

TEST(Quaternion, NormalizedHasUnitNorm) {
    quaternion<double> q(1, 2, 3, 4);
    EXPECT_NEAR(q.normalized().norm(), 1.0, 1e-10);
}

TEST(Quaternion, InverseGivesIdentity) {
    quaternion<double> q(1, 2, 3, 4);
    auto n = q.normalized();
    auto id = n * n.inverse();
    EXPECT_NEAR(id.w(), 1.0, 1e-9);
    EXPECT_NEAR(id.x(), 0.0, 1e-9);
    EXPECT_NEAR(id.y(), 0.0, 1e-9);
    EXPECT_NEAR(id.z(), 0.0, 1e-9);
}

TEST(Quaternion, RotationBy90DegreesAroundZ) {
    auto rot = quaternion<double>::from_axis_angle(0, 0, 1, M_PI / 2);
    auto result = rot.rotate(1.0, 0.0, 0.0);
    EXPECT_NEAR(result[0], 0.0, 1e-9);
    EXPECT_NEAR(result[1], 1.0, 1e-9);
    EXPECT_NEAR(result[2], 0.0, 1e-9);
}

TEST(Quaternion, SlerpMidpoint) {
    auto q0 = quaternion<double>::from_axis_angle(0, 0, 1, 0);
    auto q1 = quaternion<double>::from_axis_angle(0, 0, 1, M_PI / 2);
    auto mid = q0.slerp(q1, 0.5);
    double angle = 2 * std::acos(mid.w());
    EXPECT_NEAR(angle, M_PI / 4, 1e-6);
}

TEST(Quaternion, ThousandRotationsStayUnit) {
    auto q = quaternion<double>::from_axis_angle(1, 1, 1, 0.001).normalized();
    auto acc = q;
    for (int i = 0; i < 1000; ++i) {
        acc = (acc * q).normalized();
    }
    EXPECT_NEAR(acc.norm(), 1.0, 1e-6);
}
