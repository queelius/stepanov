#include <stepanov/dual.hpp>
#include <stepanov/matrix.hpp>
#include <stepanov/modular.hpp>
#include <stepanov/polynomial.hpp>
#include <stepanov/power.hpp>
#include <stepanov/rational.hpp>

#include <gtest/gtest.h>

#include <stdexcept>

using stepanov::power;

TEST(Power, SmallValues) {
    EXPECT_EQ(power(3, 0), 1);
    EXPECT_EQ(power(3, 1), 3);
    EXPECT_EQ(power(3, 4), 81);
    EXPECT_EQ(power(2, 10), 1024);
    EXPECT_EQ(power(0, 0), 1);
    EXPECT_EQ(power(0, 5), 0);
    EXPECT_EQ(power(-2, 2), 4);
    EXPECT_EQ(power(-2, 3), -8);
    EXPECT_EQ(power(0.5, 3), 0.125);
}

TEST(Power, AddingExponentsMultipliesPowers) {
    for (int x = -3; x <= 3; ++x)
        for (unsigned m = 0; m <= 6; ++m)
            for (unsigned n = 0; n <= 6; ++n)
                EXPECT_EQ(power(x, m + n), power(x, m) * power(x, n));
}

// One squaring too many would overflow an int, and a constant expression
// may not overflow.
TEST(Power, StopsSquaringAtTheLastBit) {
    static_assert(power(2, 30) == 1073741824);
}

TEST(Power, NegativeExponentThrows) {
    EXPECT_THROW(power(2, -1), std::invalid_argument);
}

// Every type in the library that can be multiplied works with power.
template<typename T>
void expect_power_is_repeated_product(T const& x) {
    T product = one(x);
    for (int n = 0; n <= 6; ++n) {
        EXPECT_EQ(power(x, n), product);
        product = product * x;
    }
    EXPECT_EQ(one(x) * x, x);
}

TEST(Power, WorksOnEveryTypeInTheLibrary) {
    using namespace stepanov;
    expect_power_is_repeated_product(rat<int>(-2, 3));
    expect_power_is_repeated_product(mod_int<10>(7));
    expect_power_is_repeated_product(polynomial<int>{1, -1, 2});
    expect_power_is_repeated_product(matrix<double>{{1, 1}, {1, 0}});
    expect_power_is_repeated_product(jet<double, 3>::variable(2.0));

    // == on a dual looks only at the value, so check the derivative of x^3.
    expect_power_is_repeated_product(dual<double>::variable(2.0));
    EXPECT_EQ(power(dual<double>::variable(2.0), 3).derivative(), 12.0);
}
