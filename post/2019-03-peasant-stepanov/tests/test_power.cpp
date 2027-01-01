#include <stepanov/power.hpp>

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
