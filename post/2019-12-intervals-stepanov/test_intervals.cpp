// Tests for the disjoint-intervals post.
//
// The suite is organized in four layers:
//
//   1. interval<T>: the building block.
//   2. disjoint_intervals<T>: the canonical-form container.
//   3. Boolean algebra laws: the whole point of the post.
//   4. Every operation against a plain grid of points, on random sets.
//
// Each algebraic axiom we claim in the article is checked here against a
// small handful of concrete values. Those are closed intervals that never
// touch, so on their own they miss mistakes about open ends. The random sets
// in layer 4 touch often, and that is where such mistakes show up.

#include <stepanov/interval.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <limits>
#include <optional>
#include <random>
#include <vector>

using stepanov::interval;
using stepanov::disjoint_intervals;

// =============================================================================
// interval<T>: construction, queries, intersection
// =============================================================================

TEST(Interval, DefaultIsEmpty) {
    interval<double> i{};
    EXPECT_TRUE(empty(i));
    EXPECT_FALSE(i.lower_bound().has_value());
    EXPECT_FALSE(i.upper_bound().has_value());
}

TEST(Interval, NamedConstructors) {
    EXPECT_TRUE(contains(interval<double>::closed(0, 10),    5.0));
    EXPECT_TRUE(contains(interval<double>::closed(0, 10),    0.0));
    EXPECT_TRUE(contains(interval<double>::closed(0, 10),    10.0));
    EXPECT_FALSE(contains(interval<double>::open(0, 10),     0.0));
    EXPECT_FALSE(contains(interval<double>::open(0, 10),     10.0));
    EXPECT_TRUE(contains(interval<double>::left_open(0, 10), 10.0));
    EXPECT_FALSE(contains(interval<double>::left_open(0, 10), 0.0));
    EXPECT_TRUE(contains(interval<double>::right_open(0, 10), 0.0));
    EXPECT_FALSE(contains(interval<double>::right_open(0, 10), 10.0));
    EXPECT_TRUE(contains(interval<double>::point(7),         7.0));
    EXPECT_FALSE(contains(interval<double>::point(7),        7.0000001));
}

TEST(Interval, DegenerateIsNormalizedToEmpty) {
    // Reversed bounds.
    EXPECT_TRUE(empty(interval<int>{10, 5}));
    // Same point but with an open endpoint.
    EXPECT_TRUE(empty(interval<int>::open(3, 3)));
    EXPECT_TRUE(empty(interval<int>::left_open(3, 3)));
    EXPECT_TRUE(empty(interval<int>::right_open(3, 3)));
    // Only the fully closed singleton is non-empty.
    EXPECT_FALSE(empty(interval<int>::point(3)));
}

TEST(Interval, IntersectionOfIntervals) {
    auto a = interval<double>::closed(0, 10);
    auto b = interval<double>::closed(5, 15);
    auto x = intersect(a, b);
    EXPECT_EQ(*x.lower_bound(), 5.0);
    EXPECT_EQ(*x.upper_bound(), 10.0);
    EXPECT_TRUE(x.left_closed());
    EXPECT_TRUE(x.right_closed());
}

TEST(Interval, IntersectionOpenClosedFlagsAtTie) {
    // [0, 10] ∩ (10, 20) has no point in common.
    auto a = interval<double>::closed(0, 10);
    auto b = interval<double>::left_open(10, 20);
    EXPECT_TRUE(empty(intersect(a, b)));

    // [0, 10) ∩ [10, 20] also has no point in common (10 excluded left).
    auto c = interval<double>::right_open(0, 10);
    auto d = interval<double>::closed(10, 20);
    EXPECT_TRUE(empty(intersect(c, d)));

    // [0, 10] ∩ [10, 20] keeps the shared endpoint.
    auto e = interval<double>::closed(0, 10);
    auto f = interval<double>::closed(10, 20);
    EXPECT_EQ(intersect(e, f), interval<double>::point(10));
}

// =============================================================================
// disjoint_intervals<T>: canonicalization
// =============================================================================

TEST(DisjointIntervals, EmptyInputsAreDropped) {
    disjoint_intervals<int> s{
        interval<int>::closed(1, 3),
        interval<int>{10, 5},            // reversed, empty
        interval<int>::closed(7, 9),
        interval<int>::open(4, 4)        // degenerate, empty
    };
    EXPECT_EQ(s.size(), 2u);
}

TEST(DisjointIntervals, OverlapsMerge) {
    disjoint_intervals<double> s{
        interval<double>::closed(0, 5),
        interval<double>::closed(3, 8),
        interval<double>::closed(20, 30)
    };
    EXPECT_EQ(s.size(), 2u);
    EXPECT_EQ(*s.begin()->lower_bound(), 0.0);
    EXPECT_EQ(*s.begin()->upper_bound(), 8.0);
}

TEST(DisjointIntervals, TouchingClosedMerges) {
    // [1, 3] and [3, 5] share the point 3 (both closed there): merge.
    disjoint_intervals<int> s{
        interval<int>::closed(1, 3),
        interval<int>::closed(3, 5)
    };
    EXPECT_EQ(s.size(), 1u);
    EXPECT_EQ(*s.begin()->upper_bound(), 5);
}

TEST(DisjointIntervals, TouchingBothOpenDoesNotMerge) {
    // [1, 3) and (3, 5] have a gap at 3: do NOT merge.
    disjoint_intervals<int> s{
        interval<int>::right_open(1, 3),
        interval<int>::left_open(3, 5)
    };
    EXPECT_EQ(s.size(), 2u);
}

TEST(DisjointIntervals, TouchingOneClosedMerges) {
    // [1, 3] ∪ (3, 5]. The point 3 is in the first, not the second,
    // but there is no gap: the result is [1, 5].
    disjoint_intervals<int> s{
        interval<int>::closed(1, 3),
        interval<int>::left_open(3, 5)
    };
    EXPECT_EQ(s.size(), 1u);
    EXPECT_EQ(*s.begin()->lower_bound(), 1);
    EXPECT_EQ(*s.begin()->upper_bound(), 5);
    EXPECT_TRUE(s.begin()->left_closed());
    EXPECT_TRUE(s.begin()->right_closed());
}

TEST(DisjointIntervals, MergeOfMixedOpenness) {
    // (1, 3] ∪ [3, 5): touches closed at 3, merges to (1, 5).
    disjoint_intervals<int> s{
        interval<int>::left_open(1, 3),
        interval<int>::right_open(3, 5)
    };
    EXPECT_EQ(s.size(), 1u);
    auto merged = *s.begin();
    EXPECT_EQ(*merged.lower_bound(), 1);
    EXPECT_EQ(*merged.upper_bound(), 5);
    EXPECT_FALSE(merged.left_closed());   // from (1, ...
    EXPECT_FALSE(merged.right_closed());  // from ..., 5)
}

// =============================================================================
// Point-set queries
// =============================================================================

TEST(DisjointIntervals, ContainsScalar) {
    disjoint_intervals<int> s{
        interval<int>::closed(0, 10),
        interval<int>::closed(20, 30)
    };
    EXPECT_TRUE(contains(s, 5));
    EXPECT_TRUE(contains(s, 25));
    EXPECT_FALSE(contains(s, 15));
    EXPECT_FALSE(contains(s, -1));
}

TEST(DisjointIntervals, TotalLengthFromTheIntervals) {
    disjoint_intervals<double> s{
        interval<double>::closed(20, 30),
        interval<double>::closed(0, 10)
    };
    double total = 0;
    for (auto const& i : s) total += *i.upper_bound() - *i.lower_bound();
    EXPECT_DOUBLE_EQ(total, 20.0);
}

TEST(DisjointIntervals, UnboundedEndsAreEmptyOptionals) {
    auto const outside = ~disjoint_intervals<double>{interval<double>::closed(3, 7)};
    ASSERT_EQ(outside.size(), 2u);
    auto it = outside.begin();
    EXPECT_FALSE(it->lower_bound().has_value());
    EXPECT_EQ(it->upper_bound(), 3.0);
    ++it;
    EXPECT_EQ(it->lower_bound(), 7.0);
    EXPECT_FALSE(it->upper_bound().has_value());
    // The same set, built from intervals with a missing bound.
    EXPECT_EQ(outside, (disjoint_intervals<double>{{7.0, std::nullopt, false}, {std::nullopt, 3.0, true, false}}));
}

TEST(DisjointIntervals, SmallestAndLargestInt) {
    constexpr int lo = std::numeric_limits<int>::min(), hi = std::numeric_limits<int>::max();
    disjoint_intervals<int> const ends{interval<int>::point(lo), interval<int>::point(hi)};
    EXPECT_FALSE(contains(~ends, lo));
    EXPECT_TRUE(contains(~ends, lo + 1));
    EXPECT_TRUE(contains(~ends, hi - 1));
    EXPECT_FALSE(contains(~ends, hi));
    EXPECT_EQ(~~ends, ends);
}

TEST(DisjointIntervals, NeedsOnlyAnOrder) {
    // A time has no numeric_limits, so there is no largest value to lean on.
    using std::chrono::hours;
    using time = std::chrono::sys_seconds;
    auto at = [](int h) { return time{hours{h}}; };
    disjoint_intervals<time> const work{interval<time>::closed(at(9), at(17))};
    disjoint_intervals<time> const lunch{interval<time>::right_open(at(12), at(13))};
    EXPECT_EQ(work - lunch, (disjoint_intervals<time>{interval<time>::right_open(at(9), at(12)),
                                                      interval<time>::closed(at(13), at(17))}));
}

// =============================================================================
// Boolean algebra laws
// =============================================================================
//
// We fix three concrete values and check each axiom. That is not a proof;
// the grid test at the end of the file covers touching and open ends.

namespace {

const disjoint_intervals<double> A{
    interval<double>::closed(0, 5),
    interval<double>::closed(10, 15)
};
const disjoint_intervals<double> B{
    interval<double>::closed(3, 12)
};
const disjoint_intervals<double> C{
    interval<double>::closed(-2, 2),
    interval<double>::closed(20, 25)
};

}  // namespace

TEST(Algebra, UnionCommutative) {
    EXPECT_EQ(A | B, B | A);
    EXPECT_EQ(A | C, C | A);
}

TEST(Algebra, IntersectionCommutative) {
    EXPECT_EQ(A & B, B & A);
    EXPECT_EQ(A & C, C & A);
}

TEST(Algebra, UnionAssociative) {
    EXPECT_EQ((A | B) | C, A | (B | C));
}

TEST(Algebra, IntersectionAssociative) {
    EXPECT_EQ((A & B) & C, A & (B & C));
}

TEST(Algebra, Distributive) {
    // A ∩ (B ∪ C) = (A ∩ B) ∪ (A ∩ C)
    EXPECT_EQ(A & (B | C), (A & B) | (A & C));
    // A ∪ (B ∩ C) = (A ∪ B) ∩ (A ∪ C)
    EXPECT_EQ(A | (B & C), (A | B) & (A | C));
}

TEST(Algebra, Idempotent) {
    EXPECT_EQ(A | A, A);
    EXPECT_EQ(A & A, A);
}

TEST(Algebra, Absorption) {
    EXPECT_EQ(A | (A & B), A);
    EXPECT_EQ(A & (A | B), A);
}

TEST(Algebra, DoubleComplement) {
    EXPECT_EQ(~~A, A);
}

TEST(Algebra, DeMorgan) {
    EXPECT_EQ(~(A | B), ~A & ~B);
    EXPECT_EQ(~(A & B), ~A | ~B);
}

TEST(Algebra, ComplementExcludesBoundary) {
    // ~[3, 7] should be (-inf, 3) ∪ (7, +inf). The endpoints 3 and 7 are
    // in [3, 7] and therefore NOT in its complement.
    disjoint_intervals<double> s{interval<double>::closed(3, 7)};
    auto c = ~s;
    EXPECT_FALSE(contains(c, 3.0));
    EXPECT_FALSE(contains(c, 7.0));
    EXPECT_TRUE(contains(c, 2.9999));
    EXPECT_TRUE(contains(c, 7.0001));
    // And ~(3, 7) includes 3 and 7.
    disjoint_intervals<double> o{interval<double>::open(3, 7)};
    auto co = ~o;
    EXPECT_TRUE(contains(co, 3.0));
    EXPECT_TRUE(contains(co, 7.0));
}

TEST(Algebra, DifferenceMatchesDefinition) {
    EXPECT_EQ(A - B, A & ~B);
}

TEST(Algebra, SymmetricDifferenceMatchesDefinition) {
    // A ^ B = (A - B) ∪ (B - A) = (A ∪ B) - (A ∩ B)
    EXPECT_EQ(A ^ B, (A - B) | (B - A));
    EXPECT_EQ(A ^ B, (A | B) - (A & B));
}

// =============================================================================
// Canonical form
// =============================================================================

TEST(Canonicalize, StressWithMixedOpenness) {
    std::vector<interval<double>> xs;
    for (int i = 0; i < 20; ++i) {
        xs.push_back(interval<double>::closed(i,     i + 2));
        xs.push_back(interval<double>::open(i + 1,   i + 3));
        xs.push_back(interval<double>::left_open(i,  i + 1));
        xs.push_back(interval<double>::right_open(i, i + 2));
    }
    auto s = disjoint_intervals<double>(std::move(xs));
    // The union collapses to a single interval spanning [0, 22].
    ASSERT_EQ(s.size(), 1u);
    EXPECT_EQ(*s.begin()->lower_bound(), 0.0);
    EXPECT_EQ(*s.begin()->upper_bound(), 22.0);
    EXPECT_TRUE(s.begin()->left_closed());
    EXPECT_FALSE(s.begin()->right_closed());  // last interval is open at 22
}

TEST(Canonicalize, EmptyInputProducesEmpty) {
    disjoint_intervals<int> s{};
    EXPECT_TRUE(s.empty());
    EXPECT_TRUE((~~s) == s);
}

TEST(Canonicalize, OneSetBuiltManyWays) {
    using I = interval<double>;
    using S = disjoint_intervals<double>;
    S const whole{I::closed(0, 5)};
    S const holed{I::right_open(0, 3), I::left_open(3, 5)};   // all but the point 3
    S const three{I::point(3)};
    EXPECT_EQ(holed | three, whole);
    EXPECT_EQ(whole - three, holed);
    EXPECT_EQ(whole - holed, three);
    EXPECT_EQ(whole ^ holed, three);
    EXPECT_EQ(~~holed, holed);
    EXPECT_NE(holed, whole);
}

// =============================================================================
// Every operation against a grid of points
// =============================================================================
//
// Endpoints are whole numbers from 0 to 6, so random intervals touch often.
// The points -1, -0.5, 0, ..., 7 then hit every endpoint, every gap between
// endpoints, and both outsides. Two sets are equal iff they agree on all of them.

TEST(Grid, RandomSetsAgreePointByPoint) {
    std::mt19937 rng{2019};
    auto below = [&](unsigned n) { return static_cast<int>(rng() % n); };
    auto random_set = [&] {
        std::vector<interval<double>> xs;
        for (int n = below(5); n > 0; --n)
            xs.emplace_back(below(7), below(7), below(2) == 0, below(2) == 0);
        disjoint_intervals<double> const s(xs);
        for (double x = -1; x <= 7; x += 0.5)
            EXPECT_EQ(contains(s, x), std::any_of(xs.begin(), xs.end(), [&](auto const& i) { return contains(i, x); }));
        return below(2) == 0 ? s : ~s;
    };
    disjoint_intervals<double> const none;
    for (int trial = 0; trial < 3000 && !HasFailure(); ++trial) {
        auto const a = random_set(), b = random_set();
        auto const either = a | b, both = a & b, only_a = a - b, just_one = a ^ b, not_a = ~a;
        bool same_points = true;
        for (double x = -1; x <= 7; x += 0.5) {
            bool const in_a = contains(a, x), in_b = contains(b, x);
            EXPECT_EQ(contains(either, x), in_a || in_b);
            EXPECT_EQ(contains(both, x), in_a && in_b);
            EXPECT_EQ(contains(only_a, x), in_a && !in_b);
            EXPECT_EQ(contains(just_one, x), in_a != in_b);
            EXPECT_EQ(contains(not_a, x), !in_a);
            same_points = same_points && in_a == in_b;
        }
        EXPECT_EQ(a == b, same_points);
        EXPECT_EQ(only_a | both, a);
        EXPECT_EQ(a | none, a);
        EXPECT_EQ(a & ~none, a);
        EXPECT_EQ(a | not_a, ~none);
        EXPECT_EQ(a & not_a, none);
        // Reading the intervals back and building again gives the same set.
        EXPECT_EQ(disjoint_intervals<double>(std::vector<interval<double>>(a.begin(), a.end())), a);
    }
}
