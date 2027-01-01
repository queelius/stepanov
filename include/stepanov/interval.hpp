// A reconstruction of the earlier disjoint_interval_set library, not its original code.
//
// Sets of points on a line, as a Boolean algebra. A set is stored as the sorted
// list of places where membership flips, called cuts. A cut lies just before a
// value or just after it, so [1, 3) has cuts before 1 and before 3, and the
// single point {5} has cuts before 5 and after 5. Integer sets stored this way
// are known as inversion lists.
//
//   disjoint_intervals<int> s{interval<int>::closed(1, 5), interval<int>::right_open(8, 10)};
//   for (auto i : ~s) ...   // (no end, 1), then (5, 8), then [10, no end)
//
// Two sets with equal lists hold the same points. The converse needs a value
// between any two values, and no least or greatest one. Over int, [1, 3] and
// [1, 4) hold the same integers but compare unequal, and (3, 4) is not empty().

#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <initializer_list>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace stepanov {

template<typename T>
concept endpoint = std::regular<T> && std::totally_ordered<T>;

// One interval. A missing bound means the interval has no end on that side.
// Every interval without points is stored as the same empty interval.
template<endpoint T>
class interval {
    std::optional<T> lower_, upper_;
    bool left_closed_ = false, right_closed_ = false;
    bool empty_ = true;

public:
    interval() = default;
    interval(std::optional<T> lower, std::optional<T> upper,
             bool left_closed = true, bool right_closed = true) {
        if (lower && upper && !(*lower < *upper)
            && !(*lower == *upper && left_closed && right_closed)) return;
        left_closed_ = lower && left_closed;
        right_closed_ = upper && right_closed;
        lower_ = std::move(lower);
        upper_ = std::move(upper);
        empty_ = false;
    }

    static interval closed(T a, T b)     { return {a, b, true, true}; }
    static interval open(T a, T b)       { return {a, b, false, false}; }
    static interval left_open(T a, T b)  { return {a, b, false, true}; }
    static interval right_open(T a, T b) { return {a, b, true, false}; }
    static interval point(T a)           { return {a, a, true, true}; }

    std::optional<T> lower_bound() const { return lower_; }
    std::optional<T> upper_bound() const { return upper_; }
    bool left_closed() const { return left_closed_; }
    bool right_closed() const { return right_closed_; }
    bool empty() const { return empty_; }

    friend bool empty(interval const& i) { return i.empty_; }
    friend bool contains(interval const& i, T const& x) {
        return !i.empty_
            && (!i.lower_ || *i.lower_ < x || (i.left_closed_ && *i.lower_ == x))
            && (!i.upper_ || x < *i.upper_ || (i.right_closed_ && x == *i.upper_));
    }
    friend bool operator==(interval const&, interval const&) = default;
};

template<endpoint T>
class disjoint_intervals {
    using set = disjoint_intervals;
    struct cut {
        T at;
        bool after;   // just after `at`, or just before it
        friend bool operator==(cut const&, cut const&) = default;
        friend bool operator<(cut const& a, cut const& b) {
            return a.at < b.at || (a.at == b.at && !a.after && b.after);
        }
    };
    bool starts_inside_ = false;   // is everything before the first cut a member?
    std::vector<cut> cuts_;        // strictly increasing; membership flips at each

    // Every Boolean operation is this one merge, O(n + m). It walks both lists
    // in order and cuts wherever keep(inside a, inside b) changes.
    template<typename Keep>
    static set merge(set const& a, set const& b, Keep keep) {
        set out;
        bool in_a = a.starts_inside_, in_b = b.starts_inside_;
        bool inside = out.starts_inside_ = keep(in_a, in_b);
        auto i = a.cuts_.begin(), j = b.cuts_.begin();
        while (i != a.cuts_.end() || j != b.cuts_.end()) {
            // Take the smaller cut, or both when they are equal.
            bool const take_a = j == b.cuts_.end() || (i != a.cuts_.end() && !(*j < *i));
            bool const take_b = i == a.cuts_.end() || (j != b.cuts_.end() && !(*i < *j));
            cut const& here = take_a ? *i : *j;
            if (take_a) { in_a = !in_a; ++i; }
            if (take_b) { in_b = !in_b; ++j; }
            if (keep(in_a, in_b) != inside) { inside = !inside; out.cuts_.push_back(here); }
        }
        return out;
    }

public:
    disjoint_intervals() = default;

    disjoint_intervals(interval<T> const& x) {
        if (x.empty()) return;
        if (auto a = x.lower_bound()) cuts_.push_back({*a, !x.left_closed()});
        else starts_inside_ = true;
        if (auto b = x.upper_bound()) cuts_.push_back({*b, x.right_closed()});
    }

    // Any list of intervals, in any order: unite the two halves, O(n log n).
    explicit disjoint_intervals(std::span<interval<T> const> xs) {
        auto const half = xs.size() / 2;
        if (half > 0) *this = set(xs.first(half)) | set(xs.subspan(half));
        else if (!xs.empty()) *this = xs[0];
    }
    disjoint_intervals(std::initializer_list<interval<T>> xs)
        : disjoint_intervals(std::span(xs.begin(), xs.size())) {}

    friend set operator|(set const& a, set const& b) { return merge(a, b, [](bool x, bool y) { return x || y; }); }
    friend set operator&(set const& a, set const& b) { return merge(a, b, [](bool x, bool y) { return x && y; }); }
    friend set operator-(set const& a, set const& b) { return merge(a, b, [](bool x, bool y) { return x && !y; }); }
    friend set operator^(set const& a, set const& b) { return merge(a, b, [](bool x, bool y) { return x != y; }); }
    friend set operator~(set s) { s.starts_inside_ = !s.starts_inside_; return s; }

    // Each cut that x has passed flips its membership once, O(log n).
    friend bool contains(set const& s, T const& x) {
        auto const passed = std::partition_point(s.cuts_.begin(), s.cuts_.end(),
            [&](cut const& c) { return c.at < x || (c.at == x && !c.after); }) - s.cuts_.begin();
        return s.starts_inside_ != (passed % 2 == 1);
    }

    friend bool operator==(set const&, set const&) = default;

    // Reading the intervals back, in order. Each one runs from a cut to the next.
    class iterator {
        std::vector<cut> const* cuts_ = nullptr;
        std::size_t upper_ = 0;   // index of this interval's upper cut
    public:
        using value_type = interval<T>;
        using difference_type = std::ptrdiff_t;
        iterator() = default;
        iterator(std::vector<cut> const& cuts, std::size_t upper) : cuts_(&cuts), upper_(upper) {}

        interval<T> operator*() const {
            cut const* a = upper_ > 0 ? &(*cuts_)[upper_ - 1] : nullptr;
            cut const* b = upper_ < cuts_->size() ? &(*cuts_)[upper_] : nullptr;
            return {a ? std::optional(a->at) : std::nullopt, b ? std::optional(b->at) : std::nullopt,
                    a && !a->after, b && b->after};
        }
        std::optional<interval<T>> operator->() const { return **this; }
        iterator& operator++() { upper_ += 2; return *this; }
        iterator operator++(int) { auto old = *this; ++*this; return old; }
        friend bool operator==(iterator const&, iterator const&) = default;
    };

    std::size_t size() const { return (cuts_.size() + starts_inside_ + 1) / 2; }
    bool empty() const { return size() == 0; }
    iterator begin() const { return {cuts_, starts_inside_ ? 0u : 1u}; }
    iterator end() const { return {cuts_, (starts_inside_ ? 0u : 1u) + 2 * size()}; }
};

// Two intervals share at most one interval.
template<endpoint T>
interval<T> intersect(interval<T> const& a, interval<T> const& b) {
    auto const both = disjoint_intervals<T>(a) & disjoint_intervals<T>(b);
    return both.empty() ? interval<T>{} : *both.begin();
}

} // namespace stepanov
