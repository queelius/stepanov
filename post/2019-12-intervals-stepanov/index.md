---
title: "Disjoint Intervals: Where 1D Buys You a Boolean Algebra"
date: 2019-12-15
draft: false
tags:
- C++
- generic-programming
- algorithms
- boolean-algebra
- computational-geometry
categories:
- Computer Science
- Mathematics
series:
- stepanov
series_weight: 4
math: true
description: A single interval is closed under intersection but not union or complement. A sorted, merged, canonical set of intervals is closed under all three. That simple canonical form is a property of one dimension and does not survive the move to two.
linked_project:
- stepanov
---
*A single interval is barely a thing. The right structure is a canonical set of disjoint intervals, and it turns out to be a Boolean algebra. This post builds it, checks the axioms, and names the trap that 1D lets you escape and 2D does not.*

## The Interval, Alone, Is Disappointing

Take a totally ordered set \\(T\\) (the integers, the reals, anything linearly ordered) and let \\(I\\) be a closed interval \\([a, b]\\) in \\(T\\). Two facts jump out immediately:

- The intersection of two intervals is another interval (possibly empty). So \\(I\\) is closed under \\(\cap\\).
- The union of two intervals is usually *not* an interval. \\([0, 3] \cup [5, 8]\\) has a gap, and no single interval represents it.
- The complement of an interval is usually *not* an interval either. The complement of \\([0, 10]\\) over \\(\mathbb{R}\\) is \\((-\infty, 0) \cup (10, \infty)\\), which is two intervals.

So \\(I\\) is not closed under union or complement. That closes the door on a Boolean algebra of individual intervals.

We escape by changing the object we work with. Instead of a single interval, take a *set* of intervals. The set
$$S = \lbrace [0, 3], [5, 8], [12, 20] \rbrace$$
is the natural answer. But we need to be careful about how we represent \\(S\\): a `std::vector<interval>` where someone could put \\([0, 3]\\) and \\([2, 10]\\) and \\([5, 8]\\) all in is not a useful representation. Three vectors that all describe the same underlying set would compare unequal.

The cure is a **canonical form**: one representation per value. Walk the line from left to right and write down every place where membership flips. Each such place is a **cut**, and it lies just before a value or just after it. The set \\([0, 3] \cup (5, 8]\\) has four cuts: before 0, after 3, after 5, after 8. Intervals that overlap, or meet with no gap, merge into one, and empty ones vanish, because membership does not flip there. One extra bit says whether the walk starts inside the set. The result is a sorted list of cuts, and it is the *only* such list describing the given union of points. Two canonical forms compare equal iff the underlying sets of points are equal.

That uniqueness needs a value between any two values and no first or last value, as in the rationals or the reals. Over `int`, \\([1, 3]\\) and \\([1, 4)\\) hold the same integers but have different cuts, so they compare unequal.

That is the core invariant. Everything that follows is a consequence.

## The Concept

```cpp
template<typename T>
concept endpoint = std::regular<T> && std::totally_ordered<T>;
```

We need the underlying value type to be **regular** (copyable, equality-comparable) and **totally ordered**. No other assumptions. No metric, no infinity, no arithmetic. Just order.

An interval that never ends on one side has no bound there. `lower_bound()` and `upper_bound()` return a `std::optional<T>`, and for a nonempty interval a missing value means unbounded. So the complement needs no \\(\pm\infty\\) and no largest representable value, and it works the same way for integers, strings and times.

## Endpoints Are Data, Not Decoration

The single most bug-prone thing about intervals is the handling of open and closed endpoints. It is tempting to treat open-vs-closed as a minor UI detail. It is not: the openness flags participate in the algebra.

Concretely, consider \\([0, 5]\\) and \\((5, 10]\\). At the point \\(5\\), the first interval contains it, the second does not. The union is \\([0, 10]\\), closed at both ends, because \\(5\\) is in the result via the first operand.

Now consider \\([0, 5)\\) and \\((5, 10]\\). The point \\(5\\) is in *neither*. These two intervals touch at \\(5\\) but are separated by the singleton gap \\(\lbrace 5 \rbrace\\). The union is \\([0, 5) \cup (5, 10]\\), two separate intervals.

The merge rule is: two intervals that touch at a point \\(x\\) merge iff at least one of them is closed at \\(x\\). If both are open there, they do not merge.

And the complement rule: at every finite boundary the openness *flips*. The complement of \\([3, 7]\\) is \\((-\infty, 3) \cup (7, \infty)\\): open at \\(3\\), open at \\(7\\), because the originals were closed there, and the endpoint is now excluded from the complement rather than included in the original. If you forget the flip, you end up with a "complement" that still contains the boundary points, and \\(A \cap \neg A\\) is no longer empty.

These two rules are what make the Boolean algebra work, and they are where every hand-rolled interval library I have ever read has a bug.

## The Sweep-Line Merge, and a Trap

All the work is in one merge. Walk the cuts of \\(A\\) and the cuts of \\(B\\) together from left to right, keeping track of whether you are inside \\(A\\) and whether you are inside \\(B\\). For the union, ask at each cut whether you are now inside either one, and write the cut down whenever the answer changes. Cuts that are equal are taken together, and that is all the merge rule needs. \\([0, 3)\\) ends at the cut before 3 and \\([3, 5]\\) starts at the same cut, so the answer does not change there and the two merge. \\((3, 5]\\) starts at the cut after 3, so the gap \\(\lbrace 3 \rbrace\\) stays.

To canonicalize an unsorted bag of intervals, split it in half, canonicalize each half, and take the union of the two. That is merge sort, and it runs in \\(O(n \log n)\\).

This header never sorts intervals. The other common way to canonicalize does: sort by lower endpoint, then sweep. If you write it that way, the trap is in the sort. The natural partial order on intervals is **containment**: \\(A \le B\\) iff \\(A \subseteq B\\). It is tempting to hand that to `std::sort` as a `std::less<interval>` specialization. This is Undefined Behavior.

`std::sort` requires a **strict weak ordering**: an irreflexive, transitive relation where "incomparable" is an equivalence relation. Containment is a partial order: two disjoint intervals \\([1, 3]\\) and \\([5, 7]\\) are incomparable and their "incomparability" is not transitive in the way `std::sort` requires. Feed containment to `std::sort` and it will, depending on implementation, loop forever, corrupt memory, or silently produce a wrong answer.

The fix: compare by a proper linear key. The cuts have one. Order them by value, and at the same value put "before" ahead of "after":

```cpp
friend bool operator<(cut const& a, cut const& b) {
    return a.at < b.at || (a.at == b.at && !a.after && b.after);
}
```

This is a strict weak order, so the merge is safe. Sorting intervals by their left cut is safe too: it is the lower endpoint, with closed-left before open-left at a tie. The containment relation still exists and is useful (for the subset test \\(\subseteq\\)), but it is *not* the `operator<` to sort or merge by. That distinction is the post's Stepanov moment: **one type can participate in multiple orders, and you have to pick the right one for the algorithm**.

## The Boolean Algebra

Once the canonical form is a maintained invariant, the set operations fall out:

$$A \cup B \qquad A \cap B \qquad \neg A \qquad A \setminus B \qquad A \oplus B$$

Each binary operation is the same merge with a different question at each cut. Union asks "inside \\(A\\) or inside \\(B\\)?", intersection "inside both?", difference "inside \\(A\\) but not \\(B\\)?", and symmetric difference "inside exactly one?". Complement needs no merge: it keeps every cut and flips the bit that says whether the walk starts inside.

Every one of these produces a canonical-form output, so the algebra is closed. And every one runs in \\(O(n + m)\\) on sorted input. That linearity is not a coincidence: it is what canonical form buys you.

The laws:

| Law | Statement |
|---|---|
| Commutativity | \\(A \cup B = B \cup A,\ A \cap B = B \cap A\\) |
| Associativity | \\((A \cup B) \cup C = A \cup (B \cup C),\ (A \cap B) \cap C = A \cap (B \cap C)\\) |
| Distributivity | \\(A \cap (B \cup C) = (A \cap B) \cup (A \cap C),\ A \cup (B \cap C) = (A \cup B) \cap (A \cup C)\\) |
| Identity | \\(A \cup \emptyset = A,\ A \cap U = A\\) |
| Complement | \\(A \cup \neg A = U,\ A \cap \neg A = \emptyset\\) |
| Idempotence | \\(A \cup A = A,\ A \cap A = A\\) |
| Absorption | \\(A \cup (A \cap B) = A,\ A \cap (A \cup B) = A\\) |
| De Morgan | \\(\neg(A \cup B) = \neg A \cap \neg B,\ \neg(A \cap B) = \neg A \cup \neg B\\) |

The tests exercise each of these against concrete values. Because canonical form is unique, equality is structural: `a == b` compares the two lists of cuts and the starting bit. A failed law shows up only if the values you try can break it, and closed intervals that never touch rarely do. So the tests also take thousands of random sets whose ends often touch, and compare every operation with a plain grid of points.

## Why One Dimension Is Special

Try the same construction in two dimensions. Replace each interval with an axis-aligned rectangle: two intervals, one per axis. Intersection still works (intersect each axis). But union does not.

The union of two overlapping rectangles is an L-shape, and an L-shape is not a rectangle. There is no canonical form "one rectangle per subset you want to represent". You can *decompose* the L-shape into a finite set of disjoint rectangles, but the decomposition is not unique (you can split it left-to-right or top-to-bottom). Without uniqueness, equality is not structural: two different lists of rectangles can describe the same region, so comparing representations no longer compares sets.

The complement shows where the real loss is. The complement of a rectangle is the plane with one rectangular hole. If boxes may be unbounded, as intervals were in 1D, that region is a union of four boxes (everything left of the hole, everything right of it, and the strips above and below it), so finite unions of boxes are closed under complement too, and as sets they still form a Boolean algebra. What does not survive is a cheap canonical representation. Keeping one needs a more expressive structure: slab decompositions, trapezoidal maps, BSP trees. Each of those has a proper academic literature behind it, and all of them have \\(O(n \log n)\\) or worse Boolean operations. That is Boost.Geometry territory, not a header-only toy.

So the punchline is:

> **1D admits a simple canonical form for any finite union of intervals: the sorted list of its cuts. 2D has no such list, because the edges of a region come in no single order.** That single fact is why `disjoint_intervals<T>` gets a Boolean algebra with structural equality and linear-time operations, and a list of disjoint rectangles does not.

## The Code in One Page

The full implementation is `include/stepanov/interval.hpp` in the [stepanov repository](https://github.com/queelius/stepanov). It is around 180 lines, including comments. The key pieces:

```cpp
// Two optional endpoints and two bits of openness.
template<endpoint T>
class interval { ... };

// A container that maintains canonical form as an invariant.
template<endpoint T>
class disjoint_intervals {
    using set = disjoint_intervals;
    struct cut { T at; bool after; ... };   // just before a value, or just after it
    bool starts_inside_ = false;
    std::vector<cut> cuts_;

    // The merge is the only non-trivial algorithm.
    template<typename Keep>
    static set merge(set const& a, set const& b, Keep keep);

public:
    // The Boolean algebra, as operators found by ADL.
    friend set operator|(set const& a, set const& b);   // union
    friend set operator&(set const& a, set const& b);   // intersection
    friend set operator~(set s);                        // complement
    friend set operator-(set const& a, set const& b);   // difference
    friend set operator^(set const& a, set const& b);   // symmetric difference
    ...
};
```

No parser, no formatter, no I/O. The point is the algebra, not the string handling.

## Things This Gives You

The practical payoff of a Boolean algebra is composition. If you need to express "all time slots that are not lunch, on weekdays, and when the conference room is free", you write

```cpp
(weekdays & not_lunch) - room_booked
```

and the canonical form takes care of every boundary condition for you. No manual merge loop, no comparison of endpoints, no "did I handle the case where two intervals touch at a point?" Same for IP allowlist/blocklist composition, sensor coverage gap analysis, test parameter coverage, and any other "union, intersection, complement, compose" workflow.

You also get a fast point query. `contains(s, x)` is a binary search over the cuts, so it is logarithmic: count the cuts that \\(x\\) has passed, and each one flips its membership. What you do *not* get is a cheap update when the set is large. Adding one interval merges the whole list again, where a tree would touch only a few nodes. But for modest sizes the vector layout beats any tree on constant factors, and the constant factors are what usually matter.

## Coda

Canonical form is one of Stepanov's recurring themes. Reduced fractions. Normalized floating-point numbers. Sorted and deduped sequences. In every case the move is the same: one representation per value, invariant maintained by every operation, and equality becomes structural.

Disjoint intervals are a small, self-contained case of the same pattern, and because they land in one dimension they reach all the way to a Boolean algebra. They are the deepest thing 1D gives you, and the reason to stay in 1D when you can.
