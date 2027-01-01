# stepanov

My C++ generics, following Alex Stepanov's philosophy: find the algebra a type obeys, and the algorithms follow. This is a small header-only C++20 library, together with the posts that explain it.

```cpp
#include <stepanov/power.hpp>

// 2x2 matrices can be multiplied, and the identity matrix is their one.
struct mat2 {
    long long a, b, c, d;
    constexpr mat2 operator*(mat2 const& m) const {
        return {a*m.a + b*m.c, a*m.b + b*m.d,
                c*m.a + d*m.c, c*m.b + d*m.d};
    }
};
constexpr mat2 one(mat2 const&) { return {1, 0, 0, 1}; }

int main() {
    static_assert(stepanov::power(3, 4) == 81);

    // The same function gives the 50th Fibonacci number in 8 multiplications.
    static_assert(stepanov::power(mat2{1, 1, 1, 0}, 50).b == 12586269025);
}
```

## Install

There is nothing to build. Put the `include` folder on your include path and compile as C++20:

```bash
git clone https://github.com/queelius/stepanov
g++ -std=c++20 -Istepanov/include main.cpp
```

With CMake, fetch it:

```cmake
include(FetchContent)
FetchContent_Declare(stepanov
    GIT_REPOSITORY https://github.com/queelius/stepanov
    GIT_TAG main)
FetchContent_MakeAvailable(stepanov)
target_link_libraries(my_program PRIVATE stepanov::stepanov)
```

Or install it once:

```bash
cmake -B build -DSTEPANOV_TESTS=OFF
cmake --install build --prefix ~/.local
```

and find it from any project, with `-DCMAKE_PREFIX_PATH=$HOME/.local` if CMake does not look there:

```cmake
find_package(stepanov REQUIRED)
target_link_libraries(my_program PRIVATE stepanov::stepanov)
```

## Two more examples

Sets of intervals, with union, intersection, difference and complement:

```cpp
#include <stepanov/interval.hpp>
#include <cassert>

int main() {
    using set = stepanov::disjoint_intervals<double>;
    set day{{9, 17}};
    set busy{{9, 10.5}, {10, 12}, {14, 15}};  // [9, 12] and [14, 15]
    set open = day - busy;                    // (12, 14) and (15, 17]

    assert(busy.size() == 2);
    assert(open.size() == 2);
    assert(contains(open, 13));
    assert(!contains(open, 12));
}
```

Exact derivatives of ordinary code, by running it on dual numbers:

```cpp
#include <stepanov/dual.hpp>
#include <cassert>

int main() {
    auto f = [](auto x) { return x*x*x - 3.0*x + 1.0; };
    auto [value, slope] = stepanov::differentiate(f, 2.0);

    assert(value == 3.0);
    assert(slope == 9.0);  // 3x^2 - 3 at x = 2
}
```

## Headers

Each is `#include <stepanov/NAME.hpp>`, in namespace `stepanov`.

| Header | What it gives you | Explained in |
|--------|-------------------|--------------|
| `power` | `x` to the `n` for anything with `*` and an identity | [One Algorithm, Infinite Powers](post/2019-03-peasant-stepanov/index.md) |
| `modular` | `mod_int<N>`, integers modulo a compile-time N (GCC or Clang, 64-bit) | [Modular Arithmetic as Rings](post/2019-06-modular-stepanov/index.md) |
| `prime` | Exact primality test for 64-bit integers, and Miller-Rabin with an error bound (GCC or Clang, 64-bit) | [Is It Prime?](post/2019-09-miller-rabin-stepanov/index.md) |
| `interval` | `interval<T>` and `disjoint_intervals<T>`, a Boolean algebra of sets | [Disjoint Intervals](post/2019-12-intervals-stepanov/index.md) |
| `rational` | `rat<T>`, exact fractions that throw on overflow (GCC or Clang, 64-bit) | [Exact Rational Arithmetic](post/2020-02-rational-stepanov/index.md) |
| `polynomial` | Sparse polynomials: division, GCD, evaluation, roots | [Polynomials as Euclidean Domains](post/2020-07-polynomials-stepanov/index.md) |
| `matrix` | `matrix<T>` with LU, solve, inverse, determinant and Cholesky | [Teaching Linear Algebra](post/2021-03-elementa-stepanov/index.md) |
| `dual` | `dual<T>` and Taylor jets: derivatives in forward mode | [Forward-Mode Automatic Differentiation](post/2021-09-dual-stepanov/index.md) |
| `finite_diff` | Approximate derivatives, in namespace `stepanov::finite_diff` | [Numerical Differentiation](post/2022-04-finite-diff-stepanov/index.md) |
| `autodiff` | `grad(f)` for functions of matrices: derivatives in reverse mode | [Reverse-Mode Automatic Differentiation](post/2023-01-autodiff-stepanov/index.md) |
| `integrate` | Integrals by Simpson, Gauss-Legendre and adaptive rules | [Numerical Integration](post/2023-08-integration-stepanov/index.md) |
| `accumulator` | Running statistics that can be merged and combined | [Streaming Statistics](post/2026-03-accumulator-stepanov/index.md) |
| `algebra` | The concepts `ring`, `field` and `ordered_field` that the others use | |

`interval` is a reconstruction of my retired `disjoint_interval_set` library, not its original code.

The code is written to be read. It is tested, but it is not tuned for speed.

## Posts

The posts are also at [metafunctor.com](https://metafunctor.com). Those in the table above use the library headers. These keep their own code beside them, or have none:

| Post | Code beside it |
|------|----------------|
| [One Algorithm, Infinite Powers](post/2019-03-peasant-stepanov/index.md) | 15 types for `power`, in `examples/` |
| [Runtime Polymorphism Without Inheritance](post/2024-02-type-erasure-stepanov/index.md) | `any_regular.hpp`, `any_vector.hpp` |
| [Differentiation: Three Ways](post/2025-01-differentiation-stepanov/index.md) | |
| [Seeing Structure First](post/2026-01-18-synthesis-stepanov/index.md) | |
| [Duality: The Hidden Structure of Opposites](post/2026-01-19-duality-stepanov/index.md) | |
| [Semirings: One Algorithm, Six Graph Problems](post/2026-03-semiring-stepanov/index.md) | `semiring.hpp` |
| [Lattices: Fixed Points and Iteration](post/2026-03-lattice-stepanov/index.md) | `lattice.hpp` |
| [Homomorphisms: The Maps Between Structures](post/2026-03-homomorphism-stepanov/index.md) | `homomorphism.hpp` |
| [Free Algebras: Why Lists and Polynomials Are Universal](post/2026-03-free-algebra-stepanov/index.md) | `free_algebra.hpp` |
| [Bits Follow Types](post/2026-05-codecs-functors-stepanov/index.md) | `codecs_functors.hpp` |
| [When Lists Become Bits](post/2026-05-prefix-free-stepanov/index.md) | `prefix_free.hpp` |

`lib/mutatio` is a separate small library for the post [Choosing the Algebra](https://metafunctor.com/post/2025-11-30-cbt/): `#include <mutatio.hpp>` with `-Ilib/mutatio/include`.

## Tests

```bash
cmake -B build
cmake --build build
ctest --test-dir build
```

The first run downloads GoogleTest. The tests also compile the programs on this page and the complete programs in the posts.

## Retired code

limes, alea, alga and the older copies of elementa, gradator and polynomials are at commit 286f111: `git show 286f111:lib/`. A larger and older library, with FFT, Fenwick trees and continued fractions, is at commit 514f6ca: `git show 514f6ca:include/stepanov/`.

## Author

**Alex Towell**, [metafunctor.com](https://metafunctor.com), [queelius@gmail.com](mailto:queelius@gmail.com)

## License

MIT

**Not settled yet.** This page says MIT, but the [LICENSE](LICENSE) file is GPL-3.0.
