# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Stepanov is a pedagogical monorepo exploring generic programming and algorithmic mathematics, inspired by Alex Stepanov's principle: **algorithms arise from algebraic structure**. It has two parts:

1. **`include/stepanov/`** - a small header-only C++20 library, in namespace `stepanov`
2. **`post/`** - the blog posts that explain it, each demonstrating one idea with minimal C++ code

## Build Commands

One CMake file at the root builds every test and example program:

```bash
cmake -B build
cmake --build build
ctest --test-dir build --output-on-failure

# Single test
./build/test_power
```

Any `.cpp` file under `post/` or `lib/` is picked up as a test by itself. `scripts/check_programs.py` compiles and runs the complete programs in the README and in each `index.md`, and is one of the tests.

## Architecture

### The library (`include/stepanov/`)

- There is one copy of each idea. A post that explains a library header includes it from here. Code that only teaches stays beside its post.
- Every header compiles alone, and all of them compile together. A header's test includes it first, which checks the former.
- `power.hpp` has the only repeated squaring here. Give a type `operator*` and `one(x)` and call it. (`lib/mutatio` stands alone and has its own loop.)
- `algebra.hpp` holds the concepts that more than one header needs.
- `finite_diff` has its own namespace, because `dual` also has `gradient`, `jacobian` and `hessian`.
- Another project can use the library by include path, FetchContent or `find_package(stepanov)`. The tests are off in that case.

### `lib/mutatio`

A separate small library for the post at metafunctor.com/post/2025-11-30-cbt. That page uses `<mutatio.hpp>` and the names in it, so keep them.

### Blog posts (`post/`)

Post directories use the naming convention `YYYY-MM-topic-stepanov/`. Each has `index.md` (article) and its tests. All code is C++20 and the tests use GoogleTest. The published site uses the folder names, so keep them.

| Directory | Topic | Library header |
|-----------|-------|----------------|
| `2019-03-peasant-stepanov/` | Russian peasant algorithm, 15 monoid examples | `power` |
| `2019-06-modular-stepanov/` | Integers mod N as rings | `modular` |
| `2019-09-miller-rabin-stepanov/` | Probabilistic primality testing | `prime` |
| `2019-12-intervals-stepanov/` | Disjoint intervals as a Boolean algebra, canonical form, the strict-weak-ordering trap | `interval` |
| `2020-02-rational-stepanov/` | Exact fraction arithmetic, GCD | `rational` |
| `2020-07-polynomials-stepanov/` | Polynomial arithmetic, Euclidean domains | `polynomial` |
| `2021-03-elementa-stepanov/` | Pedagogical linear algebra | `matrix` |
| `2021-09-dual-stepanov/` | Forward-mode autodiff via dual numbers | `dual` |
| `2022-04-finite-diff-stepanov/` | Numerical differentiation | `finite_diff` |
| `2023-01-autodiff-stepanov/` | Reverse-mode autodiff | `autodiff` |
| `2023-08-integration-stepanov/` | Numerical quadrature | `integrate` |
| `2024-02-type-erasure-stepanov/` | Sean Parent's value-semantic polymorphism | - |
| `2025-01-differentiation-stepanov/` | Article only (no code) | - |
| `2026-01-18-synthesis-stepanov/` | Article only (no code) | - |
| `2026-01-19-duality-stepanov/` | Article only (no code) | - |
| `2026-03-accumulator-stepanov/` | Online statistics as monoids, parallel composition | `accumulator` |
| `2026-03-semiring-stepanov/` | Semirings, graph algorithms via matrix power | `power` |
| `2026-03-lattice-stepanov/` | Lattices, fixed-point iteration, abstract interpretation | - |
| `2026-03-homomorphism-stepanov/` | Structure-preserving maps, fold as universal homomorphism | - |
| `2026-03-free-algebra-stepanov/` | Free monoids, universal property, fold as theorem | - |

## Core Design Pattern

Types satisfy concepts by providing free functions discoverable via ADL:

```cpp
x * x         // an associative product
one(x)        // its identity
```

Any type providing these works with `power()`. Semirings add `+` and `zero(x)`.

## Code Style

- **Identifiers**: `snake_case` for all names
- **Template parameters**: `PascalCase`
- **Generic algorithms**: Free functions over member functions, discoverable via ADL
- **Constexpr**: Where mathematically meaningful
- **C++ standard**: C++20

## Philosophy

- **Minimal**: Each implementation is ~100-400 lines
- **Pedagogical**: Code teaches principles, not production patterns
- **Self-contained**: Each post can be read on its own
- **Algebraic**: Structure determines algorithms (Stepanov's insight)
