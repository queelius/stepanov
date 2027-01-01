#pragma once

/**
 * @file mod_int.hpp
 * @brief Modular integers - the foundation of modern cryptography
 *
 * power(mod_int<p>{g}, secret) is literally Diffie-Hellman key exchange.
 * power(mod_int<n>{m}, e) is RSA encryption.
 * power(mod_int<m>{base}, n) computes polynomial rolling hashes.
 *
 * All of cryptography rests on efficient modular exponentiation.
 */

#include <cstdint>

namespace peasant::examples {

template<int64_t Mod>
struct mod_int {
    int64_t v;

    constexpr mod_int() : v(0) {}
    constexpr mod_int(int64_t x) : v(((x % Mod) + Mod) % Mod) {}

    constexpr bool operator==(mod_int const&) const = default;

    constexpr mod_int operator+(mod_int o) const { return mod_int{v + o.v}; }
    constexpr mod_int operator-(mod_int o) const { return mod_int{v - o.v}; }
    constexpr mod_int operator-() const { return mod_int{-v}; }
    constexpr mod_int operator*(mod_int o) const { return mod_int{v * o.v}; }
};

// What power() needs besides operator*
template<int64_t M> constexpr mod_int<M> one(mod_int<M>)  { return mod_int<M>{1}; }

// Common moduli
using mod_1e9_7 = mod_int<1000000007>;  // Common competitive programming prime
using mod_1e9_9 = mod_int<1000000009>;  // Another common prime

} // namespace peasant::examples
