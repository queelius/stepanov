#pragma once

/**
 * @file str_repeat.hpp
 * @brief String repetition via the peasant algorithm
 *
 * power(str_rep{"ab"}, 1000) builds "abab...ab" (2000 chars) in O(log n) concatenations.
 *
 * Instead of 1000 concatenations, we do ~10:
 *   "ab" → "abab" → "abababab" → ... → "ab"×1000
 *
 * This is the same algorithm, just with string concatenation as the operation.
 */

#include <string>
#include <utility>

namespace peasant::examples {

// Wrapper to give std::string the right algebraic interface
struct str_rep {
    std::string s;

    str_rep() : s() {}
    str_rep(std::string str) : s(std::move(str)) {}
    str_rep(const char* str) : s(str) {}

    bool operator==(str_rep const& o) const { return s == o.s; }

    // "Multiplication" is concatenation
    str_rep operator*(str_rep const& o) const { return str_rep{s + o.s}; }

    size_t size() const { return s.size(); }
    const std::string& str() const { return s; }
};

// What power() needs besides operator*
inline str_rep one(str_rep)  { return str_rep{""}; }  // Empty string is identity for concat

} // namespace peasant::examples
