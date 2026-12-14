#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <utility>

#include "algorithm/math_constant.h"

namespace qstorm::qtz {

struct ms {
  double x       = 0.0;
  constexpr ms() = default;
  explicit constexpr ms(double val) : x(val) {}
  constexpr     operator double() const { return x; }
  constexpr ms& operator=(double val) {
    x = val;
    return *this;
  }
};

struct hz {
  double z       = 0.0;
  constexpr hz() = default;
  explicit constexpr hz(double val) : z(val) {}
  constexpr     operator double() const { return z; }
  constexpr hz& operator=(double val) {
    z = val;
    return *this;
  }
};

struct db {
  enum class Scale : std::uint8_t { log = 0, lin = 1, wave = 2, pow = 3 };
  static constexpr Scale log  = Scale::log;
  static constexpr Scale lin  = Scale::lin;
  static constexpr Scale wave = Scale::wave;
  static constexpr Scale pow  = Scale::pow;

  double       y     = 0.0;
  Scale        scale = log;
  std::uint8_t bits  = 0;

  constexpr db() = default;
  explicit constexpr db(double val, Scale s = log, std::uint8_t depth = 0)
    : y(val), scale(s), bits(depth) {}

  operator double() const { return in_log(); }

  double operator[](Scale target) const {
    if (scale == target) return y;
    if (target == log) return in_log();
    if (target == pow) {
      if (scale == lin || scale == wave) return y * y;
      return std::pow(10.0, y / 10.0);
    }
    if (scale == lin || scale == wave) return target == lin ? std::abs(y) : y;
    if (scale == pow) return std::sqrt(std::max(0.0, y));
    return std::pow(10.0, y / 20.0);
  }

  constexpr db& operator=(double val) {
    y     = val;
    scale = log;
    bits  = 0;
    return *this;
  }

 private:
  double in_log() const {
    double level = y;
    if (scale == pow)
      level = 10.0 * std::log10(y);
    else if (scale == lin || scale == wave)
      level = 20.0 * std::log10(std::abs(y));
    if (level == -k::INF<> && bits > 0) {
      const double b = bits;
      return -b * k::DbPerBit;
    }
    return level;
  }
};

struct ch {
  enum class Layout : std::uint8_t { mono = 0, stereo = 1, mid_side = 2, plane = 3 };
  static constexpr Layout mono     = Layout::mono;
  static constexpr Layout stereo   = Layout::stereo;
  static constexpr Layout mid_side = Layout::mid_side;
  static constexpr Layout plane    = Layout::plane;

  enum class Slot : std::uint8_t { left = 0, right = 1, mid = 2, side = 3 };
  static constexpr Slot left  = Slot::left;
  static constexpr Slot right = Slot::right;
  static constexpr Slot mid   = Slot::mid;
  static constexpr Slot side  = Slot::side;
};

template <typename Owner>
struct GridIter {
  using iterator_concept = std::random_access_iterator_tag;
  using difference_type  = std::ptrdiff_t;
  using value_type       = decltype(std::declval<Owner&>().point(std::size_t{}));

  Owner*      owner = nullptr;
  std::size_t i     = 0;

  constexpr GridIter() = default;
  constexpr GridIter(Owner* o, std::size_t idx) : owner(o), i(idx) {}

  value_type operator*() const { return owner->point(i); }
  value_type operator[](difference_type n) const { return owner->point(i + n); }

  constexpr GridIter& operator++() {
    ++i;
    return *this;
  }
  constexpr GridIter operator++(int) {
    const GridIter prev = *this;
    ++i;
    return prev;
  }
  constexpr GridIter& operator--() {
    --i;
    return *this;
  }
  constexpr GridIter operator--(int) {
    const GridIter prev = *this;
    --i;
    return prev;
  }
  constexpr GridIter& operator+=(difference_type n) {
    i += n;
    return *this;
  }
  constexpr GridIter& operator-=(difference_type n) {
    i -= n;
    return *this;
  }

  friend constexpr GridIter        operator+(GridIter it, difference_type n) { return it += n; }
  friend constexpr GridIter        operator+(difference_type n, GridIter it) { return it += n; }
  friend constexpr GridIter        operator-(GridIter it, difference_type n) { return it -= n; }
  friend constexpr difference_type operator-(const GridIter& a, const GridIter& b) {
    const difference_type ai = a.i;
    const difference_type bi = b.i;
    return ai - bi;
  }
  friend constexpr bool operator==(const GridIter& a, const GridIter& b) { return a.i == b.i; }
  friend constexpr auto operator<=>(const GridIter& a, const GridIter& b) { return a.i <=> b.i; }
};

struct Qtz {
  std::size_t n   = 0;    // grid points
  double      rho = 1.0;  // grid points per axis unit
  double      pos = 0.0;  // coordinate at grid index 0

  constexpr double      step() const { return 1.0 / rho; }
  constexpr double      span() const { return n / rho; }
  constexpr double      lo() const { return pos; }
  constexpr double      hi() const { return pos + span(); }
  constexpr std::size_t size() const { return n; }
  constexpr bool        empty() const { return n == 0; }
  constexpr double      coord(std::size_t k) const { return pos + k / rho; }
  constexpr double      width(std::size_t) const { return step(); }
  std::int64_t          index(double x) const { return std::llround((x - pos) * rho); }
  std::size_t           count(double delta) const { return std::llround(delta * rho); }

  std::size_t clamp_index(double x) const {
    if (n == 0) return 0;
    const std::int64_t last = n - 1;
    return std::clamp<std::int64_t>(index(x), 0, last);
  }

  constexpr double operator[](std::size_t i) const { return coord(i); }
  constexpr double point(std::size_t i) const { return coord(i); }

  Qtz slice(double x0, double x1) const {
    const std::int64_t hi_n = n;
    const std::int64_t i0   = std::clamp<std::int64_t>(index(x0), 0, hi_n);
    const std::int64_t i1   = std::clamp<std::int64_t>(index(x1), i0, hi_n);
    const std::size_t  len  = i1 - i0;
    const std::size_t  base = i0;
    return {len, rho, coord(base)};
  }

  static constexpr Qtz unit() { return {1, 1.0, 0.0}; }

  constexpr GridIter<const Qtz> begin() const { return {this, 0}; }
  constexpr GridIter<const Qtz> end() const { return {this, n}; }
};
}

namespace qstorm {
using qtz::ch;
using qtz::db;
using qtz::hz;
using qtz::ms;
using qtz::Qtz;
}
