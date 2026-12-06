#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <ranges>
#include <span>
#include <utility>

#include "algorithm/math_constant.h"

namespace qstorm::qtz {

struct ms {
  double x = 0.0;

  constexpr ms() = default;
  constexpr ms(double val) : x(val) {}
  constexpr     operator double() const { return x; }
  constexpr ms& operator=(double val) {
    x = val;
    return *this;
  }
};

struct hz {
  double z = 0.0;

  constexpr hz() = default;
  constexpr hz(double val) : z(val) {}
  constexpr     operator double() const { return z; }
  constexpr hz& operator=(double val) {
    z = val;
    return *this;
  }
};

struct db {
  enum class Scale : uint8_t { log = 0, lin = 1, wave = 2, pow = 3 };

  static constexpr Scale log  = Scale::log;
  static constexpr Scale lin  = Scale::lin;
  static constexpr Scale wave = Scale::wave;
  static constexpr Scale pow  = Scale::pow;

  double  y     = 0.0;
  Scale   scale = log;
  uint8_t bits  = 0;

  constexpr db() = default;
  constexpr db(double val, Scale s = log, uint8_t depth = 0) : y(val), scale(s), bits(depth) {}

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
    if (level == -k::INF<> && bits > 0) return -static_cast<double>(bits) * k::DbPerBit;
    return level;
  }
};

struct ch {
  enum class Layout : uint8_t { mono = 0, stereo = 1, mid_side = 2, plane = 3 };
  enum class Slot : uint8_t { left = 0, right = 1, mid = 2, side = 3 };

  static constexpr Layout mono     = Layout::mono;
  static constexpr Layout stereo   = Layout::stereo;
  static constexpr Layout mid_side = Layout::mid_side;
  static constexpr Layout plane    = Layout::plane;

  static constexpr Slot left  = Slot::left;
  static constexpr Slot right = Slot::right;
  static constexpr Slot mid   = Slot::mid;
  static constexpr Slot side  = Slot::side;
};

template <typename Owner>
struct GridIter {
  using iterator_concept = std::random_access_iterator_tag;
  using difference_type  = std::ptrdiff_t;
  using value_type       = decltype(std::declval<Owner&>().point(size_t{}));

  Owner* owner = nullptr;
  size_t i     = 0;

  constexpr GridIter() = default;
  constexpr GridIter(Owner* o, size_t idx) : owner(o), i(idx) {}

  value_type operator*() const { return owner->point(i); }
  value_type operator[](difference_type n) const {
    return owner->point(static_cast<size_t>(static_cast<difference_type>(i) + n));
  }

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
    i = static_cast<size_t>(static_cast<difference_type>(i) + n);
    return *this;
  }
  constexpr GridIter& operator-=(difference_type n) {
    i = static_cast<size_t>(static_cast<difference_type>(i) - n);
    return *this;
  }

  friend constexpr GridIter        operator+(GridIter it, difference_type n) { return it += n; }
  friend constexpr GridIter        operator+(difference_type n, GridIter it) { return it += n; }
  friend constexpr GridIter        operator-(GridIter it, difference_type n) { return it -= n; }
  friend constexpr difference_type operator-(const GridIter& a, const GridIter& b) {
    return static_cast<difference_type>(a.i) - static_cast<difference_type>(b.i);
  }
  friend constexpr bool operator==(const GridIter& a, const GridIter& b) { return a.i == b.i; }
  friend constexpr auto operator<=>(const GridIter& a, const GridIter& b) { return a.i <=> b.i; }
};

struct Qtz {
  size_t n   = 0;    // grid points
  double rho = 1.0;  // grid points per axis unit
  double pos = 0.0;  // coordinate at grid index 0

  constexpr double step() const { return 1.0 / rho; }
  constexpr double span() const { return static_cast<double>(n) / rho; }
  constexpr double lo() const { return pos; }
  constexpr double hi() const { return pos + span(); }
  constexpr size_t size() const { return n; }
  constexpr bool   empty() const { return n == 0; }

  int64_t index(double coord) const { return std::llround((coord - pos) * rho); }
  size_t  count(double delta) const { return static_cast<size_t>(std::llround(delta * rho)); }

  size_t clamp_index(double coord) const {
    if (n == 0) return 0;
    const int64_t idx = index(coord);
    return static_cast<size_t>(std::clamp<int64_t>(idx, 0, static_cast<int64_t>(n - 1)));
  }

  constexpr double operator[](size_t i) const { return pos + static_cast<double>(i) / rho; }
  constexpr double point(size_t i) const { return (*this)[i]; }

  Qtz slice(double x0, double x1) const {
    const int64_t i0 = std::clamp<int64_t>(index(x0), 0, static_cast<int64_t>(n));
    const int64_t i1 = std::clamp<int64_t>(index(x1), i0, static_cast<int64_t>(n));
    return {static_cast<size_t>(i1 - i0), rho, (*this)[static_cast<size_t>(i0)]};
  }

  static constexpr Qtz unit() { return {1, 1.0, 0.0}; }
  static constexpr Qtz nyquist(double sample_rho) { return {1, 2.0 / sample_rho, 0.0}; }

  constexpr GridIter<const Qtz> begin() const { return {this, 0}; }
  constexpr GridIter<const Qtz> end() const { return {this, n}; }
};

template <typename Owner>
class FrameView {
  using Val = decltype(std::declval<Owner&>().frame_point(size_t{}, size_t{}).y);

  Owner* spc_ = nullptr;
  size_t row_ = 0;

 public:
  struct Iter {
    using iterator_concept = std::random_access_iterator_tag;
    using difference_type  = std::ptrdiff_t;
    using value_type       = k::pt<hz, Val>;

    Owner* spc = nullptr;
    size_t row = 0;
    size_t k   = 0;

    value_type operator*() const { return spc->frame_point(row, k); }
    value_type operator[](difference_type n) const {
      return spc->frame_point(row, static_cast<size_t>(static_cast<difference_type>(k) + n));
    }
    constexpr Iter& operator++() {
      ++k;
      return *this;
    }
    constexpr Iter operator++(int) {
      const Iter prev = *this;
      ++k;
      return prev;
    }
    constexpr Iter& operator--() {
      --k;
      return *this;
    }
    constexpr Iter operator--(int) {
      const Iter prev = *this;
      --k;
      return prev;
    }
    constexpr Iter& operator+=(difference_type n) {
      k = static_cast<size_t>(static_cast<difference_type>(k) + n);
      return *this;
    }
    constexpr Iter& operator-=(difference_type n) {
      k = static_cast<size_t>(static_cast<difference_type>(k) - n);
      return *this;
    }
    friend constexpr Iter            operator+(Iter it, difference_type n) { return it += n; }
    friend constexpr Iter            operator+(difference_type n, Iter it) { return it += n; }
    friend constexpr Iter            operator-(Iter it, difference_type n) { return it -= n; }
    friend constexpr difference_type operator-(const Iter& a, const Iter& b) {
      return static_cast<difference_type>(a.k) - static_cast<difference_type>(b.k);
    }
    friend constexpr bool operator==(const Iter& a, const Iter& b) { return a.k == b.k; }
    friend constexpr auto operator<=>(const Iter& a, const Iter& b) { return a.k <=> b.k; }
  };

  constexpr FrameView() = default;
  constexpr FrameView(Owner* s, size_t r) : spc_(s), row_(r) {}

  ms             x() const { return ms{spc_->qx_[row_]}; }
  size_t         size() const { return spc_->qz_.n; }
  bool           empty() const { return spc_->qz_.n == 0; }
  Iter           begin() const { return {spc_, row_, 0}; }
  Iter           end() const { return {spc_, row_, spc_->qz_.n}; }
  k::pt<hz, Val> operator[](size_t k) const { return spc_->frame_point(row_, k); }
};

template <typename Owner>
class BinView {
  using Val = decltype(std::declval<Owner&>().bin_point(size_t{}, size_t{}).y);

  Owner* spc_ = nullptr;
  size_t col_ = 0;

 public:
  struct Iter {
    using iterator_concept = std::random_access_iterator_tag;
    using difference_type  = std::ptrdiff_t;
    using value_type       = k::pt<ms, Val>;

    Owner* spc = nullptr;
    size_t col = 0;
    size_t i   = 0;

    value_type operator*() const { return spc->bin_point(i, col); }
    value_type operator[](difference_type n) const {
      return spc->bin_point(static_cast<size_t>(static_cast<difference_type>(i) + n), col);
    }
    constexpr Iter& operator++() {
      ++i;
      return *this;
    }
    constexpr Iter operator++(int) {
      const Iter prev = *this;
      ++i;
      return prev;
    }
    constexpr Iter& operator--() {
      --i;
      return *this;
    }
    constexpr Iter operator--(int) {
      const Iter prev = *this;
      --i;
      return prev;
    }
    constexpr Iter& operator+=(difference_type n) {
      i = static_cast<size_t>(static_cast<difference_type>(i) + n);
      return *this;
    }
    constexpr Iter& operator-=(difference_type n) {
      i = static_cast<size_t>(static_cast<difference_type>(i) - n);
      return *this;
    }
    friend constexpr Iter            operator+(Iter it, difference_type n) { return it += n; }
    friend constexpr Iter            operator+(difference_type n, Iter it) { return it += n; }
    friend constexpr Iter            operator-(Iter it, difference_type n) { return it -= n; }
    friend constexpr difference_type operator-(const Iter& a, const Iter& b) {
      return static_cast<difference_type>(a.i) - static_cast<difference_type>(b.i);
    }
    friend constexpr bool operator==(const Iter& a, const Iter& b) { return a.i == b.i; }
    friend constexpr auto operator<=>(const Iter& a, const Iter& b) { return a.i <=> b.i; }
  };

  constexpr BinView() = default;
  constexpr BinView(Owner* s, size_t c) : spc_(s), col_(c) {}

  hz             z() const { return hz{spc_->qz_[col_]}; }
  size_t         size() const { return spc_->qx_.n; }
  bool           empty() const { return spc_->qx_.n == 0; }
  Iter           begin() const { return {spc_, col_, 0}; }
  Iter           end() const { return {spc_, col_, spc_->qx_.n}; }
  k::pt<ms, Val> operator[](size_t i) const { return spc_->bin_point(i, col_); }
};

template <typename Y = double>
class Spectrum {
 public:
  struct Header {
    Qtz        qx{};
    Qtz        qz     = Qtz::unit();
    int32_t    bits   = 24;
    db::Scale  scale  = db::log;
    ch::Layout layout = ch::mono;
    uint16_t   pad    = 0;
    uint64_t   nc     = 0;
  };
  static_assert(sizeof(Header) == 64);

  struct Cell {
    Y*        slot  = nullptr;
    int       bits  = 24;
    db::Scale scale = db::log;

           operator db() const { return decode_cell(*slot, bits, scale); }
           operator double() const { return static_cast<double>(static_cast<db>(*this)); }
    double operator[](db::Scale target) const { return static_cast<db>(*this)[target]; }

    const Cell& operator=(const db& val) const {
      *slot = encode_cell(val, bits, scale);
      return *this;
    }
    const Cell& operator=(double val) const {
      *slot = encode_cell(db{val, scale, static_cast<uint8_t>(bits)}, bits, scale);
      return *this;
    }
    const Cell& operator=(const Cell& other) const { return *this = static_cast<db>(other); }
  };

  class Resampler {
    const Spectrum* spc_        = nullptr;
    double          target_rho_ = 0.0;
    const vvec<>*   phase_      = nullptr;
    int64_t         np_         = 1;
    int64_t         reach_      = 0;
    Qtz             fine_{};

   public:
    Resampler() = default;

    Resampler(const Spectrum* spc, double target_rho) : spc_(spc), target_rho_(target_rho) {
      if (spc_ && !spc_->empty() && target_rho_ != spc_->qx_.rho && band_limited(spc_->scale_)) {
        phase_ = &spc_->kaiser_table(target_rho_);
        np_    = static_cast<int64_t>(phase_->size());
        reach_ = static_cast<int64_t>(phase_->front().size() / 2);
        fine_  = Qtz{spc_->qx_.n * static_cast<size_t>(np_), spc_->qx_.rho * np_, spc_->qx_.pos};
      }
    }

    size_t n_ch() const { return spc_ ? spc_->n_ch() : 0; }

    void sample(ms x, std::span<double> dst, size_t k = 0) const {
      if (!spc_ || spc_->qx_.n == 0) return;
      const size_t nc = spc_->plane_.size();
      if (phase_) {
        const int64_t s  = fine_.index(x);
        const int64_t p  = (s % np_ + np_) % np_;
        const int64_t i  = (s - p) / np_;
        const vec<>&  w  = (*phase_)[static_cast<size_t>(p)];
        const int64_t j0 = std::max(-reach_, -i);
        const int64_t j1 = std::min<int64_t>(reach_, static_cast<int64_t>(spc_->qx_.n) - 1 - i);
        for (size_t c = 0; c < nc; ++c) {
          double total = 0.0;
          for (int64_t j = j0; j <= j1; ++j) {
            const size_t cell = static_cast<size_t>(i + j) * spc_->qz_.n + k;
            total += decode_cell(spc_->plane_[c][cell], spc_->bits_, spc_->scale_)[db::wave]
                   * w[static_cast<size_t>(j + reach_)];
          }
          dst[c] = total;
        }
        return;
      }

      if (target_rho_ == spc_->qx_.rho) {
        const size_t cell = spc_->qx_.clamp_index(x) * spc_->qz_.n + k;
        for (size_t c = 0; c < nc; ++c)
          dst[c] = decode_cell(spc_->plane_[c][cell], spc_->bits_, spc_->scale_)[spc_->scale_];
        return;
      }

      const double last = static_cast<double>(spc_->qx_.n - 1);
      const double u
        = std::clamp((static_cast<double>(x) - spc_->qx_.pos) * spc_->qx_.rho, 0.0, last);
      const size_t i0 = static_cast<size_t>(u);
      const size_t i1 = std::min(i0 + 1, spc_->qx_.n - 1);
      const double t  = u - static_cast<double>(i0);
      for (size_t c = 0; c < nc; ++c) {
        const double a
          = decode_cell(spc_->plane_[c][i0 * spc_->qz_.n + k], spc_->bits_, spc_->scale_)[db::pow];
        const double b
          = decode_cell(spc_->plane_[c][i1 * spc_->qz_.n + k], spc_->bits_, spc_->scale_)[db::pow];
        dst[c]
          = db{(1.0 - t) * a + t * b, db::pow, static_cast<uint8_t>(spc_->bits_)}[spc_->scale_];
      }
    }
  };

  Spectrum() = default;

  Spectrum(Qtz qx, int bits, db::Scale scale, Qtz qz = Qtz::unit(), size_t nc = 1)
    : Spectrum(qx, bits, scale, qz, nc, default_layout(nc)) {}

  Spectrum(Qtz qx, int bits, db::Scale scale, Qtz qz, size_t nc, ch::Layout layout)
    : qx_(qx)
    , qz_(qz)
    , bits_(bits)
    , scale_(scale)
    , layout_(layout)
    , own_(std::make_shared<vec<Y>>(nc * qx.n * qz.n)) {
    const size_t stride = qx_.n * qz_.n;
    plane_.reserve(nc);
    for (size_t c = 0; c < nc; ++c) plane_.emplace_back(own_->data() + c * stride, stride);
  }

  Spectrum(vec<Y> cell, Qtz qx, int bits, db::Scale scale, Qtz qz = Qtz::unit())
    : qx_(qx)
    , qz_(qz)
    , bits_(bits)
    , scale_(scale)
    , layout_(ch::mono)
    , own_(std::make_shared<vec<Y>>(std::move(cell)))
    , plane_{std::span<Y>(*own_)} {}

  Spectrum(const vvec<Y>& src_plane, Qtz qx, int bits, db::Scale scale, Qtz qz = Qtz::unit())
    : Spectrum(src_plane, qx, bits, scale, qz, default_layout(src_plane.size())) {}

  Spectrum(const vvec<Y>& src_plane, Qtz qx, int bits, db::Scale scale, Qtz qz, ch::Layout layout)
    : Spectrum(qx, bits, scale, qz, src_plane.size(), layout) {
    for (size_t c = 0; c < src_plane.size(); ++c)
      std::ranges::copy(src_plane[c], plane_[c].begin());
  }

  static Spectrum shape(Qtz qx, int bits, db::Scale scale, Qtz qz = Qtz::unit(), size_t nc = 1) {
    return shape(qx, bits, scale, qz, nc, default_layout(nc));
  }

  static Spectrum shape(Qtz qx, int bits, db::Scale scale, Qtz qz, size_t nc, ch::Layout layout) {
    Spectrum empty_spc;
    empty_spc.qx_     = qx;
    empty_spc.qz_     = qz;
    empty_spc.bits_   = bits;
    empty_spc.scale_  = scale;
    empty_spc.layout_ = layout;
    empty_spc.plane_.assign(nc, std::span<Y>{});
    return empty_spc;
  }

  Spectrum blank() const { return {qx_, bits_, scale_, qz_, plane_.size(), layout_}; }
  Spectrum blank(db::Scale s) const { return {qx_, bits_, s, qz_, plane_.size(), layout_}; }
  Spectrum blank(Qtz qx) const { return {qx, bits_, scale_, qz_, plane_.size(), layout_}; }
  Spectrum blank(Qtz qx, db::Scale s) const { return {qx, bits_, s, qz_, plane_.size(), layout_}; }
  Spectrum blank(Qtz qx, db::Scale s, Qtz qz, size_t nc = 1) const {
    return {qx, bits_, s, qz, nc, default_layout(nc)};
  }
  Spectrum blank(Qtz qx, db::Scale s, Qtz qz, size_t nc, ch::Layout layout) const {
    return {qx, bits_, s, qz, nc, layout};
  }

  ms         x0() const { return ms{qx_.lo()}; }
  ms         x1() const { return ms{qx_.hi()}; }
  db         y0() const { return db{floor_db(bits_), db::log, static_cast<uint8_t>(bits_)}; }
  db         y1() const { return db{0.0, db::log, static_cast<uint8_t>(bits_)}; }
  hz         z0() const { return hz{qz_.lo()}; }
  hz         z1() const { return hz{qz_.hi()}; }
  size_t     size() const { return qx_.n; }
  bool       empty() const { return qx_.n == 0; }
  size_t     n_bin() const { return qz_.n; }
  size_t     n_ch() const { return plane_.size(); }
  int        bit_depth() const { return bits_; }
  db::Scale  scale() const { return scale_; }
  ch::Layout layout() const { return layout_; }
  const Qtz& x_axis() const { return qx_; }
  const Qtz& z_axis() const { return qz_; }

  GridIter<const Spectrum> begin() const { return {this, 0}; }
  GridIter<const Spectrum> end() const { return {this, qx_.n}; }
  GridIter<Spectrum>       begin() { return {this, 0}; }
  GridIter<Spectrum>       end() { return {this, qx_.n}; }

  FrameView<const Spectrum> frame(size_t i) const { return {this, i}; }
  FrameView<Spectrum>       frame(size_t i) { return {this, i}; }
  BinView<const Spectrum>   bin(size_t k) const { return {this, k}; }
  BinView<Spectrum>         bin(size_t k) { return {this, k}; }

  std::span<const Y> span(size_t c = 0) const { return plane_[c]; }
  std::span<Y>       span(size_t c = 0) { return plane_[c]; }

  db operator[](ms x) const {
    const size_t i = qx_.clamp_index(x) * qz_.n;
    return decode_cell(plane_[0][i], bits_, scale_);
  }
  Cell operator[](ms x) {
    const size_t i = qx_.clamp_index(x) * qz_.n;
    return Cell{&plane_[0][i], bits_, scale_};
  }

  db operator[](ms x, hz z) const {
    const size_t i = qx_.clamp_index(x) * qz_.n + qz_.clamp_index(z);
    return decode_cell(plane_[0][i], bits_, scale_);
  }
  Cell operator[](ms x, hz z) {
    const size_t i = qx_.clamp_index(x) * qz_.n + qz_.clamp_index(z);
    return Cell{&plane_[0][i], bits_, scale_};
  }

  Spectrum operator[](ms lo, ms hi) const {
    const int64_t i0     = std::clamp<int64_t>(qx_.index(lo), 0, static_cast<int64_t>(qx_.n));
    const int64_t i1     = std::clamp<int64_t>(qx_.index(hi), i0, static_cast<int64_t>(qx_.n));
    const size_t  n      = static_cast<size_t>(i1 - i0);
    const size_t  offset = static_cast<size_t>(i0) * qz_.n;
    const size_t  len    = n * qz_.n;
    Spectrum      part   = *this;
    part.qx_             = Qtz{n, qx_.rho, qx_[static_cast<size_t>(i0)]};
    for (std::span<Y>& each : part.plane_) each = each.subspan(offset, len);
    return part;
  }

  Spectrum channel(size_t c) const {
    Spectrum one = *this;
    one.layout_  = ch::mono;
    one.plane_   = {plane_[c]};
    return one;
  }

  Spectrum operator[](ch::Slot slot) const {
    switch (slot) {
    case ch::left:  assert(layout_ != ch::mid_side && !plane_.empty()); return channel(0);
    case ch::right: assert(layout_ == ch::stereo && plane_.size() > 1); return channel(1);
    case ch::mid:   assert(layout_ == ch::mid_side && !plane_.empty()); return channel(0);
    case ch::side:  assert(layout_ == ch::mid_side && plane_.size() > 1); return channel(1);
    }
    return channel(0);
  }

  template <typename U = Y>
  Spectrum<U> as(db::Scale target_scale, int target_bits = 0) const {
    const int    depth = target_bits > 0 ? target_bits : bits_;
    Spectrum<U>  converted{qx_, depth, target_scale, qz_, plane_.size(), layout_};
    const size_t cells = qx_.n * qz_.n;
    for (size_t c = 0; c < plane_.size(); ++c) {
      const std::span<const Y> src = plane_[c];
      const std::span<U>       dst = converted.plane_[c];
      for (size_t i = 0; i < cells; ++i)
        dst[i] = Spectrum<U>::encode_cell(decode_cell(src[i], bits_, scale_), depth, target_scale);
    }
    return converted;
  }

  template <typename U>
  Spectrum<U> as(int target_bits = 0) const {
    return as<U>(scale_, target_bits);
  }

  Spectrum<Y> as(db::Scale target_scale) const { return as<Y>(target_scale, bits_); }

  Spectrum<Y> as(ch::Layout target_layout, db::Scale mix = db::wave) const {
    const size_t nc    = plane_.size();
    const size_t cells = qx_.n * qz_.n;

    if (target_layout == ch::mono) {
      if (nc == 1) {
        Spectrum one = *this;
        one.layout_  = ch::mono;
        return one;
      }

      if (layout_ == ch::mid_side && mix == db::wave) return channel(0);
      const Spectrum src = layout_ == ch::mid_side ? as(ch::stereo) : *this;
      Spectrum       mixed{qx_, bits_, scale_, qz_, 1, ch::mono};
      const double   count = static_cast<double>(src.plane_.size());

      for (size_t i = 0; i < cells; ++i) {
        double total = 0.0;
        for (size_t c = 0; c < src.plane_.size(); ++c)
          total += decode_cell(src.plane_[c][i], bits_, scale_)[mix];
        mixed.plane_[0][i]
          = encode_cell(db{total / count, mix, static_cast<uint8_t>(bits_)}, bits_, scale_);
      }

      return mixed;
    }

    if (target_layout == ch::mid_side) {
      if (layout_ == ch::mid_side) return *this;
      Spectrum ms_spc{qx_, bits_, scale_, qz_, 2, ch::mid_side};
      if (nc == 1) {
        std::ranges::copy(plane_[0], ms_spc.plane_[0].begin());
        return ms_spc;
      }

      for (size_t i = 0; i < cells; ++i) {
        const double l = decode_cell(plane_[0][i], bits_, scale_)[db::wave];
        const double r = decode_cell(plane_[1][i], bits_, scale_)[db::wave];
        ms_spc.plane_[0][i]
          = encode_cell(db{(l + r) * 0.5, db::wave, static_cast<uint8_t>(bits_)}, bits_, scale_);
        ms_spc.plane_[1][i]
          = encode_cell(db{(l - r) * 0.5, db::wave, static_cast<uint8_t>(bits_)}, bits_, scale_);
      }
      return ms_spc;
    }

    if (target_layout == ch::stereo) {
      if (layout_ == ch::stereo && nc == 2) return *this;
      if (nc == 1) {
        Spectrum dup = *this;
        dup.layout_  = ch::stereo;
        dup.plane_   = {plane_[0], plane_[0]};
        return dup;
      }

      if (layout_ == ch::mid_side && nc >= 2) {
        Spectrum lr{qx_, bits_, scale_, qz_, 2, ch::stereo};
        for (size_t i = 0; i < cells; ++i) {
          const double m = decode_cell(plane_[0][i], bits_, scale_)[db::wave];
          const double s = decode_cell(plane_[1][i], bits_, scale_)[db::wave];
          lr.plane_[0][i]
            = encode_cell(db{m + s, db::wave, static_cast<uint8_t>(bits_)}, bits_, scale_);
          lr.plane_[1][i]
            = encode_cell(db{m - s, db::wave, static_cast<uint8_t>(bits_)}, bits_, scale_);
        }
        return lr;
      }
    }

    return *this;
  }

  Spectrum<Y> on(const Qtz& target_qx) const {
    if (target_qx.n == qx_.n && target_qx.rho == qx_.rho && target_qx.pos == qx_.pos) return *this;
    Spectrum        dst{target_qx, bits_, scale_, qz_, plane_.size(), layout_};
    const Resampler reader = resampler(target_qx.rho);
    vec<double>     val(plane_.size());
    for (size_t i = 0; i < target_qx.n; ++i) {
      const ms x{target_qx[i]};
      for (size_t k = 0; k < qz_.n; ++k) {
        reader.sample(x, val, k);
        const db::Scale val_scale = band_limited(scale_) ? db::wave : scale_;
        for (size_t c = 0; c < plane_.size(); ++c)
          dst.plane_[c][i * qz_.n + k]
            = encode_cell(db{val[c], val_scale, static_cast<uint8_t>(bits_)}, bits_, scale_);
      }
    }
    return dst;
  }

  Resampler resampler(double target_rho) const { return Resampler{this, target_rho}; }

  vec<Y> interleaved(size_t target_nc = 0) const {
    const size_t nc = plane_.size();
    const size_t nd = target_nc > 0 ? target_nc : nc;
    const size_t n  = qx_.n * qz_.n;
    vec<Y>       packed;
    packed.reserve(n * nd);
    for (size_t i = 0; i < n; ++i)
      for (size_t d = 0; d < nd; ++d) packed.push_back(plane_[d * nc / nd][i]);
    return packed;
  }

  Header header() const {
    return {qx_,     qz_, static_cast<int32_t>(bits_),         scale_,
            layout_, 0,   static_cast<uint64_t>(plane_.size())};
  }

  vec<std::byte> header_bytes() const {
    const Header   hdr = header();
    vec<std::byte> bytes(sizeof(Header));
    std::memcpy(bytes.data(), &hdr, sizeof(Header));
    return bytes;
  }

  void append_bytes(vec<std::byte>& dst) const {
    const vec<std::byte> hdr = header_bytes();
    dst.insert(dst.end(), hdr.begin(), hdr.end());
    for (const std::span<Y>& each : plane_) {
      const std::span<const std::byte> raw = std::as_bytes(each);
      dst.insert(dst.end(), raw.begin(), raw.end());
    }
  }

  static Header read_header(const std::byte*& at) {
    Header hdr{};
    std::memcpy(&hdr, at, sizeof(Header));
    at += sizeof(Header);
    return hdr;
  }

  static Spectrum from_mapped(const std::byte*& at) {
    const Header hdr   = read_header(at);
    const size_t cells = hdr.qx.n * hdr.qz.n;
    Spectrum     spc;
    spc.qx_     = hdr.qx;
    spc.qz_     = hdr.qz;
    spc.bits_   = hdr.bits;
    spc.scale_  = hdr.scale;
    spc.layout_ = hdr.layout;
    spc.plane_.reserve(static_cast<size_t>(hdr.nc));
    for (uint64_t c = 0; c < hdr.nc; ++c) {
      Y* const first = const_cast<Y*>(reinterpret_cast<const Y*>(at));
      spc.plane_.emplace_back(first, cells);
      at += cells * sizeof(Y);
    }
    return spc;
  }

 private:
  template <typename U>
  friend class Spectrum;
  template <typename Owner>
  friend struct GridIter;
  template <typename Owner>
  friend class FrameView;
  template <typename Owner>
  friend class BinView;

  k::pt<ms, db> point(size_t i) const {
    return {ms{qx_[i]}, decode_cell(plane_[0][i * qz_.n], bits_, scale_)};
  }
  k::pt<ms, Cell> point(size_t i) {
    return {
      ms{qx_[i]},
      Cell{&plane_[0][i * qz_.n], bits_, scale_}
    };
  }

  Qtz                     qx_{};
  Qtz                     qz_     = Qtz::unit();
  int                     bits_   = 24;
  db::Scale               scale_  = db::log;
  ch::Layout              layout_ = ch::mono;
  std::shared_ptr<vec<Y>> own_;
  vec<std::span<Y>>       plane_;

  static constexpr ch::Layout default_layout(size_t nc) {
    if (nc == 1) return ch::mono;
    if (nc == 2) return ch::stereo;
    return ch::plane;
  }

  static constexpr bool band_limited(db::Scale s) { return s == db::wave || s == db::lin; }

  static constexpr double floor_db(int bits) { return -static_cast<double>(bits) * k::DbPerBit; }

  static double int_full_scale(int bits) { return std::ldexp(1.0, bits - 1); }

  static db decode_cell(Y raw, int bits, db::Scale s) {
    if constexpr (std::integral<Y>) {
      const double w = static_cast<double>(raw) / int_full_scale(bits);
      if (s == db::wave || s == db::lin) return db{w, s, static_cast<uint8_t>(bits)};
      return db{
        db{w, db::wave, static_cast<uint8_t>(bits)}
        [s], s, static_cast<uint8_t>(bits)
      };
    }
    else { return db{static_cast<double>(raw), s, static_cast<uint8_t>(bits)}; }
  }

  static Y encode_cell(const db& val, int bits, db::Scale s) {
    if constexpr (std::integral<Y>) {
      const double half   = int_full_scale(bits);
      const double scaled = std::round(val[db::wave] * half);
      return static_cast<Y>(std::clamp(scaled, -half, half - 1.0));
    }
    else {
      double v = val[s];
      if (s == db::log && v == -k::INF<>) v = floor_db(bits);
      return static_cast<Y>(v);
    }
  }

  k::pt<hz, db> frame_point(size_t row, size_t k) const {
    return {hz{qz_[k]}, decode_cell(plane_[0][row * qz_.n + k], bits_, scale_)};
  }
  k::pt<hz, Cell> frame_point(size_t row, size_t k) {
    return {
      hz{qz_[k]},
      Cell{&plane_[0][row * qz_.n + k], bits_, scale_}
    };
  }
  k::pt<ms, db> bin_point(size_t i, size_t col) const {
    return {ms{qx_[i]}, decode_cell(plane_[0][i * qz_.n + col], bits_, scale_)};
  }
  k::pt<ms, Cell> bin_point(size_t i, size_t col) {
    return {
      ms{qx_[i]},
      Cell{&plane_[0][i * qz_.n + col], bits_, scale_}
    };
  }

  struct Kaiser {
    double cutoff;  // kHz, half the lower of the two densities
    double beta;    // window shape from the stopband attenuation
    double radius;  // ms, half-length of the window
    double gain;    // passband gain, cutoff relative to source Nyquist
    double norm;    // I_0(beta), window value at center
  };

  double range_db() const {
    const double full = static_cast<double>(bits_) * k::DbPerBit;
    return scale_ == db::pow ? full * 0.5 : full;
  }

  // Kaiser 1974: half-length (A - 8) / (2.285 * dw); beta piecewise in stopband A.
  static constexpr double kaiser_length_offset     = 8.0;
  static constexpr double kaiser_length_scale      = 2.285;
  static constexpr double kaiser_beta_floor        = 21.0;
  static constexpr double kaiser_beta_ceil         = 50.0;
  static constexpr double kaiser_beta_steep        = 0.1102;
  static constexpr double kaiser_beta_steep_offset = 8.7;
  static constexpr double kaiser_beta_mid          = 0.5842;
  static constexpr double kaiser_beta_mid_power    = 0.4;
  static constexpr double kaiser_beta_mid_slope    = 0.07886;

  static double kaiser_beta(double atten) {
    const double over = atten - kaiser_beta_floor;
    if (atten > kaiser_beta_ceil) return kaiser_beta_steep * (atten - kaiser_beta_steep_offset);
    if (atten >= kaiser_beta_floor)
      return kaiser_beta_mid * std::pow(over, kaiser_beta_mid_power) + kaiser_beta_mid_slope * over;
    return 0.0;
  }

  Kaiser kaiser_shape(double target_rho) const {
    const double hi         = z1();
    const double density    = std::min(qx_.rho, target_rho);
    const double cutoff     = density * 0.5;
    const double transition = std::abs(density - 2.0 * hi);
    const double atten      = range_db();
    const double beta       = kaiser_beta(atten);
    const double extent     = qx_.span();
    const double radius = transition > 0.0
                          ? std::min(extent, (atten - kaiser_length_offset)
                                               / (2.0 * kaiser_length_scale * k::tau * transition))
                          : extent;
    const double gain   = 2.0 * cutoff / qx_.rho;
    const double norm   = std::cyl_bessel_i(0, beta);
    return {cutoff, beta, radius, gain, norm};
  }

  static double kaiser_weight(const Kaiser& k_shape, double t) {
    const double r = t / k_shape.radius;
    if (std::abs(r) > 1.0) return 0.0;
    const double u    = 2.0 * k_shape.cutoff * t;
    const double sinc = u == 0.0 ? 1.0 : std::sin(k::pi * u) / (k::pi * u);
    const double window
      = std::cyl_bessel_i(0, k_shape.beta * std::sqrt(1.0 - r * r)) / k_shape.norm;
    return k_shape.gain * sinc * window;
  }

  vvec<> kaiser_phase(double target_rho) const {
    const Kaiser  k_shape = kaiser_shape(target_rho);
    const int64_t src_hz  = std::lround(qx_.rho * 1000.0);
    const int64_t dst_hz  = std::lround(target_rho * 1000.0);
    const int64_t np      = dst_hz / std::gcd(src_hz, dst_hz);
    const int64_t reach   = static_cast<int64_t>(std::ceil(k_shape.radius * qx_.rho));
    vvec<>        phase(static_cast<size_t>(np));
    for (int64_t p = 0; p < np; ++p)
      for (int64_t j = -reach; j <= reach; ++j) {
        const double t
          = (static_cast<double>(j) - static_cast<double>(p) / static_cast<double>(np)) / qx_.rho;
        phase[static_cast<size_t>(p)].push_back(kaiser_weight(k_shape, t));
      }
    return phase;
  }

  const vvec<>& kaiser_table(double target_rho) const {
    static std::mutex                              lock;
    static std::map<std::array<double, 4>, vvec<>> table;
    const std::array<double, 4>                    key{qx_.rho, target_rho, z1(), range_db()};
    const std::scoped_lock                         hold(lock);
    const auto [at, fresh] = table.try_emplace(key);
    if (fresh) at->second = kaiser_phase(target_rho);
    return at->second;
  }
};

template <typename Y = double>
using zvec = vec<Spectrum<Y>>;

}

template <typename Owner>
inline constexpr bool std::ranges::enable_borrowed_range<qstorm::qtz::FrameView<Owner>> = true;

template <typename Owner>
inline constexpr bool std::ranges::enable_borrowed_range<qstorm::qtz::BinView<Owner>> = true;

namespace qstorm {
using qtz::ch;
using qtz::db;
using qtz::hz;
using qtz::ms;
using qtz::Qtz;
using qtz::Spectrum;
using qtz::zvec;
using Level = Spectrum<float>;
using Pcm   = Spectrum<int32_t>;
}
