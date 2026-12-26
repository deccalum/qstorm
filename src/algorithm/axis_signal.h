#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <utility>

#include "algorithm/axis_quantizer.h"
#include "algorithm/math_constant.h"

namespace qstorm::qtz {

template <typename Y = double>
class Signal {
 public:
  struct Header {
    Qtz           qx{};
    std::int32_t  bits   = 24;
    db::Scale     scale  = db::log;
    ch::Layout    layout = ch::mono;
    std::uint16_t pad    = 0;
    std::uint64_t nc     = 0;
  };

  struct Cell {
    Y*        slot  = nullptr;
    int       bits  = 24;
    db::Scale scale = db::log;

           operator db() const { return decode_cell(*slot, bits, scale); }
           operator double() const { return decode_cell(*slot, bits, scale); }
    double operator[](db::Scale target) const { return decode_cell(*slot, bits, scale)[target]; }

    const Cell& operator=(const db& val) const {
      *slot = encode_cell(val, bits, scale);
      return *this;
    }
    const Cell& operator=(double val) const {
      const std::uint8_t depth = bits;
      *slot                    = encode_cell(db{val, scale, depth}, bits, scale);
      return *this;
    }
    const Cell& operator=(const Cell& other) const {
      return *this = decode_cell(*other.slot, other.bits, other.scale);
    }
  };

  Signal() = default;

  Signal(Qtz qx, int bits, db::Scale scale, std::size_t nc = 1)
    : Signal(qx, bits, scale, nc, default_layout(nc)) {}

  Signal(Qtz qx, int bits, db::Scale scale, std::size_t nc, ch::Layout layout)
    : qx_(qx)
    , bits_(bits)
    , scale_(scale)
    , layout_(layout)
    , own_(std::make_shared<vec<Y>>(nc * qx.n)) {
    const std::size_t stride = qx_.n;
    plane_.reserve(nc);
    for (std::size_t c = 0; c < nc; ++c) plane_.emplace_back(own_->data() + c * stride, stride);
  }

  Signal(vec<Y> cell, Qtz qx, int bits, db::Scale scale)
    : qx_(qx)
    , bits_(bits)
    , scale_(scale)
    , layout_(ch::mono)
    , own_(std::make_shared<vec<Y>>(std::move(cell)))
    , plane_{std::span<Y>(*own_)} {}

  Signal(const vvec<Y>& src_plane, Qtz qx, int bits, db::Scale scale)
    : Signal(src_plane, qx, bits, scale, default_layout(src_plane.size())) {}

  Signal(const vvec<Y>& src_plane, Qtz qx, int bits, db::Scale scale, ch::Layout layout)
    : Signal(qx, bits, scale, src_plane.size(), layout) {
    for (std::size_t c = 0; c < src_plane.size(); ++c)
      std::ranges::copy(src_plane[c], plane_[c].begin());
  }

  static Signal shape(Qtz qx, int bits, db::Scale scale, std::size_t nc = 1) {
    return shape(qx, bits, scale, nc, default_layout(nc));
  }

  static Signal shape(Qtz qx, int bits, db::Scale scale, std::size_t nc, ch::Layout layout) {
    Signal empty_sig;
    empty_sig.qx_     = qx;
    empty_sig.bits_   = bits;
    empty_sig.scale_  = scale;
    empty_sig.layout_ = layout;
    empty_sig.plane_.assign(nc, std::span<Y>{});
    return empty_sig;
  }

  Signal blank() const { return {qx_, bits_, scale_, plane_.size(), layout_}; }
  Signal blank(db::Scale s) const { return {qx_, bits_, s, plane_.size(), layout_}; }
  Signal blank(Qtz qx) const { return {qx, bits_, scale_, plane_.size(), layout_}; }
  Signal blank(Qtz qx, db::Scale s) const { return {qx, bits_, s, plane_.size(), layout_}; }
  Signal blank(Qtz qx, db::Scale s, std::size_t nc) const {
    return {qx, bits_, s, nc, default_layout(nc)};
  }
  Signal blank(Qtz qx, db::Scale s, std::size_t nc, ch::Layout layout) const {
    return {qx, bits_, s, nc, layout};
  }

  struct Range { ms x0, x1; };
  ms          x0() const { return ms{qx_.lo()}; }
  ms          x1() const { return ms{qx_.hi()}; }
  Range       x_bound() const { return {x0(), x1()}; }
  ms          x(std::size_t i) const { return ms{qx_[i]}; }
  std::size_t index(ms x) const { return qx_.clamp_index(x); }
  double      step() const { return qx_.step(); }

  db y0() const {
    const std::uint8_t depth = bits_;
    return db{floor_db(bits_), db::log, depth};
  }
  db y1() const {
    const std::uint8_t depth = bits_;
    return db{0.0, db::log, depth};
  }

  std::size_t size() const { return qx_.n; }
  bool        empty() const { return qx_.n == 0; }
  std::size_t n_ch() const { return plane_.size(); }
  int         bit_depth() const { return bits_; }
  db::Scale   scale() const { return scale_; }
  ch::Layout  layout() const { return layout_; }
  const Qtz&  x_axis() const { return qx_; }

  GridIter<const Signal> begin() const { return {this, 0}; }
  GridIter<const Signal> end() const { return {this, qx_.n}; }
  GridIter<Signal>       begin() { return {this, 0}; }
  GridIter<Signal>       end() { return {this, qx_.n}; }

  std::span<const Y> span(std::size_t c = 0) const { return plane_[c]; }
  std::span<Y>       span(std::size_t c = 0) { return plane_[c]; }
  vec<Y>             value() const { return vec<Y>(plane_[0].begin(), plane_[0].end()); }

  db   operator[](ms x) const { return decode_cell(plane_[0][qx_.clamp_index(x)], bits_, scale_); }
  Cell operator[](ms x) { return Cell{&plane_[0][qx_.clamp_index(x)], bits_, scale_}; }

  Signal operator[](ms lo, ms hi) const {
    const std::int64_t hi_n = qx_.n;
    const std::int64_t i0   = std::clamp<std::int64_t>(qx_.index(lo), 0, hi_n);
    const std::int64_t i1   = std::clamp<std::int64_t>(qx_.index(hi), i0, hi_n);
    const std::size_t  off  = i0;
    const std::size_t  n    = i1 - i0;
    Signal             part = *this;
    part.qx_                = Qtz{n, qx_.rho, qx_[off]};
    for (std::span<Y>& each : part.plane_) each = each.subspan(off, n);
    return part;
  }

  Signal channel(std::size_t c) const {
    Signal one  = *this;
    one.layout_ = ch::mono;
    one.plane_  = {plane_[c]};
    return one;
  }

  Signal operator[](ch::Slot slot) const {
    switch (slot) {
    case ch::left:  assert(layout_ != ch::mid_side && !plane_.empty()); return channel(0);
    case ch::right: assert(layout_ == ch::stereo && plane_.size() > 1); return channel(1);
    case ch::mid:   assert(layout_ == ch::mid_side && !plane_.empty()); return channel(0);
    case ch::side:  assert(layout_ == ch::mid_side && plane_.size() > 1); return channel(1);
    }
    return channel(0);
  }

  template <typename U = Y>
  Signal<U> as(db::Scale target_scale, int target_bits = 0) const {
    const int         depth = target_bits > 0 ? target_bits : bits_;
    Signal<U>         converted{qx_, depth, target_scale, plane_.size(), layout_};
    const std::size_t n = qx_.n;
    for (std::size_t c = 0; c < plane_.size(); ++c) {
      const std::span<const Y> src = plane_[c];
      const std::span<U>       dst = converted.plane_[c];
      for (std::size_t i = 0; i < n; ++i)
        dst[i] = Signal<U>::encode_cell(decode_cell(src[i], bits_, scale_), depth, target_scale);
    }
    return converted;
  }

  template <typename U>
  Signal<U> as(int target_bits = 0) const {
    return as<U>(scale_, target_bits);
  }

  Signal<Y> as(db::Scale target_scale) const { return as<Y>(target_scale, bits_); }

  Signal<Y> as(ch::Layout target_layout, db::Scale mix = db::wave) const {
    const std::size_t  nc    = plane_.size();
    const std::size_t  n     = qx_.n;
    const std::uint8_t depth = bits_;

    if (target_layout == ch::mono) {
      if (nc == 1) {
        Signal one  = *this;
        one.layout_ = ch::mono;
        return one;
      }

      if (layout_ == ch::mid_side && mix == db::wave) return channel(0);
      const Signal src = layout_ == ch::mid_side ? as(ch::stereo) : *this;
      Signal       mixed{qx_, bits_, scale_, 1, ch::mono};
      const double denom = src.plane_.size();

      for (std::size_t i = 0; i < n; ++i) {
        double total = 0.0;
        for (std::size_t c = 0; c < src.plane_.size(); ++c)
          total += decode_cell(src.plane_[c][i], bits_, scale_)[mix];
        mixed.plane_[0][i] = encode_cell(db{total / denom, mix, depth}, bits_, scale_);
      }

      return mixed;
    }

    if (target_layout == ch::mid_side) {
      if (layout_ == ch::mid_side) return *this;
      Signal ms_sig{qx_, bits_, scale_, 2, ch::mid_side};
      if (nc == 1) {
        std::ranges::copy(plane_[0], ms_sig.plane_[0].begin());
        return ms_sig;
      }

      for (std::size_t i = 0; i < n; ++i) {
        const double l      = decode_cell(plane_[0][i], bits_, scale_)[db::wave];
        const double r      = decode_cell(plane_[1][i], bits_, scale_)[db::wave];
        ms_sig.plane_[0][i] = encode_cell(db{(l + r) * 0.5, db::wave, depth}, bits_, scale_);
        ms_sig.plane_[1][i] = encode_cell(db{(l - r) * 0.5, db::wave, depth}, bits_, scale_);
      }
      return ms_sig;
    }

    if (target_layout == ch::stereo) {
      if (layout_ == ch::stereo && nc == 2) return *this;
      if (nc == 1) {
        Signal dup  = *this;
        dup.layout_ = ch::stereo;
        dup.plane_  = {plane_[0], plane_[0]};
        return dup;
      }

      if (layout_ == ch::mid_side && nc >= 2) {
        Signal lr{qx_, bits_, scale_, 2, ch::stereo};
        for (std::size_t i = 0; i < n; ++i) {
          const double m  = decode_cell(plane_[0][i], bits_, scale_)[db::wave];
          const double s  = decode_cell(plane_[1][i], bits_, scale_)[db::wave];
          lr.plane_[0][i] = encode_cell(db{m + s, db::wave, depth}, bits_, scale_);
          lr.plane_[1][i] = encode_cell(db{m - s, db::wave, depth}, bits_, scale_);
        }
        return lr;
      }
    }

    return *this;
  }

  Header header() const { return {qx_, bits_, scale_, layout_, 0, plane_.size()}; }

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

  static Signal from_mapped(std::byte*& at) {
    Header hdr{};
    std::memcpy(&hdr, at, sizeof(Header));
    at += sizeof(Header);
    const std::size_t n = hdr.qx.n;
    Signal            sig;
    sig.qx_     = hdr.qx;
    sig.bits_   = hdr.bits;
    sig.scale_  = hdr.scale;
    sig.layout_ = hdr.layout;
    sig.plane_.reserve(hdr.nc);
    for (std::uint64_t c = 0; c < hdr.nc; ++c) {
      Y* const first = std::start_lifetime_as_array<Y>(at, n);
      sig.plane_.emplace_back(first, n);
      at += n * sizeof(Y);
    }
    return sig;
  }

 private:
  template <typename U>
  friend class Signal;
  template <typename Owner>
  friend struct GridIter;

  pt<ms, db> point(std::size_t i) const {
    return {ms{qx_[i]}, decode_cell(plane_[0][i], bits_, scale_)};
  }
  pt<ms, Cell> point(std::size_t i) {
    return {
      ms{qx_[i]},
      Cell{&plane_[0][i], bits_, scale_}
    };
  }

  Qtz                     qx_{};
  int                     bits_   = 24;
  db::Scale               scale_  = db::log;
  ch::Layout              layout_ = ch::mono;
  std::shared_ptr<vec<Y>> own_;
  vec<std::span<Y>>       plane_;

  static constexpr ch::Layout default_layout(std::size_t nc) {
    if (nc == 1) return ch::mono;
    if (nc == 2) return ch::stereo;
    return ch::plane;
  }

  static constexpr double floor_db(int bits) {
    const double b = bits;
    return -b * k::DbPerBit;
  }

  static double int_full_scale(int bits) { return std::ldexp(1.0, bits - 1); }

  static db decode_cell(Y raw, int bits, db::Scale s) {
    const std::uint8_t depth = bits;
    const double       raw_d = raw;
    if constexpr (std::integral<Y>) {
      const double w = raw_d / int_full_scale(bits);
      if (s == db::wave || s == db::lin) return db{w, s, depth};
      return db{
        db{w, db::wave, depth}
        [s], s, depth
      };
    }
    else { return db{raw_d, s, depth}; }
  }

  static Y encode_cell(const db& val, int bits, db::Scale s) {
    if constexpr (std::integral<Y>) {
      const double       half    = int_full_scale(bits);
      const double       scaled  = std::clamp(val[db::wave] * half, -half, half - 1.0);
      const std::int64_t rounded = std::llround(scaled);
      const Y            out     = rounded;
      return out;
    }
    else {
      double v = val[s];
      if (s == db::log && v == -k::INF<>) v = floor_db(bits);
      const Y out = v;
      return out;
    }
  }
};
}

namespace qstorm {
using qtz::Signal;
using Level = Signal<float>;
using Pcm   = Signal<std::int32_t>;
}
