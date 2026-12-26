#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <variant>

#include "algorithm/axis_quantizer.h"
#include "algorithm/math_constant.h"
#include "algorithm/math_solver.h"

namespace qstorm::algorithm {
namespace spectral {

namespace axis {
template <typename T = double>
struct OctaveHz {
  Qtz  qz{};
  bool shelf = false;

  std::size_t size() const { return qz.n + shelf; }

  T coord(std::size_t k) const {
    if (shelf && k == 0) return T{0.5} * std::exp2(qz.pos);
    return std::exp2(qz[k - shelf]);
  }

  T width(std::size_t k) const {
    if (shelf && k == 0) return std::exp2(qz.pos);
    const T step = qz.step();
    return std::exp2(qz[k - shelf]) * (std::exp2(T{0.5} * step) - std::exp2(T{-0.5} * step));
  }
};

struct LogAxis {
  Qtz qz{};

  std::size_t size() const { return qz.n; }
  double      coord(std::size_t k) const { return qz[k]; }
  double      width(std::size_t) const { return qz.step(); }
};

template <typename T = double>
struct Table {
  std::span<const T>          z{};
  std::span<const T>          dz{};
  std::shared_ptr<const void> hold{};

  std::size_t size() const { return z.size(); }
  T           coord(std::size_t k) const { return z[k]; }
  T           width(std::size_t k) const { return dz[k]; }
};

template <typename T = double>
struct Octave {
  std::variant<Qtz, OctaveHz<T>, Table<T>> axis{};

  std::size_t size() const {
    if (const auto* q = std::get_if<Qtz>(&axis)) return q->size();
    if (const auto* o = std::get_if<OctaveHz<T>>(&axis)) return o->size();
    return std::get<Table<T>>(axis).size();
  }

  T coord(std::size_t k) const {
    if (const auto* o = std::get_if<OctaveHz<T>>(&axis)) {
      if (!o->shelf) return o->qz[k];
      if (k > 0) return o->qz[k - 1];
      return o->qz.pos - T{1};
    }
    return std::log2(base_coord(k));
  }

  T width(std::size_t k) const {
    if (const auto* o = std::get_if<OctaveHz<T>>(&axis)) {
      if (!o->shelf || k > 0) return o->qz.step();
      return T{1};
    }
    const T c  = base_coord(k);
    const T w  = base_width(k);
    const T lo = std::max(c - T{0.5} * w, T{0.5} * c);
    return std::log2((c + T{0.5} * w) / lo);
  }

  static void spread(double z0, double z1, double level, const Qtz& oct, vec<double>& density) {
    const double      dz    = oct.step();
    const std::size_t i0    = std::max(0.0, (z0 - oct.pos) * oct.rho);
    const std::size_t ceil1 = std::ceil(std::max(0.0, (z1 - oct.pos) * oct.rho));
    const std::size_t i1    = std::min(oct.n, ceil1);
    for (std::size_t i = i0; i < i1; ++i) {
      const double z       = oct[i];
      const double overlap = std::min(z1, z + dz) - std::max(z0, z);
      if (overlap > 0.0) density[i] += overlap * level * oct.rho;
    }
  }

  static Qtz combine(std::span<const Qtz> qz) {
    double zmin = k::INF<>;
    double zmax = -k::INF<>;
    double rho  = 0.0;
    for (const Qtz& each : qz) {
      zmin = std::min(zmin, each.lo());
      zmax = std::max(zmax, each.hi());
      rho  = std::max(rho, each.rho);
    }
    const std::size_t n = std::ceil((zmax - zmin) * rho);
    return {n, rho, zmin};
  }

  static vvec<> resample(std::span<const Qtz> qz, const vvec<>& density, const Qtz& oct) {
    vvec<> dst(density.size(), vec<>(oct.n));
    for (std::size_t s = 0; s < density.size(); ++s) {
      const double dz = qz[s].step();
      for (std::size_t i = 0; i < density[s].size(); ++i) {
        const double z0 = qz[s][i];
        spread(z0, z0 + dz, density[s][i], oct, dst[s]);
      }
    }
    return dst;
  }

 private:
  T base_coord(std::size_t k) const {
    if (const auto* q = std::get_if<Qtz>(&axis)) return q->coord(k);
    if (const auto* o = std::get_if<OctaveHz<T>>(&axis)) return o->coord(k);
    return std::get<Table<T>>(axis).coord(k);
  }

  T base_width(std::size_t k) const {
    if (const auto* q = std::get_if<Qtz>(&axis)) return q->width(k);
    if (const auto* o = std::get_if<OctaveHz<T>>(&axis)) return o->width(k);
    return std::get<Table<T>>(axis).width(k);
  }
};

template <typename T = double>
struct Band {
  std::variant<Qtz, OctaveHz<T>, LogAxis, Table<T>, Octave<T>> axis{};

  std::size_t k0{};
  std::size_t k1{};

  std::size_t size() const { return k1 > k0 ? k1 - k0 : 0; }

  T coord(std::size_t k) const {
    const std::size_t i = k0 + k;
    if (const auto* q = std::get_if<Qtz>(&axis)) return q->coord(i);
    if (const auto* oh = std::get_if<OctaveHz<T>>(&axis)) return oh->coord(i);
    if (const auto* la = std::get_if<LogAxis>(&axis)) return la->coord(i);
    if (const auto* t = std::get_if<Table<T>>(&axis)) return t->coord(i);
    return std::get<Octave<T>>(axis).coord(i);
  }

  T width(std::size_t k) const {
    const std::size_t i = k0 + k;
    if (const auto* q = std::get_if<Qtz>(&axis)) return q->width(i);
    if (const auto* oh = std::get_if<OctaveHz<T>>(&axis)) return oh->width(i);
    if (const auto* la = std::get_if<LogAxis>(&axis)) return la->width(i);
    if (const auto* t = std::get_if<Table<T>>(&axis)) return t->width(i);
    return std::get<Octave<T>>(axis).width(i);
  }

  static vec<pt<T, T>> log_grid(T z_lo, T z_hi, double bands_per_oct) {
    const T         lo_f = std::max(z_lo, k::min_normal<T>);
    const T         hi_f = std::max(z_hi, lo_f);
    const long long lo   = std::llround(bands_per_oct * std::log2(lo_f));
    const long long hi   = std::llround(bands_per_oct * std::log2(hi_f));
    vec<pt<T, T>>   edges;
    edges.reserve(hi - lo + 1);
    for (long long m = lo; m <= hi; ++m) {
      const T z0 = m == lo ? T{0} : std::exp2((m - 0.5) / bands_per_oct);
      const T z1 = m == hi ? k::INF<T> : std::exp2((m + 0.5) / bands_per_oct);
      edges.push_back({z0, z1});
    }
    return edges;
  }
};

template <typename T = double>
struct Axis {
  std::variant<Qtz, OctaveHz<T>, LogAxis, Table<T>, Octave<T>, Band<T>> variant{};

  std::size_t size() const {
    if (const auto* q = std::get_if<Qtz>(&variant)) return q->size();
    if (const auto* oh = std::get_if<OctaveHz<T>>(&variant)) return oh->size();
    if (const auto* la = std::get_if<LogAxis>(&variant)) return la->size();
    if (const auto* t = std::get_if<Table<T>>(&variant)) return t->size();
    if (const auto* o = std::get_if<Octave<T>>(&variant)) return o->size();
    return std::get<Band<T>>(variant).size();
  }

  T coord(std::size_t k) const {
    if (const auto* q = std::get_if<Qtz>(&variant)) return q->coord(k);
    if (const auto* oh = std::get_if<OctaveHz<T>>(&variant)) return oh->coord(k);
    if (const auto* la = std::get_if<LogAxis>(&variant)) return la->coord(k);
    if (const auto* t = std::get_if<Table<T>>(&variant)) return t->coord(k);
    if (const auto* o = std::get_if<Octave<T>>(&variant)) return o->coord(k);
    return std::get<Band<T>>(variant).coord(k);
  }

  T width(std::size_t k) const {
    if (const auto* q = std::get_if<Qtz>(&variant)) return q->width(k);
    if (const auto* oh = std::get_if<OctaveHz<T>>(&variant)) return oh->width(k);
    if (const auto* la = std::get_if<LogAxis>(&variant)) return la->width(k);
    if (const auto* t = std::get_if<Table<T>>(&variant)) return t->width(k);
    if (const auto* o = std::get_if<Octave<T>>(&variant)) return o->width(k);
    return std::get<Band<T>>(variant).width(k);
  }

  bool is_octave() const {
    if (std::holds_alternative<LogAxis>(variant) || std::holds_alternative<Octave<T>>(variant))
      return true;
    if (const auto* b = std::get_if<Band<T>>(&variant))
      return std::holds_alternative<LogAxis>(b->axis) || std::holds_alternative<Octave<T>>(b->axis);
    return false;
  }

  Axis octave() const {
    if (const auto* q = std::get_if<Qtz>(&variant)) return {Octave<T>{*q}};
    if (const auto* oh = std::get_if<OctaveHz<T>>(&variant)) {
      if (!oh->shelf) return {LogAxis{oh->qz}};
      return {Octave<T>{*oh}};
    }
    if (const auto* la = std::get_if<LogAxis>(&variant)) return {*la};
    if (const auto* t = std::get_if<Table<T>>(&variant)) return {Octave<T>{*t}};
    if (const auto* o = std::get_if<Octave<T>>(&variant)) return {*o};
    const Band<T>& b = std::get<Band<T>>(variant);
    if (const auto* q = std::get_if<Qtz>(&b.axis)) return {Band<T>(Octave<T>{*q}, b.k0, b.k1)};
    if (const auto* oh = std::get_if<OctaveHz<T>>(&b.axis)) {
      if (!oh->shelf) return {Band<T>(LogAxis{oh->qz}, b.k0, b.k1)};
      if (b.k0 >= 1) return {Band<T>(LogAxis{oh->qz}, b.k0 - 1, b.k1 - 1)};
      return {Band<T>(Octave<T>{*oh}, b.k0, b.k1)};
    }
    if (const auto* t = std::get_if<Table<T>>(&b.axis)) return {Band<T>(Octave<T>{*t}, b.k0, b.k1)};
    return {b};
  }

  Axis band(std::size_t k0, std::size_t k1) const {
    if (const auto* q = std::get_if<Qtz>(&variant)) return {Band<T>(*q, k0, k1)};
    if (const auto* oh = std::get_if<OctaveHz<T>>(&variant)) return {Band<T>(*oh, k0, k1)};
    if (const auto* la = std::get_if<LogAxis>(&variant)) return {Band<T>(*la, k0, k1)};
    if (const auto* t = std::get_if<Table<T>>(&variant)) return {Band<T>(*t, k0, k1)};
    if (const auto* o = std::get_if<Octave<T>>(&variant)) return {Band<T>(*o, k0, k1)};
    const Band<T>& b = std::get<Band<T>>(variant);
    return {Band<T>(b.axis, b.k0 + k0, b.k0 + k1)};
  }
};
}

namespace dim {
template <typename T = double>
struct TableHold {
  vec<T> z;
  vec<T> dz;
  vec<T> pow;
};

template <typename T = double>
struct Overlap2D {
  std::span<const complex<T>> a{};
  std::span<const complex<T>> b{};
};

template <typename T = double>
struct Dim2 {
  using Complex = std::span<const complex<T>>;
  using Power   = std::span<const T>;
  using Store   = std::variant<Complex, Overlap2D<T>, Power>;

  static constexpr std::size_t x = 1;

  axis::Axis<T>               z_axis{};
  Store                       y_axis{};
  T                           y0{};
  std::shared_ptr<const void> hold{};

  std::size_t nz() const { return std::min(z_axis.size(), value_size()); }
  T           z(std::size_t k) const { return z_axis.coord(k); }
  T           dz(std::size_t k) const { return z_axis.width(k); }

  T power(std::size_t k) const {
    if (const auto* c = std::get_if<Complex>(&y_axis)) return std::norm((*c)[k]);
    if (const auto* o = std::get_if<Overlap2D<T>>(&y_axis))
      return std::norm(o->a[k]) + std::norm(o->b[k]);
    return std::get<Power>(y_axis)[k];
  }

  T mag(std::size_t k) const { return std::sqrt(power(k)); }
  T density(std::size_t k) const { return power(k) / dz(k); }
  T re(std::size_t k) const { return std::get<Complex>(y_axis)[k].real(); }
  T im(std::size_t k) const { return std::get<Complex>(y_axis)[k].imag(); }
  T phase(std::size_t k) const { return std::arg(std::get<Complex>(y_axis)[k]); }

  Dim2 octave() const { return {z_axis.octave(), y_axis, y0, hold}; }

  Dim2 band(T z0, T z1) const {
    const std::size_t n  = nz();
    std::size_t       k0 = 0;
    while (k0 < n && z(k0) < z0) ++k0;
    std::size_t k1 = k0;
    while (k1 < n && z(k1) < z1) ++k1;
    const std::size_t len = k1 > k0 ? k1 - k0 : 0;

    Store sub{};
    if (const auto* c = std::get_if<Complex>(&y_axis)) {
      if (len > 0) sub = c->subspan(k0, len);
    }
    else if (const auto* o = std::get_if<Overlap2D<T>>(&y_axis)) {
      if (len > 0) sub = Overlap2D<T>{o->a.subspan(k0, len), o->b.subspan(k0, len)};
    }
    else if (const auto* p = std::get_if<Power>(&y_axis)) {
      if (len > 0) sub = p->subspan(k0, len);
    }

    return {z_axis.band(k0, k1), sub, y0, hold};
  }

  static Dim2 view_power(const Qtz& qz, std::span<const T> pow, T floor_y) {
    return {axis::Axis<T>{axis::OctaveHz<T>{qz, false}}, Power{pow}, floor_y, {}};
  }

  static Dim2 view_octave_power(const Qtz& qz, std::span<const T> pow, T floor_y) {
    return {axis::Axis<T>{axis::LogAxis{qz}}, Power{pow}, floor_y, {}};
  }

  static Dim2 from_power(const Qtz& qz, vec<T> pow, T floor_y) {
    std::shared_ptr<vec<T>> buf = std::make_shared<vec<T>>(std::move(pow));
    return {axis::Axis<T>{axis::OctaveHz<T>{qz, false}}, Power{*buf}, floor_y, buf};
  }

  static Dim2 from_octave_power(const Qtz& qz, vec<T> pow, T floor_y) {
    std::shared_ptr<vec<T>> buf = std::make_shared<vec<T>>(std::move(pow));
    return {axis::Axis<T>{axis::LogAxis{qz}}, Power{*buf}, floor_y, buf};
  }

  static Dim2 from_table_pow(vec<T> z, vec<T> dz, vec<T> pow, T floor_y) {
    std::shared_ptr<TableHold<T>> buf
      = std::make_shared<TableHold<T>>(TableHold<T>{std::move(z), std::move(dz), std::move(pow)});
    const axis::Table<T> tbl{buf->z, buf->dz, buf};
    return {axis::Axis<T>{tbl}, Power{buf->pow}, floor_y, buf};
  }

 private:
  std::size_t value_size() const {
    if (const auto* c = std::get_if<Complex>(&y_axis)) return c->size();
    if (const auto* o = std::get_if<Overlap2D<T>>(&y_axis))
      return std::min(o->a.size(), o->b.size());
    return std::get<Power>(y_axis).size();
  }
};

template <typename T = double, std::size_t X1 = 0>
struct Dim3 {
  struct Complex3D {
    std::span<const complex<T>> y{};
    std::size_t                 stride_z{};
  };

  struct Overlap3D {
    std::span<const complex<T>> y{};
    std::size_t                 n_block{};
    std::size_t                 frame_nx{};
    std::size_t                 hop_frame{};
    std::size_t                 stride_z{};
  };

  struct Power3D {
    std::span<const T> p{};
    std::size_t        stride_z{};
  };

  using Variant = std::variant<Complex3D, Overlap3D, Power3D>;

  static constexpr std::size_t x = X1;

  Qtz           x_axis{};
  axis::Axis<T> z_axis{};
  Variant       variant{};
  T             y0{};
  std::size_t   x0{};
  std::size_t   x1{};
  std::size_t   z0{};
  std::size_t   z1{};

  std::shared_ptr<const void> hold{};

  std::size_t nx() const { return x1 > x0 ? x1 - x0 : 0; }
  std::size_t nz() const { return z_axis.size(); }

  Dim2<T> xz0(std::size_t i) const {
    const std::size_t n = nz();
    const std::size_t f = x0 + i;

    if (const auto* c = std::get_if<Complex3D>(&variant)) {
      const std::size_t off = f * c->stride_z + z0;
      return {z_axis, c->y.subspan(off, n), y0, hold};
    }

    if (const auto* o = std::get_if<Overlap3D>(&variant)) {
      const std::size_t b_beg  = f >= o->frame_nx ? (f - o->frame_nx) / o->hop_frame + 1 : 0;
      const std::size_t b_end  = std::min(o->n_block, f / o->hop_frame + 1);
      const std::size_t b_step = o->frame_nx * o->stride_z;
      const std::size_t t0     = f - b_beg * o->hop_frame;
      const std::size_t off0   = b_beg * b_step + t0 * o->stride_z + z0;
      if (b_beg + 1 >= b_end) return {z_axis, o->y.subspan(off0, n), y0, hold};
      const std::size_t b1   = b_beg + 1;
      const std::size_t t1   = f - b1 * o->hop_frame;
      const std::size_t off1 = b1 * b_step + t1 * o->stride_z + z0;

      const Overlap2D<T> y_axis{o->y.subspan(off0, n), o->y.subspan(off1, n)};
      return {z_axis, y_axis, y0, hold};
    }

    const Power3D&    p   = std::get<Power3D>(variant);
    const std::size_t off = f * p.stride_z + z0;
    return {z_axis, p.p.subspan(off, n), y0, hold};
  }

  Dim3 octave() const { return {x_axis, z_axis.octave(), variant, y0, x0, x1, z0, z1, hold}; }

  Dim3 band(T lo, T hi) const {
    const std::size_t n  = nz();
    std::size_t       k0 = 0;
    while (k0 < n && z_axis.coord(k0) < lo) ++k0;
    std::size_t k1 = k0;
    while (k1 < n && z_axis.coord(k1) < hi) ++k1;
    return {x_axis, z_axis.band(k0, k1), variant, y0, x0, x1, z0 + k0, z0 + k1, hold};
  }

  Dim2<T> mean() const {
    const std::size_t       n_x = nx();
    const std::size_t       n_z = nz();
    std::shared_ptr<vec<T>> buf = std::make_shared<vec<T>>(n_z, T{0});
    if (n_x > 0) {
      for (std::size_t t = 0; t < n_x; ++t) {
        const Dim2<T> frame = xz0(t);
        for (std::size_t k = 0; k < n_z; ++k) (*buf)[k] += frame.power(k);
      }
      const T inv = T{1} / n_x;
      for (std::size_t k = 0; k < n_z; ++k) (*buf)[k] *= inv;
    }
    return {z_axis, typename Dim2<T>::Power{*buf}, y0, buf};
  }

  Dim2<T> peak_hold() const {
    const std::size_t       n_x = nx();
    const std::size_t       n_z = nz();
    std::shared_ptr<vec<T>> buf = std::make_shared<vec<T>>(n_z, T{0});
    for (std::size_t t = 0; t < n_x; ++t) {
      const Dim2<T> frame = xz0(t);
      for (std::size_t k = 0; k < n_z; ++k) (*buf)[k] = std::max((*buf)[k], frame.power(k));
    }
    return {z_axis, typename Dim2<T>::Power{*buf}, y0, buf};
  }

  Dim3<T, 0> span(std::size_t x0_, std::size_t x1_) const {
    const Qtz sub_x{x1_ - x0_, x_axis.rho, x_axis[x0_]};
    return {sub_x, z_axis, variant, y0, x0 + x0_, x0 + x1_, z0, z1, hold};
  }

  static Dim3<T, 0> from_power(const Qtz& qx, const Qtz& qz, vec<T> pow, T floor) {
    std::shared_ptr<vec<T>> buf = std::make_shared<vec<T>>(std::move(pow));
    axis::Axis<T>           y{
      axis::OctaveHz<T>{qz, false}
    };
    const Power3D dimpow = {*buf, qz.n};
    return {qx, y, dimpow, floor, 0, qx.n, 0, qz.n, buf};
  }

  static Dim3<T, 0> from_table_pow(const Qtz& qx, vec<T> z, vec<T> dz, vec<T> pow, T floor) {
    const std::size_t             nz = z.size();
    std::shared_ptr<TableHold<T>> buf
      = std::make_shared<TableHold<T>>(TableHold<T>{std::move(z), std::move(dz), std::move(pow)});
    const axis::Table<T> tbl{buf->z, buf->dz, buf};
    return {qx, axis::Axis<T>(tbl), Power3D(buf->pow, nz), floor, 0, qx.n, 0, nz, buf};
  }
};
}

namespace field {
struct Power {
  template <typename T>
  static db field(const dim::Dim2<T>& d) {
    T t{};
    for (std::size_t i = 0; i < d.nz(); ++i) t += d.power(i);
    return db{t, db::pow};
  }
};

struct PowerDb {
  template <typename T>
  static T field(const dim::Dim2<T>& d) {
    const T p   = Power::field(d)[db::pow];
    const T val = db{std::max(p, d.y0), db::pow}[db::log];
    return val;
  }
};

struct Peak {
  template <typename T>
  static pt<T, db> field(const dim::Dim2<T>& d) {
    T    top_z{};
    T    top_d{};
    bool has = false;
    for (std::size_t i = 0; i < d.nz(); ++i) {
      const T p = d.density(i);
      if (!has || p > top_d) {
        top_d = p;
        top_z = d.z(i);
        has   = true;
      }
    }
    return {top_z, db(top_d, db::pow)};
  }
};

struct Centroid {
  template <typename T>
  static T field(const dim::Dim2<T>& d) {
    T num{};
    T den{};
    for (std::size_t i = 0; i < d.nz(); ++i) {
      const T p = d.power(i);
      num += d.z(i) * p;
      den += p;
    }
    return den > T{0} ? num / den : T{0};
  }
};

struct Spread {
  template <typename T>
  static T field(const dim::Dim2<T>& d) {
    const T c = Centroid::field(d);
    T       num{};
    T       den{};
    for (std::size_t i = 0; i < d.nz(); ++i) {
      const T p  = d.power(i);
      const T dz = d.z(i) - c;
      num += dz * dz * p;
      den += p;
    }
    return den > T{0} ? std::sqrt(num / den) : T{0};
  }
};

struct Flatness {
  template <typename T>
  static T field(const dim::Dim2<T>& d) {
    T w_tot{};
    T log_tot{};
    T p_tot{};
    for (std::size_t i = 0; i < d.nz(); ++i) {
      const T p = d.power(i);
      if (p <= d.y0) continue;
      const T w = d.dz(i);
      w_tot += w;
      log_tot += w * std::log(p / w);
      p_tot += p;
    }
    if (!(w_tot > T{0}) || !(p_tot > T{0})) return T{0};
    return std::exp(log_tot / w_tot - std::log(p_tot / w_tot));
  }
};

struct Tilt {
  template <typename T>
  static T field(const dim::Dim2<T>& d) {
    const axis::Axis<T> oct = d.z_axis.octave();
    T                   sw{};
    T                   sx{};
    T                   sy{};
    T                   sxx{};
    T                   sxy{};
    for (std::size_t i = 0; i < d.nz(); ++i) {
      const T p = d.power(i);
      if (!(p > d.y0)) continue;
      const T w = oct.width(i);
      const T x = oct.coord(i);
      const T y = T{10} * std::log10(d.density(i));
      sw += w;
      sx += w * x;
      sy += w * y;
      sxx += w * x * x;
      sxy += w * x * y;
    }
    const T denom = sw * sxx - sx * sx;
    if (denom == T{0}) return T{0};
    const T slope  = (sw * sxy - sx * sy) / denom;
    const T oct_db = k::oct;
    return d.z_axis.is_octave() ? slope - oct_db : slope;
  }
};

struct Rolloff {
  template <typename T>
  static T field(const dim::Dim2<T>& d, T fraction) {
    const T target = fraction * Power::field(d)[db::pow];
    T       total{};
    for (std::size_t i = 0; i < d.nz(); ++i) {
      total += d.power(i);
      if (total >= target) return d.z(i);
    }
    return d.nz() > 0 ? d.z(d.nz() - 1) : T{0};
  }
};

struct Level {
  template <typename T>
  static opt<db> field(const dim::Dim2<T>& d) {
    vec lvl;
    vec wht;
    lvl.reserve(d.nz());
    wht.reserve(d.nz());
    for (std::size_t i = 0; i < d.nz(); ++i) {
      const T p = d.power(i);
      if (!(p > d.y0)) continue;
      lvl.push_back(T{10} * std::log10(d.density(i)));
      wht.push_back(d.dz(i));
    }
    const opt thr = otsus_method(lvl, wht, k::Lin);
    if (!thr) return std::nullopt;
    return opt<db>{db(*thr, db::log)};
  }
};

struct Edge {
  template <typename T>
  static pt<T, T> field(const dim::Dim2<T>& d, db level) {
    const T threshold = level[db::log];
    T       lo{};
    T       hi{};
    bool    has = false;
    for (std::size_t i = 0; i < d.nz(); ++i) {
      const T p = d.power(i);
      if (!(p > d.y0)) continue;
      const T lvl = T{10} * std::log10(d.density(i));
      if (lvl >= threshold) {
        const T z = d.z(i);
        if (!has) {
          lo  = z;
          has = true;
        }
        hi = z;
      }
    }
    return {lo, hi};
  }
};

struct Support {
  template <typename T>
  static opt<pt<T, T>> field(const dim::Dim2<T>& d) {
    T    lo{};
    T    hi{};
    bool any = false;
    for (std::size_t i = 0; i < d.nz(); ++i) {
      if (!(d.power(i) > d.y0)) continue;
      if (!any) {
        lo  = d.z(i) - T{0.5} * d.dz(i);
        any = true;
      }
      hi = d.z(i) + T{0.5} * d.dz(i);
    }
    if (!any) return std::nullopt;
    return pt<T, T>{lo, hi};
  }
};

struct OctaveDensity {
  template <typename T>
  static std::pair<Qtz, vec<>> field(const dim::Dim2<T>& d, double rho = k::semioct) {
    const std::size_t n = d.nz();
    if (n == 0) return {Qtz(0, rho, 0.0), {}};
    if (const auto* oh = std::get_if<axis::OctaveHz<T>>(&d.z_axis.variant)) {
      if (!oh->shelf && oh->qz.rho == rho) {
        vec<double> density(n);
        for (std::size_t k = 0; k < n; ++k) density[k] = d.power(k) * rho;
        return {oh->qz, std::move(density)};
      }
    }

    if (const auto* la = std::get_if<axis::LogAxis>(&d.z_axis.variant)) {
      if (la->qz.rho == rho) {
        vec<double> density(n);
        for (std::size_t k = 0; k < n; ++k) density[k] = d.power(k) * rho;
        return {la->qz, std::move(density)};
      }
    }

    const bool        is_oct = d.z_axis.is_octave();
    const double      o0 = is_oct ? d.z(0)
                                  : std::log2(std::max(d.z(0) - T{0.5} * d.dz(0), T{0.5} * d.z(0)));
    const double      o1 = is_oct ? d.z(n - 1) + d.dz(n - 1)
                                  : std::log2(d.z(n - 1) + T{0.5} * d.dz(n - 1));
    const std::size_t n_o = std::ceil(std::max(0.0, (o1 - o0) * rho));
    const Qtz         oct{std::max<std::size_t>(1, n_o), rho, o0};
    vec               density(oct.n, 0.0);

    for (std::size_t k = 0; k < n; ++k) {
      const double a0  = is_oct ? d.z(k)
                                : std::log2(std::max(d.z(k) - T{0.5} * d.dz(k), T{0.5} * d.z(k)));
      const double a1  = is_oct ? d.z(k) + d.dz(k) : std::log2(d.z(k) + T{0.5} * d.dz(k));
      const double w   = a1 - a0;
      const double lvl = w > 0.0 ? d.power(k) / w : 0.0;
      axis::Octave<double>::spread(a0, a1, lvl, oct, density);
    }

    return {oct, std::move(density)};
  }
};

struct Distance {
  template <typename T>
  static pt<T, T> field(const dim::Dim2<T>& a, const dim::Dim2<T>& b) {
    const Qtz                ax_a{a.nz(), T{1} / a.dz(0), a.z(0)};
    const Qtz                ax_b{b.nz(), T{1} / b.dz(0), b.z(0)};
    const std::array<Qtz, 2> axis{ax_a, ax_b};
    const Qtz                common = axis::Octave<T>::combine(axis);
    vvec                     pair(2);
    pair[0].resize(a.nz());
    pair[1].resize(b.nz());
    for (std::size_t i = 0; i < a.nz(); ++i) pair[0][i] = a.power(i);
    for (std::size_t i = 0; i < b.nz(); ++i) pair[1][i] = b.power(i);
    const vvec   align = axis::Octave<T>::resample(axis, pair, common);
    const vec<>& va    = align[0];
    const vec<>& vb    = align[1];
    const double sa    = sum(va);
    const double sb    = sum(vb);
    const double sim   = cosine(va, vb);
    double       sq    = 0.0;
    std::size_t  n     = 0;

    for (std::size_t i = 0; i < common.n; ++i) {
      const double pa = sa > 0.0 ? va[i] / sa : 0.0;
      const double pb = sb > 0.0 ? vb[i] / sb : 0.0;
      if (!(pa > k::min_normal<>) || !(pb > k::min_normal<>)) continue;
      const double d = 10.0 * std::log10(pa) - 10.0 * std::log10(pb);
      sq += d * d;
      ++n;
    }

    const T rmse = n > 0 ? std::sqrt(sq / n) : k::INF<T>;
    const T s    = sim;
    return {rmse, s};
  }
};
}

}

template <typename D>
struct SpectralShape;

template <typename T>
struct SpectralShape<spectral::dim::Dim2<T>> {
  spectral::dim::Dim2<T> d{};

  std::size_t nz() const { return d.nz(); }
  T           z(std::size_t k) const { return d.z(k); }
  T           dz(std::size_t k) const { return d.dz(k); }
  db          y0() const { return db{d.y0, db::pow}; }
  T           bin_power(std::size_t k) const { return d.power(k); }
  T           bin_density(std::size_t k) const { return d.density(k); }

  SpectralShape<spectral::dim::Dim2<T>> octave() const { return {d.octave()}; }
  SpectralShape<spectral::dim::Dim2<T>> band(T z0, T z1) const { return {d.band(z0, z1)}; }

  db            power() const { return spectral::field::Power::field(d); }
  T             power_db() const { return spectral::field::PowerDb::field(d); }
  pt<T, db>     peak() const { return spectral::field::Peak::field(d); }
  T             centroid() const { return spectral::field::Centroid::field(d); }
  T             spread() const { return spectral::field::Spread::field(d); }
  T             flatness() const { return spectral::field::Flatness::field(d); }
  T             tilt() const { return spectral::field::Tilt::field(d); }
  T             rolloff(T fraction) const { return spectral::field::Rolloff::field(d, fraction); }
  opt<db>       level() const { return spectral::field::Level::field(d); }
  pt<T, T>      edge(db level) const { return spectral::field::Edge::field(d, level); }
  opt<pt<T, T>> support() const { return spectral::field::Support::field(d); }
  std::pair<Qtz, vec<double>> oct_density(double rho = k::semioct) const {
    return spectral::field::OctaveDensity::field(d, rho);
  }
};

template <typename T, std::size_t X1>
struct SpectralShape<spectral::dim::Dim3<T, X1>> {
 private:
  template <typename Type, std::size_t NX>
  using Dim3 = spectral::dim::Dim3<Type, NX>;

  template <typename Type>
  using Dim2 = spectral::dim::Dim2<Type>;

 public:
  Dim3<T, X1> d{};

  std::size_t nx() const { return d.nx(); }
  std::size_t nz() const { return d.nz(); }
  db          y0() const { return db{d.y0, db::pow}; }
  const Qtz&  x_axis() const { return d.x_axis; }

  SpectralShape<Dim3<T, X1>> octave() const { return {d.octave()}; }
  SpectralShape<Dim3<T, X1>> band(T z0, T z1) const { return {d.band(z0, z1)}; }
  SpectralShape<Dim3<T, 0>>  span(std::size_t x0, std::size_t x1) const { return {d.span(x0, x1)}; }
  SpectralShape<Dim2<T>>     xz0(std::size_t x) const { return {d.xz0(x)}; }
  SpectralShape<Dim2<T>>     mean() const { return {d.mean()}; }
  SpectralShape<Dim2<T>>     peak_hold() const { return {d.peak_hold()}; }

  auto power() const { return lift(&spectral::field::Power::field<T>); }
  auto power_db() const { return lift(&spectral::field::PowerDb::field<T>); }
  auto peak() const { return lift(&spectral::field::Peak::field<T>); }
  auto centroid() const { return lift(&spectral::field::Centroid::field<T>); }
  auto spread() const { return lift(&spectral::field::Spread::field<T>); }
  auto flatness() const { return lift(&spectral::field::Flatness::field<T>); }
  auto tilt() const { return lift(&spectral::field::Tilt::field<T>); }
  auto rolloff(T fraction) const { return lift(&spectral::field::Rolloff::field<T>, fraction); }
  auto level() const { return lift(&spectral::field::Level::field<T>); }
  auto edge(db level) const { return lift(&spectral::field::Edge::field<T>, level); }
  auto support() const { return lift(&spectral::field::Support::field<T>); }

 private:
  template <typename R>
  auto lift(R (*fn)(const Dim2<T>&)) const {
    if constexpr (X1 > 0) {
      std::array<R, X1> series{};
      const std::size_t nx = std::min(X1, d.nx());
      for (std::size_t i = 0; i < nx; ++i) series[i] = fn(d.xz0(i));
      return series;
    }
    else {
      vec<R> series(d.nx());
      for (std::size_t i = 0; i < d.nx(); ++i) series[i] = fn(d.xz0(i));
      return series;
    }
  }

  template <typename R, typename Arg>
  auto lift(R (*fn)(const Dim2<T>&, Arg), Arg arg) const {
    if constexpr (X1 > 0) {
      std::array<R, X1> serie{};
      const std::size_t nx = std::min(X1, d.nx());
      for (std::size_t i = 0; i < nx; ++i) serie[i] = fn(d.xz0(i), arg);
      return serie;
    }
    else {
      vec<R> serie(d.nx());
      for (std::size_t i = 0; i < d.nx(); ++i) serie[i] = fn(d.xz0(i), arg);
      return serie;
    }
  }
};

template <typename T>
SpectralShape(spectral::dim::Dim2<T>) -> SpectralShape<spectral::dim::Dim2<T>>;

template <typename T, std::size_t X1>
SpectralShape(spectral::dim::Dim3<T, X1>) -> SpectralShape<spectral::dim::Dim3<T, X1>>;

using Shape2D = SpectralShape<spectral::dim::Dim2<double>>;
using Shape3D = SpectralShape<spectral::dim::Dim3<double, 0>>;

}
