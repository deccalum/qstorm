#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <variant>

#include "algorithm/math_constant.h"
#include "algorithm/math_scalar.h"

namespace qstorm::synth {

template <typename Spec = void, std::floating_point T = double>
struct Wave;

namespace wave {
template <std::floating_point T>
inline T freq_ratio(T fc, T rho) {
  if (!(rho > T{0}) || !(fc > T{0})) return T{0};
  return std::clamp(fc / rho, T{0}, std::nextafter(T{0.5}, T{0}));
}

template <std::floating_point T>
constexpr T apply_polarity(T y, bool unipolar) {
  return unipolar ? T{0.5} * (y + T{1}) : y;
}

template <std::floating_point T = double>
struct State {
  T phase{};
};

template <std::floating_point T>
inline T step_phase(State<T>& st, T phase0, T dt, T df, T pm, bool sync) {
  if (sync) st.phase = algorithm::wrap_unit(phase0);
  const T t = algorithm::wrap_unit(st.phase + pm);
  st.phase  = algorithm::wrap_unit(st.phase + dt + df);
  return t;
}

// ********************************************************
// *** [Poly -BLEP/BLAMP] Analytic Morph Oscillator     ***
// *** O(1) per sample — audio rate and LFO rate        ***
// *** sine, triangle, saw, ramp, square                ***
// *** mix: sine, tri/saw, pulse; skew width            ***
// ********************************************************

namespace poly {
template <std::floating_point T = double>
struct Shape {
  std::array<T, 3> mix{T{1}, T{0}, T{0}};  // {sine, tri_saw, pulse}
  T                skew{T{0.5}};           // tri<->saw symmetry and pulse width (PWM)

  template <std::floating_point U>
    requires(!std::is_same_v<T, U>)
  constexpr operator Shape<U>() const {
    return {
      {U(mix[0]), U(mix[1]), U(mix[2])},
      U(skew)
    };
  }
};

// clang-format off
inline constexpr Shape sine     { {1.0, 0.0, 0.0}, 0.5 };
inline constexpr Shape triangle { {0.0, 1.0, 0.0}, 0.5 };
inline constexpr Shape saw      { {0.0, 1.0, 0.0}, 1.0 };
inline constexpr Shape ramp     { {0.0, 1.0, 0.0}, 0.0 };
inline constexpr Shape square   { {0.0, 0.0, 1.0}, 0.5 };
// clang-format on

template <std::floating_point T>
constexpr Shape<T> morph(const Shape<T>& a, const Shape<T>& b, std::type_identity_t<T> t) {
  const T u = std::clamp(t, T{0}, T{1});
  return {
    {
     std::lerp(a.mix[0], b.mix[0], u),
     std::lerp(a.mix[1], b.mix[1], u),
     std::lerp(a.mix[2], b.mix[2], u),
     },
    std::lerp(a.skew, b.skew, u),
  };
}

template <std::floating_point T = double>
struct Coeff {
  T        dt{};
  Shape<T> shape = sine;
  T        phase{};
  bool     unipolar = false;

 private:
  static constexpr T polyblep(T t, T step_dt) {
    if (!(step_dt > T{0})) return T{0};
    if (t < step_dt) {
      const T u = t / step_dt;
      return u + u - u * u - T{1};
    }
    if (t > T{1} - step_dt) {
      const T u = (t - T{1}) / step_dt;
      return u * u + u + u + T{1};
    }
    return T{0};
  }

  static constexpr T polyblamp(T t, T step_dt) {
    if (!(step_dt > T{0})) return T{0};
    if (t < step_dt) {
      const T u = T{1} - t / step_dt;
      return (step_dt / T{6}) * u * u * u;
    }
    if (t > T{1} - step_dt) {
      const T u = T{1} - (T{1} - t) / step_dt;
      return (step_dt / T{6}) * u * u * u;
    }
    return T{0};
  }

  static constexpr T saw_blep(T u, T step_dt) { return T{2} * u - T{1} - polyblep(u, step_dt); }

  static inline T tri_saw_blamp(T t, T step_dt, T skew) {
    const T s   = std::clamp(skew, T{0}, T{1});
    const T eps = std::cbrt(std::numeric_limits<T>::epsilon())
                * std::max(step_dt, std::numeric_limits<T>::epsilon());
    if (s >= T{1} - eps) return saw_blep(algorithm::wrap_unit(t + T{0.5}), step_dt);
    if (s <= eps) return -saw_blep(algorithm::wrap_unit(t + T{0.5}), step_dt);

    const T p0 = algorithm::wrap_unit(T{1} - T{0.5} * s);
    const T p1 = algorithm::wrap_unit(T{0.5} * s);
    const T r  = algorithm::wrap_unit(t - p0);
    const T y0 = r < s ? (-T{1} + (T{2} / s) * r) : (T{1} - (T{2} / (T{1} - s)) * (r - s));
    const T ds = T{2} / (s * (T{1} - s));
    return y0 + ds * (polyblamp(r, step_dt) - polyblamp(algorithm::wrap_unit(t - p1), step_dt));
  }

  static inline T pulse_blep(T t, T step_dt, T width) {
    const T d  = std::clamp(width, T{0}, T{1});
    const T u0 = algorithm::wrap_unit(t - (T{0.25} - T{0.5} * d));
    const T u1 = algorithm::wrap_unit(t - (T{0.25} + T{0.5} * d));
    return saw_blep(u1, step_dt) - saw_blep(u0, step_dt);
  }

 public:
  State<T> state() const { return {algorithm::wrap_unit(phase)}; }

  T eval(T t, T dt_eff) const {
    T total{};
    if (shape.mix[0] != T{0}) total += shape.mix[0] * std::sin(T{2} * k::pi_v<T> * t);
    if (shape.mix[1] != T{0}) total += shape.mix[1] * tri_saw_blamp(t, dt_eff, shape.skew);
    if (shape.mix[2] != T{0}) total += shape.mix[2] * pulse_blep(t, dt_eff, shape.skew);
    return apply_polarity(total, unipolar);
  }

  T step(State<T>& st, T df = T{0}, T pm = T{0}, bool sync = false) const {
    const T t      = step_phase(st, phase, dt, df, pm, sync);
    const T dt_eff = std::min(std::abs(dt + df), std::nextafter(T{0.5}, T{0}));
    return eval(t, dt_eff);
  }
};

template <std::floating_point T = double>
struct Spec {
  T        fc{};
  Shape<T> shape = sine;
  T        phase{};
  bool     unipolar = false;

  Coeff<T> tune(T rho) const {
    return {freq_ratio(fc, rho), shape, algorithm::wrap_unit(phase), unipolar};
  }
};
}

// ********************************************************
// *** [Unified Spectral] Morphable (m, s) Fourier Sum  ***
// *** y(x,m,s) = (8-4m)(1-0.5s)/pi^(2-m) sum W/n^(2-m) ***
// *** tri 0,0; square 1,0; saw 1,1; ramp 0,1           ***
// *** sine is rolloff 0                                ***
// ********************************************************

namespace unified {

/// |  Pure Shape  | m | s | rolloff |
/// |:-------------|:-:|:-:|:--------|
/// | Triangle     | 0 | 0 |    1    |
/// | Square       | 1 | 0 |    1    |
/// | Sawtooth     | 1 | 1 |    1    |
/// | Clausen/Ramp | 0 | 1 |    1    |
/// | Sine         | - | - |    0    |
template <std::floating_point T = double>
inline T harmonic_weight(std::size_t n, T m, T s, T rolloff = T{1}) {
  if (n == 0) return T{0};
  const T mc      = std::clamp(m, T{0}, T{1});
  const T sc      = std::clamp(s, T{0}, T{1});
  const T rc      = std::clamp(rolloff, T{0}, T{1});
  const T odd_alt = (n & 1u) == 0u ? T{0} : (((n >> 1u) & 1u) == 0u ? T{1} : T{-1});
  const T odd_pos = (n & 1u) != 0u ? T{1} : T{0};
  const T all_alt = (n & 1u) != 0u ? T{1} : T{-1};
  const T w       = std::lerp(std::lerp(odd_alt, odd_pos, mc), all_alt, sc);
  const T exp_p   = T{2} - mc;
  const T scale   = (T{8} - T{4} * mc) * (T{1} - T{0.5} * sc) / std::pow(k::pi_v<T>, exp_p);
  const T raw     = scale * w / std::pow(T(n), exp_p);
  if (n == 1) return std::lerp(T{1}, raw, rc);
  if (rc == T{0}) return T{0};
  return raw * std::pow(rc, T(n - 1));
}

template <std::floating_point T = double>
inline void fill_harmonic(vec<T>& dst, std::size_t n_max, T nyq, T m, T s, T rolloff) {
  dst.clear();
  if (n_max == 0) return;
  const T rc    = std::clamp(rolloff, T{0}, T{1});
  const T floor = std::numeric_limits<T>::epsilon();
  dst.reserve(n_max);
  T decay = T{1};
  for (std::size_t n = 1; n <= n_max; ++n) {
    if (n > 1) {
      decay *= rc;
      if (decay <= floor) break;
    }
    const T fade = (n == 1 || !(nyq > T{0})) ? T{1} : std::clamp(nyq - T(n), T{0}, T{1});
    const T base = harmonic_weight<T>(n, m, s, n == 1 ? rc : T{1});
    dst.push_back(base * decay * fade);
  }
  while (dst.size() > 1 && dst.back() == T{0}) dst.pop_back();
}

template <std::floating_point T = double>
struct Coeff {
  T      dt{};
  vec<T> weight;
  T      phase{};
  bool   unipolar = false;

  State<T> state() const { return {algorithm::wrap_unit(phase)}; }

  T eval(T t) const {
    if (weight.empty()) return apply_polarity(T{0}, unipolar);
    const T theta   = T{2} * k::pi_v<T> * t;
    const T cos_t   = std::cos(theta);
    const T two_cos = T{2} * cos_t;
    T       s_prev2 = T{0};
    T       s_prev1 = std::sin(theta);
    T       total   = weight[0] * s_prev1;
    for (std::size_t i = 1; i < weight.size(); ++i) {
      const T s_curr = two_cos * s_prev1 - s_prev2;
      s_prev2        = s_prev1;
      s_prev1        = s_curr;
      total += weight[i] * s_curr;
    }
    return apply_polarity(total, unipolar);
  }

  T step(State<T>& st, T df = T{0}, T pm = T{0}, bool sync = false) const {
    return eval(step_phase(st, phase, dt, df, pm, sync));
  }
};

template <std::floating_point T = double>
struct Spec {
  T           fc{};
  T           m{};
  T           s{};
  T           rolloff{T{1}};
  std::size_t harmonic{};
  T           phase{};
  bool        unipolar = false;

  Coeff<T> tune(T rho) const {
    Coeff<T> c;
    c.dt       = freq_ratio(fc, rho);
    c.phase    = algorithm::wrap_unit(phase);
    c.unipolar = unipolar;
    if (!(c.dt > T{0})) {
      const std::size_t n_max = harmonic > 0 ? harmonic : std::size_t{1};
      fill_harmonic(c.weight, n_max, T{0}, m, s, rolloff);
      return c;
    }
    const T           nyq   = T{0.5} / c.dt;
    const std::size_t n_nyq = std::size_t(std::floor(nyq));
    const std::size_t n_max = harmonic > 0 ? std::min(harmonic, n_nyq) : n_nyq;
    fill_harmonic(c.weight, n_max, nyq, m, s, rolloff);
    return c;
  }
};
}

// ********************************************************
// *** [Wavetable] Octave-Mipmapped Band-Limited Table  ***
// *** O(1) cubic Hermite lookup, arbitrary spectra     ***
// *** each mip halves the harmonic limit               ***
// *** from sin/cos weights or one cycle                ***
// ********************************************************

namespace table {
template <std::floating_point T = double>
struct Bank {
  vvec<T> mip;
};

template <std::floating_point T = double>
inline Bank<T>
build_harmonic(std::span<const T> sin_w, std::span<const T> cos_w, std::size_t table_size) {
  const std::size_t n    = std::max<std::size_t>(4, std::bit_ceil(table_size));
  const std::size_t half = n / 2;
  const std::size_t n_h  = std::max(sin_w.size(), cos_w.size());

  Bank<T> bank;
  for (std::size_t max_h = half - 1; max_h >= 1; max_h >>= 1u) {
    const std::size_t limit = std::min(max_h, n_h);
    vec<T>            level(n, T{0});
    for (std::size_t i = 0; i < n; ++i) {
      const T theta = T{2} * k::pi_v<T> * T(i) / T(n);
      T       total = T{0};
      for (std::size_t h = 1; h <= limit; ++h) {
        const T a     = h <= cos_w.size() ? cos_w[h - 1] : T{0};
        const T b     = h <= sin_w.size() ? sin_w[h - 1] : T{0};
        const T angle = T(h) * theta;
        total += a * std::cos(angle) + b * std::sin(angle);
      }
      level[i] = total;
    }
    bank.mip.push_back(std::move(level));
    if (max_h == 1) break;
  }

  return bank;
}

template <std::floating_point T = double>
inline Bank<T> build_cycle(std::span<const T> cycle) {
  if (cycle.empty()) return {};
  const std::size_t n     = std::max<std::size_t>(4, std::bit_ceil(cycle.size()));
  const std::size_t max_h = n / 2 - 1;

  vec<T> resampled(n);
  for (std::size_t i = 0; i < n; ++i) {
    const T           u  = T(i) * T(cycle.size()) / T(n);
    const std::size_t i0 = std::size_t(u) % cycle.size();
    const std::size_t i1 = (i0 + 1) % cycle.size();
    const T           f  = u - std::floor(u);
    resampled[i]         = std::lerp(cycle[i0], cycle[i1], f);
  }

  vec<T>  sin_w(max_h, T{0});
  vec<T>  cos_w(max_h, T{0});
  const T norm = T{2} / T(n);
  for (std::size_t h = 1; h <= max_h; ++h) {
    T cos_sum = T{0};
    T sin_sum = T{0};
    for (std::size_t i = 0; i < n; ++i) {
      const T angle = T{2} * k::pi_v<T> * T(h) * T(i) / T(n);
      cos_sum += resampled[i] * std::cos(angle);
      sin_sum += resampled[i] * std::sin(angle);
    }
    cos_w[h - 1] = norm * cos_sum;
    sin_w[h - 1] = norm * sin_sum;
  }

  return build_harmonic<T>(sin_w, cos_w, n);
}

template <std::floating_point T = double>
inline Bank<T> build_unified(T m, T s, T rolloff, std::size_t table_size) {
  const std::size_t n     = std::max<std::size_t>(4, std::bit_ceil(table_size));
  const std::size_t max_h = n / 2 - 1;
  vec<T>            sin_w;
  unified::fill_harmonic(sin_w, max_h, T{0}, m, s, rolloff);
  return build_harmonic<T>(sin_w, {}, n);
}

template <std::floating_point T = double>
inline std::shared_ptr<const vec<Bank<T>>>
build_unified_morph(T m0, T s0, T r0, T m1, T s1, T r1, std::size_t n_frame,
                    std::size_t table_size) {
  const std::size_t n = std::max<std::size_t>(1, n_frame);
  auto              x = std::make_shared<vec<Bank<T>>>();
  x->reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    const T u = n > 1 ? T(i) / T(n - 1) : T{0};
    x->push_back(build_unified<T>(std::lerp(m0, m1, u), std::lerp(s0, s1, u), std::lerp(r0, r1, u),
                                  table_size));
  }
  return x;
}

template <std::floating_point T = double>
struct Coeff {
  T                                   dt{};
  std::shared_ptr<const vec<Bank<T>>> frame;
  T                                   pos{};
  T                                   phase{};
  bool                                unipolar = false;

 private:
  static inline T hermite_lookup(std::span<const T> level, T t) {
    const std::size_t n = level.size();
    if (n < 4) return T{0};
    const std::size_t mask = n - 1;
    const T           idx  = t * T(n);
    const std::size_t i1   = std::size_t(idx) & mask;
    const T           f    = idx - std::floor(idx);
    const T           y0   = level[(i1 - 1) & mask];
    const T           y1   = level[i1];
    const T           y2   = level[(i1 + 1) & mask];
    const T           y3   = level[(i1 + 2) & mask];
    return algorithm::hermite4(y0, y1, y2, y3, f);
  }

  static inline T sample_bank(const Bank<T>& bank, T t, T dt_eff) {
    if (bank.mip.empty() || bank.mip[0].empty()) return T{0};
    const std::size_t size  = bank.mip[0].size();
    const std::size_t max_k = bank.mip.size() - 1;
    if (!(dt_eff > T{0})) return hermite_lookup(bank.mip[0], t);
    if (dt_eff >= T{0.5}) return T{0};

    const T           kf = std::log2(std::max(T{2} * T(size) * dt_eff, T{1}));
    const std::size_t k0 = std::min(max_k, std::size_t(std::floor(kf)));
    const std::size_t k1 = std::min(max_k, k0 + 1);
    const T           u  = kf - std::floor(kf);
    const T           v0 = hermite_lookup(bank.mip[k0], t);
    if (k0 == k1 || u == T{0}) return v0;
    const T v1 = hermite_lookup(bank.mip[k1], t);
    return std::lerp(v0, v1, u);
  }

 public:
  State<T> state() const { return {algorithm::wrap_unit(phase)}; }

  T eval(T t, T dt_eff) const {
    if (!frame || frame->empty()) return apply_polarity(T{0}, unipolar);
    const std::size_t n = frame->size();
    if (n == 1) return apply_polarity(sample_bank((*frame)[0], t, dt_eff), unipolar);

    const T           u  = std::clamp(pos, T{0}, T{1}) * T(n - 1);
    const std::size_t f0 = std::min(n - 1, std::size_t(std::floor(u)));
    const std::size_t f1 = std::min(n - 1, f0 + 1);
    const T           w  = u - std::floor(u);
    const T           v0 = sample_bank((*frame)[f0], t, dt_eff);
    if (f0 == f1 || w == T{0}) return apply_polarity(v0, unipolar);
    const T v1 = sample_bank((*frame)[f1], t, dt_eff);
    return apply_polarity(std::lerp(v0, v1, w), unipolar);
  }

  T step(State<T>& st, T df = T{0}, T pm = T{0}, bool sync = false) const {
    const T t = step_phase(st, phase, dt, df, pm, sync);
    return eval(t, std::abs(dt + df));
  }
};

template <std::floating_point T = double>
struct Spec {
  T                                   fc{};
  std::shared_ptr<const vec<Bank<T>>> frame;
  T                                   pos{};
  T                                   phase{};
  bool                                unipolar = false;

  Coeff<T> tune(T rho) const {
    return {freq_ratio(fc, rho), frame, std::clamp(pos, T{0}, T{1}), algorithm::wrap_unit(phase),
            unipolar};
  }
};
}

template <std::floating_point T = double>
using Variant
  = std::variant<Wave<poly::Spec<T>, T>, Wave<unified::Spec<T>, T>, Wave<table::Spec<T>, T>>;
}

// ********************************************************
// *** [Wave] Generic & Type-Erased Variant Wrapper     ***
// *** poly, unified spectral, wavetable                ***
// ********************************************************
template <typename Spec, std::floating_point T>
struct Wave {
  using Coeff = decltype(std::declval<const Spec&>().tune(T{}));
  using State = decltype(std::declval<const Coeff&>().state());

  Spec  spec{};
  Coeff coeff{};
  State state{};

  void load(T rho) {
    coeff = spec.tune(rho);
    state = coeff.state();
  }

  void tune(T rho) { coeff = spec.tune(rho); }
  void reset() { state = coeff.state(); }
  T&   fc() { return spec.fc; }
  T    step(T df = T{0}, T pm = T{0}, bool sync = false) { return coeff.step(state, df, pm, sync); }

  void step_buffer(std::span<T> buffer, std::span<const T> df = {}, std::span<const T> pm = {}) {
    if (df.empty() && pm.empty()) {
      for (T& x : buffer) x = coeff.step(state);
      return;
    }

    for (std::size_t i = 0; i < buffer.size(); ++i) {
      const T f = i < df.size() ? df[i] : T{0};
      const T p = i < pm.size() ? pm[i] : T{0};
      buffer[i] = coeff.step(state, f, p, false);
    }
  }
};

template <std::floating_point T>
struct Wave<void, T> {
  wave::Variant<T> variant{};

 private:
  // clang-format off
  struct Load  { T rho; void operator()(auto& w) const { w.load(rho); } };
  struct Tune  { T rho; void operator()(auto& w) const { w.tune(rho); } };
  struct Reset {        void operator()(auto& w) const { w.reset(); } };
  struct Fc    { T&          operator()(auto& w) const { return w.fc(); } };
  // clang-format on

  struct Step {
    T    df, pm;
    bool sync;
    T    operator()(auto& w) const { return w.step(df, pm, sync); }
  };

  struct Buffer {
    std::span<T>       buf;
    std::span<const T> df, pm;
    void               operator()(auto& w) const { w.step_buffer(buf, df, pm); }
  };

 public:
  Wave() = default;

  template <typename W>
    requires(!std::same_as<std::remove_cvref_t<W>, Wave>
             && std::constructible_from<wave::Variant<T>, W>)
  Wave(W&& w) : variant(std::forward<W>(w)) {}

  void load(T rho) { std::visit(Load{rho}, variant); }
  void tune(T rho) { std::visit(Tune{rho}, variant); }
  void reset() { std::visit(Reset{}, variant); }
  T&   fc() { return std::visit(Fc{}, variant); }

  T step(T df = T{0}, T pm = T{0}, bool sync = false) {
    return std::visit(Step{df, pm, sync}, variant);
  }

  void step_buffer(std::span<T> buffer, std::span<const T> df = {}, std::span<const T> pm = {}) {
    std::visit(Buffer{buffer, df, pm}, variant);
  }
};

}
