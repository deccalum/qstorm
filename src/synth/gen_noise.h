#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <utility>
#include <variant>

#include "algorithm/math_scalar.h"
#include "algorithm/sim_distribution.h"
#include "algorithm/sim_random.h"

namespace qstorm::synth {
template <typename Spec = void, std::floating_point T = double>
struct Noise;

namespace noise {
using Source = algorithm::rng::Source;
using Dist   = algorithm::Distribution;

inline constexpr std::size_t default_rng_idx
  = Source{std::in_place_type<algorithm::rng::MT19937>}.index();

template <std::floating_point T>
inline T draw_sample(Source& rng, const Dist& dist) {
  return T(algorithm::dist::quantile(dist, algorithm::rng::uniform_open(rng)));
}

template <std::floating_point T>
constexpr T rate_ratio(T rate, T rho) {
  if (!(rho > T{0}) || !(rate > T{0})) return T{0};
  return std::clamp(rate / rho, T{0}, T{1});
}

// ********************************************************
// *** [White] Full-Bandwidth i.i.d. Distribution Noise ***
// *** amplitude default Normal(0, 1)                   ***
// ********************************************************

namespace white {
template <std::floating_point T = double>
struct State {
  Source source{};
};

template <std::floating_point T = double>
struct Coeff {
  Dist          amp       = algorithm::dist::Normal{0.0, 1.0};
  std::size_t   rng_index = default_rng_idx;
  std::uint64_t seed      = 1;
  bool          active    = false;

 private:
  struct UniformFill {
    std::span<double> buffer;
    void              operator()(auto& source) const {
      for (double& u : buffer) u = algorithm::rng::bits_uniform(source);
    }
  };

  struct QuantileFill {
    std::span<double> buffer;
    void              operator()(const auto& dist) const {
      for (double& x : buffer) x = algorithm::dist::quantile(dist, x);
    }
  };

 public:
  State<T> state() const { return {algorithm::rng::seeded_source(rng_index, seed)}; }

  T step(State<T>& st) const {
    if (!active) return T{0};
    return draw_sample<T>(st.source, amp);
  }

  void step_buffer(State<T>& st, std::span<T> buffer) const {
    if (!active) {
      std::ranges::fill(buffer, T{0});
      return;
    }
    if constexpr (std::same_as<T, double>) {
      std::visit(UniformFill{buffer}, st.source);
      std::visit(QuantileFill{buffer}, amp);
    }
    else {
      for (T& x : buffer) x = draw_sample<T>(st.source, amp);
    }
  }

  T psd(T, T) const { return active ? T{1} : T{0}; }
};

template <std::floating_point T = double>
struct Spec {
  Dist          amp       = algorithm::dist::Normal{0.0, 1.0};
  std::size_t   rng_index = default_rng_idx;
  std::uint64_t seed      = 1;

  Coeff<T> tune(T rho) const { return {amp, rng_index, seed, rho > T{0}}; }
};
}

// ********************************************************
// *** [Clocked] Sample-and-Hold / Smooth Value Noise   ***
// *** smooth = 0: stepped S&H                          ***
// *** smooth = 1: cubic Hermite                        ***
// *** fc is holds per ms, smooth in 0..1               ***
// *** amplitude default Normal(0, 1)                   ***
// ********************************************************

namespace clocked {
template <std::floating_point T = double>
struct State {
  Source           source{};
  std::array<T, 4> y{};
  T                phase{};
};

template <std::floating_point T = double>
struct Coeff {
  T             dt{};
  T             smooth{};
  Dist          amp       = algorithm::dist::Normal{0.0, 1.0};
  std::size_t   rng_index = default_rng_idx;
  std::uint64_t seed      = 1;
  bool          active    = false;

  State<T> state() const {
    State<T> st{algorithm::rng::seeded_source(rng_index, seed), {}, T{0}};
    for (T& each : st.y) each = draw_sample<T>(st.source, amp);
    return st;
  }

  T step(State<T>& st) const {
    if (!active) return T{0};
    const T held = st.y[1];
    const T y
      = smooth > T{0}
        ? std::lerp(held, algorithm::hermite4(st.y[0], st.y[1], st.y[2], st.y[3], st.phase), smooth)
        : held;
    st.phase += dt;
    if (st.phase >= T{1}) {
      st.phase -= T{1};
      st.y[0] = st.y[1];
      st.y[1] = st.y[2];
      st.y[2] = st.y[3];
      st.y[3] = draw_sample<T>(st.source, amp);
    }
    return y;
  }

  T psd(T f, T rho) const {
    if (!active || !(dt > T{0})) return T{0};
    const T          u    = f / (dt * rho);
    const T          s    = algorithm::sinc(u);
    const complex<T> h_sh = s * std::polar(T{1}, -k::pi_v<T> * u);
    const T          h_cr = s * s * s * (T{3} * s - T{2} * std::cos(k::pi_v<T> * u));
    const complex<T> h    = (T{1} - smooth) * h_sh + smooth * complex<T>{h_cr, T{0}};
    return std::norm(h);
  }
};

template <std::floating_point T = double>
struct Spec {
  T             fc{};
  T             smooth{};
  Dist          amp       = algorithm::dist::Normal{0.0, 1.0};
  std::size_t   rng_index = default_rng_idx;
  std::uint64_t seed      = 1;

  Coeff<T> tune(T rho) const {
    return {
      rate_ratio(fc, rho), std::clamp(smooth, T{0}, T{1}), amp, rng_index, seed, rho > T{0},
    };
  }
};
}

// ********************************************************
// *** [Velvet] Jittered-Grid Sparse Impulse Noise      ***
// *** Anti-bunched flat spectrum: rate impulses / ms   ***
// *** jitter in 0..1 across the grid                   ***
// *** amplitude default Binary(-1, 1)                  ***
// ********************************************************

namespace velvet {
template <std::floating_point T = double>
struct State {
  Source source{};
  T      phase{};
  T      fire{};
  bool   fired = false;
};

template <std::floating_point T = double>
struct Coeff {
  T             dt{};
  T             jitter{T{1}};
  Dist          amp       = algorithm::dist::Binary{-1.0, 1.0, 0.5};
  std::size_t   rng_index = default_rng_idx;
  std::uint64_t seed      = 1;
  bool          active    = false;

  State<T> state() const {
    Source  src  = algorithm::rng::seeded_source(rng_index, seed);
    const T fire = jitter * T(algorithm::rng::uniform_open(src));
    return {std::move(src), T{0}, fire, false};
  }

  T step(State<T>& st) const {
    if (!active || !(dt > T{0})) return T{0};
    T y{};
    st.phase += dt;
    if (!st.fired && st.phase >= st.fire) {
      y += draw_sample<T>(st.source, amp);
      st.fired = true;
    }
    if (st.phase >= T{1}) {
      st.phase -= T{1};
      st.fire  = jitter * T(algorithm::rng::uniform_open(st.source));
      st.fired = false;
      if (st.phase > st.fire) {
        y += draw_sample<T>(st.source, amp);
        st.fired = true;
      }
    }
    return y;
  }

  T psd(T, T) const { return (active && dt > T{0}) ? dt : T{0}; }
};

template <std::floating_point T = double>
struct Spec {
  T             rate{};
  T             jitter{T{1}};
  Dist          amp       = algorithm::dist::Binary{-1.0, 1.0, 0.5};
  std::size_t   rng_index = default_rng_idx;
  std::uint64_t seed      = 1;

  Coeff<T> tune(T rho) const {
    return {
      rate_ratio(rate, rho), std::clamp(jitter, T{0}, T{1}), amp, rng_index, seed, rho > T{0},
    };
  }
};
}

// ********************************************************
// *** [Dust] Memoryless Poisson Sparse Impulse Noise   ***
// *** Time-rescaled Exp(1) hazard: rate impulses / ms  ***
// *** impulses in one sample are summed                ***
// *** amplitude default Binary(-1, 1)                  ***
// ********************************************************

namespace dust {
template <std::floating_point T = double>
struct State {
  Source source{};
  T      remain{};
};

template <std::floating_point T = double>
struct Coeff {
  T             dt{};
  Dist          amp       = algorithm::dist::Binary{-1.0, 1.0, 0.5};
  std::size_t   rng_index = default_rng_idx;
  std::uint64_t seed      = 1;
  bool          active    = false;

  State<T> state() const {
    Source  src = algorithm::rng::seeded_source(rng_index, seed);
    const T gap = -std::log(T(algorithm::rng::uniform_open(src)));
    return {std::move(src), gap};
  }

  T step(State<T>& st) const {
    if (!active || !(dt > T{0})) return T{0};
    st.remain -= dt;
    if (st.remain > T{0}) return T{0};
    T total{};
    while (st.remain <= T{0}) {
      total += draw_sample<T>(st.source, amp);
      st.remain += -std::log(T(algorithm::rng::uniform_open(st.source)));
    }
    return total;
  }

  T psd(T, T) const { return (active && dt > T{0}) ? dt : T{0}; }
};

template <std::floating_point T = double>
struct Spec {
  T             rate{};
  Dist          amp       = algorithm::dist::Binary{-1.0, 1.0, 0.5};
  std::size_t   rng_index = default_rng_idx;
  std::uint64_t seed      = 1;

  Coeff<T> tune(T rho) const { return {rate_ratio(rate, rho), amp, rng_index, seed, rho > T{0}}; }
};
}

template <std::floating_point T = double>
using Variant = std::variant<Noise<white::Spec<T>, T>, Noise<clocked::Spec<T>, T>,
                             Noise<velvet::Spec<T>, T>, Noise<dust::Spec<T>, T>>;

struct White {};

template <std::floating_point T = double>
struct Clocked {
  T fc{};
  T smooth{};
};

template <std::floating_point T = double>
struct Velvet {
  T rate{};
  T jitter{T{1}};
};

template <std::floating_point T = double>
struct Dust {
  T rate{};
};

template <std::floating_point T = double>
using Mode = std::variant<White, Clocked<T>, Velvet<T>, Dust<T>>;

template <std::floating_point T = double>
struct Config {
  Dist          amp       = algorithm::dist::Normal{0.0, 1.0};
  std::size_t   rng_index = default_rng_idx;
  std::uint64_t seed      = 1;
  Mode<T>       mode{};
};
}

// ********************************************************
// *** [Noise] Generic & Type-Erased Variant Wrapper    ***
// *** white, clocked, velvet, dust                     ***
// ********************************************************
template <typename Spec, std::floating_point T>
struct Noise {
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
  void reseed(std::uint64_t seed) { spec.seed = seed; }
  void reset() { state = coeff.state(); }
  T    step() { return coeff.step(state); }
  void step_buffer(std::span<T> buffer) {
    if constexpr (std::same_as<Spec, noise::white::Spec<T>>)
      coeff.step_buffer(state, buffer);
    else
      for (T& x : buffer) x = coeff.step(state);
  }
  T    psd(T f, T rho) const { return coeff.psd(f, rho); }
};

template <std::floating_point T>
struct Noise<void, T> {
  noise::Variant<T> variant{};

 private:
  // clang-format off
  struct Load       { T              rho; void operator()(      auto& n) const { n.load(rho); } };
  struct Tune       { T              rho; void operator()(      auto& n) const { n.tune(rho); } };
  struct Reseed     { std::uint64_t seed; void operator()(      auto& n) const { n.reseed(seed); } };
  struct Reset      {                     void operator()(      auto& n) const { n.reset(); } };
  struct StepBuffer { std::span<T>   buf; void operator()(      auto& n) const { n.step_buffer(buf); } };
  struct Step       {                        T operator()(      auto& n) const { return n.step(); } };
  struct Psd        { T f; T rho;            T operator()(const auto& n) const { return n.psd(f, rho); } };
  // clang-format on
 public:
  Noise() = default;

  template <typename N>
    requires(!std::same_as<std::remove_cvref_t<N>, Noise>
             && std::constructible_from<noise::Variant<T>, N>)
  Noise(N&& n) : variant(std::forward<N>(n)) {}

  void load(T rho) { std::visit(Load{rho}, variant); }
  void tune(T rho) { std::visit(Tune{rho}, variant); }
  void reseed(std::uint64_t seed) { std::visit(Reseed{seed}, variant); }
  void reset() { std::visit(Reset{}, variant); }
  T    step() { return std::visit(Step{}, variant); }
  void step_buffer(std::span<T> buffer) { std::visit(StepBuffer{buffer}, variant); }
  T    psd(T f, T rho) const { return std::visit(Psd{f, rho}, variant); }
};

namespace noise {
template <std::floating_point T = double>
Config<T> config_of(const Noise<void, T>& ns) {
  if (const Noise<white::Spec<T>, T>* w = std::get_if<Noise<white::Spec<T>, T>>(&ns.variant))
    return {w->spec.amp, w->spec.rng_index, w->spec.seed, White{}};
  if (const Noise<clocked::Spec<T>, T>* c = std::get_if<Noise<clocked::Spec<T>, T>>(&ns.variant))
    return {c->spec.amp, c->spec.rng_index, c->spec.seed, Clocked<T>{c->spec.fc, c->spec.smooth}};
  if (const Noise<velvet::Spec<T>, T>* v = std::get_if<Noise<velvet::Spec<T>, T>>(&ns.variant))
    return {v->spec.amp, v->spec.rng_index, v->spec.seed, Velvet<T>{v->spec.rate, v->spec.jitter}};
  const Noise<dust::Spec<T>, T>& d = std::get<Noise<dust::Spec<T>, T>>(ns.variant);
  return {d.spec.amp, d.spec.rng_index, d.spec.seed, Dust<T>{d.spec.rate}};
}

template <std::floating_point T = double>
Noise<void, T> from_config(const Config<T>& cfg) {
  if (const Clocked<T>* c = std::get_if<Clocked<T>>(&cfg.mode)) {
    Noise<clocked::Spec<T>, T> out{};
    out.spec = {c->fc, c->smooth, cfg.amp, cfg.rng_index, cfg.seed};
    return out;
  }
  if (const Velvet<T>* v = std::get_if<Velvet<T>>(&cfg.mode)) {
    Noise<velvet::Spec<T>, T> out{};
    out.spec = {v->rate, v->jitter, cfg.amp, cfg.rng_index, cfg.seed};
    return out;
  }
  if (const Dust<T>* d = std::get_if<Dust<T>>(&cfg.mode)) {
    Noise<dust::Spec<T>, T> out{};
    out.spec = {d->rate, cfg.amp, cfg.rng_index, cfg.seed};
    return out;
  }
  Noise<white::Spec<T>, T> out{};
  out.spec = {cfg.amp, cfg.rng_index, cfg.seed};
  return out;
}
}

}
