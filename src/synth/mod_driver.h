#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <utility>

#include "algorithm/dsp_envelope.h"
#include "algorithm/math_constant.h"
#include "algorithm/sim_distribution.h"
#include "algorithm/sim_random.h"
#include "synth/gen_noise.h"
#include "synth/gen_waveform.h"

namespace qstorm::synth::mod {
template <std::floating_point T = double>
using Combine = T (*)(T initial, T delta);

template <std::floating_point T = double> constexpr T add(T initial, T delta) {
  return initial + delta;
}
template <std::floating_point T = double> constexpr T mul(T initial, T delta) {
  return initial * (T{1} + delta);
}
template <std::floating_point T = double> inline T oct(T initial, T delta) {
  return initial * std::exp2(delta);
}
template <std::floating_point T = double> inline T db_mul(T initial, T delta) {
  return initial * std::exp(delta * T{k::DbToLn});
}

template <typename S, typename T = double> concept Tune = requires(S& s, T rho) { s.tune(rho); };

template <typename Input, typename T = double>
concept Signal = std::same_as<std::remove_cvref_t<Input>, T> || requires(const Input& input) {
  { input.value() } -> std::same_as<const T&>;
};

template <std::floating_point T, Signal<T> Input>
constexpr const T* signal_address(const Input& input) {
  if constexpr (std::same_as<std::remove_cvref_t<Input>, T>)
    return &input;
  else
    return &input.value();
}

template <typename S, std::floating_point T>
void tune_unit(void* owner, T rho) {
  static_cast<S*>(owner)->tune(rho);
}

template <std::floating_point T = double>
struct Router {
 private:
  struct Target {
    T*               output  = nullptr;
    T                initial = T{0};
    T                prev    = T{0};
    T                delta   = T{0};
    Combine<T>       combine = add<T>;
    opt<std::size_t> tuner_i{};
    bool             reset = true;
  };

  struct Cord {
    const T*    input    = nullptr;
    const T*    scale    = nullptr;
    std::size_t target_i = 0;
    T           depth    = T{0};
  };

  struct Tuner {
    void* owner            = nullptr;
    void (*tune)(void*, T) = nullptr;
    bool dirty             = false;
  };

  vec<Target> target;
  vec<Cord>   cord;
  vec<Tuner>  tuner;
  T           prev_rho = T{0};

  T initial_of(const T* output) const {
    for (const Target& each : target)
      if (each.output == output && each.reset) return each.initial;
    return *output;
  }

  std::size_t init_target(T* output, Combine<T> combine, opt<std::size_t> tuner_i) {
    T    initial = *output;
    bool first   = true;
    for (std::size_t i = 0; i < target.size(); ++i) {
      if (target[i].output != output) continue;
      if (target[i].reset) {
        initial = target[i].initial;
        if (!target[i].tuner_i && tuner_i) target[i].tuner_i = tuner_i;
      }
      first = false;
      if (target[i].combine == combine) return i;
    }
    target.push_back({output, initial, *output, T{0}, combine, tuner_i, first});
    return target.size() - 1;
  }

  template <Tune<T> S>
  std::size_t init_tuner(S& unit) {
    void* p = &unit;
    for (std::size_t i = 0; i < tuner.size(); ++i)
      if (tuner[i].owner == p) return i;
    tuner.push_back({p, &tune_unit<S, T>, false});
    return tuner.size() - 1;
  }

 public:
  Router()                         = default;
  Router(const Router&)            = delete;
  Router& operator=(const Router&) = delete;
  Router(Router&&)                 = delete;
  Router& operator=(Router&&)      = delete;

  template <Signal<T> In>
  void assign(const In& input, T& output, T depth, Combine<T> combine = add<T>,
              const T* scale = nullptr) {
    const std::size_t i = init_target(&output, combine, std::nullopt);
    cord.push_back({signal_address<T>(input), scale, i, depth});
  }

  template <Signal<T> In, Tune<T> S>
  void assign_tuned(const In& input, S& unit, T& output, T depth, Combine<T> combine = add<T>,
                    const T* scale = nullptr) {
    const std::size_t ti = init_tuner(unit);
    const std::size_t i  = init_target(&output, combine, ti);
    cord.push_back({signal_address<T>(input), scale, i, depth});
  }

  template <Signal<T> In, Tune<T> S>
  void assign_morph(const In& input, S& unit, std::span<T> output, std::span<const T> goal,
                    const T* scale = nullptr) {
    const std::size_t n = std::min(output.size(), goal.size());
    for (std::size_t i = 0; i < n; ++i) {
      const T d = goal[i] - initial_of(&output[i]);
      if (d == T{0}) continue;
      assign_tuned(input, unit, output[i], d, add<T>, scale);
    }
  }

  void step(T rho) {
    for (Target& each : target) each.delta = T{0};
    for (const Cord& each : cord) {
      const T s = each.scale ? *each.scale : T{1};
      target[each.target_i].delta += each.depth * s * (*each.input);
    }
    for (Target& each : target) {
      if (each.reset) {
        each.prev    = *each.output;
        *each.output = each.combine(each.initial, each.delta);
      }
      else { *each.output = each.combine(*each.output, each.delta); }
    }
    for (const Target& each : target)
      if (each.reset && each.tuner_i && *each.output != each.prev)
        tuner[*each.tuner_i].dirty = true;
    const bool rate_change = (rho != prev_rho);
    prev_rho               = rho;
    for (Tuner& each : tuner) {
      if (each.dirty || rate_change) {
        each.tune(each.owner, rho);
        each.dirty = false;
      }
    }
  }

  void reset(T rho) {
    for (const Target& each : target)
      if (each.reset) *each.output = each.initial;
    prev_rho = rho;
    for (Tuner& each : tuner) {
      each.tune(each.owner, rho);
      each.dirty = false;
    }
  }

  void clear() {
    target.clear();
    cord.clear();
    tuner.clear();
    prev_rho = T{0};
  }
};

// ********************************************************
// *** [Lag] Rate-Invariant Exponential Smoother        ***
// *** Symmetric one-pole when rise == fall (ms)        ***
// *** a = exp(-1/(tau*rho)), tau in ms                 ***
// ********************************************************
#
struct Lag {
  double rise{};
  double fall{};

 private:
  double rise_a  = 0.0;
  double fall_a  = 0.0;
  double current = 0.0;

 public:
  constexpr Lag(double r = 0.0, double f = 0.0) : rise(r), fall(f) {}
  void          load(double rho, double initial = 0.0);
  void          tune(double rho);
  void          snap(double x) { current = x; }
  const double& value() const { return current; }

  double step(double x) {
    const double a = x >= current ? rise_a : fall_a;
    current        = a * current + (1.0 - a) * x;
    return current;
  }

  void step_buffer(std::span<const double> src, std::span<double> dst);
};

// ********************************************************
// *** [Adsr] Rate-Invariant algorithm::ADSR Driver     ***
// *** log_scale=true: dB -> linear, false: raw curve   ***
// *** states: idle, held, releasing                    ***
// ********************************************************
struct Adsr {
  algorithm::ADSR<> adsr{};
  bool              log_scale = false;

 private:
  static constexpr std::uint8_t state_idle      = 0;
  static constexpr std::uint8_t state_held      = 1;
  static constexpr std::uint8_t state_releasing = 2;

  double       rho        = 0.0;
  double       pos        = 0.0;
  double       rel_origin = 0.0;
  double       rel_shift  = 0.0;
  std::size_t  level_i    = 0;
  std::uint8_t state      = state_idle;
  double       current    = 0.0;

  double release_origin() const;
  void   eval(double x, double shift);

 public:
  Adsr() = default;
  Adsr(algorithm::ADSR<> adsr, bool log_scale = false)
    : adsr(std::move(adsr)), log_scale(log_scale) {}

  template <typename X, typename Y, typename S>
  static Adsr convert(const algorithm::ADSR<X, Y, S>& src, bool log = false) {
    algorithm::ADSR
    dst {
      .bound = {
        .x0      = src.bound.x0,
        .y0      = src.bound.y0,
        .peak    = {src.bound.peak.x, src.bound.peak.y},
        .sustain = src.bound.sustain,
        .x1      = src.bound.x1,
        .y1      = src.bound.y1,
        .center  = src.bound.center, },
      .stage = vec<algorithm::ADSR<>::Stage>(src.stage.size()),
    };

    for (std::size_t i = 0; i < src.stage.size(); ++i) {
      const auto& s      = src.stage[i].level;
      dst.stage[i].level = {
        .c0  = { s.c0.x,  s.c0.y, s.c0.slope},
        .c   = {  s.c.x,   s.c.y,  s.c.slope},
        .c1  = { s.c1.x,  s.c1.y, s.c1.slope},
        .qc0 = {s.qc0.a, s.qc0.b,    s.qc0.c},
        .qc1 = {s.qc1.a, s.qc1.b,    s.qc1.c},
      };
    }

    return {std::move(dst), log};
  }

  void          load(double target_rho);
  void          tune(double target_rho);
  void          gate_on();
  void          gate_off();
  void          reset();
  bool          active() const { return state != state_idle; }
  const double& value() const { return current; }
  double        step();
  void          step_buffer(std::span<double> buffer);
};

// ********************************************************
// *** [Drift] Rate-Invariant Ornstein-Uhlenbeck AR(1)  ***
// *** Var(y) = sigma^2, autocorr(dt) = exp(-dt / tau)  ***
// *** phi = exp(-1/(tau*rho)), tau in ms               ***
// ********************************************************
#
struct Drift {
  double        tau{};
  double        sigma   = 1.0;
  std::size_t   rng_idx = noise::default_rng_idx;
  std::uint64_t seed    = 1;

 private:
  double                 phi     = 0.0;
  double                 drive   = 0.0;
  double                 current = 0.0;
  algorithm::rng::Source rng{};

 public:
  constexpr Drift(double t = 0.0, double s = 1.0, std::size_t rng_i = noise::default_rng_idx,
                  std::uint64_t sd = 1)
    : tau(t), sigma(s), rng_idx(rng_i), seed(sd) {}
  static double tau_from_wander(double wander, double step);

  void          load(double rho);
  void          tune(double rho);
  void          reseed(std::uint64_t s) { seed = s; }
  void          reset() { current = 0.0; }
  const double& value() const { return current; }

  double step() {
    if (!(drive > 0.0)) {
      current *= phi;
      return current;
    }

    const double u   = algorithm::rng::uniform_open(rng);
    const double eps = algorithm::dist::quantile(algorithm::dist::Normal{0.0, 1.0}, u);
    current          = phi * current + drive * eps;
    return current;
  }

  void step_buffer(std::span<double> buffer);
};

// ********************************************************
// *** [Clock] Rate-Invariant Periodic Sync Trigger     ***
// *** rate in triggers / ms (= kHz)                    ***
// *** true once each time the cycle wraps              ***
// ********************************************************
#
struct Clock {
  double rate{};
  double phase{};

 private:
  double dt      = 0.0;
  double current = 0.0;

 public:
  constexpr Clock(double r = 0.0, double p = 0.0) : rate(r), phase(p) {}
  void          load(double rho);
  void          tune(double rho);
  void          reset();
  const double& value() const { return current; }

  bool step() {
    if (!(dt > 0.0)) return false;
    current += dt;

    if (current >= 1.0) {
      current -= std::floor(current);
      return true;
    }

    return false;
  }
};

// ********************************************************
// *** [Burst] Rate-Invariant Poisson Micro-Burst       ***
// *** rate in triggers / ms, optional exp decay        ***
// *** Exp(1) gaps; decay multiplies rate               ***
// ********************************************************
#
struct Burst {
  double        rate{};
  double        decay{};
  std::size_t   rng_idx = noise::default_rng_idx;
  std::uint64_t seed    = 1;

 private:
  double base_dt = 0.0;
  double rate_dt = 0.0;
  double decay_a = 1.0;
  double remain  = 0.0;

  algorithm::rng::Source rng{};

 public:
  constexpr Burst(double r = 0.0, double d = 0.0, std::size_t rng_i = noise::default_rng_idx,
                  std::uint64_t sd = 1)
    : rate(r), decay(d), rng_idx(rng_i), seed(sd) {}
  void load(double rho);
  void tune(double rho);
  void reseed(std::uint64_t s) { seed = s; }
  void trigger();

  bool step() {
    if (!(rate_dt > 0.0)) return false;
    remain -= rate_dt;
    rate_dt *= decay_a;
    if (rate_dt < k::min_normal<double>) rate_dt = 0.0;
    if (remain > 0.0) return false;
    while (remain <= 0.0) remain += -std::log(algorithm::rng::uniform_open(rng));
    return true;
  }
};

// ********************************************************
// *** [LFO] Sample-Holding Waveform Modulator          ***
// *** holds the latest Wave sample                     ***
// *** Wave plus a retrigger flag                       ***
// ********************************************************
#
struct LFO {
  Wave<> wave{};
  bool   retrigger = true;

 private:
  double current = 0.0;

 public:
  LFO() = default;
  template <typename W>
    requires(!std::same_as<std::remove_cvref_t<W>, LFO> && std::constructible_from<Wave<>, W>)
  LFO(W&& w, bool trig = true) : wave(std::forward<W>(w)), retrigger(trig) {}

  void load(double rho) {
    wave.load(rho);
    current = 0.0;
  }

  void tune(double rho) { wave.tune(rho); }

  void reset() {
    wave.reset();
    current = 0.0;
  }

  const double& value() const { return current; }

  double step() {
    current = wave.step();
    return current;
  }
};
}
