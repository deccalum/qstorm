#include "synth/mod_driver.h"

#include "algorithm/math_scalar.h"

namespace qstorm::synth::mod {
namespace {
double exp_pole(double tau, double rho) {
  if (!(tau > 0.0) || !(rho > 0.0)) return 0.0;
  return std::exp(-1.0 / (tau * rho));
}
}

void Lag::load(double rho, double initial) {
  tune(rho);
  current = initial;
}

void Lag::tune(double rho) {
  rise_a = exp_pole(rise, rho);
  fall_a = exp_pole(fall, rho);
}

void Lag::step_buffer(std::span<const double> src, std::span<double> dst) {
  const std::size_t n = std::min(src.size(), dst.size());
  for (std::size_t i = 0; i < n; ++i) dst[i] = step(src[i]);
}

double Adsr::release_origin() const {
  const double x0 = adsr.bound.x0;
  const double x1 = adsr.bound.x1;
  const double s  = adsr.bound.sustain;
  if (s >= x0 && s <= x1) return s;
  return adsr.stage.empty() ? x1 : adsr.stage.back().level.c0.x;
}

void Adsr::eval(double x, double shift) {
  const double lvl = algorithm::cross_level(adsr, x, level_i) + shift;
  current          = log_scale ? std::exp(lvl * k::DbToLn) : lvl;
}

void Adsr::load(double target_rho) {
  tune(target_rho);
  reset();
}

void Adsr::tune(double target_rho) {
  const double next = target_rho > 0.0 ? target_rho : 0.0;
  if (rho > 0.0 && next > 0.0 && state != state_idle) pos *= next / rho;
  rho = next;
}

void Adsr::gate_on() {
  if (adsr.stage.empty()) {
    state   = state_held;
    current = log_scale ? 1.0 : adsr.bound.y1;
    return;
  }
  reset();
  state = state_held;
  eval(adsr.bound.x0, 0.0);
}

void Adsr::gate_off() {
  if (state == state_idle || state == state_releasing) return;
  if (adsr.stage.empty()) {
    reset();
    return;
  }
  if (!(rel_origin < adsr.bound.x1)) {
    reset();
    return;
  }

  const double x_pos = std::min(adsr.bound.x0 + (rho > 0.0 ? pos / rho : 0.0), rel_origin);
  std::size_t  yi    = level_i;
  const double xy    = algorithm::cross_level(adsr, x_pos, yi);
  std::size_t  xi    = 0;
  const double y0    = algorithm::cross_level(adsr, rel_origin, xi);
  rel_shift          = xy - y0;

  pos     = 0.0;
  level_i = 0;
  state   = state_releasing;
  eval(rel_origin, rel_shift);
}

void Adsr::reset() {
  pos        = 0.0;
  rel_origin = release_origin();
  rel_shift  = 0.0;
  level_i    = 0;
  state      = state_idle;
  current    = 0.0;
}

double Adsr::step() {
  if (state == state_idle) return 0.0;
  if (adsr.stage.empty()) return current;

  if (state == state_held) {
    pos += 1.0;
    const double x = std::min(adsr.bound.x0 + (rho > 0.0 ? pos / rho : 0.0), rel_origin);
    eval(x, 0.0);
    return current;
  }

  pos += 1.0;
  const double x = rel_origin + (rho > 0.0 ? pos / rho : 0.0);
  if (x >= adsr.bound.x1) {
    reset();
    return 0.0;
  }
  eval(x, rel_shift);
  return current;
}

void Adsr::step_buffer(std::span<double> buffer) {
  for (double& x : buffer) x = step();
}

double Drift::tau_from_wander(double wander, double step) {
  if (!(step > 0.0) || !(wander > 0.0) || !(wander < 1.0)) return 0.0;
  return -step / std::log(wander);
}

void Drift::load(double rho) {
  tune(rho);
  rng     = algorithm::rng::seeded_source(rng_idx, seed);
  current = 0.0;
}

void Drift::tune(double rho) {
  phi   = exp_pole(tau, rho);
  drive = rho > 0.0 ? sigma * std::sqrt(std::max(0.0, 1.0 - phi * phi)) : 0.0;
}

void Drift::step_buffer(std::span<double> buffer) {
  for (double& x : buffer) x = step();
}

void Clock::load(double rho) {
  tune(rho);
  reset();
}

void Clock::tune(double rho) { dt = (rho > 0.0 && rate > 0.0) ? (rate / rho) : 0.0; }

void Clock::reset() { current = algorithm::wrap_unit(phase); }

void Burst::load(double rho) {
  tune(rho);
  rng = algorithm::rng::seeded_source(rng_idx, seed);
  trigger();
}

void Burst::tune(double rho) {
  const double next = (rho > 0.0 && rate > 0.0) ? (rate / rho) : 0.0;
  if (base_dt > 0.0 && next > 0.0)
    rate_dt *= next / base_dt;
  else
    rate_dt = next;
  base_dt = next;
  decay_a = (decay > 0.0 && rho > 0.0) ? std::exp(-1.0 / (decay * rho)) : 1.0;
}

void Burst::trigger() {
  rate_dt = base_dt;
  remain  = -std::log(algorithm::rng::uniform_open(rng));
}
}
