#pragma once

#include <bit>
#include <variant>

#include "algorithm/axis_quantizer.h"
#include "algorithm/math_solver.h"
#include "algorithm/sim_random.h"

namespace qstorm::algorithm::filter {

struct PoleZero { vec<k::pt<>> pole, zero; };

using Filter = std::variant<PoleZero>;

inline k::pt<> root_factor(const k::pt<>& root, const Qtz& sample) {
  const double radius = std::exp(-k::pi * root.y / sample.rho);
  if (root.x == 0.0) return {-radius, 0.0};
  if (root.x == k::INF<>) return {radius, 0.0};
  const double angle = k::tau * root.x / sample.rho;
  return {-2.0 * radius * std::cos(angle), radius * radius};
}

inline bool real_root(const k::pt<>& root) { return root.x == 0.0 || root.x == k::INF<>; }

inline size_t root_order(const vec<k::pt<>>& root) {
  size_t order = 0;
  for (const k::pt<>& each : root) order += real_root(each) ? 1 : 2;
  return order;
}

inline vec<> root_polynomial(const vec<k::pt<>>& root, const Qtz& sample) {
  vec<> polynomial{1.0};
  for (const k::pt<>& each : root) {
    const k::pt<> factor = root_factor(each, sample);
    const bool    real   = real_root(each);
    vec<>         next(polynomial.size() + (real ? 1 : 2));
    for (size_t k = 0; k < polynomial.size(); ++k) {
      next[k] += polynomial[k];
      next[k + 1] += factor.x * polynomial[k];
      if (!real) next[k + 2] += factor.y * polynomial[k];
    }
    polynomial = next;
  }
  return polynomial;
}

inline vec<k::pt<>> root_polynomial_form(const vec<>& polynomial, const Qtz& sample) {
  const vcomplex<> root = polynomial_root(polynomial);
  vec<k::pt<>>     form;
  for (size_t i = 0; i < root.size(); ++i) {
    const std::complex<double>& each      = root[i];
    const double                radius    = std::abs(each);
    const double                bandwidth = -std::log(radius) * sample.rho / k::pi;
    const std::complex<double>  conjugate = std::conj(each);
    size_t                      nearest   = i;
    for (size_t j = 0; j < root.size(); ++j)
      if (std::abs(root[j] - conjugate) < std::abs(root[nearest] - conjugate)) nearest = j;
    const bool real = nearest == i;
    if (real && each.real() < 0.0) form.push_back({k::INF<>, bandwidth});
    if (real && each.real() >= 0.0) form.push_back({0.0, bandwidth});
    if (!real && each.imag() > 0.0)
      form.push_back({std::arg(each) / k::tau * sample.rho, bandwidth});
  }
  return form;
}

inline double density(const PoleZero& shape, double z, const Qtz& sample) {
  const std::complex<double> delay = std::polar(1.0, -k::tau * z / sample.rho);
  double                     power = 1.0;
  for (const k::pt<>& each : shape.zero) {
    const k::pt<> factor = root_factor(each, sample);
    power *= std::norm(1.0 + factor.x * delay + factor.y * delay * delay);
  }
  for (const k::pt<>& each : shape.pole) {
    const k::pt<> factor = root_factor(each, sample);
    power /= std::norm(1.0 + factor.x * delay + factor.y * delay * delay);
  }
  return power;
}

inline double polynomial_power(const vec<>& polynomial, double z, const Qtz& sample) {
  const std::complex<double> delay = std::polar(1.0, -k::tau * z / sample.rho);
  std::complex<double>       response{0.0, 0.0};
  std::complex<double>       power{1.0, 0.0};
  for (double each : polynomial) {
    response += each * power;
    power *= delay;
  }
  return std::norm(response);
}

inline vec<> minimum_phase(const vec<>& polynomial, const Qtz& sample) {
  vec<k::pt<>> form = root_polynomial_form(polynomial, sample);
  for (k::pt<>& each : form) each.y = std::abs(each.y);
  return root_polynomial(form, sample);
}

inline PoleZero pole_zero(const vec<>& pole, const vec<>& zero, const Qtz& sample) {
  return {root_polynomial_form(pole, sample), root_polynomial_form(zero, sample)};
}

inline vec<> inverse_filter(const Spectrum<>& spc, const PoleZero& shape) {
  const vec<> pole = root_polynomial(shape.pole, spc.x_axis());
  const vec<> zero = root_polynomial(shape.zero, spc.x_axis());
  const vec<> back(zero.begin() + 1, zero.end());

  const std::span<const double> sample = spc.span();
  const rng::Input<double>      input{sample};
  const rng::Recurrence<double> recur = rng::recurrence_filter<double>(0, pole, back);
  rng::Graph<double>            graph = rng::node_graph<double>({input, recur});

  vec<> residual(sample.size());
  rng::generate(graph, residual);
  return residual;
}

inline double section_rms(const k::pt<>& root, bool feedback, const Qtz& sample) {
  const k::pt<> f = root_factor(root, sample);
  if (!feedback) return std::sqrt(1.0 + f.x * f.x + f.y * f.y);
  if (real_root(root)) {
    const double d = 1.0 - f.x * f.x;
    return d > 0.0 ? 1.0 / std::sqrt(d) : 1.0;
  }
  const double d = (1.0 - f.y) * ((1.0 + f.y) * (1.0 + f.y) - f.x * f.x);
  return d > 0.0 ? std::sqrt((1.0 + f.y) / d) : 1.0;
}

inline vec<k::pt<>> balanced_roots(const vec<k::pt<>>& root, double nyquist) {
  vec<k::pt<>> active;
  for (const k::pt<>& each : root)
    if (real_root(each) || each.x < nyquist) active.push_back(each);
  const size_t n = active.size();
  if (n < 3) return active;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j)
      if (active[j].x < active[i].x) std::swap(active[i], active[j]);
  const size_t m    = std::bit_ceil(n);
  const int    bits = std::countr_zero(m);
  vec<k::pt<>> ordered;
  ordered.reserve(n);
  for (size_t i = 0; i < m; ++i) {
    size_t rev = 0;
    for (int b = 0; b < bits; ++b) rev = (rev << 1) | ((i >> b) & 1);
    if (rev < n) ordered.push_back(active[rev]);
  }
  return ordered;
}

inline size_t section_cascade(vec<rng::Node<double>>& node, size_t input, const vec<k::pt<>>& root,
                              bool feedback, const Qtz& sample, double stage_scale = 1.0) {
  const double       nyquist = sample.rho / 2.0;
  const vec<k::pt<>> ordered = balanced_roots(root, nyquist);
  size_t             last    = input;
  for (const k::pt<>& each : ordered) {
    const vec<>  factor = root_polynomial({each}, sample);
    const double scale  = stage_scale / section_rms(each, feedback, sample);
    if (feedback) {
      const vec<> tail(factor.begin() + 1, factor.end());
      node.push_back(rng::recurrence_filter<double>(last, {scale}, tail));
    }
    else {
      vec<> head = factor;
      for (double& coeff : head) coeff *= scale;
      node.push_back(rng::recurrence_filter<double>(last, head, {}));
    }
    last = node.size() - 1;
  }
  return last;
}

inline double filter_log_rms(const PoleZero& shape, double rho, size_t& count) {
  constexpr size_t min_grid       = 4096;
  constexpr size_t max_grid       = 32768;
  constexpr double samples_per_bw = 4.0;

  count = 0;
  const Qtz    sample{1, rho, 0.0};
  const double nyquist = rho / 2.0;
  vec<k::pt<>> zero_f;
  vec<k::pt<>> pole_f;
  double       log_norm = 0.0;
  double       min_bw   = k::INF<>;
  for (const k::pt<>& each : shape.zero) {
    if (!real_root(each) && each.x >= nyquist) continue;
    zero_f.push_back(root_factor(each, sample));
    log_norm += 2.0 * std::log(section_rms(each, false, sample));
    ++count;
  }
  for (const k::pt<>& each : shape.pole) {
    if (!real_root(each) && each.x >= nyquist) continue;
    pole_f.push_back(root_factor(each, sample));
    log_norm += 2.0 * std::log(section_rms(each, true, sample));
    if (each.y > 0.0) min_bw = std::min(min_bw, each.y);
    ++count;
  }
  if (count == 0) return 0.0;

  size_t grid = min_grid;
  if (std::isfinite(min_bw) && min_bw > 0.0) {
    const double needed = std::ceil(samples_per_bw * nyquist / min_bw);
    grid                = std::clamp<size_t>(static_cast<size_t>(needed), min_grid, max_grid);
  }

  vec<>  log_p(grid);
  double top = -k::INF<>;
  for (size_t k = 0; k < grid; ++k) {
    const double               z     = (k + 0.5) * nyquist / grid;
    const std::complex<double> delay = std::polar(1.0, -k::tau * z / rho);
    const std::complex<double> d2    = delay * delay;
    double                     lp    = -log_norm;
    for (const k::pt<>& f : zero_f)
      lp += std::log(std::max(std::norm(1.0 + f.x * delay + f.y * d2), k::Tiny));
    for (const k::pt<>& f : pole_f)
      lp -= std::log(std::max(std::norm(1.0 + f.x * delay + f.y * d2), k::Tiny));
    log_p[k] = lp;
    top      = std::max(top, lp);
  }
  double sum = 0.0;
  for (double lp : log_p) sum += std::exp(lp - top);
  return 0.5 * (top + std::log(sum / grid));
}

inline double filter_rms(const PoleZero& shape, double rho) {
  size_t count = 0;
  return std::exp(filter_log_rms(shape, rho, count));
}
}
