#pragma once
#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <iterator>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

#include "algorithm/math_constant.h"

namespace qstorm::algorithm {
template <std::ranges::input_range R, typename P = std::identity>
constexpr double sum(R&& r, P p = {}) {
  double tot = 0.0;
  for (auto&& e : r) {
    const double x = std::invoke(p, e);
    tot += x;
  }
  return tot;
}

template <std::ranges::forward_range R>
constexpr std::size_t argmax(R&& r) {
  auto distance = std::ranges::distance(std::ranges::begin(r), std::ranges::max_element(r));
  return distance;
}

template <std::ranges::forward_range R>
constexpr std::size_t argmin(R&& r) {
  auto distance = std::ranges::distance(std::ranges::begin(r), std::ranges::min_element(r));
  return distance;
}

template <std::ranges::forward_range R, typename P>
vec<> difference(R&& r, P p) {
  vec delta;
  for (auto&& [prev, next] : r | std::views::adjacent<2>) {
    const double x = std::invoke(p, prev);
    const double y = std::invoke(p, next);
    delta.push_back(y - x);
  }
  return delta;
}

template <std::ranges::random_access_range R>
double difference(R&& pt) {
  const std::size_t n     = std::ranges::size(pt);
  double            total = 0.0;
  for (std::size_t i = 0; i + 3 < n; ++i) {
    const auto [x0, y0] = pt[i];
    const auto [x1, y1] = pt[i + 1];
    const auto [x2, y2] = pt[i + 2];
    const auto [x3, y3] = pt[i + 3];
    (void)x0;
    (void)x1;
    (void)x2;
    (void)x3;
    const double d = y3 - 3.0 * y2 + 3.0 * y1 - y0;
    total += d * d;
  }
  return total / (20 * (n - 3));
}

template <std::ranges::input_range R, typename P = std::identity>
vec<> run_sum(R&& r, P p = {}) {
  vec cumulative{0.0};
  for (auto&& e : r) {
    const double x = std::invoke(p, e);
    cumulative.push_back(cumulative.back() + x);
  }
  return cumulative;
}

template <std::ranges::input_range R, typename P = std::identity>
constexpr double average(R&& r, P p = {}) {
  double      tot = 0.0;
  std::size_t n   = 0;
  for (auto&& e : r) {
    const double x = std::invoke(p, e);
    tot += x;
    ++n;
  }
  return tot / n;
}

template <std::ranges::input_range R, typename P = std::identity>
vec<> moving_average(R&& r, std::size_t radius, P p = {}) {
  const vec         total = run_sum(r, p);
  const std::size_t n     = total.size() - 1;
  vec<>             smooth(n);
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t i0    = i >= radius ? i - radius : 0;
    const std::size_t i1    = std::min(n, i + radius + 1);
    const double      count = i1 - i0;
    smooth[i]               = (total[i1] - total[i0]) / count;
  }
  return smooth;
}

template <std::ranges::input_range R, std::ranges::input_range W>
double weighted_average(R&& value, W&& weight) {
  double moment = 0.0;
  double total  = 0.0;
  for (auto&& [vi, wi] : std::views::zip(value, weight)) {
    moment += vi * wi;
    total += wi;
  }
  return moment / total;
}

template <std::ranges::input_range R, typename P>
  requires std::ranges::range<std::ranges::range_value_t<R>>
constexpr double average_nested(R&& r, P p) {
  return average(r | std::views::join, p);
}

template <typename T, typename A, typename B>
constexpr T ratio(A numerator, B denominator) {
  const T num = numerator;
  const T den = denominator;
  return num / den;
}

template <std::ranges::input_range R>
vec<std::ranges::range_value_t<R>> sort(R&& r) {
  vec<std::ranges::range_value_t<R>> v = std::forward<R>(r) | std::ranges::to<std::vector>();
  std::ranges::sort(v);
  return v;
}

template <std::ranges::input_range R>
double percentile(R&& r, double fraction) {
  const std::vector v     = sort(r);
  const std::size_t n     = v.size();
  const std::size_t rank  = fraction * n;
  const std::size_t index = std::min(n - 1, rank);
  return v.at(index);
}

template <std::ranges::input_range R>
double median(R&& r) {
  const std::vector v   = sort(r);
  const std::size_t mid = v.size() / 2;
  const double      m0  = v.at((v.size() - 1) / 2);
  const double      m1  = v.at(mid);
  return (m0 + m1) / 2.0;
}

template <typename R>
double median(R&& r) {
  return median(r | std::views::join);
}

template <std::ranges::forward_range R, typename P>
double variance(R&& r, P p, std::size_t d) {
  const double mean = average(r, p);
  double       tot  = 0.0;
  std::size_t  n    = 0;
  for (auto&& e : r) {
    const double x     = std::invoke(p, e);
    const double delta = x - mean;
    tot += delta * delta;
    ++n;
  }
  return tot / (n - d);
}

template <std::ranges::input_range R>
double noise_variance(R&& r) {
  const vec delta = difference(r, std::identity{});
  return delta.empty() ? k::eps : std::max(0.5 * variance(delta, std::identity{}, 0), k::eps);
}

template <std::ranges::forward_range X, std::ranges::forward_range Y>
double covariance(X&& x, Y&& y) {
  const double xbar = average(x);
  const double ybar = average(y);
  double       tot  = 0.0;
  std::size_t  n    = 0;
  for (auto&& [xi, yi] : std::views::zip(x, y)) {
    const double dx = xi - xbar;
    const double dy = yi - ybar;
    tot += dx * dy;
    ++n;
  }
  return tot / n;
}

template <std::ranges::forward_range X, std::ranges::forward_range Y>
double slope(X&& x, Y&& y) {
  const double cov   = covariance(x, y);
  const double var_x = variance(x, std::identity{}, 0);
  return cov / var_x;
}

template <std::ranges::forward_range Y>
double slope(Y&& y, double dx) {
  const std::size_t n = std::ranges::distance(y);
  vec               x(n);
  for (std::size_t i = 0; i < n; ++i) x[i] = i * dx;
  return slope(x, y);
}

template <std::ranges::forward_range X, std::ranges::forward_range Y>
double correlation(X&& x, Y&& y) {
  const double cov  = covariance(x, y);
  const double sd_x = std::sqrt(variance(x, std::identity{}, 0));
  const double sd_y = std::sqrt(variance(y, std::identity{}, 0));
  return cov / (sd_x * sd_y);
}

template <std::ranges::forward_range X, std::ranges::forward_range Y>
double cosine(X&& x, Y&& y) {
  double dot   = 0.0;
  double nrg_x = 0.0;
  double nrg_y = 0.0;
  for (auto&& [a, b] : std::views::zip(x, y)) {
    const double u = a;
    const double v = b;
    dot += u * v;
    nrg_x += u * u;
    nrg_y += v * v;
  }
  return dot / std::sqrt(nrg_x * nrg_y);
}

template <std::ranges::input_range R, typename P = std::identity>
double average_below(R&& r, double threshold, P p = {}) {
  double      tot = 0.0;
  std::size_t n   = 0;
  for (auto&& e : r) {
    const double x = std::invoke(p, e);
    if (x >= threshold) continue;
    tot += x;
    ++n;
  }
  return tot / n;
}

template <std::invocable<int> F>
double sigma(F fn, int i0, int i1) {
  return std::ranges::fold_left(std::views::iota(i0, i1 + 1) | std::views::transform(std::move(fn)),
                                0.0, std::plus<>{});
}

inline double gamma_series(double a, double x) {
  double term = 1.0 / a;
  double tot  = term;
  for (double ap = a + 1.0; std::abs(term) > std::abs(tot) * k::eps; ap += 1.0) {
    term *= x / ap;
    tot += term;
  }
  return tot;
}

inline double gamma_fraction(double a, double x) {
  double b = x + 1.0 - a;
  double c = 1.0 / k::Tiny;
  double d = 1.0 / b;
  double h = d;
  for (int i = 1;; ++i) {
    const double an = -i * (i - a);
    b += 2.0;
    d = an * d + b;
    if (std::abs(d) < k::Tiny) d = k::Tiny;
    c = b + an / c;
    if (std::abs(c) < k::Tiny) c = k::Tiny;
    d                = 1.0 / d;
    const double del = d * c;
    h *= del;
    if (std::abs(del - 1.0) <= k::eps) return h;
  }
}

inline double gamma_p(double a, double x) {
  const double prefactor = std::exp(a * std::log(x) - x - std::lgamma(a));
  return x < a + 1.0 ? prefactor * gamma_series(a, x) : 1.0 - prefactor * gamma_fraction(a, x);
}

inline double beta_fraction(double a, double b, double x) {
  double c = 1.0;
  double d = 1.0 - (a + b) * x / (a + 1.0);
  if (std::abs(d) < k::Tiny) d = k::Tiny;
  d        = 1.0 / d;
  double h = d;
  for (int m = 1;; ++m) {
    const double even = m * (b - m) * x / ((a + 2.0 * m - 1.0) * (a + 2.0 * m));
    d                 = 1.0 + even * d;
    if (std::abs(d) < k::Tiny) d = k::Tiny;
    d = 1.0 / d;
    c = 1.0 + even / c;
    if (std::abs(c) < k::Tiny) c = k::Tiny;
    h *= d * c;
    const double odd = -(a + m) * (a + b + m) * x / ((a + 2.0 * m) * (a + 2.0 * m + 1.0));
    d                = 1.0 + odd * d;
    if (std::abs(d) < k::Tiny) d = k::Tiny;
    d = 1.0 / d;
    c = 1.0 + odd / c;
    if (std::abs(c) < k::Tiny) c = k::Tiny;
    const double del = d * c;
    h *= del;
    if (std::abs(del - 1.0) <= k::eps) return h;
  }
}

inline double beta_p(double a, double b, double x) {
  const double prefactor = std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b)
                                    + a * std::log(x) + b * std::log(1.0 - x));

  const bool flip = x > (a + 1.0) / (a + b + 2.0);
  return flip ? 1.0 - prefactor * beta_fraction(b, a, 1.0 - x) / b
              : prefactor * beta_fraction(a, b, x) / a;
}

template <std::ranges::forward_range R, typename P = std::identity>
double kurtosis(R&& r, P p = {}) {
  const double mean = average(r, p);
  double       mu2  = 0.0;
  double       mu4  = 0.0;
  std::size_t  n    = 0;
  for (auto&& e : r) {
    const double d  = std::invoke(p, e) - mean;
    const double d2 = d * d;
    mu2 += d2;
    mu4 += d2 * d2;
    ++n;
  }
  mu2 /= n;
  mu4 /= n;
  return mu4 / (mu2 * mu2) - 3.0;
}

template <typename T>
std::size_t centroid_index(std::span<const T> t) {
  const double mean = average(t);
  double       tot  = 0.0;
  std::size_t  n    = 0;
  for (std::size_t i = 0; i < t.size(); ++i) {
    if (t[i] < mean) continue;
    tot += i;
    ++n;
  }
  return tot / n;
}

constexpr double iou(double a0, double a1, double b0, double b1) {
  const double inter = std::min(a1, b1) - std::max(a0, b0);
  const double uni   = std::max(a1, b1) - std::min(a0, b0);
  return (inter <= 0.0 || uni <= 0.0) ? 0.0 : inter / uni;
}

inline double itakura_saito(double observed, double expected) {
  const double ratio = observed / expected;
  return ratio - std::log(ratio) - 1.0;
}

// TODO: turn generic and/or overload
inline vec<> normalize(std::span<const double> residual, std::size_t block) {
  vec normalized;
  for (std::size_t i0 = 0; i0 + block <= residual.size(); i0 += block) {
    double power = 0.0;
    for (std::size_t i = i0; i < i0 + block; ++i) power += residual[i] * residual[i];
    const double rms = std::sqrt(power / block);
    for (std::size_t i = i0; i < i0 + block; ++i) normalized.push_back(residual[i] / rms);
  }
  return normalized;
}

template <std::ranges::input_range R, std::ranges::input_range S>
constexpr double squared_error(R&& observed, S&& expected) {
  double total = 0;
  for (auto&& [y, yhat] : std::views::zip(observed, expected)) {
    const double residual = y - yhat;
    total += residual * residual;
  }
  return total;
}

template <std::ranges::input_range R, std::invocable<double> F>
constexpr double squared_error(R&& pt, F&& fn, double x0 = 0.0) {
  double total = 0.0;
  for (auto&& [px, py] : pt) {
    const double residual = py - std::invoke(fn, px - x0);
    total += residual * residual;
  }
  return total;
}

inline double bic_cost(double sse, double variance, double dof, std::size_t n) {
  return sse / variance + dof * std::log(n);
}

template <typename T>
vec<> series_autocorr(std::span<const T> v, std::size_t lags) {
  double energy = 0.0;
  for (double each : v) energy += each * each;
  vec<> autocorr;
  for (std::size_t lag = 1; lag <= lags; ++lag) {
    double tot = 0.0;
    for (std::size_t i = 0; i + lag < v.size(); ++i) tot += v[i] * v[i + lag];
    autocorr.push_back(tot / energy);
  }
  return autocorr;
}

template <typename Y>
Y rms(std::span<const Y> level) {
  Y pwr = 0;
  for (Y each : level) pwr += each * each;
  const Y n = level.size();
  return std::sqrt(pwr / n);
}

inline double effective_penalty(double total, double effective) {
  return total / effective * std::log(effective);
}

template <std::floating_point T>
inline T sinc(T x) {
  if (std::abs(x) <= std::sqrt(k::min_normal<T>)) return T{1};
  const T px = k::pi_v<T> * x;
  return std::sin(px) / px;
}

template <std::floating_point T>
constexpr T wrap_unit(T p) {
  const T w = p - std::floor(p);
  return w >= T{1} ? T{0} : w;
}

template <std::floating_point T>
constexpr T hermite4(T y0, T y1, T y2, T y3, T f) {
  const T c1 = T{0.5} * (y2 - y0);
  const T c2 = y0 - T{2.5} * y1 + T{2} * y2 - T{0.5} * y3;
  const T c3 = T{0.5} * (y3 - y0) + T{1.5} * (y1 - y2);
  return ((c3 * f + c2) * f + c1) * f + y1;
}

}
