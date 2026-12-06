#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <iterator>
#include <numbers>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "algorithm/math_constant.h"
#include "algorithm/math_scalar.h"
#include "algorithm/math_solver.h"

namespace qstorm::algorithm::dist {
// clang-format off
struct Normal          {double mean;     double sigma;};
struct Lognormal       {double mu;       double sigma;};
struct Gamma           {double shape;    double scale;};
struct Weibull         {double shape;    double scale;};
struct Exponential     {double rate;                  };
struct ChiSquared      {double dof;                   };
struct ExtremeValue    {double location; double scale;};
struct Cauchy          {double location; double scale;};
struct Uniform         {double x0;          double x1;};
struct PiecewiseLinear {vec<k::pt<>>         pt;};
struct StudentT        {double dof; double location; double scale;};
struct Binary          {double x0; double x1; double p;};
using Distribution = std::variant<Normal, Lognormal, Gamma, Weibull, Exponential, ChiSquared, ExtremeValue, Cauchy, StudentT, PiecewiseLinear, Uniform, Binary>;

inline double cdf(const Normal& dist, double x)       { return 0.5*std::erfc(-(x - dist.mean) / (dist.sigma*k::sqrt2)); }
inline double cdf(const Lognormal& dist, double x)    { return x <= 0.0 ? 0.0 : 0.5*std::erfc(-(std::log(x) - dist.mu) / (dist.sigma*k::sqrt2)); }
inline double cdf(const Gamma& dist, double x)        { return x <= 0.0 ? 0.0 : gamma_p(dist.shape, x / dist.scale); }
inline double cdf(const Weibull& dist, double x)      { return x <= 0.0 ? 0.0 : 1.0 - std::exp(-std::pow(x / dist.scale, dist.shape)); }
inline double cdf(const Exponential& dist, double x)  { return x <= 0.0 ? 0.0 : 1.0 - std::exp(-dist.rate*x); }
inline double cdf(const ChiSquared& dist, double x)   { return x <= 0.0 ? 0.0 : gamma_p(dist.dof / 2.0, x / 2.0); }
inline double cdf(const ExtremeValue& dist, double x) { return std::exp(-std::exp(-(x - dist.location) / dist.scale)); }
inline double cdf(const Cauchy& dist, double x)       { return 0.5 + std::atan((x - dist.location) / dist.scale) / k::pi; }
inline double cdf(const Uniform& dist, double x)      { return std::clamp((x - dist.x0) / (dist.x1 - dist.x0), 0.0, 1.0); }
inline double cdf(const Binary& dist, double x)       { return x < dist.x0 ? 0.0 : x < dist.x1 ? 1.0 - dist.p : 1.0; }
// clang-format on

inline double cdf(const StudentT& dist, double x) {
  const double t  = (x - dist.location) / dist.scale;
  const double ib = beta_p(0.5, dist.dof / 2.0, t * t / (t * t + dist.dof));
  return 0.5 + std::copysign(0.5 * ib, t);
}

inline double cdf(const PiecewiseLinear& dist, double x) {
  const auto hi  = std::ranges::upper_bound(dist.pt, x, {}, &k::pt<>::x);
  double     cdf = 0.0;
  if (hi == dist.pt.begin())
    cdf = dist.pt.front().y;
  else if (hi == dist.pt.end())
    cdf = dist.pt.back().y;
  else {
    const k::pt<>& a = *std::prev(hi);
    const k::pt<>& b = *hi;
    cdf              = std::lerp(a.y, b.y, (x - a.x) / (b.x - a.x));
  }
  return cdf;
}

template <typename T>
double cdf_inverse(const T& dist, double u, double x0, double x1) {
  double (*family_cdf)(const T&, double) = cdf;
  const std::array<double, 2> bracket    = bracket_expand(family_cdf, x0, x1, u, dist);
  return bisect(family_cdf, bracket[0], bracket[1], u, dist);
}

// clang-format off
inline double quantile(const Normal&       dist, double u) { return cdf_inverse(dist, u, dist.mean - dist.sigma, dist.mean + dist.sigma);         }
inline double quantile(const Lognormal&    dist, double u) { return std::exp(quantile(Normal{dist.mu, dist.sigma}, u));                           }
inline double quantile(const Gamma&        dist, double u) { return cdf_inverse(dist, u, 0.0, dist.shape * dist.scale);                           }
inline double quantile(const Weibull&      dist, double u) { return dist.scale * std::pow(-std::log1p(-u), 1.0 / dist.shape);                     }
inline double quantile(const Exponential&  dist, double u) { return -std::log1p(-u) / dist.rate;                                                  }
inline double quantile(const ChiSquared&   dist, double u) { return quantile(Gamma{dist.dof / 2.0, 2.0}, u);                                      }
inline double quantile(const ExtremeValue& dist, double u) { return dist.location - dist.scale * std::log(-std::log(u));                          }
inline double quantile(const Cauchy&       dist, double u) { return dist.location + dist.scale * std::tan(k::pi * (u - 0.5));                     }
inline double quantile(const StudentT&     dist, double u) { return cdf_inverse(dist, u, dist.location - dist.scale, dist.location + dist.scale); }
inline double quantile(const Uniform&      dist, double u) { return dist.x0 + u * (dist.x1 - dist.x0);                                            }
inline double quantile(const Binary&       dist, double u) { return u < 1.0 - dist.p ? dist.x0 : dist.x1;                                         }
// clang-format on

inline double quantile(const PiecewiseLinear& dist, double u) {
  const auto hi = std::ranges::upper_bound(dist.pt, u, {}, &k::pt<>::y);
  double     x  = 0.0;
  if (hi == dist.pt.begin())
    x = dist.pt.front().x;
  else if (hi == dist.pt.end())
    x = dist.pt.back().x;
  else {
    const k::pt<>& a = *std::prev(hi);
    const k::pt<>& b = *hi;
    x                = std::lerp(a.x, b.x, (u - a.y) / (b.y - a.y));
  }
  return x;
}

template <size_t I = 0>
double quantile(const Distribution& dist, double u) {
  if constexpr (I + 1 < std::variant_size_v<Distribution>) {
    if (dist.index() != I) return quantile<I + 1>(dist, u);
  }
  return quantile(std::get<I>(dist), u);
}

template <size_t I = 0>
double cdf(const Distribution& dist, double x) {
  if constexpr (I + 1 < std::variant_size_v<Distribution>) {
    if (dist.index() != I) return cdf<I + 1>(dist, x);
  }
  return cdf(std::get<I>(dist), x);
}

inline std::optional<Normal> estimate(std::type_identity<Normal>, std::span<const double> v) {
  const double mean = average(v);
  const double sd   = std::sqrt(variance(v, std::identity{}, 0));
  return Normal{mean, sd};
}

inline std::optional<Lognormal> estimate(std::type_identity<Lognormal>, std::span<const double> v) {
  std::optional<Lognormal> lognormal;
  if (v.front() > 0.0) {
    vec log;
    for (const double x : v) log.push_back(std::log(x));
    const double mu = average(log);
    const double sd = std::sqrt(variance(log, std::identity{}, 0));
    lognormal       = Lognormal{mu, sd};
  }
  return lognormal;
}

inline std::optional<Gamma> estimate(std::type_identity<Gamma>, std::span<const double> v) {
  std::optional<Gamma> gamma;
  if (v.front() > 0.0) {
    const double mean = average(v);
    const double vari = variance(v, std::identity{}, 0);
    gamma             = Gamma{mean * mean / vari, vari / mean};
  }
  return gamma;
}

inline double weibull_cv(double shape) {
  const double log_g1 = std::lgamma(1.0 + 1.0 / shape);
  const double log_g2 = std::lgamma(1.0 + 2.0 / shape);
  return std::sqrt(std::exp(log_g2 - 2.0 * log_g1) - 1.0);
}

inline std::optional<Weibull> estimate(std::type_identity<Weibull>, std::span<const double> v) {
  std::optional<Weibull> weibull;
  if (v.front() > 0.0) {
    const double mean  = average(v);
    const double sd    = std::sqrt(variance(v, std::identity{}, 0));
    const double cv    = sd / mean;
    const double shape = bisect(weibull_cv, k::WeibullShapeLo, k::WeibullShapeHi, cv);
    const double scale = mean / std::tgamma(1.0 + 1.0 / shape);
    weibull            = Weibull{shape, scale};
  }
  return weibull;
}

inline std::optional<Exponential>
estimate(std::type_identity<Exponential>, std::span<const double> v) {
  return v.front() <= 0.0 ? std::nullopt : std::optional{Exponential{1.0 / average(v)}};
}

inline std::optional<ChiSquared>
estimate(std::type_identity<ChiSquared>, std::span<const double> v) {
  return v.front() <= 0.0 ? std::nullopt : std::optional{ChiSquared{average(v)}};
}

inline std::optional<ExtremeValue>
estimate(std::type_identity<ExtremeValue>, std::span<const double> v) {
  const double mean  = average(v);
  const double sd    = std::sqrt(variance(v, std::identity{}, 0));
  const double scale = sd * std::sqrt(6.0) / k::pi;
  return ExtremeValue{mean - std::numbers::egamma * scale, scale};
}

inline std::optional<Cauchy> estimate(std::type_identity<Cauchy>, std::span<const double> v) {
  return Cauchy{median(v), (percentile(v, 0.75) - percentile(v, 0.25)) / 2.0};
}

inline double log_density(const StudentT& dist, double x) {
  const double t          = (x - dist.location) / dist.scale;
  const double half_shape = (dist.dof + 1.0) / 2.0;
  const double norm_term  = std::lgamma(half_shape) - std::lgamma(dist.dof / 2.0)
                          - 0.5 * std::log(dist.dof * k::pi) - std::log(dist.scale);
  return norm_term - half_shape * std::log1p(t * t / dist.dof);
}

inline double student_t(const StudentT& dist, std::span<const double> v) {
  double likelihood = 0.0;
  for (double x : v) likelihood += log_density(dist, x);
  return likelihood;
}

inline StudentT student_t_dof(std::span<const double> v, double dof, const StudentT& start) {
  StudentT dist{dof, start.location, start.scale};
  double   likelihood = student_t(dist, v);
  while (true) {
    vec<> sample_weight;
    for (double x : v) {
      const double t    = (x - dist.location) / dist.scale;
      const double each = (dof + 1.0) / (dof + t * t);
      sample_weight.push_back(each);
    }

    const double location   = weighted_average(v, sample_weight);
    double       dispersion = 0.0;
    for (size_t i = 0; i < v.size(); ++i) {
      const double d = v[i] - location;
      dispersion += sample_weight[i] * d * d;
    }

    const StudentT next{dof, location, std::sqrt(dispersion / v.size())};
    const double   next_likelihood = student_t(next, v);

    if (!(next_likelihood > likelihood)) break;
    dist       = next;
    likelihood = next_likelihood;
  }

  return dist;
}

inline double student_t_dof_(std::span<const double> v, const StudentT& start, double log_dof) {
  const StudentT dist = student_t_dof(v, std::exp(log_dof), start);
  return student_t(dist, v);
}

inline StudentT student_t_max(std::span<const double> v, const StudentT& start) {
  const double step = std::numbers::ln2;
  double       mid  = std::log(start.dof);
  double       lo   = mid - step;
  double       hi   = mid + step;

  double l = student_t_dof_(v, start, lo);
  double m = student_t_dof_(v, start, mid);
  double h = student_t_dof_(v, start, hi);
  while (l > m) {
    hi  = mid;
    h   = m;
    mid = lo;
    m   = l;
    lo  = mid - 2.0 * (hi - mid);
    l   = student_t_dof_(v, start, lo);
  }
  while (h > m) {
    lo  = mid;
    l   = m;
    mid = hi;
    m   = h;
    hi  = mid + 2.0 * (mid - lo);
    h   = student_t_dof_(v, start, hi);
  }

  const double log_dof = section_peak_ref(student_t_dof_, lo, hi, v, start);
  return student_t_dof(v, std::exp(log_dof), start);
}

inline std::optional<StudentT> estimate(std::type_identity<StudentT>, std::span<const double> v) {
  const double            kurt = kurtosis(v, std::identity{});
  std::optional<StudentT> student_t;
  if (kurt > 0.0) {
    const double   dof   = 4.0 + 6.0 / kurt;
    const double   var   = variance(v, std::identity{}, 0);
    const double   scale = std::sqrt(var * (dof - 2.0) / dof);
    const StudentT start{dof, median(v), scale};
    student_t = student_t_max(v, start);
  }
  return student_t;
}

inline std::optional<PiecewiseLinear>
estimate(std::type_identity<PiecewiseLinear>, std::span<const double> v) {
  const double                   n  = v.size();
  const double                   x0 = v.front();
  const double                   dx = v.back() - x0;
  std::optional<PiecewiseLinear> piecewiselinear;
  if (dx > 0.0) {
    vec x(v.size());
    vec y(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
      x[i] = (v[i] - x0) / dx;
      y[i] = (i + 0.5) / n;
    }

    const vec<size_t> vertex = rdp(x, y, k::PiecewiseTolerance);
    vec<k::pt<>>      pt(vertex.size());
    for (size_t i = 0; i < vertex.size(); ++i) pt[i] = {v[vertex[i]], y[vertex[i]]};
    piecewiselinear = PiecewiseLinear{pt};
  }

  return piecewiselinear;
}

inline std::optional<Uniform> estimate(std::type_identity<Uniform>, std::span<const double> v) {
  const auto [x0, x1] = std::ranges::minmax(v);
  std::optional<Uniform> uniform;
  if (x1 > x0) uniform = Uniform{x0, x1};
  return uniform;
}

inline std::optional<Binary> estimate(std::type_identity<Binary>, std::span<const double> v) {
  const auto [x0, x1]            = std::ranges::minmax(v);
  const size_t          low      = std::ranges::count(v, x0);
  const size_t          high     = std::ranges::count(v, x1);
  const bool            two_kind = x1 > x0 && low + high == v.size();
  std::optional<Binary> binary;
  if (two_kind) binary = Binary{x0, x1, static_cast<double>(high) / v.size()};
  return binary;
}

inline vec<Distribution> estimate_all(std::span<const double> v) {
  vec<Distribution> d;
  if (auto dist = estimate(std::type_identity<Normal>{}, v)) d.push_back(*dist);
  if (auto dist = estimate(std::type_identity<Lognormal>{}, v)) d.push_back(*dist);
  if (auto dist = estimate(std::type_identity<Gamma>{}, v)) d.push_back(*dist);
  if (auto dist = estimate(std::type_identity<Weibull>{}, v)) d.push_back(*dist);
  if (auto dist = estimate(std::type_identity<Exponential>{}, v)) d.push_back(*dist);
  if (auto dist = estimate(std::type_identity<ChiSquared>{}, v)) d.push_back(*dist);
  if (auto dist = estimate(std::type_identity<ExtremeValue>{}, v)) d.push_back(*dist);
  if (auto dist = estimate(std::type_identity<Cauchy>{}, v)) d.push_back(*dist);
  if (auto dist = estimate(std::type_identity<StudentT>{}, v)) d.push_back(*dist);
  if (auto dist = estimate(std::type_identity<PiecewiseLinear>{}, v)) d.push_back(*dist);
  if (auto dist = estimate(std::type_identity<Uniform>{}, v)) d.push_back(*dist);
  if (auto dist = estimate(std::type_identity<Binary>{}, v)) d.push_back(*dist);
  return d;
}

inline double ks_d(std::span<const double> v, const Distribution& dist) {
  const double n  = v.size();
  double       y1 = 0.0;
  for (size_t i = 0; i < v.size(); ++i) {
    const double F     = cdf(dist, v[i]);
    const double Fn_lo = i / n;
    const double Fn_hi = (i + 1) / n;
    y1                 = std::max({y1, std::abs(Fn_hi - F), std::abs(Fn_lo - F)});
  }
  return y1;
}

inline double ks_p(size_t n, double d) {
  const double t     = std::sqrt(n) * d;
  double       s     = 0.0;
  const bool   small = t < 1.0;
  for (int j = 1; j <= k::KsTerm; ++j)
    s += small ? std::exp(-(2 * j - 1.0) * (2 * j - 1.0) * k::pi * k::pi / (8.0 * t * t))
               : (j % 2 ? 1.0 : -1.0) * std::exp(-2.0 * j * j * t * t);
  return small ? 1.0 - std::sqrt(k::tau) / t * s : 2.0 * s;
}

inline double fidelity_kolmogorov_smirnov(const Distribution& dist, std::span<const double> v) {
  return ks_p(v.size(), ks_d(v, dist));
}

enum class Fidelity : int { kolmogorov_smirnov, anderson_darling, schwarz };

inline double fidelity_anderson_darling(const Distribution& dist, std::span<const double> v) {
  const size_t n     = v.size();
  double       total = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double low  = cdf(dist, v[i]);
    const double high = cdf(dist, v[n - 1 - i]);
    total += (2.0 * i + 1.0) * (std::log(low) + std::log1p(-high));
  }
  const double a_squared = -static_cast<double>(n) - total / n;
  return -a_squared;
}

inline double log_density(const Normal& dist, double x) {
  const double z = (x - dist.mean) / dist.sigma;
  return -0.5 * z * z - std::log(dist.sigma) - 0.5 * std::log(k::tau);
}

inline double log_density(const Lognormal& dist, double x) {
  if (x <= 0.0) return -k::INF<>;
  const double log_x = std::log(x);
  const double z     = (log_x - dist.mu) / dist.sigma;
  return -0.5 * z * z - std::log(dist.sigma) - log_x - 0.5 * std::log(k::tau);
}

inline double log_density(const Gamma& dist, double x) {
  if (x <= 0.0) return -k::INF<>;
  const double shape_term = (dist.shape - 1.0) * std::log(x) - x / dist.scale;
  const double norm_term  = std::lgamma(dist.shape) + dist.shape * std::log(dist.scale);
  return shape_term - norm_term;
}

inline double log_density(const Weibull& dist, double x) {
  if (x <= 0.0) return -k::INF<>;
  const double ratio = x / dist.scale;
  return std::log(dist.shape / dist.scale) + (dist.shape - 1.0) * std::log(ratio)
       - std::pow(ratio, dist.shape);
}

inline double log_density(const Exponential& dist, double x) {
  if (x < 0.0) return -k::INF<>;
  return std::log(dist.rate) - dist.rate * x;
}

inline double log_density(const ChiSquared& dist, double x) {
  const Gamma gamma{dist.dof / 2.0, 2.0};
  return log_density(gamma, x);
}

inline double log_density(const ExtremeValue& dist, double x) {
  const double z = (x - dist.location) / dist.scale;
  return -std::log(dist.scale) - z - std::exp(-z);
}

inline double log_density(const Cauchy& dist, double x) {
  const double z = (x - dist.location) / dist.scale;
  return -std::log(k::pi * dist.scale) - std::log1p(z * z);
}

inline double log_density(const Uniform& dist, double x) {
  if (x < dist.x0 || x > dist.x1) return -k::INF<>;
  return -std::log(dist.x1 - dist.x0);
}

inline double log_density(const Binary& dist, double x) {
  if (x == dist.x0) return std::log1p(-dist.p);
  if (x == dist.x1) return std::log(dist.p);
  return -k::INF<>;
}

inline double log_density(const PiecewiseLinear& dist, double x) {
  const auto hi = std::ranges::upper_bound(dist.pt, x, {}, &k::pt<>::x);
  if (hi == dist.pt.begin() || hi == dist.pt.end()) return -k::INF<>;
  const k::pt<>& a = *std::prev(hi);
  const k::pt<>& b = *hi;
  return std::log((b.y - a.y) / (b.x - a.x));
}

template <size_t I = 0>
double log_density(const Distribution& dist, double x) {
  if constexpr (I + 1 < std::variant_size_v<Distribution>) {
    if (dist.index() != I) return log_density<I + 1>(dist, x);
  }
  return log_density(std::get<I>(dist), x);
}

// clang-format off
inline size_t dimension(const Normal&)            { return 2; }
inline size_t dimension(const Lognormal&)         { return 2; }
inline size_t dimension(const Gamma&)             { return 2; }
inline size_t dimension(const Weibull&)           { return 2; }
inline size_t dimension(const Exponential&)       { return 1; }
inline size_t dimension(const ChiSquared&)        { return 1; }
inline size_t dimension(const ExtremeValue&)      { return 2; }
inline size_t dimension(const Cauchy&)            { return 2; }
inline size_t dimension(const StudentT&)          { return 3; }
inline size_t dimension(const Uniform&)           { return 2; }
inline size_t dimension(const Binary&)            { return 3; }
inline size_t dimension(const PiecewiseLinear& d) { return 2 * d.pt.size(); }
// clang-format on

template <size_t I = 0>
size_t dimension(const Distribution& dist) {
  if constexpr (I + 1 < std::variant_size_v<Distribution>) {
    if (dist.index() != I) return dimension<I + 1>(dist);
  }
  return dimension(std::get<I>(dist));
}

inline double fidelity_schwarz(const Distribution& dist, std::span<const double> v) {
  double log_likelihood = 0.0;
  for (double each : v) log_likelihood += log_density(dist, each);
  const double n       = v.size();
  const double penalty = 0.5 * dimension(dist) * effective_penalty(n, n);
  return log_likelihood - penalty;
}

inline double fidelity(const Distribution& dist, std::span<const double> v, Fidelity fidelity) {
  switch (fidelity) {
  case Fidelity::kolmogorov_smirnov: return fidelity_kolmogorov_smirnov(dist, v);
  case Fidelity::anderson_darling:   return fidelity_anderson_darling(dist, v);
  case Fidelity::schwarz:            return fidelity_schwarz(dist, v);
  }
  std::unreachable();
}

inline vec<>
fidelity_all(const vec<Distribution>& family, std::span<const double> v, Fidelity fidelity) {
  vec<> family_fidelity;
  for (const Distribution& each : family)
    family_fidelity.push_back(dist::fidelity(each, v, fidelity));
  return family_fidelity;
}
}
