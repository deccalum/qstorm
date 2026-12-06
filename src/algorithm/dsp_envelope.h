#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <optional>
#include <span>
#include <vector>

#include "algorithm/axis_quantizer.h"
#include "algorithm/dsp_window.h"
#include "algorithm/math_scalar.h"
#include "algorithm/math_solver.h"

namespace qstorm::algorithm {
template <typename Y = double>
k::pt<size_t, Y> envelope_peak(const Spectrum<Y>& spc) {
  const std::span<const Y> rms  = spc.span();
  const size_t             peak = argmax(rms);
  return {peak, rms[peak]};
}

template <typename Y>
size_t left_crossing(std::span<const Y> rms, size_t i, double level) {
  while (i > 0 && rms[i - 1] >= level) i--;
  return i;
}

template <typename Y>
std::optional<size_t> right_crossing(std::span<const Y> rms, size_t i, double level) {
  for (size_t j = i; j < rms.size(); j++)
    if (rms[j] <= level) return j;
  return std::nullopt;
}

template <typename Y = double>
double attack_time(const Spectrum<Y>& spc, double dy0, double dy1) {
  const std::span<const Y> rms  = spc.span();
  const k::pt<size_t, Y>   peak = envelope_peak(spc);
  const size_t             i0   = left_crossing(rms, peak.x, dy0 + peak.y);

  size_t i1 = peak.x;
  for (size_t i = i0; i < peak.x; i++)
    if (rms[i] >= dy1 + peak.y) {
      i1 = i;
      break;
    }

  const double n = static_cast<double>(i1 - i0);
  return n * spc.x_axis().step();
}

template <typename Y = double>
double release_time(const Spectrum<Y>& spc, double dy0, double dy1) {
  const std::span<const Y> rms  = spc.span();
  const k::pt<size_t, Y>   peak = envelope_peak(spc);
  const size_t             i0   = right_crossing(rms, peak.x, dy1 + peak.y).value_or(peak.x);
  const size_t             i1   = right_crossing(rms, i0, dy0 + peak.y).value_or(spc.size() - 1);
  const double             n    = static_cast<double>(i1 - i0);
  return n * spc.x_axis().step();
}

template <typename Y = double>
double sustain_level(const Spectrum<Y>& spc, double dy1) {
  const std::span<const Y> rms  = spc.span();
  const k::pt<size_t, Y>   peak = envelope_peak(spc);
  const size_t             i0   = left_crossing(rms, peak.x, dy1 + peak.y);
  const size_t             i1   = right_crossing(rms, peak.x, dy1 + peak.y).value_or(peak.x);
  return average(rms.subspan(i0, i1 - i0)) - peak.y;
}

template <typename Y = double>
double noise_floor(const Spectrum<Y>& spc, double dy0) {
  const k::pt<size_t, Y> peak = envelope_peak(spc);

  vec level;
  for (auto [x, y] : spc) {
    (void)x;
    level.push_back(y);
  }
  return average_below(level, dy0 + peak.y) - peak.y;
}

template <typename Y = double>
std::optional<double> envelope_level(const Spectrum<Y>& spc) {
  const double             y0  = spc.y0();
  const std::span<const Y> rms = spc.span();
  vec                      lvl;
  for (size_t i = 0; i < spc.size(); i++)
    if (rms[i] > y0) lvl.push_back(rms[i]);
  const vec weight(lvl.size(), 1.0);
  return otsus_method(lvl, weight, k::Lin);
}

template <typename Y = double>
double decay_rate(const Spectrum<Y>& spc, double dy0) {
  const std::span<const Y> rms  = spc.span();
  const k::pt<size_t, Y>   peak = envelope_peak(spc);
  const size_t             i1   = right_crossing(rms, peak.x, dy0 + peak.y).value_or(spc.size());
  return slope(rms.subspan(peak.x, i1 - peak.x), spc.x_axis().step());
}

template <typename Y = double>
double temporal_centroid(const Spectrum<Y>& spc) {
  vec position;
  vec power;
  for (auto [x, y] : spc) {
    position.push_back(x);
    power.push_back(y[db::pow]);
  }
  return weighted_average(position, power);
}

template <typename Y = double>
std::array<Quadratic<>, 3> bound_quadratic(const Spectrum<Y>& spc, const std::array<ms, 4>& bound,
                                           const std::array<double, 3>& anchor) {
  std::array<Quadratic<>, 3> curve;
  for (size_t i = 0; i + 1 < bound.size(); ++i) {
    vec<k::pt<>> segment;
    for (auto [x, y] : spc[bound[i], bound[i + 1]]) segment.push_back({x - bound[i], y});
    curve[i] = point_quad_anchor(segment, anchor[i]);
  }
  return curve;
}

template <typename Y = double>
vec<> macro_point(const Spectrum<Y>& spc, double smooth, double tolerance) {
  const Spectrum<Y> sm = moving_average(spc, smooth);
  vec<>             xs;
  vec<>             lvl;
  for (auto [x, y] : sm) {
    xs.push_back(x);
    lvl.push_back(y);
  }

  const double y1 = *std::ranges::max_element(lvl);
  const double x0 = xs.front();
  const double dx = xs.back() - x0;

  vec x_norm;
  vec y_norm;
  for (size_t i = 0; i < xs.size(); ++i) {
    x_norm.push_back((xs[i] - x0) / dx);
    y_norm.push_back(lvl[i] - y1);
  }

  const vec<size_t> vertex = rdp(x_norm, y_norm, tolerance);
  vec<>             x_vertex;
  for (size_t i : vertex) x_vertex.push_back(xs[i]);
  return x_vertex;
}

inline double lag_one_autocorr(const vec<>& deviation) {
  const double mean = average(deviation);
  vec<>        centered;
  for (double v : deviation) centered.push_back(v - mean);
  const vec<> autocorr = series_autocorr(std::span<const double>(centered), 1);
  return autocorr.front();
}

template <typename Y = double>
vec<> spike_interval(const Spectrum<Y>& spc, double smooth, double deviation) {
  const Spectrum<Y> sm = moving_average(spc, smooth);

  const double y0 = spc.y0();
  vec          ratio;
  vec<>        ratio_time;
  for (auto [x, y] : spc) {
    const double sm_y = sm[x];
    ratio_time.push_back(x);
    if (sm_y > y0)
      ratio.push_back(y - sm_y);
    else
      ratio.push_back(0.0);
  }
  const size_t n = ratio.size();

  const double mean      = average(ratio);
  const double sd        = std::sqrt(variance(ratio, std::identity{}, 0));
  const double threshold = mean + deviation * sd;

  vec xs;
  for (size_t i = 1; i + 1 < n; i++)
    if (ratio[i] > threshold && ratio[i] >= ratio[i - 1] && ratio[i] >= ratio[i + 1])
      xs.push_back(ratio_time[i]);

  return difference(xs, std::identity{});
}

template <std::ranges::random_access_range M>
vec<size_t> sustain_edge(M&& mask, size_t hold, size_t refractory) {
  const auto   m = std::ranges::begin(mask);
  const size_t n = std::ranges::size(mask);
  vec<size_t>  hit;
  const long   space = refractory;
  long         i0    = -space;

  size_t i = 0;
  while (i < n) {
    const long at    = i;
    const long since = at - i0;
    const bool ready = since >= space;
    if (m[i] && ready) {
      const size_t hold_end = std::min(n, i + hold);
      bool         held     = true;
      for (size_t j = i; j < hold_end; ++j) {
        if (!m[j]) {
          held = false;
          break;
        }
      }

      if (held) {
        hit.push_back(i);
        i0 = i;
        i += refractory;
        continue;
      }
    }
    ++i;
  }

  return hit;
}

template <typename Y = double>
vvec<> mirror_correlation(const Spectrum<Y>& spc) {
  const std::span<const Y> value = spc.span();
  const size_t             n     = value.size();
  vvec<>                   correlation;
  for (size_t c = 0; c < n; ++c) {
    const size_t reach   = std::min(c, n - 1 - c);
    double       product = 0.0;
    double       total   = value[c];
    double       square  = 0.0;
    vec<>        centre;

    for (size_t t = 1; t <= reach; ++t) {
      const double right = value[c + t];
      const double left  = value[c - t];
      product += right * left;
      total += right + left;
      square += right * right + left * left;
      const double mean        = total / (2 * t + 1);
      const double pair_sum    = total - value[c];
      const double numerator   = product - mean * pair_sum + t * mean * mean;
      const double denominator = (square - 2 * mean * pair_sum + 2 * t * mean * mean) / 2;
      centre.push_back(numerator / denominator);
    }

    correlation.push_back(centre);
  }

  return correlation;
}

template <typename Y = double>
vec<Qtz> mirror_centre(const Spectrum<Y>& spc) {
  const vvec<>               correlation = mirror_correlation(spc);
  const size_t               n           = correlation.size();
  const size_t               widest      = n / 2;
  vec<size_t>                ridge_last;
  vec<double>                ridge_peak;
  vec<k::pt<size_t, size_t>> ridge_apex;
  vec<size_t>                open;
  for (size_t t = 0; t < widest; ++t) {
    vec<size_t> next_open;
    for (size_t c = 1; c + 1 < n; ++c) {
      if (correlation[c].size() <= t) continue;
      const double here  = correlation[c][t];
      const bool   left  = correlation[c - 1].size() <= t || here > correlation[c - 1][t];
      const bool   right = correlation[c + 1].size() <= t || here >= correlation[c + 1][t];
      if (!left || !right) continue;

      size_t joined = ridge_last.size();
      for (size_t r : open)
        if (ridge_last[r] + 1 >= c && ridge_last[r] <= c + 1) joined = r;

      if (joined == ridge_last.size()) {
        ridge_last.push_back(c);
        ridge_peak.push_back(here);
        ridge_apex.push_back({c, t});
      }

      ridge_last[joined] = c;
      if (here > ridge_peak[joined]) {
        ridge_peak[joined] = here;
        ridge_apex[joined] = {c, t};
      }

      next_open.push_back(joined);
    }
    open = next_open;
  }

  const vec<>  ridge_weight(ridge_peak.size(), 1.0);
  const double ridge_cut = *otsus_method(ridge_peak, ridge_weight, k::Lin);

  vec<k::pt<double, size_t>> strongest;
  for (size_t r = 0; r < ridge_peak.size(); ++r) strongest.push_back({ridge_peak[r], r});
  std::ranges::sort(strongest, std::ranges::greater{}, &k::pt<double, size_t>::x);

  vec<k::pt<size_t, size_t>> kept;
  for (const auto& [peak, r] : strongest) {
    if (peak < ridge_cut) continue;
    const auto [centre, t] = ridge_apex[r];
    bool same_shape        = false;
    for (const auto& [kept_centre, kept_t] : kept) {
      const size_t distance = centre > kept_centre ? centre - kept_centre : kept_centre - centre;
      same_shape            = same_shape || distance <= std::min(t, kept_t) + 1;
    }

    if (!same_shape) kept.push_back({centre, t});
  }

  const Qtz& qx = spc.x_axis();
  vec<Qtz>   range;
  for (const auto& [centre, t] : kept) {
    const size_t half = t + 1;
    const double x0   = qx[centre - half];
    range.push_back({2 * half + 1, qx.rho, x0});
  }

  std::ranges::sort(range, {}, &Qtz::pos);
  return range;
}

inline vec<> band_power(const Spectrum<>& spc, const vec<>& weight) {
  const std::span<const double> power = spc.span();
  const size_t                  nz    = spc.n_bin();
  vec<>                         level(spc.size());
  for (size_t k = 0; k < nz; ++k)
    for (size_t i = 0; i < spc.size(); ++i) level[i] += weight[k] * power[i * nz + k];
  return level;
}

inline double
cross_level(std::span<const Quadratic<ms, db>::Cross> curve, double x, size_t& cursor) {
  if (curve.empty()) return k::F;
  if (cursor >= curve.size() || x < curve[cursor].c0.x) cursor = 0;
  while (cursor + 1 < curve.size() && x > curve[cursor].c1.x) ++cursor;
  return curve[cursor](x);
}
}
