#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <optional>
#include <span>
#include <vector>

#include "algorithm/axis_quantizer.h"
#include "algorithm/axis_signal.h"
#include "algorithm/math_quadratic.h"
#include "algorithm/math_scalar.h"
#include "algorithm/math_solver.h"

namespace qstorm::algorithm {
template <typename X = double, typename Y = double, typename S = double>
struct ADSR {
  using Cross = typename Quadratic<X, Y, S>::Cross;
  using Knot  = typename Quadratic<X, Y, S>::Knot;

  struct Bound {
    X        x0;
    Y        y0;
    pt<X, Y> peak;
    X        sustain;
    X        x1;
    Y        y1;
    X        center;

    Bound shifted(double shift) const {
      Bound rebased   = *this;
      rebased.x0      = X{x0 + shift};
      rebased.peak.x  = X{peak.x + shift};
      rebased.sustain = X{sustain + shift};
      rebased.x1      = X{x1 + shift};
      rebased.center  = X{center + shift};
      return rebased;
    }

    Bound relative_x0() const {
      Bound relative = shifted(-x0);
      relative.x0    = X{0.0};
      return relative;
    }
  };

  struct Stage {
    Cross level;

    Stage shifted(double shift) const {
      Stage rebased      = *this;
      rebased.level.c0.x = X{level.c0.x + shift};
      rebased.level.c.x  = X{level.c.x + shift};
      rebased.level.c1.x = X{level.c1.x + shift};
      return rebased;
    }

    Stage relative_to_x0(double x0) const { return shifted(-x0); }
  };

  Bound      bound{};
  vec<Stage> stage;

  X          x0() const { return bound.x0; }
  Bound      relative_bound() const { return bound.relative_x0(); }
  vec<Stage> relative_stages() const {
    vec<Stage> out;
    out.reserve(stage.size());
    for (const Stage& each : stage) out.push_back(each.relative_to_x0(bound.x0));
    return out;
  }
};

template <typename Y = double>
pt<ms, db> envelope_peak(const Signal<Y>& spc) {
  const std::span<const Y> rms  = spc.span();
  const std::size_t        peak = argmax(rms);
  const ms                 x    = spc.x(peak);
  return {x, spc[x]};
}

template <typename Y>
std::size_t left_crossing(std::span<const Y> rms, std::size_t i, double level) {
  while (i > 0 && rms[i - 1] >= level) i--;
  return i;
}

template <typename Y>
std::optional<std::size_t> right_crossing(std::span<const Y> rms, std::size_t i, double level) {
  for (std::size_t j = i; j < rms.size(); j++)
    if (rms[j] <= level) return j;
  return std::nullopt;
}

template <typename Y = double>
double attack_time(const Signal<Y>& spc, double dy0, double dy1) {
  const std::span<const Y> rms    = spc.span();
  const std::size_t        i_peak = argmax(rms);
  const double             peak_y = rms[i_peak];
  const std::size_t        i0     = left_crossing(rms, i_peak, dy0 + peak_y);

  std::size_t i1 = i_peak;
  for (std::size_t i = i0; i < i_peak; i++)
    if (rms[i] >= dy1 + peak_y) {
      i1 = i;
      break;
    }

  const double n = i1 - i0;
  return n * spc.step();
}

template <typename Y = double>
double release_time(const Signal<Y>& spc, double dy0, double dy1) {
  const std::span<const Y> rms    = spc.span();
  const std::size_t        i_peak = argmax(rms);
  const double             peak_y = rms[i_peak];
  const std::size_t        i0     = right_crossing(rms, i_peak, dy1 + peak_y).value_or(i_peak);
  const std::size_t        i1     = right_crossing(rms, i0, dy0 + peak_y).value_or(spc.size() - 1);
  const double             n      = i1 - i0;
  return n * spc.step();
}

template <typename Y = double>
double sustain_level(const Signal<Y>& spc, double dy1) {
  const std::span<const Y> rms    = spc.span();
  const std::size_t        i_peak = argmax(rms);
  const double             peak_y = rms[i_peak];
  const std::size_t        i0     = left_crossing(rms, i_peak, dy1 + peak_y);
  const std::size_t        i1 = right_crossing(rms, i_peak, dy1 + peak_y).value_or(spc.size() - 1);
  return average(rms.subspan(i0, i1 - i0 + 1)) - peak_y;
}

template <typename Y = double>
double noise_floor(const Signal<Y>& spc, double dy0) {
  const pt<ms, db> peak = envelope_peak(spc);

  vec level;
  for (auto [x, y] : spc) {
    (void)x;
    level.push_back(y);
  }
  return average_below(level, dy0 + peak.y) - peak.y;
}

template <typename Y = double>
std::optional<double> envelope_level(const Signal<Y>& spc) {
  const double             y0  = spc.y0();
  const std::span<const Y> rms = spc.span();
  vec                      lvl;
  for (std::size_t i = 0; i < spc.size(); i++)
    if (rms[i] > y0) lvl.push_back(rms[i]);
  const vec weight(lvl.size(), 1.0);
  return otsus_method(lvl, weight, k::Lin);
}

template <typename Y = double>
double temporal_centroid(const Signal<Y>& spc) {
  vec position;
  vec power;
  for (auto [x, y] : spc) {
    position.push_back(x);
    power.push_back(y[db::pow]);
  }
  return weighted_average(position, power);
}

template <typename Y = double>
vec<> macro_point(const Signal<Y>& spc, double smooth, double tolerance) {
  const vec         lvl = moving_average(spc.span(), spc.x_axis().count(smooth));
  const std::size_t n   = lvl.size();
  vec               xs(n);
  for (std::size_t i = 0; i < n; ++i) xs[i] = spc.x_axis()[i];

  const double y1 = *std::ranges::max_element(lvl);
  const double x0 = xs.front();
  const double dx = xs.back() - x0;

  vec x_norm;
  vec y_norm;
  for (std::size_t i = 0; i < n; ++i) {
    x_norm.push_back((xs[i] - x0) / dx);
    y_norm.push_back(lvl[i] - y1);
  }

  const vec<std::size_t> vertex = rdp(x_norm, y_norm, tolerance);
  vec                    x_vertex;
  for (std::size_t i : vertex) x_vertex.push_back(xs[i]);
  return x_vertex;
}

inline double lag_one_autocorr(std::span<const double> deviation) {
  const double mean = average(deviation);
  vec          centered;
  for (double v : deviation) centered.push_back(v - mean);
  const vec<> autocorr = series_autocorr(std::span<const double>(centered), 1);
  return autocorr.front();
}

template <typename Y = double>
vec<> spike_interval(const Signal<Y>& spc, double smooth, double deviation) {
  const vec sm = moving_average(spc.span(), spc.x_axis().count(smooth));

  const double y0 = spc.y0();
  vec          ratio;
  vec          ratio_time;
  std::size_t  idx = 0;
  for (auto [x, y] : spc) {
    const double sm_y = sm[idx++];
    ratio_time.push_back(x);
    if (sm_y > y0)
      ratio.push_back(y - sm_y);
    else
      ratio.push_back(0.0);
  }
  const std::size_t n = ratio.size();

  const double mean      = average(ratio);
  const double sd        = std::sqrt(variance(ratio, std::identity{}, 0));
  const double threshold = mean + deviation * sd;

  vec xs;
  for (std::size_t i = 1; i + 1 < n; i++)
    if (ratio[i] > threshold && ratio[i] >= ratio[i - 1] && ratio[i] >= ratio[i + 1])
      xs.push_back(ratio_time[i]);

  return difference(xs, std::identity{});
}

template <typename X, typename Y, typename S>
inline void stage_cursor(const ADSR<X, Y, S>& adsr, double x, std::size_t& i) {
  if (i >= adsr.stage.size() || x < adsr.stage[i].level.c0.x) i = 0;
  while (i + 1 < adsr.stage.size() && x > adsr.stage[i].level.c1.x) ++i;
}

template <typename X, typename Y, typename S>
inline double cross_level(const ADSR<X, Y, S>& adsr, double x, std::size_t& i) {
  if (adsr.stage.empty()) return adsr.bound.y1;
  stage_cursor(adsr, x, i);
  return adsr.stage[i].level(x);
}

template <typename Y = double>
opt<ADSR<ms, db>::Bound> adsr_bound(const Signal<Y>& spc) {
  const opt lvl = envelope_level(spc);
  if (!lvl) return std::nullopt;
  const pt<ms, db> peak = envelope_peak(spc);
  const double     thr  = *lvl - peak.y;
  const ms         x0{peak.x - attack_time(spc, thr, 0.0)};
  const ms         x1{peak.x + release_time(spc, thr, 0.0)};
  const ms         sus{peak.x + release_time(spc, sustain_level(spc, thr), 0.0)};
  const ms         c{temporal_centroid(spc)};

  return ADSR<ms, db>::Bound{x0, spc[x0], peak, sus, x1, spc[x1], c};
}

template <typename Y = double>
opt<ADSR<ms, db>> adsr_threshold(const Signal<Y>& spc) {
  const opt<ADSR<ms, db>::Bound> bound = adsr_bound(spc);
  if (!bound) return std::nullopt;
  return ADSR<ms, db>{*bound, {}};
}

template <typename X = double, typename Y = double, typename S = double,
          std::ranges::random_access_range R>
ADSR<X, Y, S> adsr_from_knots(const R& source, std::span<const std::size_t> breakpt) {
  const vec<typename Quadratic<X, Y, S>::Knot> knot = linked_knot<X, Y, S>(source, breakpt);
  const std::size_t                            n    = knot.size();
  if (n < 2) return {};

  const auto [x_first, y_first] = *std::ranges::begin(source);
  double peak_x                 = x_first;
  double peak_y                 = y_first;
  Y      peak_val               = y_first;
  vec    pos;
  vec    weight;
  double weight_sum = 0.0;
  for (auto&& [px, py] : source) {
    const double x = px;
    const double y = py;
    if (y > peak_y) {
      peak_y   = y;
      peak_x   = x;
      peak_val = py;
    }
    const double w = std::abs(y);
    pos.push_back(x);
    weight.push_back(w);
    weight_sum += w;
  }

  const X peak{peak_x};
  X       sustain = knot[n - 1].x;
  for (std::size_t k = 1; k + 1 < n; ++k) {
    if (knot[k].x > peak) {
      sustain = knot[k].x;
      break;
    }
  }

  const double center_x = weight_sum > 0.0 ? weighted_average(pos, weight)
                                           : 0.5 * (knot[0].x + knot[n - 1].x);

  ADSR<X, Y, S> adsr{
    .bound =
      {
        .x0      = knot[0].x,
        .y0      = knot[0].y,
        .peak    = {peak, peak_val},
        .sustain = sustain,
        .x1      = knot[n - 1].x,
        .y1      = knot[n - 1].y,
        .center  = X{center_x},
      },
    .stage = vec<typename ADSR<X, Y, S>::Stage>(n - 1),
  };

  for (std::size_t k = 0; k + 1 < n; ++k)
    adsr.stage[k].level
      = span_crosspoint<X, Y, S>(source, breakpt[k], breakpt[k + 1], knot[k], knot[k + 1]);
  return adsr;
}

template <typename Y = double>
ADSR<ms, db> adsr_from_knots(const Signal<Y>& source, std::span<const std::size_t> breakpt) {
  ADSR<ms, db> adsr = adsr_from_knots<ms, db>(source, breakpt);
  if (!adsr.stage.empty()) adsr.bound.center = ms{temporal_centroid(source)};
  return adsr;
}
}
