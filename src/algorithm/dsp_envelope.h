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
#include "algorithm/math_scalar.h"
#include "algorithm/math_solver.h"

namespace qstorm::algorithm {
struct ADSR {
  using Level = Quadratic<ms, db>::Cross;
  using Pitch = Quadratic<ms, hz>::Cross;
  using Shape = Quadratic<hz, db>::Cross;

  struct Bound {
    ms     x0;
    ms     peak;
    ms     sustain;
    ms     x1;
    db     y1;
    double energy;
    ms     center;
  };

  struct Stage {
    Level      level;
    opt<Pitch> pitch;
  };

  Bound      bound{};
  vec<Stage> stage;
};

template <typename Y = double>
k::pt<std::size_t, Y> envelope_peak(const Signal<Y>& spc) {
  const std::span<const Y> rms  = spc.span();
  const std::size_t        peak = argmax(rms);
  return {peak, rms[peak]};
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
  const std::span<const Y>    rms  = spc.span();
  const k::pt<std::size_t, Y> peak = envelope_peak(spc);
  const std::size_t           i0   = left_crossing(rms, peak.x, dy0 + peak.y);

  std::size_t i1 = peak.x;
  for (std::size_t i = i0; i < peak.x; i++)
    if (rms[i] >= dy1 + peak.y) {
      i1 = i;
      break;
    }

  const double n = i1 - i0;
  return n * spc.x_axis().step();
}

template <typename Y = double>
double release_time(const Signal<Y>& spc, double dy0, double dy1) {
  const std::span<const Y>    rms  = spc.span();
  const k::pt<std::size_t, Y> peak = envelope_peak(spc);
  const std::size_t           i0   = right_crossing(rms, peak.x, dy1 + peak.y).value_or(peak.x);
  const std::size_t           i1   = right_crossing(rms, i0, dy0 + peak.y).value_or(spc.size() - 1);
  const double                n    = i1 - i0;
  return n * spc.x_axis().step();
}

template <typename Y = double>
double sustain_level(const Signal<Y>& spc, double dy1) {
  const std::span<const Y>    rms  = spc.span();
  const k::pt<std::size_t, Y> peak = envelope_peak(spc);
  const std::size_t           i0   = left_crossing(rms, peak.x, dy1 + peak.y);
  const std::size_t           i1   = right_crossing(rms, peak.x, dy1 + peak.y).value_or(peak.x);
  return average(rms.subspan(i0, i1 - i0)) - peak.y;
}

template <typename Y = double>
double noise_floor(const Signal<Y>& spc, double dy0) {
  const k::pt<std::size_t, Y> peak = envelope_peak(spc);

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
  const vec<>       lvl = moving_average(spc.span(), spc.x_axis().count(smooth));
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
  const vec<> sm = moving_average(spc.span(), spc.x_axis().count(smooth));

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

inline void stage_cursor(std::span<const ADSR::Stage> stage, double x, std::size_t& i) {
  if (i >= stage.size() || x < stage[i].level.c0.x) i = 0;
  while (i + 1 < stage.size() && x > stage[i].level.c1.x) ++i;
}

inline double cross_level(std::span<const ADSR::Stage> stage, double x, std::size_t& i) {
  if (stage.empty()) return k::F;
  stage_cursor(stage, x, i);
  return stage[i].level(x);
}

inline opt<double> cross_pitch(std::span<const ADSR::Stage> stage, double x, std::size_t& i) {
  if (stage.empty()) return std::nullopt;
  stage_cursor(stage, x, i);
  if (!stage[i].pitch) return std::nullopt;
  return (*stage[i].pitch)(x);
}
}
