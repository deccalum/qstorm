#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <span>

#include "algorithm/axis_quantizer.h"
#include "algorithm/axis_signal.h"
#include "algorithm/math_scalar.h"

namespace qstorm::io {
inline constexpr std::size_t wave_plane = 3;

template <typename Y = double>
Signal<Y> sample_peak(const Signal<Y>& ch, std::size_t plane = wave_plane) {
  const std::size_t nc   = ch.n_ch();
  Signal<Y>         lane = ch.blank(ch.x_axis(), ch.scale(), nc * plane, ch::plane);
  for (std::size_t c = 0; c < nc; ++c) {
    const std::span<const Y> src = ch.span(c);
    std::ranges::copy(src, lane.span(c * plane).begin());
    std::ranges::copy(src, lane.span(c * plane + 1).begin());
    if (plane < wave_plane) continue;
    const std::span<Y> mag = lane.span(c * plane + 2);
    for (std::size_t i = 0; i < src.size(); ++i) mag[i] = std::abs(src[i]);
  }
  return lane;
}

template <typename Y = double>
void span_peak(const Signal<Y>& lane, ms x0, ms x1, Signal<Y>& peak, std::size_t dst_i,
               std::size_t plane = wave_plane) {
  const Signal<Y> slice = lane[x0, x1];
  for (std::size_t c = 0; c < lane.n_ch(); c += plane) {
    peak.span(c)[dst_i]     = std::ranges::min(slice.span(c));
    peak.span(c + 1)[dst_i] = std::ranges::max(slice.span(c + 1));
    if (plane < wave_plane) continue;
    peak.span(c + 2)[dst_i] = algorithm::rms<Y>(slice.span(c + 2));
  }
}

inline Qtz pair_axis(const Qtz& qx) { return {(qx.n + 1) / 2, qx.rho / 2.0, qx.pos}; }

template <typename Y = double>
Signal<Y> pair_peak(const Signal<Y>& lane, std::size_t plane = wave_plane) {
  const Qtz& src_x = lane.x_axis();
  const Qtz  qx    = pair_axis(src_x);
  Signal<Y>  peak  = lane.blank(qx);
  for (std::size_t i = 0; i < qx.n; ++i) {
    const ms lo{src_x[2 * i]};
    const ms hi{src_x[std::min(2 * i + 2, src_x.n)]};
    span_peak(lane, lo, hi, peak, i, plane);
  }
  return peak;
}

template <typename Y = double>
vec<Signal<Y>> waveform_level(const Signal<Y>& ch, std::size_t plane = wave_plane) {
  vec<Signal<Y>> level{sample_peak(ch, plane)};
  while (level.back().size() > 1) level.push_back(pair_peak(level.back(), plane));
  return level;
}

template <typename Y = double>
const Signal<Y>& level_for(const vec<Signal<Y>>& level, double x0, double x1, std::size_t nx) {
  for (std::size_t i = level.size(); i-- > 0;)
    if (level[i][ms{x0}, ms{x1}].size() >= nx) return level[i];
  return level.front();
}

template <typename Y = double>
Signal<Y> column_peak(const Signal<Y>& lane, double x0, double x1, std::size_t nx,
                      std::size_t plane = wave_plane) {
  const Qtz&   src_x = lane.x_axis();
  const double rho   = algorithm::ratio<double>(nx, x1 - x0);
  const Qtz    qx{nx, rho, x0};
  Signal<Y>    peak = lane.blank(qx);
  const double xe   = src_x[src_x.n - 1];
  for (std::size_t i = 0; i < nx; ++i) {
    const ms lo{qx[i]};
    const ms hi{qx[i + 1]};
    if (!lane[lo, hi].empty())
      span_peak(lane, lo, hi, peak, i, plane);
    else {
      const std::size_t idx = src_x.clamp_index(std::min<double>(lo, xe));
      span_peak(lane, ms{src_x[idx]}, ms{src_x[idx + 1]}, peak, i, plane);
    }
  }
  return peak;
}

template <typename Y = double>
Signal<Y> view_wave(const vec<Signal<Y>>& level, double x0, double x1, std::size_t nx,
                    std::size_t plane = wave_plane) {
  const Signal<Y>& sample = level.front();
  if (sample[ms{x0}, ms{x1}].size() >= nx)
    return column_peak(level_for(level, x0, x1, nx), x0, x1, nx, plane);
  const Qtz&         qx   = sample.x_axis();
  const std::int64_t hi_n = qx.n;
  const std::int64_t from = std::max<std::int64_t>(0, qx.index(x0) - 1);
  const std::int64_t to   = std::min<std::int64_t>(hi_n, qx.index(x1) + 1);
  const std::size_t  f    = from;
  const std::size_t  t    = to;
  return sample[ms{qx[f]}, ms{qx[t]}];
}

inline vec<Level> waveform_pyramid(const Pcm& pcm, std::size_t yn) {
  const Level envelope = pcm.as<float>();
  vec<Level>  level    = waveform_level(envelope, 2);
  while (level.size() < yn) level.push_back(pair_peak(level.back(), 2));
  return level;
}
}
