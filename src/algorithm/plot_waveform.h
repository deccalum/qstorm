#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <span>

#include "algorithm/axis_quantizer.h"
#include "algorithm/math_scalar.h"

namespace qstorm::algorithm {
inline constexpr size_t wave_plane = 3;

template <typename Y = double>
Spectrum<Y> sample_peak(const Spectrum<Y>& ch, size_t plane = wave_plane) {
  const size_t nc   = ch.n_ch();
  Spectrum<Y>  lane = ch.blank(ch.x_axis(), ch.scale(), ch.z_axis(), nc * plane, ch::plane);
  for (size_t c = 0; c < nc; ++c) {
    const std::span<const Y> src = ch.span(c);
    std::ranges::copy(src, lane.span(c * plane).begin());
    std::ranges::copy(src, lane.span(c * plane + 1).begin());
    if (plane < wave_plane) continue;
    const std::span<Y> mag = lane.span(c * plane + 2);
    for (size_t i = 0; i < src.size(); ++i) mag[i] = std::abs(src[i]);
  }
  return lane;
}

template <typename Y>
Y rms(std::span<const Y> level) {
  Y pwr = 0;
  for (Y each : level) pwr += each * each;
  return std::sqrt(pwr / static_cast<Y>(level.size()));
}

template <typename Y = double>
void span_peak(const Spectrum<Y>& lane, ms x0, ms x1, Spectrum<Y>& peak, size_t dst_i,
               size_t plane = wave_plane) {
  const Spectrum<Y> slice = lane[x0, x1];
  for (size_t c = 0; c < lane.n_ch(); c += plane) {
    peak.span(c)[dst_i]     = std::ranges::min(slice.span(c));
    peak.span(c + 1)[dst_i] = std::ranges::max(slice.span(c + 1));
    if (plane < wave_plane) continue;
    peak.span(c + 2)[dst_i] = rms<Y>(slice.span(c + 2));
  }
}

inline Qtz pair_axis(const Qtz& qx) { return {(qx.n + 1) / 2, qx.rho / 2.0, qx.pos}; }

template <typename Y = double>
Spectrum<Y> pair_peak(const Spectrum<Y>& lane, size_t plane = wave_plane) {
  const Qtz&  src_x = lane.x_axis();
  const Qtz   qx    = pair_axis(src_x);
  Spectrum<Y> peak  = lane.blank(qx);
  for (size_t i = 0; i < qx.n; ++i) {
    const ms lo{src_x[2 * i]};
    const ms hi{src_x[std::min(2 * i + 2, src_x.n)]};
    span_peak(lane, lo, hi, peak, i, plane);
  }
  return peak;
}

template <typename Y = double>
vec<Spectrum<Y>> waveform_level(const Spectrum<Y>& ch, size_t plane = wave_plane) {
  vec<Spectrum<Y>> level{sample_peak(ch, plane)};
  while (level.back().size() > 1) level.push_back(pair_peak(level.back(), plane));
  return level;
}

template <typename Y = double>
const Spectrum<Y>& level_for(const vec<Spectrum<Y>>& level, double x0, double x1, size_t nx) {
  for (size_t i = level.size(); i-- > 0;)
    if (level[i][ms{x0}, ms{x1}].size() >= nx) return level[i];
  return level.front();
}

template <typename Y = double>
Spectrum<Y>
column_peak(const Spectrum<Y>& lane, double x0, double x1, size_t nx, size_t plane = wave_plane) {
  const Qtz&   src_x = lane.x_axis();
  const double rho   = ratio<double>(nx, x1 - x0);
  const Qtz    qx{nx, rho, x0};
  Spectrum<Y>  peak = lane.blank(qx);
  const double xe   = src_x[src_x.n - 1];
  for (size_t i = 0; i < nx; ++i) {
    const ms lo{qx[i]};
    const ms hi{qx[i + 1]};
    if (!lane[lo, hi].empty())
      span_peak(lane, lo, hi, peak, i, plane);
    else {
      const size_t idx = src_x.clamp_index(std::min<double>(lo, xe));
      span_peak(lane, ms{src_x[idx]}, ms{src_x[idx + 1]}, peak, i, plane);
    }
  }
  return peak;
}

template <typename Y = double>
Spectrum<Y> view_wave(const vec<Spectrum<Y>>& level, double x0, double x1, size_t nx,
                      size_t plane = wave_plane) {
  const Spectrum<Y>& sample = level.front();
  if (sample[ms{x0}, ms{x1}].size() >= nx)
    return column_peak(level_for(level, x0, x1, nx), x0, x1, nx, plane);
  const Qtz&    qx   = sample.x_axis();
  const int64_t from = std::max<int64_t>(0, qx.index(x0) - 1);
  const int64_t to   = std::min<int64_t>(static_cast<int64_t>(qx.n), qx.index(x1) + 1);
  return sample[ms{qx[static_cast<size_t>(from)]}, ms{qx[static_cast<size_t>(to)]}];
}
}
