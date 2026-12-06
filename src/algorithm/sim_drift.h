#pragma once

#include <optional>
#include <span>
#include <vector>

#include "algorithm/axis_quantizer.h"
#include "algorithm/dsp_envelope.h"
#include "algorithm/dsp_window.h"
#include "algorithm/math_constant.h"
#include "algorithm/math_scalar.h"
#include "algorithm/sim_distribution.h"

namespace qstorm::algorithm {
struct Drift {
  vec<k::pt<>>       point;
  dist::Distribution deviation;
  double             wander;
};

template <typename Y = double>
Drift drift(const Spectrum<Y>& spc, double smooth, double tolerance) {
  const Spectrum<Y> sm = moving_average(spc, smooth);
  const double      y0 = spc.y0();
  vec               deviation;
  for (auto [x, y] : spc) {
    const double sm_y = sm[x];
    if (sm_y > y0 && y > y0) deviation.push_back(y - sm_y);
  }
  const vec                     deviation_sorted = sort(deviation);
  const std::span<const double> span{deviation_sorted};
  const vec<dist::Distribution> family = dist::estimate_all(span);
  const vec<>  fidelity = dist::fidelity_all(family, span, dist::Fidelity::kolmogorov_smirnov);
  const double wander   = lag_one_autocorr(deviation);
  const vec<>  x_vertex = macro_point(spc, smooth, tolerance);
  vec<k::pt<>> pt;
  for (double x : x_vertex) pt.push_back(k::pt<>{x, spc[ms{x}]});

  return Drift{pt, family[argmax(fidelity)], wander};
}

template <typename Y = double>
std::optional<dist::Distribution>
recurrence(const Spectrum<Y>& spc, double smooth, double deviation, double significance) {
  const vec                         gap = spike_interval(spc, smooth, deviation);
  std::optional<dist::Distribution> distribution;
  if (gap.size() >= 2) {
    const vec                     gap_sorted = sort(gap);
    const std::span<const double> span{gap_sorted};
    const vec<dist::Distribution> family = dist::estimate_all(span);
    const vec    fidelity = dist::fidelity_all(family, span, dist::Fidelity::kolmogorov_smirnov);
    const size_t peak     = argmax(fidelity);
    if (fidelity[peak] >= significance) distribution = family[peak];
  }
  return distribution;
}
}
