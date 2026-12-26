#pragma once

#include <span>
#include <vector>

#include "algorithm/axis_quantizer.h"
#include "algorithm/axis_signal.h"
#include "algorithm/dsp_envelope.h"
#include "algorithm/math_constant.h"
#include "algorithm/math_scalar.h"
#include "algorithm/sim_distribution.h"

namespace qstorm::algorithm {
struct Drift {
  vec<pt<>>    point;
  Distribution deviation;
  double       wander;
};

template <typename Y = double>
Drift drift(const Signal<Y>& spc, double smooth, double tolerance) {
  const vec<>  sm = moving_average(spc.span(), spc.x_axis().count(smooth));
  const double y0 = spc.y0();
  vec          deviation;
  std::size_t  idx = 0;
  for (auto [x, y] : spc) {
    (void)x;
    const double sm_y = sm[idx++];
    if (sm_y > y0 && y > y0) deviation.push_back(y - sm_y);
  }
  const vec                     deviation_sorted = sort(deviation);
  const std::span<const double> span{deviation_sorted};
  const vec<Distribution>       family = dist::estimate_all(span);
  const vec    fidelity = dist::fidelity_all(family, span, dist::Fidelity::kolmogorov_smirnov);
  const double wander   = lag_one_autocorr(deviation);
  const vec    x_vertex = macro_point(spc, smooth, tolerance);
  vec<pt<>>    drift;
  for (double x : x_vertex) drift.push_back(pt<>{x, spc[ms{x}]});

  return Drift{drift, family[argmax(fidelity)], wander};
}

inline pt<> residual_ou(std::span<const double> residual, double step) {
  if (residual.size() < 2) return {0.0, 0.0};
  const double var   = variance(residual, std::identity{}, 0);
  const double sigma = var > 0.0 ? std::sqrt(var) : 0.0;
  if (!(sigma > 0.0) || !(step > 0.0)) return {0.0, sigma};
  const double r1  = lag_one_autocorr(residual);
  const double tau = (r1 > k::eps && r1 < 1.0 - k::eps) ? (-step / std::log(r1)) : 0.0;
  return {tau, sigma};
}

template <typename Y = double>
opt<Distribution>
recurrence(const Signal<Y>& spc, double smooth, double deviation, double significance) {
  const vec         gap = spike_interval(spc, smooth, deviation);
  opt<Distribution> dist;
  if (gap.size() >= 2) {
    const vec                     gap_sorted = sort(gap);
    const std::span<const double> span{gap_sorted};
    const vec<Distribution>       family = dist::estimate_all(span);
    const vec fidelity     = dist::fidelity_all(family, span, dist::Fidelity::kolmogorov_smirnov);
    const std::size_t peak = argmax(fidelity);
    if (fidelity[peak] >= significance) dist = family[peak];
  }
  return dist;
}
}
