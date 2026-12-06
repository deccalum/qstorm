#pragma once

#include <cstddef>
#include <span>

#include "algorithm/axis_quantizer.h"
#include "algorithm/dsp_envelope.h"
#include "algorithm/math_solver.h"
#include "synth/noise_generator.h"
#include "synth/source.h"

namespace qstorm::synth {
struct Voice {
  noise::Generator generator;

  vec<algorithm::Quadratic<ms, db>::Cross> curve;

  double origin = 0.0;
  double limit  = 0.0;
  double gain   = 1.0;
  size_t nc     = 1;
  size_t cursor = 0;

  double x0() const { return origin; }
  bool   done(ms x) const { return x >= limit; }

  void prepare(double target_rho) {
    generator.prepare(target_rho);
    cursor = 0;
  }

  double sample(ms x) {
    if (x < origin || x > limit || curve.empty()) return 0.0;
    const double level = algorithm::cross_level(curve, x, cursor);
    return generator.next() * gain * db{level, db::log}[db::lin];
  }

  void amplitude_pos(ms x, std::span<double> dst) {
    const double s = sample(x);
    for (double& cell : dst) cell = s;
  }
};

static_assert(Source<Voice>);
}
