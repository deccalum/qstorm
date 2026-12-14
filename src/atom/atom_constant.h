#pragma once

#include "algorithm/axis_quantizer.h"
#include "algorithm/dsp_envelope.h"
#include "algorithm/math_constant.h"
#include "synth/dsp_filter.h"

namespace qstorm::atom {
using ADSR   = algorithm::ADSR;
using Filter = synth::Filter<>;
using RawI   = qtz::GridIter<const struct Raw>;

// Raw definition of an atom before being defined
// usually with/by the following structs in this file.
struct Raw {
  vec<> val;
  Qtz   axis;

  k::pt<>     point(std::size_t i) const { return {axis[i], val[i]}; }
  std::size_t size() const { return val.size(); }
  bool        empty() const { return val.empty(); }
  RawI        begin() const { return {this, 0}; }
  RawI        end() const { return {this, val.size()}; }
};

struct Spectral {
  k::pt<hz, db> peak;
  hz            center;
  double        spread;
  hz            low;
  hz            high;
  double        tilt;
  double        flatness;
  struct Band {
    hz     center;
    double width;
    db     power;
  };
};
}
