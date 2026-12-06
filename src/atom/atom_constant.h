#pragma once
#include <variant>

#include "algorithm/axis_quantizer.h"
#include "algorithm/dsp_filter.h"
#include "algorithm/math_constant.h"
#include "algorithm/sim_drift.h"
#include "algorithm/sim_waveform.h"

namespace qstorm::atom {
using Distribution = algorithm::dist::Distribution;
using Filter       = algorithm::filter::Filter;
using RawI         = qtz::GridIter<const struct Raw>;

// Raw definition of an atom before being defined
// usually with/by the following structs in this file.
struct Raw {
  vec<> val;
  Qtz   axis;

  k::pt<> point(size_t i) const { return {axis[i], val[i]}; }
  size_t  size() const { return val.size(); }
  bool    empty() const { return val.empty(); }
  RawI    begin() const { return {this, 0}; }
  RawI    end() const { return {this, val.size()}; }
};

struct Spectral {
  k::pt<hz, db> peak;
  hz            center;
  double        spread;
  hz            low;
  hz            high;
  double        tilt;
  double        flatness;
  Filter        filter;
  struct Band {
    hz     center;
    double width;
    db     power;
  };
};

struct ADSR {
  using Level = algorithm::Quadratic<ms, db>::Cross;
  using Pitch = algorithm::Quadratic<ms, hz>::Cross;
  using Shape = algorithm::Quadratic<hz, db>::Cross;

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

  struct Contour {
    Bound               bound;
    opt<Spectral::Band> band;
    vec<Stage>          stage;
  };

  ms     x0;
  ms     peak;
  ms     sustain;
  ms     x1;
  db     y1;
  quad   attack;
  quad   decay;
  quad   release;
  double energy;
  ms     center;
};

struct Transient {
  double           prominence;
  double           ms;
  ADSR             adsr;
  Spectral         spectral;
  algorithm::Locus locus;
};

template <typename T>
struct Series {
  vec<T>           step;
  algorithm::Locus locus;
  algorithm::Drift drift;
};

struct Noise {
  algorithm::filter::PoleZero shape;
  opt<Distribution>           dist;
};

using Component = std::variant<Raw, Spectral, Spectral::Band, algorithm::Drift, ADSR, ADSR::Contour,
                               algorithm::Locus, Series<Spectral>, Series<algorithm::Drift>>;
}
