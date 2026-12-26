#pragma once

#include "algorithm/axis_quantizer.h"
#include "algorithm/axis_signal.h"
#include "algorithm/axis_spectrum.h"
#include "algorithm/dsp_envelope.h"
#include "algorithm/math_quadratic.h"
#include "synth/dsp_filter.h"
#include "synth/gen_noise.h"

namespace qstorm::atom {
using ADSR     = algorithm::ADSR<ms, db>;
using Filter   = synth::Filter<>;
using Noise    = synth::Noise<>;
using Axis     = algorithm::spectral::axis::Band<>;
using Dim2     = algorithm::spectral::dim::Dim2<double>;
using FullAxis = algorithm::spectral::axis::Axis<double>;

using Shp2D = algorithm::Shape2D;

namespace field {
using Dim2     = algorithm::spectral::dim::Dim2<double>;
using Peak     = decltype(algorithm::spectral::field::Peak::field(Dim2{}));
using Centroid = decltype(algorithm::spectral::field::Centroid::field(Dim2{}));
using Spread   = decltype(algorithm::spectral::field::Spread::field(Dim2{}));
using Edge     = decltype(algorithm::spectral::field::Edge::field(Dim2{}, db{}));
using Tilt     = decltype(algorithm::spectral::field::Tilt::field(Dim2{}));
using Flatness = decltype(algorithm::spectral::field::Flatness::field(Dim2{}));
using Power    = decltype(algorithm::spectral::field::Power::field(Dim2{}));
using PowerDb  = decltype(algorithm::spectral::field::PowerDb::field(Dim2{}));
}

namespace movement {
using Knot  = algorithm::Quadratic<ms, db>::Knot;
using Cross = algorithm::Quadratic<ms, db, double>::Cross;

struct Weight {
  double mean = 1.0;
  double hi   = 0.0;
  double lo   = 0.0;
};

struct Contour {
  vec<ADSR>                    adsr;
  vec<algorithm::ADSR<ms, hz>> center;
  vec<algorithm::ADSR<ms, hz>> spread;
  vec<pt<>>                    ou;
};
}

struct Spectral {
  field::Peak     peak;
  field::Centroid centroid;
  field::Spread   spread;
  field::Edge     edge;
  field::Tilt     tilt;
  field::Flatness flatness;
};

struct BroadBand {
  Qtz                  qz;
  vec<Axis>            axis;
  vec<field::Centroid> centroid;
  vec<field::Spread>   spread;
  vec<field::Power>    power;
  vvec<>               spectrum;
  vec<Signal<>>        activation;
};

struct Atom {
  vvec<>             spectrum;
  vvec<>             activation;
  vec<Qtz>           octave;
  vvec<>             density;
  vec<opt<Spectral>> spectral;
  vec<opt<ADSR>>     adsr;
};
}
