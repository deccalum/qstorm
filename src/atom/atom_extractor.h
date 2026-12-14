#pragma once

#include <tuple>
#include <variant>

#include "algorithm/axis_quantizer.h"
#include "algorithm/axis_signal.h"
#include "algorithm/axis_spectrum.h"
#include "algorithm/dsp_transform.h"
#include "algorithm/sim_matrix.h"
#include "atom/atom_constant.h"
#include "atom/atom_thunder.h"

namespace qstorm::atom {
struct Domain {
  db                          floor;
  k::pt<ms, db>               peak;
  std::variant<thunder::Root> root;
};

using Factor = std::variant<thunder::Factor>;

struct Window {
  Domain domain;
  ADSR   adsr;
};

struct WindowBatch {
  vec<Window>                  window;
  vec<Pcm>                     pcm;
  vec<algorithm::TimeFrequency> tf;
  opt<double>                  z1;
};

struct BandAtom {
  Spectral::Band band;
  Raw            spectrum;
  Raw            activation;
  Raw            frequency;
  Raw            width;
};

struct Atom {
  Raw           spectrum;
  Raw           activation;
  Raw           density;
  opt<Spectral> spectral;
  opt<ADSR>     adsr;
};

WindowBatch extract_window(const Signal<>& env_win, const Pcm& pcm_mono, const Factor& factor,
                           const algorithm::Transform& spec = {});

namespace movement {
std::pair<ADSR, k::pt<>>
extract_moving_adsr(const algorithm::Shape3D& sp, double energy);
std::pair<ADSR, k::pt<>> extract_moving_adsr(const Raw& level, const Raw& centroid, double energy);
}

namespace spectral {
opt<Spectral> extract_spectrum(const algorithm::Shape2D& sp);
vec<BandAtom> extract_band(const algorithm::TimeFrequency& tf, double bands_per_octave = 3.0);
}

namespace matrix {
using namespace qstorm::matrix;
Signal<>  activation_envelope(const algorithm::TimeFrequency& tf, const vec<>& spectrum,
                              const vec<>& activation);
vec<Atom> extract_atom(const algorithm::TimeFrequency& tf, const Matrix& W, const Matrix& H,
                       const Relevance& relevance);
}

}
