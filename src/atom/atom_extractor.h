#pragma once

#include <span>
#include <variant>

#include "algorithm/axis_quantizer.h"
#include "algorithm/axis_signal.h"
#include "algorithm/axis_spectrum.h"
#include "algorithm/dsp_transform.h"
#include "algorithm/sim_matrix.h"
#include "atom/atom_constant.h"
#include "atom/atom_ocean.h"
#include "atom/atom_thunder.h"

namespace qstorm::atom {
using Factor = std::variant<thunder::Factor, ocean::Factor>;
using Root   = std::variant<thunder::Root, ocean::Root>;

struct Window {
  vec<db>                       floor;
  vec<pt<ms, db>>               peak;
  vec<Root>                     root;
  vec<ADSR>                     adsr;
  vec<Pcm>                      pcm;
  vec<algorithm::TimeFrequency> tf;
  opt<>                         z1;
};

Window extract_window(const Signal<>& env_win, const Pcm& pcm_mono, const Factor& factor,
                      const algorithm::Transform& spec = {});

namespace movement {
struct BandSummary {
  field::Centroid centroid;
  field::Spread   spread;
  field::Power    power;
};

void        extract_moving_adsr(const algorithm::Shape3D& sp, Contour& contour);
void        extract_moving_adsr(const Signal<>& level, Contour& contour);
void        moving_bands(const algorithm::Shape3D& sp, Contour& contour,
                         std::span<const Weight> weight = {}, double bands_per_octave = 3.0);
BandSummary band_summary(const Contour& contour, std::size_t idx);
}

namespace spectral {
opt<Spectral> extract_spectrum(const algorithm::Shape2D& sp);
BroadBand     static_bands(const algorithm::Shape2D& sp, double bands_per_octave = 3.0);
BroadBand     static_bands(const algorithm::TimeFrequency& tf, double bands_per_octave = 3.0);
}

namespace matrix {
using namespace qstorm::matrix;

struct Factorization {
  Relevance relevance;
  vec<>     residual;
  Atom      atom;
};

struct Group {
  vvec<>           cosine;
  vvec<>           correlation;
  vvec<bool>       related;
  vec<std::size_t> spectrum;
  vec<std::size_t> event;
};

Signal<>      activation_envelope(const algorithm::TimeFrequency& tf, const vec<>& spectrum,
                                  const vec<>& activation);
Atom          extract_atom(const algorithm::TimeFrequency& tf, const Matrix& W, const Matrix& H);
Factorization atomize(const algorithm::TimeFrequency& tf, const Ard& factor);
Group         group_atom(const vvec<>& spectrum, const vvec<>& activation, const vvec<>& density);
vec<std::size_t> link_density(std::span<const Qtz> axis, const vvec<>& density);
}

}
