#pragma once

#include <optional>
#include <span>
#include <variant>

#include "algorithm/axis_quantizer.h"
#include "algorithm/dsp_filter.h"
#include "algorithm/dsp_stft.h"
#include "algorithm/sim_matrix.h"
#include "atom/atom_constant.h"
#include "atom/atom_thunder.h"

namespace qstorm::atom {
struct Domain {
  db            floor;
  k::pt<ms, db> peak;

  std::variant<thunder::Root> root;
};
using Factor = std::variant<thunder::Factor>;

struct Atom {
  std::optional<Domain> domain;
  vec<Component>        component;
  vec<Atom>             atom;
};

vec<Atom> extract_root_atom(const Spectrum<>& window, const Factor& factor);

namespace movement {
ADSR::Contour extract_adsr(const Spectrum<>& source, double variance, double energy,
                           std::optional<Spectral::Band> band = std::nullopt);
ADSR::Contour extract_adsr(const Raw& source, double variance, double energy,
                           std::optional<Spectral::Band> band = std::nullopt);
}

namespace spectral {
opt<Spectral>       extract_spectrum(const zvec<>& band);
Atom                extract_band(const algorithm::stft::Stft& cmn);
Atom                extract_band(const algorithm::stft::Stft& cmn, const matrix::Ard& ard);
vec<Spectral::Band> extract_band(const Spectral& source);
vec<Spectral::Band> extract_band(const Raw& source, double variance);
}

namespace matrix {
using namespace qstorm::matrix;
Spectrum<> activation_envelope(const zvec<>& band, const vec<>& spectrum, const vec<>& activation);
Atom       extract_component_atom(const zvec<>& band, const Matrix& W, const Matrix& H,
                                  const Relevance& relevance);
}

namespace noise {
using namespace algorithm::filter;
PoleZero
extract_component_filter(const vec<Qtz>& qz, const Qtz& sample, std::span<const double> spectrum);
}

}
