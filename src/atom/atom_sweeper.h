#pragma once

#include <array>
#include <cstddef>
#include <span>

#include "algorithm/axis_spectrum.h"
#include "algorithm/math_constant.h"
#include "atom/atom_constant.h"
#include "synth/dsp_filter.h"

namespace qstorm::atom {
namespace sweep {
inline constexpr double q_butterworth = 1.0 / k::sqrt2;
inline constexpr double q_oct3rd      = 1.0 / k::oct3rd;

inline constexpr std::array<double, 7>      q{0.5, q_butterworth, 1.0, 1.5, 2.0, 3.0, q_oct3rd};
inline constexpr std::array<double, 4>      res{0.0, 0.2, 0.4, 0.6};
inline constexpr std::array<double, 5>      fc_ratio{0.6, 0.8, 1.0, 1.25, 1.6};
inline constexpr std::array<double, 3>      smooth{0.0, 0.5, 1.0};
inline constexpr std::array<double, 3>      noise_ratio{1.0, 2.0, 4.0};
inline constexpr std::array<std::size_t, 3> bw_order{2, 4, 6};

namespace pole = synth::filter::pole;
inline constexpr std::array<synth::filter::Pass<2>, 2> pole_pass{
  pole::lp,
  pole::hp,
};

namespace svf = synth::filter::svf;
inline constexpr std::array<synth::filter::Pass<3>, 4> svf_pass{
  svf::lp,
  svf::hp,
  svf::band,
  svf::notch,
};

namespace biquad = synth::filter::biquad;
inline constexpr std::array<synth::filter::Pass<3>, 4> biquad_pass{
  biquad::lp,
  biquad::hp,
  biquad::band,
  biquad::notch,
};

namespace ladder = synth::filter::ladder;
inline constexpr std::array<synth::filter::Pass<5>, 11> ladder_pass{
  ladder::lp6,  ladder::lp12, ladder::lp18, ladder::lp24, ladder::hp6,   ladder::hp12,
  ladder::hp18, ladder::hp24, ladder::bp6,  ladder::bp12, ladder::notch,
};

}

template <std::size_t N, std::floating_point T = double> using Pass = synth::filter::Pass<N, T>;
struct SweepTable {
  std::span<const double>      q           = sweep::q;
  std::span<const double>      res         = sweep::res;
  std::span<const double>      fc_ratio    = sweep::fc_ratio;
  std::span<const double>      smooth      = sweep::smooth;
  std::span<const double>      noise_ratio = sweep::noise_ratio;
  std::span<const std::size_t> bw_order    = sweep::bw_order;
  std::span<const Pass<2>>     pole_pass   = sweep::pole_pass;
  std::span<const Pass<3>>     svf_pass    = sweep::svf_pass;
  std::span<const Pass<3>>     biquad_pass = sweep::biquad_pass;
  std::span<const Pass<5>>     ladder_pass = sweep::ladder_pass;
  double                       oct_step    = 3.0;
};

struct Sweeper {
  vec<Noise>       noise;
  vec<vec<Filter>> filter;
  vec<>            similarity;
  vec<>            rmse;
};

namespace filter {
Sweeper sweep_filters(const BroadBand& band, double rho, const SweepTable& table = {});
Sweeper
sweep_filters(std::span<const algorithm::Shape2D> target, double rho, const SweepTable& table = {});
}
}
