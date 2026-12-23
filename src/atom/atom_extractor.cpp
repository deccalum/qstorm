#include "atom/atom_extractor.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <optional>
#include <span>
#include <utility>
#include <variant>

#include "algorithm/dsp_envelope.h"
#include "algorithm/math_constant.h"
#include "algorithm/math_scalar.h"
#include "algorithm/math_solver.h"
#include "algorithm/sim_drift.h"

namespace qstorm::atom {
template <std::size_t I = 0>
vec<Window> extract_window_pos(const Signal<>& signal, const Factor& factor) {
  if constexpr (I + 1 < std::variant_size_v<Factor>) {
    if (factor.index() != I) return extract_window_pos<I + 1>(signal, factor);
  }
  vec<ADSR>   adsr;
  vec<Window> window;

  const vec<std::variant_alternative_t<I, decltype(Domain::root)>> domain_root
    = root(signal, std::get<I>(factor), adsr);
  for (std::size_t j = 0; j < domain_root.size(); ++j) {
    const Domain domain{domain_root[j].floor, domain_root[j].peak, domain_root[j]};
    window.push_back(Window{domain, adsr[j]});
  }

  return window;
}

WindowBatch extract_window(const Signal<>& signal, const Pcm& pcm_mono, const Factor& factor,
                           const algorithm::Transform& spec) {
  WindowBatch batch{};
  batch.window = extract_window_pos(signal, factor);
  batch.pcm.reserve(batch.window.size());
  batch.tf.reserve(batch.window.size());
  for (const Window& each : batch.window) {
    const double             x0      = each.adsr.bound.x0;
    const double             x1      = std::min<double>(each.adsr.bound.x1, pcm_mono.x1());
    const Pcm                clip    = pcm_mono[ms{x0}, ms{x1}];
    const Signal             part    = clip.as<double>();
    algorithm::TimeFrequency tf      = algorithm::forward(part, spec);
    const opt                support = algorithm::power_shape(tf).peak_hold().support();
    if (support) batch.z1 = batch.z1 ? std::max(*batch.z1, support->y) : support->y;
    batch.pcm.push_back(clip);
    batch.tf.push_back(std::move(tf));
  }

  return batch;
}

namespace movement {
ADSR reconstruct_adsr(const Raw& source, std::span<const std::size_t> breakpt, double energy,
                      const Raw* pitch_source = nullptr) {
  if (source.size() < 2 || breakpt.size() < 2) return {};

  const vec<algorithm::Quadratic<ms, db>::Knot> knot
    = algorithm::linked_knot<ms, db>(source, breakpt);
  if (knot.size() < 2) return {};

  vec<algorithm::Quadratic<ms, hz>::Knot> pitch_knot;
  const bool with_pitch = pitch_source != nullptr && pitch_source->size() == source.size();
  if (with_pitch) pitch_knot = algorithm::linked_knot<ms, hz>(*pitch_source, breakpt);

  vec<ADSR::Stage> stage;
  stage.reserve(knot.size() - 1);
  for (std::size_t k = 0; k + 1 < knot.size(); ++k) {
    const ADSR::Level level = algorithm::span_crosspoint<ms, db>(source, breakpt[k], breakpt[k + 1],
                                                                 knot[k], knot[k + 1]);
    opt<ADSR::Pitch>  pitch;

    if (with_pitch && pitch_knot.size() == knot.size() && pitch_knot[k].y > 0.0
        && pitch_knot[k + 1].y > 0.0) {
      pitch = algorithm::span_crosspoint<ms, hz>(*pitch_source, breakpt[k], breakpt[k + 1],
                                                 pitch_knot[k], pitch_knot[k + 1]);
    }

    stage.push_back(ADSR::Stage{level, pitch});
  }

  double peak_x = knot.front().x;
  double peak_y = -k::INF<>;
  vec    pos;
  vec    pow;
  double tot_pow = 0.0;
  pos.reserve(source.size());
  pow.reserve(source.size());
  for (auto&& [px, py] : source) {
    const double x = px;
    const double y = py;

    if (y > peak_y) {
      peak_y = y;
      peak_x = x;
    }

    const double p = db{y, db::log}[db::pow];
    pos.push_back(x);
    pow.push_back(p);
    tot_pow += p;
  }

  ms sustain = knot.back().x;
  for (std::size_t k = 1; k + 1 < knot.size(); ++k) {
    if (knot[k].x > peak_x) {
      sustain = knot[k].x;
      break;
    }
  }

  const double center = tot_pow > 0.0 ? algorithm::weighted_average(pos, pow)
                                      : std::midpoint<double>(knot.front().x, knot.back().x);

  const ADSR::Bound bound{
    .x0      = knot.front().x,
    .peak    = ms{peak_x},
    .sustain = sustain,
    .x1      = knot.back().x,
    .y1      = knot.back().y,
    .energy  = energy,
    .center  = ms{center},
  };

  return ADSR{bound, std::move(stage)};
}

opt<ADSR> extract_adsr_threshold(const Signal<>& spc, double energy) {
  opt<ADSR>                        adsr;
  const opt                        level = algorithm::envelope_level(spc);
  const k::pt<std::size_t, double> peak  = algorithm::envelope_peak(spc);

  const double threshold = *level - peak.y;
  const ms     x_peak{spc.x_axis()[peak.x]};
  const double attack  = algorithm::attack_time(spc, threshold, 0.0);
  const double release = algorithm::release_time(spc, threshold, 0.0);
  const double sustain = algorithm::sustain_level(spc, threshold);
  const double decay   = algorithm::release_time(spc, sustain, 0.0);
  const ms     center{algorithm::temporal_centroid(spc)};
  const ms     x0{x_peak - attack};
  const ms     x_sustain{x_peak + decay};
  const ms     x1{x_peak + release};
  const double y_end = spc[x1];

  const ADSR::Bound bound{
    .x0      = x0,
    .peak    = x_peak,
    .sustain = x_sustain,
    .x1      = x1,
    .y1      = db{y_end, db::log},
    .energy  = energy,
    .center  = center,
  };

  adsr = ADSR{bound, {}};
  return adsr;
}

std::pair<ADSR, k::pt<>> extract_moving_adsr(const Raw& level, const Raw& centroid, double energy) {
  const vec    delta = algorithm::difference(level.val, std::identity{});
  const double var   = std::max(0.5 * algorithm::variance(delta, std::identity{}, 0), k::eps);
  const Raw*   pitch = centroid.size() == level.size() ? &centroid : nullptr;
  const vec<std::size_t> breakpt = algorithm::bic_quadratic_breakpoints(level, var);
  ADSR                   adsr    = reconstruct_adsr(level, breakpt, energy, pitch);

  vec         residual;
  std::size_t seg = 0;
  residual.reserve(level.size());
  for (auto [x, y] : level) residual.push_back(y - algorithm::cross_level(adsr.stage, x, seg));

  const k::pt ou = algorithm::residual_ou(residual, level.axis.step());
  return {std::move(adsr), ou};
}

std::pair<ADSR, k::pt<>> extract_moving_adsr(const algorithm::Shape3D& sp, double energy) {
  const Qtz& qx = sp.x_axis();
  Raw        level{sp.power_db(), qx};
  Raw        centroid{sp.centroid(), qx};
  return extract_moving_adsr(level, centroid, energy);
}
}

namespace matrix {
Signal<> activation_envelope(const algorithm::TimeFrequency& tf, const vec<>& spectrum,
                             const vec<>& activation) {
  const double top = *std::ranges::max_element(spectrum);
  Signal       envelope{algorithm::time_axis(tf), algorithm::bit_depth(tf), db::log, 1};
  std::size_t  i = 0;

  for (auto [x, y] : envelope) {
    (void)x;
    y = db{activation[i++] * top, db::pow};
  }

  return envelope;
}

vec<Atom> extract_atom(const algorithm::TimeFrequency& tf, const Matrix& W, const Matrix& H,
                       const Relevance& relevance) {
  const std::size_t nz = W.row.n;
  const std::size_t nk = W.col.n;
  const std::size_t nx = H.col.n;
  const Qtz         qx = H.col;
  const Qtz         qz = W.row;
  vec<Atom>         atom;
  atom.reserve(nk);

  for (std::size_t k = 0; k < nk; ++k) {
    Raw spectrum;
    spectrum.val.resize(nz);
    for (std::size_t f = 0; f < nz; ++f) spectrum.val[f] = W.cell[f * nk + k];
    spectrum.axis = qz;

    Raw activation;
    activation.val.resize(nx);
    for (std::size_t t = 0; t < nx; ++t) activation.val[t] = H.cell[k * nx + t];
    activation.axis  = qx;
    const double top = *std::ranges::max_element(activation.val);

    const algorithm::Shape2D col = algorithm::shape(tf, spectrum.val, top);
    auto [oct, oct_val]          = col.oct_density();
    Raw density{std::move(oct_val), oct};

    const Signal        spc   = activation_envelope(tf, spectrum.val, activation.val);
    const opt<Spectral> shape = spectral::extract_spectrum(col);
    const opt<ADSR>     adsr  = movement::extract_adsr_threshold(spc, relevance.share[k]);

    atom.push_back(Atom{
      .spectrum   = std::move(spectrum),
      .activation = std::move(activation),
      .density    = std::move(density),
      .spectral   = shape,
      .adsr       = adsr,
    });
  }

  return atom;
}
}

namespace spectral {
Spectral extract_spectrum(const algorithm::Shape2D& sp) {
  Spectral     spectral;
  const opt    level  = sp.level();
  const double center = sp.centroid();
  const k::pt  edge   = sp.edge(*level);
  const k::pt  peak   = sp.peak();

  spectral = Spectral{
    .peak     = {hz(peak.x), peak.y},
    .center   = hz{center},
    .spread   = sp.spread(),
    .lo       = hz{edge.x},
    .hi       = hz{edge.y},
    .tilt     = sp.tilt(),
    .flatness = sp.flatness(),
  };

  return spectral;
}

vec<BandAtom> extract_band(const algorithm::TimeFrequency& tf, double bands_per_octave) {
  const algorithm::Shape3D sp     = algorithm::power_shape(tf);
  const algorithm::Shape2D avg    = sp.mean();
  const std::size_t        nz     = sp.nz();
  const Qtz&               qx     = sp.x_axis();
  const Qtz                qz     = algorithm::freq_axis(tf);
  const double             y0_pow = sp.y0()[db::pow];
  const long long          lo     = std::llround(bands_per_octave * std::log2(avg.z(0)));
  const long long          hi     = std::llround(bands_per_octave * std::log2(avg.z(nz - 1)));
  const double             hf     = 0.5 / bands_per_octave;
  const double             nom    = std::exp2(hf) - std::exp2(-hf);

  vec<BandAtom> extracted;
  for (long long m = lo; m <= hi; ++m) {
    const double             z0 = m == lo ? 0.0 : std::exp2((m - 0.5) / bands_per_octave);
    const double             z1 = m == hi ? k::INF<> : std::exp2((m + 0.5) / bands_per_octave);
    const algorithm::Shape3D b  = sp.band(z0, z1);
    if (b.nz() == 0) continue;

    const algorithm::Shape2D b_avg = avg.band(z0, z1);
    if (!(b_avg.power()[db::pow] > y0_pow)) continue;

    Raw               spectrum{vec(nz, 0.0), qz};
    const std::size_t r0 = b.d.z0 - sp.d.z0;
    const std::size_t r1 = b.d.z1 - sp.d.z0;
    for (std::size_t r = r0; r < r1; ++r) spectrum.val[r] = avg.bin_power(r);

    const double         center = b_avg.centroid();
    const double         span   = b_avg.z(b_avg.nz() - 1) - b_avg.z(0);
    const double         width  = std::max(span, center * nom);
    const Spectral::Band band(hz{center}, width, db{b_avg.power_db(), db::log});

    extracted.push_back(BandAtom{
      .band       = band,
      .spectrum   = std::move(spectrum),
      .activation = Raw{b.power_db(), qx},
      .frequency  = Raw{b.centroid(), qx},
      .width      = Raw{  b.spread(), qx},
    });
  }

  return extracted;
}
}

}
