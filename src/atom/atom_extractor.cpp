#include "atom/atom_extractor.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <tuple>
#include <utility>
#include <variant>

#include "algorithm/dsp_envelope.h"
#include "algorithm/math_constant.h"
#include "algorithm/math_scalar.h"
#include "algorithm/math_solver.h"
#include "algorithm/sim_drift.h"

namespace qstorm::atom {

namespace {
double floor_db(double p, double y0) {
  return p > 0.0 ? std::max(db{p, db::pow}[db::log], y0) : y0;
}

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

ADSR reconstruct_adsr(const Raw& source, std::span<const std::size_t> breakpoint, double energy,
                      const Raw* pitch_source = nullptr) {
  if (source.size() < 2 || breakpoint.size() < 2) return {};

  const vec<algorithm::Quadratic<ms, db>::Knot> knot
    = algorithm::linked_knot<ms, db>(source, breakpoint);
  if (knot.size() < 2) return {};

  vec<algorithm::Quadratic<ms, hz>::Knot> pitch_knot;
  const bool                              with_pitch
    = pitch_source != nullptr && pitch_source->size() == source.size();
  if (with_pitch) pitch_knot = algorithm::linked_knot<ms, hz>(*pitch_source, breakpoint);

  vec<ADSR::Stage> stage;
  stage.reserve(knot.size() - 1);
  for (std::size_t k = 0; k + 1 < knot.size(); ++k) {
    const ADSR::Level level = algorithm::span_crosspoint<ms, db>(
      source, breakpoint[k], breakpoint[k + 1], knot[k], knot[k + 1]);
    opt<ADSR::Pitch> pitch;

    if (with_pitch && pitch_knot.size() == knot.size() && pitch_knot[k].y > 0.0
        && pitch_knot[k + 1].y > 0.0) {
      pitch = algorithm::span_crosspoint<ms, hz>(*pitch_source, breakpoint[k], breakpoint[k + 1],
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
  opt<ADSR> adsr;
  const opt level = algorithm::envelope_level(spc);
  if (level) {
    const k::pt<std::size_t, double> peak = algorithm::envelope_peak(spc);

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
  }

  return adsr;
}

}

WindowBatch extract_window(const Signal<>& signal, const Pcm& pcm_mono, const Factor& factor,
                           const algorithm::Transform& spec) {
  WindowBatch batch{};
  batch.window = extract_window_pos(signal, factor);
  batch.pcm.reserve(batch.window.size());
  batch.tf.reserve(batch.window.size());
  for (const Window& each : batch.window) {
    const double             x0   = each.adsr.bound.x0;
    const double             x1   = std::min<double>(each.adsr.bound.x1, pcm_mono.x1());
    const Pcm                clip = pcm_mono[ms{x0}, ms{x1}];
    const Signal<>           part = clip.as<double>();
    algorithm::TimeFrequency tf   = algorithm::forward(part, spec);
    const opt<double>        edge = algorithm::window_edge(tf);
    if (edge) batch.z1 = batch.z1 ? std::max(*batch.z1, *edge) : *edge;
    batch.pcm.push_back(clip);
    batch.tf.push_back(std::move(tf));
  }
  return batch;
}

namespace movement {
std::pair<ADSR, k::pt<>> extract_moving_adsr(const Raw& level, const Raw& centroid, double energy) {
  if (level.size() < 2)
    return {
      {},
      {0.0, 0.0}
    };

  const vec              delta      = algorithm::difference(level.val, std::identity{});
  const double           var        = std::max(0.5 * algorithm::variance(delta, std::identity{}, 0), k::eps);
  const Raw*             pitch      = centroid.size() == level.size() ? &centroid : nullptr;
  const vec<std::size_t> breakpoint = algorithm::bic_quadratic_breakpoints(level, var);
  ADSR                   adsr       = reconstruct_adsr(level, breakpoint, energy, pitch);

  vec         residual;
  std::size_t seg = 0;
  residual.reserve(level.size());
  for (auto [x, y] : level) residual.push_back(y - algorithm::cross_level(adsr.stage, x, seg));

  const k::pt<> ou = algorithm::residual_ou(residual, level.axis.step());
  return {std::move(adsr), ou};
}

std::pair<ADSR, k::pt<>> extract_moving_adsr(const algorithm::Shape3D& sp, double energy) {
  const Qtz&        qx  = sp.x_axis();
  const double      y0  = db{sp.y0(), db::pow}[db::log];
  const vec<double> pow = sp.power();
  const vec<double> ctr = sp.centroid();

  Raw level;
  level.axis = qx;
  level.val.resize(qx.n, y0);
  for (std::size_t i = 0; i < qx.n; ++i) level.val[i] = floor_db(pow[i], y0);

  Raw centroid{ctr, qx};
  return extract_moving_adsr(level, centroid, energy);
}
}

namespace matrix {
Signal<> activation_envelope(const algorithm::TimeFrequency& tf, const vec<>& spectrum,
                             const vec<>& activation) {
  const double top = *std::ranges::max_element(spectrum);
  Signal<>     envelope{algorithm::time_axis(tf), algorithm::bit_depth(tf), db::log, 1};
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
  vec<Atom>         atoms;
  atoms.reserve(nk);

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

    auto [oct, oct_val] = algorithm::oct_density(tf, spectrum.val);
    Raw density{std::move(oct_val), oct};

    const algorithm::Shape2D col   = algorithm::shape(tf, spectrum.val, top);
    const Signal<>           spc   = activation_envelope(tf, spectrum.val, activation.val);
    const opt<Spectral>      shape = spectral::extract_spectrum(col);
    const opt<ADSR>          adsr  = extract_adsr_threshold(spc, relevance.share[k]);

    atoms.push_back(Atom{
      .spectrum   = std::move(spectrum),
      .activation = std::move(activation),
      .density    = std::move(density),
      .spectral   = shape,
      .adsr       = adsr,
    });
  }

  return atoms;
}
}

namespace spectral {

namespace {
bool lower_band_center(const BandAtom& a, const BandAtom& b) {
  return a.band.center < b.band.center;
}
}

opt<Spectral> extract_spectrum(const algorithm::Shape2D& sp) {
  const opt<double> level = sp.level();
  opt<Spectral>     spectral;
  if (level) {
    const double  center = sp.centroid();
    const k::pt<> edge   = sp.edge(*level);
    const k::pt<> peak   = sp.peak();

    spectral = Spectral{
      .peak     = {hz{peak.x}, db{db{peak.y, db::pow}[db::log], db::log}},
      .center   = hz{center},
      .spread   = sp.spread(),
      .low      = hz{edge.x},
      .high     = hz{edge.y},
      .tilt     = sp.octave().tilt() - k::oct,
      .flatness = sp.flatness(),
    };
  }

  return spectral;
}

vec<BandAtom> extract_band(const algorithm::TimeFrequency& tf, double bands_per_octave) {
  const matrix::Matrix V      = matrix::power_matrix(tf);
  const std::size_t    nz     = V.row.n;
  const std::size_t    nx     = V.col.n;
  const Qtz            qz     = V.row;
  const Qtz            qx     = V.col;
  const double         y0_pow = algorithm::noise_floor(tf);
  const double         y0     = db{y0_pow, db::pow}[db::log];
  const vec            rw     = algorithm::row_weight(tf);

  const algorithm::SpectralShape frame = algorithm::power_shape(tf).xz0(0);
  vec                            freq(nz);
  vec<long long>                 group(nz);
  long long                      lo = std::numeric_limits<long long>::max();
  long long                      hi = std::numeric_limits<long long>::min();
  for (std::size_t r = 0; r < nz; ++r) {
    const double    z   = frame.z(r);
    const long long idx = std::llround(bands_per_octave * std::log2(z));
    freq[r]             = z;
    group[r]            = idx;
    lo                  = std::min(lo, idx);
    hi                  = std::max(hi, idx);
  }

  vec mean_row(nz);
  for (std::size_t r = 0; r < nz; ++r) {
    double s = 0.0;
    for (std::size_t t = 0; t < nx; ++t) s += V.cell[r * nx + t];
    mean_row[r] = s / nx;
  }

  const double  half_band = 0.5 / bands_per_octave;
  const double  nom_ratio = std::exp2(half_band) - std::exp2(-half_band);
  vec<BandAtom> extracted;
  for (long long m = lo; m <= hi; ++m) {
    vec<std::size_t> member;
    Raw              spectrum{vec<>(nz, 0.0), qz};
    double           w_sum      = 0.0;
    double           band_scale = 0.0;
    double           f_num      = 0.0;
    double           z_lo       = k::INF<>;
    double           z_hi       = 0.0;
    for (std::size_t r = 0; r < nz; ++r) {
      if (group[r] != m) continue;
      member.push_back(r);
      const double p  = mean_row[r];
      spectrum.val[r] = p;
      w_sum += p;
      const double tp = rw[r] * p;
      band_scale += tp;
      f_num += freq[r] * tp;
      z_lo = std::min(z_lo, freq[r]);
      z_hi = std::max(z_hi, freq[r]);
    }
    if (member.empty() || !(w_sum > y0_pow) || !(band_scale > 0.0)) continue;

    const double inv_scale = w_sum / band_scale;
    Raw          activation{vec<>(nx), qx};
    double       power_sum = 0.0;
    for (std::size_t t = 0; t < nx; ++t) {
      double tp = 0.0;
      for (std::size_t r : member) tp += rw[r] * V.cell[r * nx + t];
      const double p = tp * inv_scale;
      power_sum += p;
      activation.val[t] = floor_db(p, y0);
    }

    const double center   = f_num / band_scale;
    const double width    = std::max(z_hi - z_lo, center * nom_ratio);
    const double pow_mean = power_sum / nx;
    const double power_db = floor_db(pow_mean, y0);
    const Spectral::Band band(hz{center}, width, db{power_db, db::log});

    extracted.push_back(BandAtom{
      .band       = band,
      .spectrum   = std::move(spectrum),
      .activation = std::move(activation),
      .frequency  = {},
      .width      = {},
    });
  }

  std::ranges::sort(extracted, lower_band_center);
  return extracted;
}
}

}
