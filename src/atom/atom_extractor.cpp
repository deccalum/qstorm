#include "atom/atom_extractor.h"

#include <algorithm>
#include <array>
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
#include <vector>

#include "algorithm/axis_quantizer.h"
#include "algorithm/dsp_envelope.h"
#include "algorithm/dsp_spectrum.h"
#include "algorithm/dsp_stft.h"
#include "algorithm/math_constant.h"
#include "algorithm/math_scalar.h"
#include "algorithm/math_solver.h"
#include "algorithm/sim_matrix.h"
#include "atom/atom_constant.h"

namespace qstorm::atom {

namespace {
template <size_t I = 0>
vec<Atom> extract_root_atom_at(const Spectrum<>& window, const Factor& factor) {
  if constexpr (I + 1 < std::variant_size_v<Factor>) {
    if (factor.index() != I) return extract_root_atom_at<I + 1>(window, factor);
  }
  vec<ADSR> adsr;
  vec<Atom> atom;

  const vec<std::variant_alternative_t<I, decltype(Domain::root)>> domain_root
    = root(window, std::get<I>(factor), adsr);
  for (size_t j = 0; j < domain_root.size(); ++j) {
    const Domain domain{domain_root[j].floor, domain_root[j].peak, domain_root[j]};
    atom.push_back(Atom{domain, {adsr[j]}, {}});
  }
  return atom;
}

bool lower_merge_step(const quad::Merge& a, const quad::Merge& b, double zero_tol) {
  const bool a_zero = a.delta_sse <= zero_tol;
  const bool b_zero = b.delta_sse <= zero_tol;
  if (a_zero && b_zero) return a.bend < b.bend;
  if (a_zero != b_zero) return a_zero;
  return a.delta_sse < b.delta_sse;
}

template <std::ranges::random_access_range R>
quad::Merge
span_merge_step(R&& source, const vec<size_t>& breakpoint, const vec<quad::Error>& span, size_t k) {
  const auto   i  = std::ranges::begin(source);
  const size_t ia = breakpoint[k - 1];
  const size_t ib = breakpoint[k];
  const size_t ic = breakpoint[k + 1];

  const auto [xa, ya] = i[ia];
  const auto [xb, yb] = i[ib];
  const auto [xc, yc] = i[ic];

  const double ya_val = ya;
  const double yb_val = yb;
  const double yc_val = yc;

  const double dx      = xc - xa;
  const double u       = dx > 0.0 ? (xb - xa) / dx : 0.0;
  const double chord_y = ya_val + (yc_val - ya_val) * u;

  const quad::Error merged = algorithm::quadratic_error(source, ia, ic, ya_val, yc_val);

  const double split_sse = span[k - 1].sse + span[k].sse;
  const double delta_sse = std::max(0.0, merged.sse - split_sse);
  return {merged, delta_sse, std::abs(yb_val - chord_y)};
}

vec<size_t> initial_breakpoint(size_t n) {
  vec<size_t> breakpoint(n);
  for (size_t i = 0; i < n; ++i) breakpoint[i] = i;
  return breakpoint;
}

template <std::ranges::random_access_range R>
  requires std::ranges::sized_range<R>
vec<size_t> merge_breakpoint(R&& source, vec<size_t> breakpoint, double variance) {
  const size_t n = std::ranges::size(source);
  if (n < 2 || breakpoint.size() <= 2) return breakpoint;

  const auto       it = std::ranges::begin(source);
  const size_t     m  = breakpoint.size() - 1;
  vec<quad::Error> span(m);
  for (size_t k = 0; k < m; ++k) {
    const auto [xa, ya] = it[breakpoint[k]];
    const auto [xb, yb] = it[breakpoint[k + 1]];
    (void)xa;
    (void)xb;
    span[k] = algorithm::quadratic_error(source, breakpoint[k], breakpoint[k + 1], ya, yb);
  }

  vec<quad::Merge> step(breakpoint.size());
  for (size_t k = 1; k + 1 < breakpoint.size(); ++k)
    step[k] = span_merge_step(source, breakpoint, span, k);

  const double zero_tol = k::eps * std::max(variance, k::eps);
  while (breakpoint.size() > 2) {
    size_t target = 1;
    for (size_t k = 2; k + 1 < breakpoint.size(); ++k)
      if (lower_merge_step(step[k], step[target], zero_tol)) target = k;

    const double split_sse = span[target - 1].sse + span[target].sse;
    const bool   improves  = variance > 0.0
                             ? algorithm::bic_cost(step[target].merged.sse, variance, 1.0, n)
                                 <= algorithm::bic_cost(split_sse, variance, 4.0, n)
                             : step[target].delta_sse <= zero_tol;
    if (!improves) break;

    breakpoint.erase(breakpoint.begin() + target);
    span[target - 1] = step[target].merged;
    span.erase(span.begin() + target);
    step.erase(step.begin() + target);

    if (target > 1 && target < breakpoint.size())
      step[target - 1] = span_merge_step(source, breakpoint, span, target - 1);
    if (target + 1 < breakpoint.size())
      step[target] = span_merge_step(source, breakpoint, span, target);
  }

  return breakpoint;
}

template <std::ranges::random_access_range R>
  requires std::ranges::sized_range<R>
ADSR::Contour reconstruct_adsr(R&& source, std::span<const size_t> breakpoint, double energy,
                               std::optional<Spectral::Band> band) {
  if (std::ranges::size(source) < 2 || breakpoint.size() < 2) return {};

  const vec<algorithm::Quadratic<ms, db>::Knot> knot
    = algorithm::linked_knot<ms, db>(source, breakpoint);
  if (knot.size() < 2) return {};

  vec<ADSR::Stage> stage;
  stage.reserve(knot.size() - 1);
  for (size_t k = 0; k + 1 < knot.size(); ++k) {
    const ADSR::Level level = algorithm::span_crosspoint<ms, db>(
      source, breakpoint[k], breakpoint[k + 1], knot[k], knot[k + 1]);
    stage.push_back(ADSR::Stage{level, std::nullopt});
  }

  double peak_x = knot.front().x;
  double peak_y = -k::INF<>;
  vec<>  position;
  vec<>  power;
  double total_power = 0.0;
  position.reserve(std::ranges::size(source));
  power.reserve(std::ranges::size(source));
  for (auto&& [px, py] : source) {
    const double x = px;
    const double y = py;
    if (y > peak_y) {
      peak_y = y;
      peak_x = x;
    }
    const double p = db{y, db::log}[db::pow];
    position.push_back(x);
    power.push_back(p);
    total_power += p;
  }

  ms sustain = knot.back().x;
  for (size_t k = 1; k + 1 < knot.size(); ++k) {
    if (knot[k].x > peak_x) {
      sustain = knot[k].x;
      break;
    }
  }

  const double center = total_power > 0.0 ? algorithm::weighted_average(position, power)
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
  return ADSR::Contour{bound, band, std::move(stage)};
}

template <std::ranges::random_access_range R>
  requires std::ranges::sized_range<R>
ADSR::Contour
extract_adsr_range(R&& source, double variance, double energy, std::optional<Spectral::Band> band) {
  const vec<size_t> seed       = initial_breakpoint(std::ranges::size(source));
  const vec<size_t> breakpoint = merge_breakpoint(source, seed, variance);
  return reconstruct_adsr(source, breakpoint, energy, band);
}

opt<ADSR> extract_adsr_threshold(const Spectrum<>& spc, double energy) {
  std::optional<ADSR> adsr;
  const opt<>         level = algorithm::envelope_level(spc);
  if (level) {
    const k::pt<size_t, double> peak = algorithm::envelope_peak(spc);

    const double threshold = *level - peak.y;
    const ms     x_peak    = spc.x_axis()[peak.x];
    const double attack    = algorithm::attack_time(spc, threshold, 0.0);
    const double release   = algorithm::release_time(spc, threshold, 0.0);
    const double sustain   = algorithm::sustain_level(spc, threshold);
    const double decay     = algorithm::release_time(spc, sustain, 0.0);
    const ms     center    = algorithm::temporal_centroid(spc);

    const ms     x0        = x_peak - attack;
    const ms     x_sustain = x_peak + decay;
    const ms     x1        = x_peak + release;
    const double y_onset   = spc[x0];
    const double y_end     = spc[x1];
    const double y_sustain = peak.y + sustain;

    const std::array<quad, 3> curve
      = algorithm::bound_quadratic(spc, {x0, x_peak, x_sustain, x1}, {y_onset, peak.y, y_sustain});

    adsr = ADSR{
      .x0      = x0,
      .peak    = x_peak,
      .sustain = x_sustain,
      .x1      = x1,
      .y1      = {y_end, db::log},
      .attack  = curve[0],
      .decay   = curve[1],
      .release = curve[2],
      .energy  = energy,
      .center  = center,
    };
  }
  return adsr;
}
}

vec<Atom> extract_root_atom(const Spectrum<>& window, const Factor& factor) {
  return extract_root_atom_at(window, factor);
}

namespace movement {
ADSR::Contour extract_adsr(const Spectrum<>& source, double variance, double energy,
                           std::optional<Spectral::Band> band) {
  return extract_adsr_range(source, variance, energy, band);
}

ADSR::Contour extract_adsr(const Raw& source, double variance, double energy,
                           std::optional<Spectral::Band> band) {
  return extract_adsr_range(source, variance, energy, band);
}
}

namespace matrix {
Spectrum<> activation_envelope(const zvec<>& band, const vec<>& spectrum, const vec<>& activation) {
  const double top      = *std::ranges::max_element(spectrum);
  Spectrum<>   envelope = band.front().blank(band.front().x_axis(), db::log, Qtz::unit());
  size_t       i        = 0;
  for (auto [x, y] : envelope) {
    (void)x;
    y = db{activation[i++] * top, db::pow};
  }
  return envelope;
}

Atom extract_component_atom(const zvec<>& band, const Matrix& W, const Matrix& H,
                            const Relevance& relevance) {
  const size_t      row      = W.row.n;
  const size_t      ncomp    = W.col.n;
  const size_t      nx       = H.col.n;
  const Qtz         qx       = H.col;
  const Qtz         qz       = W.row;
  const Qtz         octave   = algorithm::octave_axis(band);
  const vec<Qtz>    bin_axis = algorithm::band_bin_axis(band);
  const vec<size_t> r0       = algorithm::band_row_offset(bin_axis);
  Atom              atom;

  for (size_t i = 0; i < ncomp; ++i) {
    Raw spectrum;
    spectrum.val.resize(row);
    for (size_t j = 0; j < row; ++j) spectrum.val[j] = W.cell[j * ncomp + i];
    spectrum.axis = qz;

    Raw activation;
    activation.val.resize(nx);
    for (size_t j = 0; j < nx; ++j) activation.val[j] = H.cell[i * nx + j];
    activation.axis  = qx;
    const double top = *std::ranges::max_element(activation.val);

    Raw density;
    density.val  = algorithm::octave_density(band, octave, spectrum.val);
    density.axis = octave;

    zvec<> col;
    for (size_t b = 0; b < band.size(); ++b) {
      const Qtz  frame{1, band[b].x_axis().rho, band[b].x_axis().pos};
      Spectrum<> col_band = band[b].blank(frame, db::log, band[b].z_axis());
      size_t     j        = r0[b];
      for (auto [z, y] : col_band.frame(0)) {
        (void)z;
        y = db{spectrum.val[j++] * top, db::pow};
      }
      col.push_back(col_band);
    }

    const Spectrum      spc   = activation_envelope(band, spectrum.val, activation.val);
    const opt<Spectral> shape = spectral::extract_spectrum(col);
    const opt<ADSR>     adsr  = extract_adsr_threshold(spc, relevance.share[i]);

    Atom component;
    component.component.push_back(std::move(spectrum));
    component.component.push_back(std::move(activation));
    component.component.push_back(std::move(density));
    if (shape) component.component.push_back(*shape);
    if (adsr) component.component.push_back(*adsr);
    atom.atom.push_back(std::move(component));
  }

  return atom;
}
}

namespace spectral {
namespace {
bool lower_band_center(const Atom& a, const Atom& b) {
  return std::get<Spectral::Band>(a.component.front()).center
       < std::get<Spectral::Band>(b.component.front()).center;
}
}

opt<Spectral> extract_spectrum(const zvec<>& band) {
  const opt<>   level = algorithm::spectral_level(band);
  opt<Spectral> spectral;
  if (level) {
    const double  center = algorithm::spectral_centroid(band);
    const k::pt<> edge   = algorithm::spectral_edge(band, *level);
    const k::pt<> peak   = algorithm::spectral_peak(band);

    spectral = Spectral{
      .peak     = {hz{peak.x}, db{peak.y, db::log}},
      .center   = hz{center},
      .spread   = algorithm::spectral_spread(band, center),
      .low      = hz{edge.x},
      .high     = hz{edge.y},
      .tilt     = algorithm::spectral_tilt(band),
      .flatness = algorithm::spectral_flatness(band),
      .filter   = algorithm::filter::PoleZero{},
    };
  }

  return spectral;
}

Atom extract_band(const algorithm::stft::Stft& cmn) {
  constexpr double bands_per_octave     = 3.0;
  constexpr double min_band_power_ratio = 1e-8;

  const vec<Qtz>    bin_axis = algorithm::band_bin_axis(cmn.band);
  const vec<size_t> r0       = algorithm::band_row_offset(bin_axis);
  const size_t      row      = r0.back();
  const Qtz&        qx       = cmn.band.front().x_axis();
  const size_t      nx       = qx.n;
  const double      y0       = cmn.band.front().y0();
  if (row == 0 || nx == 0) return {};

  vec<>    freq(row);
  vec<>    bin_scale(row);
  vec<int> group(row, 0);
  int      lo = std::numeric_limits<int>::max();
  int      hi = std::numeric_limits<int>::min();
  for (size_t b = 0; b < bin_axis.size(); ++b) {
    const double w = algorithm::stft::fft_size(cmn.sample, bin_axis[b]);
    for (size_t k = 0; k < bin_axis[b].n; ++k) {
      const size_t r = r0[b] + k;
      const double z = bin_axis[b][k];
      freq[r]        = z;
      bin_scale[r]   = 2.0 / w;
      const int idx  = z > 0.0 ? int(std::llround(bands_per_octave * std::log2(z))) : 0;
      group[r]       = idx;
      if (z > 0.0) {
        lo = std::min(lo, idx);
        hi = std::max(hi, idx);
      }
    }
  }
  if (lo > hi) return {};

  const matrix::Matrix V = matrix::power_matrix(cmn.band);
  vec<>                mean_row(row);
  double               total_time_power = 0.0;
  for (size_t r = 0; r < row; ++r) {
    double s = 0.0;
    for (size_t t = 0; t < nx; ++t) s += V.cell[r * nx + t];
    mean_row[r] = s / nx;
    total_time_power += bin_scale[r] * mean_row[r];
  }
  if (!(total_time_power > 0.0)) return {};

  const Qtz qz_row{row, 1.0, 0.0};
  Atom      extracted;
  for (int m = lo; m <= hi; ++m) {
    vec<size_t> member;
    Raw         spectrum{vec<>(row), qz_row};
    double      w_sum      = 0.0;
    double      band_scale = 0.0;
    double      f_num      = 0.0;
    double      z_lo       = k::INF<>;
    double      z_hi       = 0.0;
    for (size_t r = 0; r < row; ++r) {
      if (freq[r] <= 0.0 || group[r] != m) continue;
      member.push_back(r);
      const double p  = mean_row[r];
      spectrum.val[r] = p;
      w_sum += p;
      const double tp = bin_scale[r] * p;
      band_scale += tp;
      f_num += freq[r] * tp;
      z_lo = std::min(z_lo, freq[r]);
      z_hi = std::max(z_hi, freq[r]);
    }
    if (member.empty() || !(w_sum > 0.0) || !(band_scale > total_time_power * min_band_power_ratio))
      continue;

    const double inv_scale = w_sum / band_scale;
    Raw          activation{vec<>(nx), qx};
    double       power_sum = 0.0;
    for (size_t t = 0; t < nx; ++t) {
      double tp = 0.0;
      for (size_t r : member) tp += bin_scale[r] * V.cell[r * nx + t];
      const double p = tp * inv_scale;
      power_sum += p;
      const double lvl  = p > 0.0 ? double(db{p, db::pow}) : y0;
      activation.val[t] = std::max(lvl, y0);
    }

    const double center   = f_num / band_scale;
    const double width    = std::max(z_hi - z_lo, center * k::oct3rd);
    const double pow_mean = power_sum / nx;
    const double power_db = pow_mean > 0.0 ? std::max<double>(db{pow_mean, db::pow}, y0) : y0;

    const Spectral::Band band{
      hz{center},
      width,
      db{power_db, db::log},
    };

    Atom child;
    child.component.push_back(band);
    child.component.push_back(std::move(spectrum));
    child.component.push_back(std::move(activation));
    extracted.atom.push_back(std::move(child));
  }

  return extracted;
}

Atom extract_band(const algorithm::stft::Stft& cmn, const matrix::Ard& ard) {
  constexpr float ard_power_floor = 1e-15f;

  matrix::Matrix V  = matrix::power_matrix(cmn.band);
  const float floor = std::max(ard_power_floor, float(db{cmn.band.front().y0(), db::log}[db::pow]));
  for (float& cell : V.cell)
    if (cell < floor) cell = floor;
  auto [W, H]                   = matrix::init_factorization(V, ard);
  const vec<>             R_wht = algorithm::band_row_weight(cmn.band);
  const matrix::Relevance rel   = matrix::non_neg_matrix_factorization(V, W, H, ard, R_wht, {}, {});

  const size_t      row      = W.row.n;
  const size_t      ncomp    = W.col.n;
  const size_t      nx       = H.col.n;
  const vec<Qtz>    bin_axis = algorithm::band_bin_axis(cmn.band);
  const vec<size_t> r0       = algorithm::band_row_offset(bin_axis);
  const double      y0       = cmn.band.front().y0();

  Atom extracted;
  for (size_t i = 0; i < ncomp; ++i) {
    if (!rel.relevant[i]) continue;

    Raw spectrum;
    spectrum.val.resize(row);
    for (size_t j = 0; j < row; ++j) spectrum.val[j] = W.cell[j * ncomp + i];
    spectrum.axis = W.row;

    const double w_sum = algorithm::sum(spectrum.val);
    if (!(w_sum > 0.0)) continue;

    Raw activation;
    activation.val.resize(nx);
    activation.axis  = H.col;
    double power_sum = 0.0;
    for (size_t j = 0; j < nx; ++j) {
      const double p = w_sum * H.cell[i * nx + j];
      power_sum += p;
      const double lvl  = p > 0.0 ? double(db{p, db::pow}) : y0;
      activation.val[j] = std::max(lvl, y0);
    }

    const double pow_mean = power_sum / nx;
    const double h_mean   = pow_mean / w_sum;

    zvec<> col;
    for (size_t b = 0; b < cmn.band.size(); ++b) {
      const Qtz  frame{1, cmn.band[b].x_axis().rho, cmn.band[b].x_axis().pos};
      Spectrum<> col_band = cmn.band[b].blank(frame, db::log, cmn.band[b].z_axis());
      size_t     j        = r0[b];
      for (auto [z, y] : col_band.frame(0)) {
        (void)z;
        y = db{spectrum.val[j++] * h_mean, db::pow};
      }
      col.push_back(col_band);
    }

    const double center = algorithm::spectral_centroid(col);
    const opt<>  level  = algorithm::spectral_level(col);
    double       width  = 2.0 * algorithm::spectral_spread(col, center);
    if (level) {
      const k::pt<> edge = algorithm::spectral_edge(col, *level);
      if (edge.y > edge.x) width = edge.y - edge.x;
    }
    const double power_db = pow_mean > 0.0 ? std::max<double>(db{pow_mean, db::pow}, y0) : y0;
    const Spectral::Band band{
      hz{center},
      width,
      db{power_db, db::log},
    };

    Atom child;
    child.component.push_back(band);
    child.component.push_back(std::move(spectrum));
    child.component.push_back(std::move(activation));
    extracted.atom.push_back(std::move(child));
  }

  std::ranges::sort(extracted.atom, lower_band_center);
  return extracted;
}

vec<Spectral::Band> extract_band(const Spectral& source) {
  return {
    Spectral::Band{source.center, source.high - source.low, source.peak.y}
  };
}

vec<Spectral::Band> extract_band(const Raw& source, double variance) {
  const size_t n = source.size();
  if (n < 2) return {};

  const vec<size_t> seed       = initial_breakpoint(n);
  const vec<size_t> breakpoint = merge_breakpoint(source, seed, variance);
  const auto        it         = std::ranges::begin(source);

  vec<Spectral::Band> band;
  band.reserve(breakpoint.size() - 1);
  for (size_t k = 0; k + 1 < breakpoint.size(); ++k) {
    const size_t i0          = breakpoint[k];
    const size_t i1          = breakpoint[k + 1];
    const auto [z0, y_first] = it[i0];
    const auto [z1, y_last]  = it[i1];
    (void)y_first;
    (void)y_last;

    vec<>  freq;
    vec<>  power;
    double total_power = 0.0;
    double y_sum       = 0.0;
    for (size_t j = i0; j <= i1; ++j) {
      const auto [pz, py] = it[j];
      const double z      = pz;
      const double y      = py;
      const double p      = db{y, db::log}[db::pow];
      freq.push_back(z);
      power.push_back(p);
      total_power += p;
      y_sum += y;
    }
    const double count  = i1 - i0 + 1;
    const double center = total_power > 0.0 ? algorithm::weighted_average(freq, power)
                                            : std::midpoint<double>(z0, z1);
    const double lvl = total_power > 0.0 ? double(db{total_power / count, db::pow}) : y_sum / count;
    band.push_back(Spectral::Band{
      hz{center},
      z1 - z0, db{lvl, db::log}
    });
  }
  return band;
}
}

namespace noise {
PoleZero
extract_component_filter(const vec<Qtz>& qz, const Qtz& sample, std::span<const double> spectrum) {
  if (qz.empty() || spectrum.empty()) return PoleZero{};
  const vec<>  z = algorithm::row_frequency(qz);
  const size_t n = std::min(z.size(), spectrum.size());
  if (n < 2) return PoleZero{};

  const double rho_top = qz.back().rho;
  vec<>        weight;
  vec<>        density;
  weight.reserve(n);
  density.reserve(n);
  double peak = 0.0;
  size_t r    = 0;
  for (const Qtz& each : qz) {
    for (size_t k = 0; k < each.n && r < n; ++k, ++r) {
      const double w = rho_top / each.rho;
      const double d = spectrum[r] * each.rho;
      weight.push_back(w);
      density.push_back(d);
      peak = std::max(peak, d);
    }
  }
  if (!(peak > 0.0)) return PoleZero{};

  constexpr double filter_floor_ratio = 1e-6;
  constexpr size_t max_ar_order       = 32;
  constexpr double min_weight_sum     = 2.0;

  const double floor = peak * filter_floor_ratio;
  double       w_sum = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (density[i] < floor) density[i] = floor;
    w_sum += weight[i];
  }

  const size_t max_order = std::min<size_t>(n - 1, max_ar_order);
  const vec<>  z_used(z.begin(), z.begin() + n);
  const vvec<> pole_order = algorithm::pole_polynomial(
    algorithm::row_autocorr(z_used, density, weight, sample, max_order));
  if (pole_order.size() < 2) return PoleZero{};

  const double penalty    = std::log(std::max(w_sum, min_weight_sum));
  size_t       order      = 0;
  double       lowest_bic = k::INF<>;
  for (size_t p = 0; p < pole_order.size(); ++p) {
    vec<>  shape(n);
    double ratio_sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
      const double inv
        = 1.0 / std::max(polynomial_power(pole_order[p], z_used[i], sample), k::Tiny);
      shape[i] = inv;
      ratio_sum += weight[i] * (density[i] / inv);
    }
    const double gain = ratio_sum / w_sum;
    double       div  = 0.0;
    for (size_t i = 0; i < n; ++i)
      div += weight[i] * algorithm::itakura_saito(density[i], gain * shape[i]);
    const double bic = 2.0 * div + p * penalty;
    if (bic < lowest_bic) {
      lowest_bic = bic;
      order      = p;
    }
  }

  if (pole_order[order].size() < 2) return PoleZero{};
  return pole_zero(pole_order[order], {1.0}, sample);
}
}

}
