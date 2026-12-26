#include "atom/atom_extractor.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <tuple>
#include <utility>
#include <variant>

#include "algorithm/axis_signal.h"
#include "algorithm/dsp_envelope.h"
#include "algorithm/math_constant.h"
#include "algorithm/math_quadratic.h"
#include "algorithm/math_scalar.h"
#include "algorithm/sim_drift.h"
#include "atom/atom_constant.h"

namespace qstorm::atom {
namespace {
template <typename R>
void window_domain(const vec<R>& domain, Window& window) {
  const std::size_t n = domain.size();
  window.floor.reserve(n);
  window.peak.reserve(n);
  window.root.reserve(n);
  for (const R& each : domain) {
    window.floor.push_back(each.floor);
    window.peak.push_back(each.peak);
    window.root.emplace_back(each);
  }
}
}

void extract_window_pos(const Signal<>& signal, const Factor& factor, Window& window) {
  if (const thunder::Factor* f = std::get_if<thunder::Factor>(&factor)) {
    const vec<thunder::Root> thunder = thunder::root(signal, *f, window.adsr);
    window_domain(thunder, window);
  }
  else if (const ocean::Factor* f = std::get_if<ocean::Factor>(&factor)) {
    const vec<ocean::Root> ocean = ocean::root(signal, *f, window.adsr);
    window_domain(ocean, window);
  }
}

Window extract_window(const Signal<>& signal, const Pcm& pcm_mono, const Factor& factor,
                      const algorithm::Transform& transform) {
  Window window{};
  extract_window_pos(signal, factor, window);
  const std::size_t n       = window.adsr.size();
  const ms          pcm_end = pcm_mono.x1();
  window.pcm.resize(n);
  window.tf.resize(n);
  for (std::size_t k = 0; k < n; ++k) {
    const ADSR::Bound& bound         = window.adsr[k].bound;
    const ms           x1            = std::min(bound.x1, pcm_end);
    window.pcm[k]                    = pcm_mono[bound.x0, x1];
    const Signal wave                = window.pcm[k].as<double>();
    window.tf[k]                     = algorithm::forward(wave, transform);
    const algorithm::Shape3D shape   = algorithm::power_shape(window.tf[k]);
    const algorithm::Shape2D held    = shape.peak_hold();
    const opt<pt<>>          support = held.support();
    if (support) window.z1 = window.z1 ? std::max(*window.z1, support->y) : support->y;
  }

  return window;
}

namespace movement {
void extract_moving_adsr(const Signal<>& level, Contour& contour) {
  const std::size_t             n       = level.size();
  const double                  step    = level.step();
  const std::span<const double> y       = level.span();
  const double                  noise   = algorithm::noise_variance(y);
  const vec<std::size_t>        breakpt = algorithm::bic_quadratic_breakpoints(level, noise);
  const ADSR                    adsr    = algorithm::adsr_from_knots(level, breakpt);

  vec         resid(n);
  std::size_t seg = 0;
  std::size_t i   = 0;
  for (auto [x, yi] : level) resid[i++] = yi - algorithm::cross_level(adsr, x, seg);
  const pt<> ou = algorithm::residual_ou(resid, step);

  contour.adsr.push_back(adsr);
  contour.ou.push_back(ou);
}

void extract_moving_adsr(const algorithm::Shape3D& sp, Contour& contour) {
  const Qtz&         qx   = sp.x_axis();
  const std::int32_t bits = std::llround(-sp.y0()[db::log] / k::DbPerBit);
  const Signal       level{sp.power_db(), qx, bits, db::log};
  extract_moving_adsr(level, contour);
}

void moving_bands(const algorithm::Shape3D& sp, Contour& contour, std::span<const Weight> weight,
                  double band_per_oct) {
  (void)weight;
  const std::size_t  nx       = sp.nx();
  const Qtz&         qx       = sp.x_axis();
  const db           y0       = sp.y0();
  const double       floor_db = y0[db::log];
  const double       floor_pw = y0[db::pow];
  const std::int32_t bits     = std::llround(-floor_db / k::DbPerBit);

  const algorithm::Shape2D ref  = sp.xz0(0);
  const std::size_t        nz   = ref.nz();
  const vec<pt<>>          edge = Axis::log_grid(ref.z(0), ref.z(nz - 1), band_per_oct);

  vec<pt<>> active_edge;
  active_edge.reserve(edge.size());
  for (const pt<>& e : edge)
    if (ref.band(e.x, e.y).nz() > 0) active_edge.push_back(e);

  for (const pt<>& e : active_edge) {
    vec             y_raw(nx);
    vec             z_val(nx);
    vec             s_val(nx);
    vec<bool>       valid(nx, false);
    vec<pt<ms, hz>> z_pts(nx);
    vec<pt<ms, hz>> s_pts(nx);

    for (std::size_t t = 0; t < nx; ++t) {
      const algorithm::Shape2D sub = sp.xz0(t).band(e.x, e.y);
      const field::Power       pow = sub.power();
      y_raw[t]                     = std::max(pow[db::log], floor_db);
      if (pow[db::pow] > floor_pw) {
        z_val[t] = sub.centroid();
        s_val[t] = sub.spread();
        valid[t] = true;
      }
    }

    const algorithm::Shape2D ref_sub = ref.band(e.x, e.y);
    const double             mid_z   = 0.5 * (ref_sub.z(0) + ref_sub.z(ref_sub.nz() - 1));
    std::size_t              first_v = 0;
    while (first_v < nx && !valid[first_v]) ++first_v;
    double last_z = first_v < nx ? z_val[first_v] : mid_z;
    double last_s = first_v < nx ? s_val[first_v] : 0.0;

    for (std::size_t t = 0; t < nx; ++t) {
      if (valid[t]) {
        last_z = z_val[t];
        last_s = s_val[t];
      }
      else {
        z_val[t] = last_z;
        s_val[t] = last_s;
      }

      const ms x = ms{qx[t]};
      z_pts[t]   = {x, hz{z_val[t]}};
      s_pts[t]   = {x, hz{s_val[t]}};
    }

    const Signal level{std::move(y_raw), qx, bits, db::log};
    extract_moving_adsr(level, contour);

    const double                  z_noise = algorithm::noise_variance(z_val);
    const vec<std::size_t>        z_bp    = algorithm::bic_quadratic_breakpoints(z_pts, z_noise);
    const algorithm::ADSR<ms, hz> z_adsr  = algorithm::adsr_from_knots<ms, hz>(z_pts, z_bp);
    contour.center.push_back(z_adsr);

    const double                  s_noise = algorithm::noise_variance(s_val);
    const vec<std::size_t>        s_bp    = algorithm::bic_quadratic_breakpoints(s_pts, s_noise);
    const algorithm::ADSR<ms, hz> s_adsr  = algorithm::adsr_from_knots<ms, hz>(s_pts, s_bp);
    contour.spread.push_back(s_adsr);
  }
}

BandSummary band_summary(const Contour& contour, std::size_t idx) {
  std::size_t  zi = 0;
  std::size_t  si = 0;
  const ms     tc = contour.adsr[idx].bound.center;
  const double zc = algorithm::cross_level(contour.center[idx], tc, zi);
  const double sc = algorithm::cross_level(contour.spread[idx], tc, si);
  const db     yp = contour.adsr[idx].bound.peak.y;
  return {zc, sc, yp};
}

void decimate_filter_parameters();
void decimate_bands();
void decimate_adsr_stages() {
  /*
    a stage continuiing to decline/ascend from prevoius point could become one
    stage by merge.
    extracting neglible bands or merging present ones might work, might also need
    A/B audible testing in studio/.

  Decimation:
    - Percentage Decimation: adsr stages rated by significance 0..1. The output is
      rendered and audible at any percent or decimated to a clear A-D-S-R stage.
    - Weighted: A band or a selection of bands selected as (in)significance 0..1.
      Weight also applicable on the time axis.
  */
}
}

namespace matrix {
Signal<> activation_envelope(const algorithm::TimeFrequency& tf, const vec<>& spectrum,
                             const vec<>& activation) {
  const double       top  = *std::ranges::max_element(spectrum);
  const Qtz          qx   = algorithm::time_axis(tf);
  const std::int32_t bits = algorithm::bit_depth(tf);
  Signal             env{qx, bits, db::log, 1};
  std::size_t        i = 0;

  for (auto [x, y] : env) {
    (void)x;
    y = db{activation[i++] * top, db::pow};
  }

  return env;
}

Atom extract_atom(const algorithm::TimeFrequency& tf, const Matrix& W, const Matrix& H) {
  const std::size_t n  = W.col.n;
  const std::size_t nf = W.row.n;
  const std::size_t nt = H.col.n;
  const vec         spectrum(nf);
  const vec         activation(nt);

  Atom atom{};
  atom.spectrum.resize(n, spectrum);
  atom.activation.resize(n, activation);
  atom.octave.resize(n);
  atom.density.resize(n);
  atom.spectral.resize(n);
  atom.adsr.resize(n);

  for (std::size_t k = 0; k < n; ++k) {
    for (std::size_t f = 0; f < nf; ++f) atom.spectrum[k][f] = W.cell[f * n + k];
    for (std::size_t t = 0; t < nt; ++t) atom.activation[k][t] = H.cell[k * nt + t];
    const double top = *std::ranges::max_element(atom.activation[k]);
    const Shp2D  col = algorithm::shape(tf, atom.spectrum[k], top);
    const Signal env = activation_envelope(tf, atom.spectrum[k], atom.activation[k]);
    std::tie(atom.octave[k], atom.density[k]) = col.oct_density();
    atom.spectral[k]                          = spectral::extract_spectrum(col);
    atom.adsr[k]                              = algorithm::adsr_threshold(env);
  }

  return atom;
}

Factorization atomize(const algorithm::TimeFrequency& tf, const Ard& factor) {
  const Matrix V        = floored_power_matrix(tf);
  auto [W, H]           = init_factorization(V, factor);
  const vec       rw    = algorithm::row_weight(tf);
  const double    ce    = algorithm::effective_cells(tf);
  const Relevance rel   = non_neg_matrix_factorization(V, W, H, factor, rw, ce);
  const vec       resid = algorithm::band_residual(tf, rel.residual);
  const Atom      atom  = extract_atom(tf, W, H);
  return {rel, resid, atom};
}

Group group_atom(const vvec<>& spectrum, const vvec<>& activation, const vvec<>& density) {
  const vvec             pair_cos     = cos_matrix(spectrum);
  const vvec             pair_corr    = corr_matrix(activation);
  const vvec<bool>       pair_rel     = shift_related(activation);
  const vec<std::size_t> spectrum_set = complete_linkage(pair_cos, overlap_related(density));
  const vec<std::size_t> event_set    = complete_linkage(pair_corr, pair_rel);
  return {pair_cos, pair_corr, pair_rel, spectrum_set, event_set};
}

vec<std::size_t> link_density(std::span<const Qtz> axis, const vvec<>& density) {
  const Qtz        oct      = algorithm::spectral::axis::Octave<>::combine(axis);
  const vvec       oct_den  = algorithm::spectral::axis::Octave<>::resample(axis, density, oct);
  const vvec       pair_cos = cos_matrix(oct_den);
  const vvec<bool> pair_rel = overlap_related(oct_den);
  return complete_linkage(pair_cos, pair_rel);
}
}

namespace spectral {
opt<Spectral> extract_spectrum(const algorithm::Shape2D& sp) {
  const opt<db> lvl = sp.level();
  if (!lvl) return std::nullopt;
  return Spectral{
    .peak     = sp.peak(),
    .centroid = sp.centroid(),
    .spread   = sp.spread(),
    .edge     = sp.edge(*lvl),
    .tilt     = sp.tilt(),
    .flatness = sp.flatness(),
  };
}

BroadBand static_bands(const algorithm::Shape2D& sp, double band_per_oct) {
  const std::size_t nz   = sp.nz();
  const double      z_lo = sp.z(0);
  const double      z_hi = sp.z(nz - 1);
  const vec<pt<>>   edge = Axis::log_grid(z_lo, z_hi, band_per_oct);
  const std::size_t base = std::holds_alternative<Axis>(sp.d.z_axis.variant)
                           ? std::get<Axis>(sp.d.z_axis.variant).k0
                           : 0;

  BroadBand band{};
  for (const pt<>& e : edge) {
    const algorithm::Shape2D sub = sp.band(e.x, e.y);
    if (sub.nz() == 0) continue;
    const field::Power    pow      = sub.power();
    const Axis&           axis     = std::get<Axis>(sub.d.z_axis.variant);
    const field::Centroid centroid = sub.centroid();
    const field::Spread   spread   = sub.spread();
    band.axis.push_back(axis);
    band.centroid.push_back(centroid);
    band.spread.push_back(spread);
    band.power.push_back(pow);
    vec<>& row = band.spectrum.emplace_back(nz, 0.0);
    for (std::size_t r = axis.k0 - base; r < axis.k1 - base; ++r) row[r] = sp.bin_power(r);
  }

  return band;
}

BroadBand static_bands(const algorithm::TimeFrequency& tf, double band_per_oct) {
  const algorithm::Shape3D sp   = algorithm::power_shape(tf);
  const algorithm::Shape2D avg  = sp.mean();
  BroadBand                band = static_bands(avg, band_per_oct);
  const Qtz&               qx   = sp.x_axis();
  const std::int32_t       bits = algorithm::bit_depth(tf);
  band.qz                       = algorithm::freq_axis(tf);

  const std::size_t n = band.axis.size();
  band.activation.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    const Axis&              axis  = band.axis[i];
    const double             z0    = avg.z(axis.k0);
    const double             z1    = avg.z(axis.k1 - 1);
    const double             z_hi  = std::nextafter(z1, k::INF<>);
    const algorithm::Shape3D dim   = sp.band(z0, z_hi);
    vec                      level = dim.power_db();
    band.activation.emplace_back(std::move(level), qx, bits, db::log);
  }

  return band;
}
}

}
