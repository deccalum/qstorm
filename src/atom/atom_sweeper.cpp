#include "atom/atom_sweeper.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <utility>

#include "algorithm/exec_threads.h"
#include "algorithm/math_constant.h"

namespace qstorm::atom::filter {
namespace {

namespace family {
inline constexpr std::size_t pole    = 0;
inline constexpr std::size_t svf     = 1;
inline constexpr std::size_t biquad  = 2;
inline constexpr std::size_t ladder  = 3;
inline constexpr std::size_t bw_band = 4;
}

struct FreqBasis {
  double rho  = 0.0;
  double z_lo = 0.0;
  double z_hi = 0.0;
  vec<>  z;
  vec<>  dz;
  vec<>  w_tan;
  vec<>  phi;
};

struct TargetSpan {
  std::span<const double> pow;
  double                  centroid = 0.0;
  double                  edge_lo  = 0.0;
  double                  edge_hi  = 0.0;
  std::size_t             k0       = 0;
  std::size_t             k1       = 0;
  double                  tot_pow  = 0.0;
  double                  na2      = 0.0;
};

struct NoiseTable {
  vvec<>     psd_dz;
  vec<Noise> gen;
};

struct FilterPoint {
  std::size_t flt_family = family::svf;
  std::size_t pass_idx   = 0;
  double      fc         = 0.0;
  double      fc_hi      = 0.0;
  double      q_or_res   = 1.0 / k::sqrt2;
  std::size_t bw_order   = 4;
};

struct LowestError {
  double      rmse       = k::INF<>;
  double      similarity = 0.0;
  FilterPoint point{};
  std::size_t noise_idx = 0;
};

struct SweepContext {
  const FreqBasis*            basis;
  const SweepTable*           table;
  std::span<const TargetSpan> target;
  std::span<const double>     whole_fc;
  std::span<const double>     whole_edge;
  bool                        full_span;
  Sweeper*                    sweeper;
};

FreqBasis build_basis(const FullAxis& axis, double rho) {
  const std::size_t nz = axis.size();
  FreqBasis         b{};
  b.rho = rho;
  b.z.resize(nz);
  b.dz.resize(nz);
  b.w_tan.resize(nz);
  b.phi.resize(nz);

  for (std::size_t k = 0; k < nz; ++k) {
    const double fk    = axis.coord(k);
    const double ratio = fk / rho;
    b.z[k]             = fk;
    b.dz[k]            = axis.width(k);
    b.w_tan[k]         = ratio >= 0.5 ? k::INF<> : std::tan(k::pi * ratio);
    const double s     = std::sin(k::pi * std::min(ratio, 0.5));
    b.phi[k]           = s * s;
  }

  b.z_lo = std::max(b.z.front(), k::min_normal<>);
  b.z_hi = std::nextafter(0.5 * rho, 0.0);
  return b;
}

vec<> log_cutoffs(double z0, double z1, double oct_step) {
  const long long lo = std::llround(oct_step * std::log2(z0));
  const long long hi = std::llround(oct_step * std::log2(z1));
  vec             grid;
  grid.reserve(hi >= lo ? hi - lo + 1 : 0);
  for (long long m = lo; m <= hi; ++m) {
    const double step_m = m;
    const double fc     = std::clamp(std::exp2(step_m / oct_step), z0, z1);
    if (grid.empty() || fc > grid.back()) grid.push_back(fc);
  }
  return grid;
}

NoiseTable
build_noise_table(const FreqBasis& basis, const SweepTable& sw_tb, double ref_fc, bool clocked) {
  namespace noise      = synth::noise;
  const std::size_t nf = basis.z.size();
  const std::size_t nn = clocked ? (1 + sw_tb.noise_ratio.size() * sw_tb.smooth.size()) : 1;
  NoiseTable        n_tb{};
  n_tb.psd_dz.reserve(nn);
  n_tb.gen.reserve(nn);

  synth::Noise<noise::white::Spec<>, double> white{};
  white.reseed(2025);
  white.tune(basis.rho);
  n_tb.psd_dz.push_back(basis.dz);
  n_tb.gen.emplace_back(std::move(white));

  if (!clocked) return n_tb;

  for (double nr : sw_tb.noise_ratio) {
    const double fc = std::clamp(ref_fc * nr, basis.z_lo, basis.z_hi);
    for (double sm : sw_tb.smooth) {
      synth::Noise<noise::clocked::Spec<double>, double> cl{};
      cl.spec.fc     = fc;
      cl.spec.smooth = sm;
      cl.reseed(2025);
      cl.tune(basis.rho);
      vec row(nf);
      for (std::size_t k = 0; k < nf; ++k) row[k] = cl.psd(basis.z[k], basis.rho) * basis.dz[k];
      n_tb.psd_dz.push_back(std::move(row));
      n_tb.gen.emplace_back(std::move(cl));
    }
  }

  return n_tb;
}

void compare_h2(std::span<const double> h2, const TargetSpan& target, const NoiseTable& noise,
                const FilterPoint& point, LowestError& lowest) {
  const std::size_t nf     = h2.size();
  const std::size_t nn     = noise.psd_dz.size();
  const double      inv_sa = 1.0 / target.tot_pow;

  for (std::size_t i = 0; i < nn; ++i) {
    const std::span<const double> ndz = noise.psd_dz[i];
    double                        sb  = 0.0;
    double                        nb2 = 0.0;

    for (std::size_t k = 0; k < nf; ++k) {
      const double vb = h2[k] * ndz[k];
      sb += vb;
      nb2 += vb * vb;
    }

    if (!(sb > 0.0)) continue;
    const double inv_sb = 1.0 / sb;
    double       dot    = 0.0;
    double       sq     = 0.0;
    double       w_sum  = 0.0;
    for (std::size_t k = target.k0; k < target.k1; ++k) {
      const double va = target.pow[k];
      const double vb = h2[k] * ndz[k];
      dot += va * vb;
      const double pa = va * inv_sa;
      const double pb = vb * inv_sb;
      if (!(pa > k::min_normal<>) || !(pb > k::min_normal<>)) continue;
      const double d = 10.0 * std::log10(pa / pb);
      sq += pa * d * d;
      w_sum += pa;
    }

    const double rmse = w_sum > 0.0 ? std::sqrt(sq / w_sum) : k::INF<>;
    if (rmse < lowest.rmse) {
      const double similar

        = (target.na2 > 0.0 && nb2 > 0.0) ? dot / std::sqrt(target.na2 * nb2) : 0.0;
      lowest = {rmse, similar, point, i};
    }
  }
}

void sweep_cutoff(double fc, const FreqBasis& basis, const SweepTable& table,
                  const TargetSpan& target, const NoiseTable& noise, vec<>& h2,
                  LowestError& lowest) {
  namespace flt        = synth::filter;
  const std::size_t nf = basis.z.size();

  for (std::size_t i = 0; i < table.pole_pass.size(); ++i) {
    const flt::pole::Coeff c = flt::pole::Spec{fc, table.pole_pass[i]}.tune(basis.rho);
    for (std::size_t k = 0; k < nf; ++k) h2[k] = c.mag2(basis.w_tan[k]);
    compare_h2(h2, target, noise, {family::pole, i, fc, 0.0, 0.0, 0}, lowest);
  }

  for (double q : table.q) {
    for (std::size_t i = 0; i < table.svf_pass.size(); ++i) {
      const flt::svf::Coeff c = flt::svf::Spec{fc, q, table.svf_pass[i]}.tune(basis.rho);
      for (std::size_t k = 0; k < nf; ++k) h2[k] = c.mag2(basis.w_tan[k]);
      compare_h2(h2, target, noise, {family::svf, i, fc, 0.0, q, 0}, lowest);
    }

    for (std::size_t i = 0; i < table.biquad_pass.size(); ++i) {
      const flt::biquad::Coeff c = flt::biquad::Spec{fc, q, table.biquad_pass[i]}.tune(basis.rho);
      const flt::biquad::Mag2Poly poly = c.mag2_poly();
      for (std::size_t k = 0; k < nf; ++k) h2[k] = poly.eval(basis.phi[k]);
      compare_h2(h2, target, noise, {family::biquad, i, fc, 0.0, q, 0}, lowest);
    }
  }

  for (double res : table.res) {
    for (std::size_t i = 0; i < table.ladder_pass.size(); ++i) {
      const flt::ladder::Coeff<4, double> c
        = flt::ladder::Spec<4, double>{fc, res, table.ladder_pass[i], 0.0}.tune(basis.rho);
      for (std::size_t k = 0; k < nf; ++k) h2[k] = c.mag2(basis.w_tan[k]);
      compare_h2(h2, target, noise, {family::ladder, i, fc, 0.0, res, 0}, lowest);
    }
  }
}

void sweep_bw_pair(double fc_lo, double fc_hi, const FreqBasis& basis, const SweepTable& table,
                   const TargetSpan& target, const NoiseTable& noise, vec<>& h2,
                   LowestError& lowest) {
  const std::size_t nf   = basis.z.size();
  const double      g_lo = std::tan(k::pi * synth::filter::cutoff_ratio(fc_lo, basis.rho));
  const double      g_hi = std::tan(k::pi * synth::filter::cutoff_ratio(fc_hi, basis.rho));
  for (std::size_t ord : table.bw_order) {
    for (std::size_t k = 0; k < nf; ++k)
      h2[k] = synth::filter::butterworth_band_mag2(g_lo, g_hi, ord, basis.w_tan[k]);
    compare_h2(h2, target, noise, {family::bw_band, 0, fc_lo, fc_hi, 0.0, ord}, lowest);
  }
}

vec<Filter> build_filter(const FilterPoint& point, const SweepTable& table, double rho) {
  namespace flt = synth::filter;
  vec<Filter> built;
  if (point.flt_family == family::pole) {
    synth::Filter<vec<flt::pole::Spec<double>>, double> f{};
    f.spec.push_back({point.fc, table.pole_pass[point.pass_idx]});
    built.push_back(Filter{std::move(f)});
  }
  else if (point.flt_family == family::svf) {
    synth::Filter<vec<flt::svf::Spec<double>>, double> f{};
    f.spec.push_back({point.fc, point.q_or_res, table.svf_pass[point.pass_idx]});
    built.push_back(Filter{std::move(f)});
  }
  else if (point.flt_family == family::biquad) {
    synth::Filter<vec<flt::biquad::Spec<double>>, double> f{};
    f.spec.push_back({point.fc, point.q_or_res, table.biquad_pass[point.pass_idx]});
    built.push_back(Filter{std::move(f)});
  }
  else if (point.flt_family == family::ladder) {
    synth::Filter<vec<flt::ladder::Spec<4, double>>, double> f{};
    f.spec.push_back({point.fc, point.q_or_res, table.ladder_pass[point.pass_idx], 0.0});
    built.push_back(Filter{std::move(f)});
  }
  else { built = flt::butterworth_band(point.fc, point.fc_hi, point.bw_order); }
  for (Filter& each : built) each.tune(rho);
  return built;
}

void sweep_range(std::size_t i0, std::size_t i1, const SweepContext* ctx) {
  const FreqBasis&  basis = *ctx->basis;
  const SweepTable& table = *ctx->table;
  vec               h2(basis.z.size());

  for (std::size_t i = i0; i < i1; ++i) {
    const TargetSpan& target = ctx->target[i];
    const double      ref_fc = std::clamp(target.centroid, basis.z_lo, basis.z_hi);
    const NoiseTable  noise  = build_noise_table(basis, table, ref_fc, ctx->full_span);
    LowestError       lowest{};

    if (ctx->full_span) {
      for (double fc : ctx->whole_fc) sweep_cutoff(fc, basis, table, target, noise, h2, lowest);
      sweep_cutoff(ref_fc, basis, table, target, noise, h2, lowest);

      const std::size_t ne = ctx->whole_edge.size();
      for (std::size_t a = 0; a < ne; ++a)
        for (std::size_t b = a + 1; b < ne; ++b)
          sweep_bw_pair(ctx->whole_edge[a], ctx->whole_edge[b], basis, table, target, noise, h2,
                        lowest);
    }
    else {
      for (double r : table.fc_ratio) {
        const double fc = std::clamp(ref_fc * r, basis.z_lo, basis.z_hi);
        sweep_cutoff(fc, basis, table, target, noise, h2, lowest);
      }

      const double half_w = 0.5 * std::max(target.edge_hi - target.edge_lo, k::min_normal<>);
      for (double r : table.fc_ratio) {
        const double fc_lo = std::clamp(ref_fc - half_w * r, basis.z_lo, basis.z_hi);
        const double fc_hi = std::clamp(ref_fc + half_w * r, basis.z_lo, basis.z_hi);
        if (fc_hi > fc_lo) sweep_bw_pair(fc_lo, fc_hi, basis, table, target, noise, h2, lowest);
      }
    }

    ctx->sweeper->noise[i]      = noise.gen[lowest.noise_idx];
    ctx->sweeper->filter[i]     = build_filter(lowest.point, table, basis.rho);
    ctx->sweeper->similarity[i] = lowest.similarity;
    ctx->sweeper->rmse[i]       = lowest.rmse;
  }
}

Sweeper run_sweep(const FreqBasis& basis, std::span<const TargetSpan> target,
                  const SweepTable& table, bool full_span) {
  const std::size_t n = target.size();
  Sweeper           sweep{};
  sweep.noise.resize(n);
  sweep.filter.resize(n);
  sweep.similarity.resize(n);
  sweep.rmse.resize(n);

  const vec whole_fc = full_span ? log_cutoffs(basis.z_lo, basis.z_hi, table.oct_step) : vec{};
  const vec whole_edge
    = full_span ? log_cutoffs(basis.z_lo, basis.z_hi, std::max(1.0, 0.5 * table.oct_step)) : vec{};

  const std::size_t combo
    = (full_span ? whole_fc.size() : table.fc_ratio.size())
    * (table.pole_pass.size() + table.q.size() * (table.svf_pass.size() + table.biquad_pass.size())
       + table.res.size() * table.ladder_pass.size());
  const std::size_t work = n * std::max<std::size_t>(1, combo) * basis.z.size();

  const SweepContext ctx{&basis, &table, target, whole_fc, whole_edge, full_span, &sweep};
  algorithm::in_parallel(n, work, sweep_range, &ctx);
  return sweep;
}
}

Sweeper sweep_filters(const BroadBand& band, double rho, const SweepTable& table) {
  const std::size_t n    = band.axis.size();
  const std::size_t nz   = band.spectrum[0].size();
  const std::size_t base = band.axis[0].k0;
  const Axis        full_band{band.axis[0].axis, base, base + nz};
  const FullAxis    z_axis{full_band};
  const FreqBasis   basis = build_basis(z_axis, rho);

  vec<TargetSpan> target;
  target.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    const Axis&       a   = band.axis[i];
    const std::size_t z1  = a.size() - 1;
    const double      lo  = std::max(a.coord(0) - 0.5 * a.width(0), basis.z_lo);
    const double      hi  = std::min(a.coord(z1) + 0.5 * a.width(z1), basis.z_hi);
    const std::size_t k0  = a.k0 - base;
    const std::size_t k1  = a.k1 - base;
    double            tot = 0.0;
    double            na2 = 0.0;
    for (std::size_t k = k0; k < k1; ++k) {
      const double p = band.spectrum[i][k];
      tot += p;
      na2 += p * p;
    }
    target.push_back({band.spectrum[i], band.centroid[i], lo, hi, k0, k1, tot, na2});
  }

  return run_sweep(basis, target, table, false);
}

Sweeper
sweep_filters(std::span<const algorithm::Shape2D> target, double rho, const SweepTable& table) {
  const std::size_t n     = target.size();
  const FreqBasis   basis = build_basis(target[0].d.z_axis, rho);
  const std::size_t nz    = basis.z.size();

  vvec            storage(n, vec(nz));
  vec<TargetSpan> span;
  span.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    double total = 0.0;
    double na2   = 0.0;
    for (std::size_t k = 0; k < nz; ++k) {
      const double p = target[i].bin_power(k);
      storage[i][k]  = p;
      total += p;
      na2 += p * p;
    }
    span.push_back({storage[i], target[i].centroid(), 0.0, 0.0, 0, nz, total, na2});
  }

  return run_sweep(basis, span, table, true);
}
}
