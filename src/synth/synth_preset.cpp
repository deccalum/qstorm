#include "synth/synth_preset.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <utility>

#include "algorithm/math_constant.h"

namespace qstorm::synth {
namespace {
double chain_mag2(std::span<const Filter<>> chain, double f, double rho) {
  double      mag2 = 1.0;
  std::size_t k    = 0;
  while (k < chain.size()) {
    if (!chain[k].parallel) {
      mag2 *= std::norm(chain[k].response(f, rho));
      ++k;
      continue;
    }

    complex sum{};
    while (k < chain.size() && chain[k].parallel) {
      sum += chain[k].response(f, rho);
      ++k;
    }

    mag2 *= std::norm(sum);
  }

  return mag2;
}

double voice_psd(const Noise<>& noise, std::span<const Filter<>> chain, double f, double rho) {
  return noise.psd(f, rho) * chain_mag2(chain, f, rho);
}

struct QuadSpan {
  double a;
  double b;
  double fa;
  double fm;
  double fb;
  double s;
};
}

double voice_noise_power(Noise<>& noise, std::span<Filter<>> chain, double rho, double rel_tol) {
  noise.tune(rho);
  for (Filter<>& flt : chain) flt.tune(rho);
  const double nyq = 0.5 * rho;
  if (!(nyq > k::min_normal<>)) return 0.0;

  vec<> knot;
  knot.push_back(0.0);
  knot.push_back(nyq);
  for (Filter<>& flt : chain)
    for (std::size_t s = 0; const double* fc = flt.fc(s); ++s)
      if (*fc > 0.0 && *fc < nyq) knot.push_back(*fc);
  std::ranges::sort(knot);
  knot.erase(std::ranges::unique(knot).begin(), knot.end());

  vec<QuadSpan> stack;
  stack.reserve(knot.size());
  double pending = 0.0;
  for (std::size_t i = 0; i + 1 < knot.size(); ++i) {
    const double a  = knot[i];
    const double b  = knot[i + 1];
    const double m  = std::midpoint(a, b);
    const double fa = voice_psd(noise, chain, a, rho);
    const double fm = voice_psd(noise, chain, m, rho);
    const double fb = voice_psd(noise, chain, b, rho);
    const double s  = (b - a) * (fa + 4.0 * fm + fb) / 6.0;
    stack.push_back({a, b, fa, fm, fb, s});
    pending += s;
  }

  double total = 0.0;
  while (!stack.empty()) {
    const QuadSpan q = stack.back();
    stack.pop_back();
    pending -= q.s;

    const double m  = std::midpoint(q.a, q.b);
    const double lm = std::midpoint(q.a, m);
    const double rm = std::midpoint(m, q.b);
    if (!(q.a < lm && lm < m && m < rm && rm < q.b)) {
      total += q.s;
      continue;
    }

    const double flm = voice_psd(noise, chain, lm, rho);
    const double frm = voice_psd(noise, chain, rm, rho);
    const double sl  = (m - q.a) * (q.fa + 4.0 * flm + q.fm) / 6.0;
    const double sr  = (q.b - m) * (q.fm + 4.0 * frm + q.fb) / 6.0;
    const double s2  = sl + sr;
    const double err = std::fabs(s2 - q.s) / 15.0;
    const double est = std::max(0.0, total + pending + s2);
    const double tol = rel_tol * std::max(s2, est * ((q.b - q.a) / nyq));

    if (err <= tol) { total += std::max(0.0, s2 + (s2 - q.s) / 15.0); }
    else {
      pending += s2;
      stack.push_back({m, q.b, q.fm, frm, q.fb, sr});
      stack.push_back({q.a, m, q.fa, flm, q.fm, sl});
    }
  }

  return total / nyq;
}

void apply_voice(Voice& v, const BandVoice& spec, double rho) {
  const double nyq = 0.5 * rho;
  v.noise.push_back(spec.noise);
  v.filter = spec.filter;

  double z0 = 0.0;
  if (spec.centroid) {
    z0                  = *spec.centroid;
    const bool   spread = spec.spread && std::isfinite(*spec.spread) && *spec.spread > 0.0;
    const double hw     = spread ? std::sqrt(3.0) * *spec.spread : 0.5 * k::oct3rd * z0;
    const double lo     = z0 - hw;
    const double fc_hi  = std::min(z0 + hw, std::nextafter(nyq, 0.0));
    const double fc_lo  = std::max(lo, 0.0);

    if (v.filter.empty()) {
      if (lo <= 0.0 && fc_hi > 0.0)
        for (Filter<>& flt : filter::butterworth_lp(fc_hi, 4)) v.filter.push_back(std::move(flt));
      else if (fc_lo < fc_hi)
        for (Filter<>& flt : filter::butterworth_band(fc_lo, fc_hi, 4))
          v.filter.push_back(std::move(flt));
      else
        v.gain = 0.0;
    }
  }

  if (v.gain > 0.0 && !v.filter.empty()) {
    const double p_out = voice_noise_power(v.noise[0], v.filter, rho);
    v.gain             = p_out > k::min_normal<> ? 1.0 / std::sqrt(p_out) : 0.0;
  }

  v.amp = mod::Adsr::convert(spec.amp, true);

  if (spec.z && v.gain > 0.0 && !v.filter.empty()) {
    algorithm::ADSR<ms, hz> z_adsr = *spec.z;
    z_adsr.bound.y0                = hz{z_adsr.bound.y0 - z0};
    z_adsr.bound.peak.y            = hz{z_adsr.bound.peak.y - z0};
    z_adsr.bound.y1                = hz{z_adsr.bound.y1 - z0};

    for (algorithm::ADSR<ms, hz>::Stage& s : z_adsr.stage) {
      s.level.c0.y = hz{s.level.c0.y - z0};
      s.level.c.y  = hz{s.level.c.y - z0};
      s.level.c1.y = hz{s.level.c1.y - z0};
      s.level.qc0.c -= z0;
      s.level.qc1.c -= z0;
    }

    v.adsr.push_back(mod::Adsr::convert(z_adsr, false));
    for (Filter<>& flt : v.filter)
      for (std::size_t s = 0; double* fc = flt.fc(s); ++s)
        v.router.assign_tuned(v.adsr[0], flt, *fc, 1.0, mod::add);
  }

  if (spec.drift_tau > 0.0 && spec.drift_sigma > 0.0) {
    mod::Drift d{};
    d.tau   = spec.drift_tau;
    d.sigma = spec.drift_sigma;
    v.drift.push_back(d);
    v.router.assign(v.drift[0], v.gain, 1.0, mod::db_mul);
  }
}

double apply_preset(Engine& engine, const Preset& preset, double rho) {
  engine.allocate = preset.allocate;
  engine.resize_pool(preset.band.size());

  double sum_pow = 0.0;
  for (std::size_t i = 0; i < preset.band.size(); ++i) {
    const BandVoice& spec  = preset.band[i];
    Voice&           voice = engine.voice(i);
    apply_voice(voice, spec, rho);

    if (voice.gain > 0.0 && !spec.amp.stage.empty()) {
      double peak = spec.amp.stage[0].level.c0.y;
      for (const algorithm::ADSR<ms, db>::Stage& st : spec.amp.stage) {
        peak = std::max<double>(peak, st.level.c.y);
        peak = std::max<double>(peak, st.level.c1.y);
      }
      sum_pow += db{peak, db::log}[db::pow];
    }
  }

  return sum_pow > 0.0 ? preset.headroom / std::sqrt(sum_pow) : 1.0;
}
}
