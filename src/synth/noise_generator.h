#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <variant>

#include "algorithm/axis_quantizer.h"
#include "algorithm/dsp_filter.h"
#include "algorithm/dsp_spectrum.h"
#include "algorithm/dsp_stft.h"
#include "algorithm/dsp_window.h"
#include "algorithm/math_constant.h"
#include "algorithm/sim_distribution.h"
#include "algorithm/sim_random.h"

namespace qstorm::synth::noise {
struct SpectralTier {
  Qtz   qz;
  vec<> gain;
};

struct Spectral { vec<SpectralTier> tier; };

using Shape    = std::variant<algorithm::filter::PoleZero, Spectral>;
using Dist     = algorithm::dist::Distribution;
using RngGraph = algorithm::rng::Graph<double>;

struct Variant {
  Shape                  shape      = algorithm::filter::PoleZero{};
  Dist                   amplitude  = algorithm::dist::Normal{0.0, 1.0};
  std::optional<Dist>    recurrence = std::nullopt;
  algorithm::rng::Source rng_op
    = algorithm::rng::seeded(std::type_identity<algorithm::rng::MT19937>{}, 1);
};

inline Spectral spectral_from_power(const vec<Qtz>& qz, std::span<const double> power) {
  constexpr double tier_skip_ratio = 1e-10;

  Spectral spec;
  if (qz.empty() || power.empty()) return spec;

  double top = 0.0;
  for (double each : power) top = std::max(top, each);
  if (!(top > 0.0)) return spec;

  const vec<size_t> r0 = algorithm::band_row_offset(qz);
  for (size_t b = 0; b < qz.size(); ++b) {
    double tier_top = 0.0;
    for (size_t k = 0; k < qz[b].n && r0[b] + k < power.size(); ++k)
      tier_top = std::max(tier_top, power[r0[b] + k]);
    if (tier_top <= top * tier_skip_ratio) continue;

    vec<> gain(qz[b].n, 0.0);
    for (size_t k = 0; k < qz[b].n && r0[b] + k < power.size(); ++k) {
      const double cell = power[r0[b] + k];
      gain[k]           = cell > 0.0 ? std::sqrt(cell) : 0.0;
    }
    spec.tier.push_back(SpectralTier{qz[b], std::move(gain)});
  }
  return spec;
}

struct TierState {
  size_t     w      = 0;
  size_t     hop    = 0;
  double     inv_ov = 0.0;
  vec<>      hann;
  vec<>      gain;
  vec<>      in_buf;
  vec<>      overlap;
  size_t     in_pos = 0;
  size_t     pos    = 0;
  size_t     ready  = 0;
  vcomplex<> frame;
  RngGraph   graph;

  void process_hop() {
    const size_t mask = w - 1;
    for (size_t i = 0; i < hop; ++i) {
      in_buf[in_pos] = algorithm::rng::next(graph);
      in_pos         = (in_pos + 1) & mask;
    }
    for (size_t j = 0; j < w; ++j)
      frame[j] = std::complex<double>{in_buf[(in_pos + j) & mask] * hann[j], 0.0};

    algorithm::fft(std::span<std::complex<double>>(frame));

    const size_t half = w / 2;
    frame[0]          = {0.0, 0.0};
    for (size_t k = 1; k < half; ++k) {
      const double g = gain[k];
      frame[k] *= g;
      frame[w - k] *= g;
    }
    frame[half] *= gain[half];

    algorithm::inverse_fft(std::span<std::complex<double>>(frame));

    for (size_t j = 0; j < w; ++j) overlap[(pos + j) & mask] += frame[j].real() * hann[j] * inv_ov;

    ready = hop;
  }

  void prime() {
    in_buf.assign(w, 0.0);
    overlap.assign(w, 0.0);
    frame.assign(w, {0.0, 0.0});
    in_pos = 0;
    pos    = 0;
    ready  = 0;

    for (double& s : in_buf) s = algorithm::rng::next(graph);
    const size_t mask   = w - 1;
    const size_t warmup = w / hop - 1;
    for (size_t m = 0; m < warmup; ++m) {
      process_hop();
      for (size_t i = 0; i < hop; ++i) {
        overlap[pos] = 0.0;
        pos          = (pos + 1) & mask;
      }
      ready = 0;
    }
  }

  double next() {
    if (ready == 0) process_hop();
    const double s = overlap[pos];
    overlap[pos]   = 0.0;
    pos            = (pos + 1) & (w - 1);
    --ready;
    return s;
  }
};

struct Generator {
  Variant        variant;
  uint64_t       seed = 1;
  double         rho  = 0.0;
  RngGraph       graph;
  vec<TierState> tier;

  void prepare(double target_rho) {
    rho   = target_rho;
    graph = {};
    tier.clear();

    if (const auto* pz = std::get_if<algorithm::filter::PoleZero>(&variant.shape)) {
      prepare_filter(*pz, target_rho);
      return;
    }
    if (const auto* spec = std::get_if<Spectral>(&variant.shape)) {
      prepare_spectral(*spec, target_rho);
      return;
    }
  }

  double next() {
    if (std::holds_alternative<Spectral>(variant.shape)) {
      double total = 0.0;
      for (TierState& each : tier) total += each.next();
      return total;
    }
    if (graph.node.empty()) return 0.0;
    return algorithm::rng::next(graph);
  }

 private:
  void prepare_filter(const algorithm::filter::PoleZero& shape, double target_rho) {
    const Qtz    sample{1, target_rho, 0.0};
    size_t       count       = 0;
    const double log_rms     = algorithm::filter::filter_log_rms(shape, target_rho, count);
    const double stage_scale = count > 0 ? std::exp(-log_rms / count) : 1.0;

    vec<algorithm::rng::Node<double>> node;
    const algorithm::rng::Source      source
      = algorithm::rng::seeded_source(variant.rng_op.index(), seed);
    node.push_back(algorithm::rng::source_unit(source, std::nullopt));
    node.push_back(algorithm::rng::Quantile{0, variant.amplitude});
    const size_t zero
      = algorithm::filter::section_cascade(node, 1, shape.zero, false, sample, stage_scale);
    algorithm::filter::section_cascade(node, zero, shape.pole, true, sample, stage_scale);
    graph = algorithm::rng::node_graph<double>(node);
  }

  void prepare_spectral(const Spectral& spec, double target_rho) {
    constexpr double exact_bin_tol = 1e-6;
    if (spec.tier.empty() || !(target_rho > 0.0)) return;

    const Qtz      sample_rate{1, target_rho, 0.0};
    double         total_power = 0.0;
    vec<TierState> built;
    built.reserve(spec.tier.size());

    for (size_t b = 0; b < spec.tier.size(); ++b) {
      const SpectralTier& src_tier = spec.tier[b];
      if (src_tier.qz.n == 0 || src_tier.gain.empty()) continue;

      const size_t raw_w = algorithm::stft::fft_size(sample_rate, src_tier.qz);
      const size_t w     = std::bit_ceil(std::max(algorithm::stft::min_fft_size, raw_w));
      const size_t half  = w / 2;
      const size_t hop   = w / algorithm::stft::hop_divisor;
      if (hop == 0) continue;

      vec<>      bin_gain(half + 1, 0.0);
      const bool aligned
        = std::abs(static_cast<double>(w) - src_tier.qz.rho * target_rho) < exact_bin_tol;
      if (aligned) {
        const size_t k0 = algorithm::stft::bin_0(src_tier.qz);
        for (size_t k = 0; k < src_tier.qz.n && k < src_tier.gain.size(); ++k) {
          const size_t bin = k0 + k;
          if (bin > 0 && bin <= half) bin_gain[bin] = src_tier.gain[k];
        }
      }
      else {
        const double lo = src_tier.qz.lo();
        const double hi = src_tier.qz.hi();
        for (size_t bin = 1; bin <= half; ++bin) {
          const double z = static_cast<double>(bin) * target_rho / static_cast<double>(w);
          if (z < lo || z >= hi) continue;
          const size_t k = src_tier.qz.clamp_index(z);
          if (k < src_tier.gain.size()) bin_gain[bin] = src_tier.gain[k];
        }
      }

      double tier_power = 0.0;
      for (size_t bin = 1; bin < half; ++bin)
        tier_power += (2.0 / w) * bin_gain[bin] * bin_gain[bin];
      tier_power += (1.0 / w) * bin_gain[half] * bin_gain[half];
      if (!(tier_power > 0.0)) continue;
      total_power += tier_power;

      TierState state;
      state.w      = w;
      state.hop    = hop;
      state.hann   = algorithm::periodic_hann(w);
      state.inv_ov = 1.0 / algorithm::stft::overlap_gain(state.hann, hop);
      state.gain   = std::move(bin_gain);

      const uint64_t               tier_seed = algorithm::rng::mix_seed(seed, b);
      const algorithm::rng::Source src
        = algorithm::rng::seeded_source(variant.rng_op.index(), tier_seed);
      state.graph = algorithm::rng::node_graph<double>({
        algorithm::rng::source_unit(src, std::nullopt),
        algorithm::rng::Quantile{0, variant.amplitude},
      });
      built.push_back(std::move(state));
    }

    if (!(total_power > 0.0)) return;
    const double inv_rms = 1.0 / std::sqrt(total_power);
    for (TierState& state : built) {
      for (double& g : state.gain) g *= inv_rms;
      state.prime();
    }
    tier = std::move(built);
  }
};

inline vec<Generator> generator(const vec<Variant>& def, const vec<uint64_t>& seed, double rho) {
  vec<Generator> out;
  out.reserve(def.size());
  for (size_t i = 0; i < def.size(); ++i) {
    Generator g;
    g.variant = def[i];
    g.seed    = i < seed.size() ? seed[i] : static_cast<uint64_t>(i + 1);
    g.prepare(rho);
    out.push_back(std::move(g));
  }
  return out;
}
}
