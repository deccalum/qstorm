#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <ranges>

#include "algorithm/axis_quantizer.h"
#include "algorithm/dsp_stft.h"
#include "algorithm/math_constant.h"
#include "algorithm/plot_waveform.h"

namespace qstorm::algorithm {
template <std::ranges::forward_range L, std::ranges::forward_range R>
double side_ratio(L&& left, R&& right) {
  double nrg_mid  = 0.0;
  double nrg_side = 0.0;
  for (auto&& [a, b] : std::views::zip(left, right)) {
    const double l    = a;
    const double r    = b;
    const double mid  = (l + r) / 2;
    const double side = (l - r) / 2;
    nrg_mid += mid * mid;
    nrg_side += side * side;
  }

  return nrg_side / (nrg_mid + nrg_side);
}

template <std::ranges::forward_range L, std::ranges::forward_range R>
double energy_balance(L&& left, R&& right) {
  double nrg_l = 0.0;
  double nrg_r = 0.0;
  for (auto&& [a, b] : std::views::zip(left, right)) {
    const double l = a;
    const double r = b;
    nrg_l += std::abs(l);
    nrg_r += std::abs(r);
  }

  return nrg_r / (nrg_l + nrg_r);
}

inline Spectrum<> sample_level(const Pcm& pcm, double input, double edge) {
  const Qtz    z{1, 1.0 / edge, 0.0};
  const size_t nc = pcm.n_ch();
  Spectrum<>   sample{pcm.x_axis(), pcm.bit_depth(), db::log, z, nc, pcm.layout()};
  for (size_t c = 0; c < nc; ++c) {
    const std::span<const int32_t> amp = pcm.span(c);
    Spectrum<>                     ch  = sample.channel(c);
    size_t                         i   = 0;

    for (auto [x, y] : ch) {
      (void)x;
      y = db{static_cast<double>(amp[i++]) / input, db::lin};
    }
  }

  return sample;
}

inline vec<Level> waveform_pyramid(const Pcm& pcm, size_t yn) {
  const Level envelope = pcm.as<float>();
  vec<Level>  level    = waveform_level(envelope, 2);
  while (level.size() < yn) level.push_back(pair_peak(level.back(), 2));
  return level;
}

inline double signal_edge(const Spectrum<>& signal) {
  const vec<Qtz> qz    = stft::axis_octave_bin(signal);
  const Qtz&     src_x = signal.x_axis();
  const size_t   nc    = signal.n_ch();
  const double   count = static_cast<double>(nc);

  for (size_t b = qz.size(); b-- > 0;) {
    const Qtz&    band  = qz[b];
    const size_t  w     = stft::fft_size(src_x, band);
    const Qtz     qx    = stft::axis_full_frame(signal, w);
    const size_t  half  = w / 2;
    const vec     hann  = algorithm::periodic_hann(w);
    const double  gain  = algorithm::sum(hann);
    const int64_t first = stft::frame_0(src_x, qx);
    const int64_t hop   = static_cast<int64_t>(stft::frame_hop(src_x, qx));
    const size_t  k0    = stft::bin_0(band);
    vec           peak(band.n);

    for (size_t i = 0; i < qx.n; ++i) {
      const int64_t centre = first + static_cast<int64_t>(i) * hop;
      vec           mono(band.n);
      for (size_t c = 0; c < nc; ++c) {
        const vcomplex dft = stft::frame_dft(signal.span(c), hann, centre);
        for (size_t k = 0; k < band.n; ++k) {
          const size_t bin  = k0 + k;
          const double norm = bin == 0 || bin == half ? gain : gain / 2.0;
          mono[k] += std::norm(dft[bin] / norm) / count;
        }
      }

      for (size_t k = 0; k < band.n; ++k) peak[k] = std::max(peak[k], mono[k]);
    }

    for (size_t k = band.n; k-- > 0;)
      if (db{peak[k], db::pow} > signal.y0()) return band[k + 1];
  }

  return qz.front().pos;
}
}
