#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

#include "algorithm/axis_quantizer.h"
#include "algorithm/dsp_spectrum.h"
#include "algorithm/dsp_window.h"
#include "algorithm/exec_threads.h"
#include "algorithm/math_constant.h"
#include "algorithm/math_scalar.h"

namespace qstorm::algorithm::stft {
inline constexpr size_t hop_divisor  = 4;
inline constexpr size_t min_fft_size = 4;

struct Stft {
  Qtz    sample;  // signal axis the bands were cut from
  zvec<> band;    // vector of band on its own axis
};

// bins per kHz × samples per ms — samples in one window
inline size_t fft_size(const Qtz& sample, const Qtz& qz) {
  return static_cast<size_t>(std::round(qz.rho * sample.rho));
}

// samples per ms ÷ frames per ms — samples between frame centres
inline size_t frame_hop(const Qtz& sample, const Qtz& qx) {
  return static_cast<size_t>(std::round(sample.rho / qx.rho));
}

// sample under the centre of frame 0 — negative before the signal
inline int64_t frame_0(const Qtz& sample, const Qtz& qx) {
  return std::llround((qx.pos - sample.pos) * sample.rho);
}

// dft bin of the axis' first pt
inline size_t bin_0(const Qtz& qz) { return static_cast<size_t>(std::round(qz.pos * qz.rho)); }

// fractional index on onto of pt i of from
inline double frame_position(const Qtz& from, int64_t i, const Qtz& onto) {
  const double x = from.pos + static_cast<double>(i) / from.rho;
  return (x - onto.pos) * onto.rho;
}

inline std::pair<int64_t, int64_t> window_range(int64_t n, int64_t w, int64_t s0) {
  return {std::max<int64_t>(0, -s0), std::min<int64_t>(w, n - s0)};
}

inline vcomplex<>
frame_dft(std::span<const double> v, std::span<const double> hann, int64_t centre) {
  const int64_t w     = static_cast<int64_t>(hann.size());
  const int64_t s0    = centre - w / 2;
  const auto [j0, j1] = window_range(static_cast<int64_t>(v.size()), w, s0);
  vcomplex<> dft(static_cast<size_t>(w));
  for (int64_t j = j0; j < j1; ++j)
    dft[static_cast<size_t>(j)] = v[static_cast<size_t>(s0 + j)] * hann[static_cast<size_t>(j)];
  fft(std::span<std::complex<double>>(dft));
  return dft;
}

inline void
overlap_add(std::span<double> v, vcomplex<> dft, std::span<const double> hann, int64_t centre) {
  const int64_t w     = static_cast<int64_t>(hann.size());
  const int64_t s0    = centre - w / 2;
  const auto [j0, j1] = window_range(static_cast<int64_t>(v.size()), w, s0);
  inverse_fft(std::span<std::complex<double>>(dft));
  for (int64_t j = j0; j < j1; ++j)
    v[static_cast<size_t>(s0 + j)]
      += dft[static_cast<size_t>(j)].real() * hann[static_cast<size_t>(j)];
}

inline void
window_coverage(std::span<double> coverage, std::span<const double> hann, int64_t centre) {
  const int64_t w     = static_cast<int64_t>(hann.size());
  const int64_t s0    = centre - w / 2;
  const auto [j0, j1] = window_range(static_cast<int64_t>(coverage.size()), w, s0);
  for (int64_t j = j0; j < j1; ++j)
    coverage[static_cast<size_t>(s0 + j)]
      += hann[static_cast<size_t>(j)] * hann[static_cast<size_t>(j)];
}

inline Stft common_frame(const Stft& native) {
  Qtz qx = native.band.front().x_axis();
  for (const Spectrum<>& each : native.band)
    if (each.x_axis().rho > qx.rho) qx = each.x_axis();

  zvec<> band;
  for (const Spectrum<>& each : native.band) band.push_back(each.on(qx));
  return {native.sample, band};
}

inline double overlap_gain(std::span<const double> hann, size_t hop) {
  double total = 0.0;
  for (size_t j = 0; j < hann.size(); j += hop) total += hann[j] * hann[j];
  return total;
}

inline Spectrum<> frame_power(const Spectrum<>& signal, const Qtz& qx, const Qtz& qz) {
  const Qtz&    src_x  = signal.x_axis();
  const size_t  w      = fft_size(src_x, qz);
  const vec<>   hann   = periodic_hann(w);
  const double  energy = window_energy(hann);
  const int64_t first  = frame_0(src_x, qx);
  const int64_t hop    = static_cast<int64_t>(frame_hop(src_x, qx));
  const size_t  k0     = bin_0(qz);
  const size_t  nc     = signal.n_ch();
  Spectrum<>    power  = signal.blank(qx, db::pow, qz, nc, signal.layout());

  for (size_t c = 0; c < nc; ++c) {
    const std::span<const double> ch_span = signal.span(c);
    const std::span<double>       dst     = power.span(c);
    int64_t                       centre  = first;
    for (size_t i = 0; i < qx.n; ++i, centre += hop) {
      const vcomplex<> dft = frame_dft(ch_span, hann, centre);
      for (size_t k = 0; k < qz.n; ++k) dst[i * qz.n + k] = std::norm(dft[k0 + k]) / energy;
    }
  }

  return power;
}

inline vvec<std::complex<double>> signal_dft(const Spectrum<>& signal) {
  const size_t               nx = signal.size();
  const size_t               nc = signal.n_ch();
  const size_t               n  = std::bit_ceil(2 * nx);
  vvec<std::complex<double>> whole(nc, vcomplex<>(n));
  for (size_t c = 0; c < nc; ++c) {
    const std::span<const double> sample = signal.span(c);
    for (size_t s = 0; s < nx; ++s) whole[c][s] = sample[s];
    fft(std::span<std::complex<double>>(whole[c]));
  }
  return whole;
}

inline vvec<> band_part(const vvec<std::complex<double>>& whole, const vec<Qtz>& qz, size_t b,
                        size_t nx, double sr) {
  const size_t nc = whole.size();
  const size_t n  = whole.front().size();
  vvec<>       part(nc, vec<>(nx));
  for (size_t c = 0; c < nc; ++c) {
    vcomplex<> filtered(n);

    for (size_t k = 0; k < n; ++k) {
      const size_t mirror = k <= n / 2 ? k : n - k;
      const double z      = ratio<double>(mirror, n) * sr;
      filtered[k]         = whole[c][k] * band_weight(qz, b, z);
    }

    inverse_fft(std::span<std::complex<double>>(filtered));
    for (size_t s = 0; s < nx; ++s) part[c][s] = filtered[s].real();
  }

  return part;
}

inline vec<size_t> mask_row(const vec<Qtz>& qz, size_t b, size_t nz) {
  const vec<size_t> r0 = band_row_offset(qz);
  vec<size_t>       row(nz);
  for (size_t k = 0; k < nz; ++k) {
    const double z  = static_cast<double>(k) / qz[b].rho;
    size_t       bz = 0;
    while (bz + 1 < qz.size() && qz[bz + 1].pos <= z) ++bz;
    row[k] = r0[bz] + qz[bz].clamp_index(z);
  }
  return row;
}

inline void
band_frame_dft(size_t f0, size_t f1, const vvec<>& part, const vec<>& hann, int64_t first,
               int64_t hop, int64_t frame_i0, vvec<std::complex<double>>& framed) {
  const size_t nc = part.size();
  const size_t nz = hann.size() / 2 + 1;
  for (size_t f = f0; f < f1; ++f) {
    const int64_t centre = first + (frame_i0 + static_cast<int64_t>(f)) * hop;
    for (size_t c = 0; c < nc; ++c) {
      const vcomplex<>      dft = frame_dft(part[c], hann, centre);
      std::complex<double>* dst = framed[c].data() + f * nz;
      std::copy_n(dft.data(), nz, dst);
    }
  }
}

inline void masked_band_range(size_t m0, size_t m1, std::span<const vvec<>> mask,
                              const vvec<std::complex<double>>& framed, const vec<>& hann,
                              const vec<>& coverage, const Qtz& band_x, const Qtz& qx,
                              const vec<size_t>& row, int64_t first, int64_t hop, int64_t frame_i0,
                              size_t n_frame, vec<Spectrum<>>& total) {
  const size_t nc   = framed.size();
  const size_t nx   = coverage.size();
  const size_t w    = hann.size();
  const size_t half = w / 2;
  const size_t nz   = half + 1;
  const double last = static_cast<double>(qx.n - 1);

  for (size_t m = m0; m < m1; ++m) {
    bool active = false;
    for (size_t k = 0; k < nz && !active; ++k)
      for (double v : mask[m][row[k]])
        if (v != 0.0) {
          active = true;
          break;
        }
    if (!active) continue;

    vvec<> sum_ch(nc, vec<>(nx));
    vec<>  gain(nz);
    for (size_t f = 0; f < n_frame; ++f) {
      const int64_t i      = frame_i0 + static_cast<int64_t>(f);
      const int64_t centre = first + i * hop;
      const double  u      = std::clamp(frame_position(band_x, i, qx), 0.0, last);
      const size_t  i0     = static_cast<size_t>(u);
      const size_t  i1     = std::min(i0 + 1, qx.n - 1);
      const double  t      = u - static_cast<double>(i0);
      double        top    = 0.0;
      for (size_t k = 0; k < nz; ++k) {
        gain[k] = (1.0 - t) * mask[m][row[k]][i0] + t * mask[m][row[k]][i1];
        top     = std::max(top, gain[k]);
      }
      if (top == 0.0) continue;

      for (size_t c = 0; c < nc; ++c) {
        const std::complex<double>* src = framed[c].data() + f * nz;
        vcomplex<>                  dft(w);
        dft[0]    = src[0] * gain[0];
        dft[half] = src[half] * gain[half];
        for (size_t k = 1; k < half; ++k) {
          const std::complex<double> v = src[k] * gain[k];
          dft[k]                       = v;
          dft[w - k]                   = std::conj(v);
        }
        overlap_add(sum_ch[c], std::move(dft), hann, centre);
      }
    }

    for (size_t c = 0; c < nc; ++c) {
      const std::span<double> dst = total[m].span(c);
      for (size_t s = 0; s < nx; ++s)
        if (coverage[s] > 0.0) dst[s] += sum_ch[c][s] / coverage[s];
    }
  }
}

inline vec<Spectrum<>> masked_signal(const Spectrum<>& signal, const Stft& stft, const Qtz& qx,
                                     std::span<const vvec<>> mask) {
  const size_t    nx = signal.size();
  const size_t    nc = signal.n_ch();
  const size_t    nm = mask.size();
  vec<Spectrum<>> total;
  total.reserve(nm);
  for (size_t m = 0; m < nm; ++m) total.push_back(signal.blank());
  if (nx == 0 || nm == 0) return total;

  const vec<Qtz>                   qz    = band_bin_axis(stft.band);
  const vvec<std::complex<double>> whole = signal_dft(signal);
  const double                     sr    = signal.x_axis().rho;

  for (size_t b = 0; b < stft.band.size(); ++b) {
    const Qtz&        band_x = stft.band[b].x_axis();
    const size_t      w      = fft_size(stft.sample, qz[b]);
    const size_t      half   = w / 2;
    const size_t      nz     = half + 1;
    const vec<>       hann   = periodic_hann(w);
    const int64_t     first  = frame_0(stft.sample, band_x);
    const int64_t     hop    = static_cast<int64_t>(frame_hop(stft.sample, band_x));
    const vec<size_t> row    = mask_row(qz, b, nz);

    int64_t frame_i0 = 0;
    while (first + (frame_i0 - 1) * hop + static_cast<int64_t>(half) > 0) --frame_i0;
    while (first + frame_i0 * hop + static_cast<int64_t>(half) <= 0) ++frame_i0;
    int64_t frame_i1 = static_cast<int64_t>(band_x.n);
    while (first + frame_i1 * hop - static_cast<int64_t>(half) < static_cast<int64_t>(nx))
      ++frame_i1;
    while (frame_i1 > frame_i0
           && first + (frame_i1 - 1) * hop - static_cast<int64_t>(half) >= static_cast<int64_t>(nx))
      --frame_i1;
    if (frame_i1 <= frame_i0) continue;

    const size_t n_frame = static_cast<size_t>(frame_i1 - frame_i0);
    const vvec<> part    = band_part(whole, qz, b, nx, sr);
    vec<>        coverage(nx);
    for (int64_t i = frame_i0; i < frame_i1; ++i) window_coverage(coverage, hann, first + i * hop);

    vvec<std::complex<double>> framed(nc, vcomplex<>(n_frame * nz));
    in_parallel(n_frame, n_frame * w * nc, band_frame_dft, part, hann, first, hop, frame_i0,
                framed);
    in_parallel(nm, nm * n_frame * w * nc, masked_band_range, mask, framed, hann, coverage, band_x,
                qx, row, first, hop, frame_i0, n_frame, total);
  }
  return total;
}

inline vec<Qtz> axis_octave_bin(const Qtz& qx) {
  const size_t nmax = std::bit_floor(qx.n);
  const size_t nz   = nmax / 2 + 1;
  const double zmin = ratio<double>(qx.rho, nmax);
  const double zmax = ratio<double>(nz * qx.rho, nmax);
  const double dx   = qx.span();
  const double dz   = zmax - zmin;
  const double x    = std::sqrt(dx / dz);
  const size_t nx   = x * qx.rho;
  const size_t nmin = std::bit_floor(nx);

  vec<Qtz> band;
  double   z1 = zmax;
  for (size_t n = nmin; z1 > zmin; n = std::min(2 * n, nmax)) {
    const double z0  = n == nmax ? zmin : std::max(zmin, z1 / 2);
    const size_t w   = std::bit_floor(size_t(qx.rho * std::sqrt(dx / (z1 - z0))));
    const size_t k0  = std::ceil(z0 * w / qx.rho);
    const size_t k1  = std::ceil(z1 * w / qx.rho);
    const double rho = ratio<double>(w, qx.rho);
    const double pos = k0 / rho;
    band.push_back(Qtz{k1 - k0, rho, pos});
    z1 = z0;
  }

  std::ranges::reverse(band);
  return band;
}

inline vec<Qtz> axis_octave_bin(const Spectrum<>& signal) {
  return axis_octave_bin(signal.x_axis());
}

inline Qtz axis_inner_bin(const Spectrum<>& signal, size_t w) {
  const double rho = w / signal.x_axis().rho;
  return {w / 2 - 1, rho, 1.0 / rho};
}

inline Qtz axis_full_frame(const Qtz& qx, size_t w) {
  const size_t half = w / 2;
  const size_t hop  = w / hop_divisor;
  const size_t nx   = (qx.n - w) / hop + 1;
  return {nx, qx.rho / hop, qx.pos + half / qx.rho};
}

inline Qtz axis_full_frame(const Spectrum<>& signal, size_t w) {
  return axis_full_frame(signal.x_axis(), w);
}

inline Stft octave_stft(const Spectrum<>& signal) {
  const Qtz& qx_sig = signal.x_axis();
  zvec<>     band;
  for (const Qtz& qz : axis_octave_bin(signal)) {
    const Qtz qx = axis_full_frame(signal, fft_size(qx_sig, qz));
    band.push_back(frame_power(signal, qx, qz).as(ch::mono, db::pow));
  }
  return {qx_sig, band};
}

inline double parseval_scale(const vec<Qtz>& qz, double sample_rho,
                             std::span<const double> spectrum, bool peak_norm) {
  if (spectrum.empty()) return 0.0;
  const vec<size_t> r0         = band_row_offset(qz);
  double            time_power = 0.0;
  double            w_sum      = 0.0;
  double            w_top      = 0.0;
  for (size_t b = 0; b < qz.size(); ++b) {
    const double w = fft_size(Qtz{1, sample_rho, 0.0}, qz[b]);
    for (size_t k = 0; k < qz[b].n && r0[b] + k < spectrum.size(); ++k) {
      const double v = spectrum[r0[b] + k];
      time_power += (2.0 / w) * v;
      w_sum += v;
      w_top = std::max(w_top, v);
    }
  }
  const double denom = peak_norm ? w_top : w_sum;
  return denom > 0.0 ? std::sqrt(time_power / denom) : 0.0;
}

inline double band_level_variance(const Stft& stft) {
  double total  = 0.0;
  double square = 0.0;
  for (const Spectrum<>& band : stft.band) {
    vec<> mean(band.n_bin());
    for (size_t i = 0; i < band.size(); ++i) {
      size_t k = 0;
      for (auto [z, y] : band.frame(i)) {
        (void)z;
        mean[k++] += y[db::pow] / static_cast<double>(band.size());
      }
    }

    const double inflation = bin_inflation(periodic_hann(fft_size(stft.sample, band.z_axis())));
    for (double each : mean) {
      total += each;
      square += inflation * each * each;
    }
  }

  return k::DbPerLn * k::DbPerLn * square / (total * total);
}
}
