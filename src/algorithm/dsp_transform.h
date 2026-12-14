#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <utility>
#include <variant>

#include "algorithm/axis_quantizer.h"
#include "algorithm/axis_signal.h"
#include "algorithm/axis_spectrum.h"
#include "algorithm/exec_threads.h"
#include "algorithm/math_constant.h"
#include "algorithm/math_scalar.h"
#include "algorithm/math_solver.h"

namespace qstorm::algorithm {

// ********************************************************
// *** [ FFT & WINDOW ] SHARED PRIMITIVES *****************
// ********************************************************

template <typename X>
void bit_reverse(std::span<std::complex<X>> x) {
  const std::size_t n = x.size();
  for (std::size_t i = 1, j = 0; i < n; ++i) {
    std::size_t bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) std::swap(x[i], x[j]);
  }
}

template <typename X>
void fft(std::span<std::complex<X>> x) {
  const std::size_t n = x.size();
  bit_reverse(x);

  for (std::size_t w = 2; w <= n; w <<= 1) {
    const std::size_t     hf    = w / 2;
    const X               angle = -X{2} * k::pi_v<X> / w;
    const std::complex<X> step  = std::polar(X{1}, angle);
    for (std::size_t i = 0; i < n; i += w) {
      std::complex<X> twiddle{X{1}, X{0}};
      for (std::size_t j = 0; j < hf; ++j) {
        const std::complex<X> even = x[i + j];
        const std::complex<X> odd  = x[i + j + hf] * twiddle;
        x[i + j]                   = even + odd;
        x[i + j + hf]              = even - odd;
        twiddle *= step;
      }
    }
  }
}

template <typename X>
void inverse_fft(std::span<std::complex<X>> x) {
  for (std::complex<X>& each : x) each = std::conj(each);
  fft(x);
  const X scale = X{1} / x.size();
  for (std::complex<X>& each : x) each = std::conj(each) * scale;
}

inline vec<> periodic_hann(std::size_t n) {
  vec hann;
  hann.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double theta = k::tau * i / n;
    hann.push_back((1.0 - std::cos(theta)) / 2.0);
  }
  return hann;
}

inline double window_energy(std::span<const double> hann) {
  double total = 0.0;
  for (double each : hann) total += each * each;
  return total;
}

inline double frame_inflation(std::span<const double> hann, std::size_t hop) {
  const std::size_t w      = hann.size();
  const double      energy = window_energy(hann);
  double            total  = 1.0;
  for (std::size_t shift = hop; shift < w; shift += hop) {
    double overlap = 0.0;
    for (std::size_t j = 0; j + shift < w; ++j) overlap += hann[j] * hann[j + shift];
    total += 2.0 * (overlap / energy) * (overlap / energy);
  }
  return total;
}

inline double bin_inflation(std::span<const double> hann) {
  const std::size_t w      = hann.size();
  const double      energy = window_energy(hann);
  double            total  = 1.0;
  for (std::size_t k_idx = 1; k_idx < w / 2; ++k_idx) {
    complex leak{0.0, 0.0};
    for (std::size_t j = 0; j < w; ++j)
      leak += hann[j] * hann[j] * std::polar(1.0, -k::tau * k_idx * j / w);
    const double correlation = std::norm(leak) / (energy * energy);
    if (!(correlation > k::eps)) break;
    total += 2.0 * correlation;
  }
  return total;
}

// ********************************************************
// *** [STFT] MULTI-BAND OCTAVE ***************************
// ********************************************************

struct Stft {
  struct Spec {};

  struct Band {
    Qtz   qx{};
    Qtz   qz{};
    vec<> pow{};
  };

  struct Header {
    Qtz           sample{};
    std::int32_t  bits{};
    std::uint32_t pad{};
    double        y0{};
    std::uint64_t n_native{};
    std::uint64_t n_common{};
  };

  static constexpr std::size_t hop_divisor  = 4;
  static constexpr std::size_t min_fft_size = 4;

  Qtz          sample{};
  std::int32_t bits{};
  double       y0{};
  vec<Band>    native{};
  vec<Band>    common{};

  std::size_t n_frame() const { return common.front().qx.n; }

  std::size_t n_freq() const {
    std::size_t total = 0;
    for (const Band& each : common) total += each.qz.n;
    return total;
  }

  void append_bytes(vec<std::byte>& dst) const {
    const Header                     h{sample, bits, 0, y0, native.size(), common.size()};
    const std::span<const std::byte> h_b = std::as_bytes(std::span{&h, 1});
    dst.insert(dst.end(), h_b.begin(), h_b.end());
    for (const Band& each : native) append_band(each, dst);
    for (const Band& each : common) append_band(each, dst);
  }

  static Stft from_mapped(std::byte*& at) {
    Header h{};
    std::memcpy(&h, at, sizeof(Header));
    at += sizeof(Header);
    Stft out{};
    out.sample = h.sample;
    out.bits   = h.bits;
    out.y0     = h.y0;
    out.native.reserve(h.n_native);
    for (std::uint64_t b = 0; b < h.n_native; ++b) out.native.push_back(read_band(at));
    out.common.reserve(h.n_common);
    for (std::uint64_t b = 0; b < h.n_common; ++b) out.common.push_back(read_band(at));
    return out;
  }

 private:
  static void append_band(const Band& b, vec<std::byte>& dst) {
    const std::array<Qtz, 2>         axis{b.qx, b.qz};
    const std::span<const std::byte> a_b = std::as_bytes(std::span{axis});
    const std::span<const std::byte> p_b = std::as_bytes(std::span{b.pow});
    dst.insert(dst.end(), a_b.begin(), a_b.end());
    dst.insert(dst.end(), p_b.begin(), p_b.end());
  }

  static Band read_band(std::byte*& at) {
    std::array<Qtz, 2> axis{};
    std::memcpy(axis.data(), at, sizeof(axis));
    at += sizeof(axis);
    const std::size_t n = axis[0].n * axis[1].n;
    Band              b{axis[0], axis[1], vec(n)};
    std::memcpy(b.pow.data(), at, n * sizeof(double));
    at += n * sizeof(double);
    return b;
  }
};

namespace stft {
inline std::size_t fft_size(const Qtz& sample, const Qtz& qz) {
  return std::llround(qz.rho * sample.rho);
}

inline std::size_t frame_hop(const Qtz& sample, const Qtz& qx) {
  return std::llround(sample.rho / qx.rho);
}

inline std::int64_t frame_0(const Qtz& sample, const Qtz& qx) {
  return std::llround((qx.pos - sample.pos) * sample.rho);
}

inline std::size_t bin_0(const Qtz& qz) { return std::llround(qz.pos * qz.rho); }

inline double frame_position(const Qtz& from, std::int64_t i, const Qtz& onto) {
  const double idx = i;
  const double x   = from.pos + idx / from.rho;
  return (x - onto.pos) * onto.rho;
}

inline std::pair<std::int64_t, std::int64_t>
window_range(std::int64_t n, std::int64_t w, std::int64_t s0) {
  return {std::max<std::int64_t>(0, -s0), std::min<std::int64_t>(w, n - s0)};
}

inline double crossover_step(const vec<Qtz>& qz, std::size_t boundary, double z) {
  const Qtz&   next = qz[boundary + 1];
  const double edge = next.pos;
  const double dz   = k::hann_lobe * next.step();
  const double t    = std::clamp((z - edge) / dz + 0.5, 0.0, 1.0);
  return 0.5 - 0.5 * std::cos(k::pi * t);
}

inline double band_weight(const vec<Qtz>& qz, std::size_t b, double z) {
  const double below = b == 0 ? 1.0 : crossover_step(qz, b - 1, z);
  const double above = b + 1 == qz.size() ? 0.0 : crossover_step(qz, b, z);
  return below - above;
}

inline vec<Qtz> band_bin_axis(const vec<Stft::Band>& bands) {
  vec<Qtz> qz;
  qz.reserve(bands.size());
  for (const Stft::Band& each : bands) qz.push_back(each.qz);
  return qz;
}

inline vec<std::size_t> band_row_offset(const vec<Qtz>& qz) {
  vec<std::size_t> r0{0};
  r0.reserve(qz.size() + 1);
  for (const Qtz& each : qz) r0.push_back(r0.back() + each.n);
  return r0;
}

inline vcomplex<>
frame_dft(std::span<const double> v, std::span<const double> hann, std::int64_t centre) {
  const std::int64_t w  = hann.size();
  const std::int64_t vn = v.size();
  const std::int64_t s0 = centre - w / 2;
  const auto [j0, j1]   = window_range(vn, w, s0);
  vcomplex dft(hann.size());

  for (std::int64_t j = j0; j < j1; ++j) {
    const std::size_t jj = j;
    const std::size_t ss = s0 + j;
    dft[jj]              = complex{v[ss] * hann[jj], 0.0};
  }

  fft(std::span<complex<>>(dft));
  return dft;
}

inline void overlap_add(std::span<double> v, vcomplex<> dft, std::span<const double> hann,
                        std::int64_t centre) {
  const std::int64_t w  = hann.size();
  const std::int64_t vn = v.size();
  const std::int64_t s0 = centre - w / 2;
  const auto [j0, j1]   = window_range(vn, w, s0);
  inverse_fft(std::span<complex<>>(dft));
  for (std::int64_t j = j0; j < j1; ++j) {
    const std::size_t jj = j;
    const std::size_t ss = s0 + j;
    v[ss] += dft[jj].real() * hann[jj];
  }
}

inline void
window_coverage(std::span<double> coverage, std::span<const double> hann, std::int64_t centre) {
  const std::int64_t w  = hann.size();
  const std::int64_t cn = coverage.size();
  const std::int64_t s0 = centre - w / 2;
  const auto [j0, j1]   = window_range(cn, w, s0);
  for (std::int64_t j = j0; j < j1; ++j) {
    const std::size_t jj = j;
    const std::size_t ss = s0 + j;
    coverage[ss] += hann[jj] * hann[jj];
  }
}

inline vec<Qtz> axis_octave_bin(const Qtz& qx) {
  const std::size_t nmax = std::max(Stft::min_fft_size, std::bit_floor(qx.n));
  const std::size_t nz   = nmax / 2 + 1;
  const double      zmin = ratio<double>(qx.rho, nmax);
  const double      zmax = ratio<double>(nz * qx.rho, nmax);
  const double      dx   = qx.span();
  const double      dz   = zmax - zmin;
  const double      x    = std::sqrt(dx / dz);
  const std::size_t nx   = std::max<std::size_t>(Stft::min_fft_size, x * qx.rho);
  const std::size_t nmin = std::min(nmax, std::bit_floor(nx));

  vec<Qtz> band;
  double   z1 = zmax;
  for (std::size_t n = nmin; z1 > zmin; n = std::min(2 * n, nmax)) {
    const double      z0  = n == nmax ? zmin : std::max(zmin, z1 / 2.0);
    const std::size_t raw = qx.rho * std::sqrt(dx / (z1 - z0));
    const std::size_t max = std::max(Stft::min_fft_size, raw);
    const std::size_t w   = std::clamp(std::bit_floor(max), Stft::min_fft_size, nmax);
    const std::size_t k0  = std::ceil(z0 * w / qx.rho);
    const std::size_t k1  = std::ceil(z1 * w / qx.rho);
    const double      rho = ratio<double>(w, qx.rho);
    const double      pos = k0 / rho;
    band.push_back(Qtz{k1 - k0, rho, pos});
    z1 = z0;
  }

  std::ranges::reverse(band);
  return band;
}

inline Qtz axis_full_frame(const Qtz& qx, std::size_t w) {
  const std::size_t half = w / 2;
  const std::size_t hop  = std::max<std::size_t>(1, w / Stft::hop_divisor);
  const std::size_t nx   = qx.n >= w ? (qx.n - w) / hop + 1 : 1;
  return {nx, qx.rho / hop, qx.pos + half / qx.rho};
}

inline void frame_pow_range(std::size_t i0, std::size_t i1, std::span<const double> ch_span,
                            const vec<>& hann, double energy, std::int64_t first, std::int64_t hop,
                            std::size_t k0, std::size_t nz, vec<>& dst) {
  for (std::size_t i = i0; i < i1; ++i) {
    const std::int64_t ii     = i;
    const std::int64_t centre = first + ii * hop;
    const vcomplex     dft    = frame_dft(ch_span, hann, centre);
    for (std::size_t k = 0; k < nz; ++k) dst[i * nz + k] = std::norm(dft[k0 + k]) / energy;
  }
}

inline Stft::Band frame_power(const Signal<>& mono, const Qtz& qx, const Qtz& qz) {
  const Qtz&         src_x  = mono.x_axis();
  const std::size_t  w      = fft_size(src_x, qz);
  const vec          hann   = periodic_hann(w);
  const double       energy = window_energy(hann);
  const std::int64_t x0     = frame_0(src_x, qx);
  const std::int64_t hop    = frame_hop(src_x, qx);
  const std::size_t  k0     = bin_0(qz);
  vec                pow(qx.n * qz.n, 0.0);

  in_parallel(qx.n, qx.n * w, frame_pow_range, mono.span(0), hann, energy, x0, hop, k0, qz.n, pow);
  return Stft::Band{qx, qz, std::move(pow)};
}

inline Stft::Band resample_band(const Stft::Band& src, const Qtz& target_qx) {
  const std::size_t nz = src.qz.n;
  vec               dst(target_qx.n * nz, 0.0);
  for (std::size_t i = 0; i < target_qx.n; ++i) {
    const double      x  = target_qx[i];
    const std::size_t si = src.qx.clamp_index(x);
    std::copy_n(src.pow.data() + si * nz, nz, dst.data() + i * nz);
  }

  return Stft::Band{target_qx, src.qz, std::move(dst)};
}

inline vvec<complex<>> signal_dft(const Signal<>& signal) {
  const std::size_t nx = signal.size();
  const std::size_t nc = signal.n_ch();
  const std::size_t n  = std::bit_ceil(2 * nx);
  vvec<complex<>>   whole(nc, vcomplex<>(n));
  for (std::size_t c = 0; c < nc; ++c) {
    const std::span<const double> sample = signal.span(c);
    for (std::size_t s = 0; s < nx; ++s) whole[c][s] = complex{sample[s], 0.0};
    fft(std::span<complex<>>(whole[c]));
  }

  return whole;
}

inline vvec<> band_part(const vvec<complex<>>& whole, const vec<Qtz>& qz, std::size_t b,
                        std::size_t nx, double sr) {
  const std::size_t nc = whole.size();
  const std::size_t n  = whole.front().size();
  vvec              part(nc, vec<>(nx));
  for (std::size_t c = 0; c < nc; ++c) {
    vcomplex<> band(n);
    for (std::size_t k = 0; k < n; ++k) {
      const std::size_t mirror = k <= n / 2 ? k : n - k;
      const double      z      = ratio<double>(mirror, n) * sr;
      band[k]                  = whole[c][k] * band_weight(qz, b, z);
    }

    inverse_fft(std::span<complex<>>(band));
    for (std::size_t s = 0; s < nx; ++s) part[c][s] = band[s].real();
  }

  return part;
}

inline vec<std::size_t> mask_row(const vec<Qtz>& qz, std::size_t b, std::size_t nz) {
  const vec<std::size_t> r0 = band_row_offset(qz);
  vec<std::size_t>       row(nz);
  for (std::size_t k = 0; k < nz; ++k) {
    const double z  = ratio<double>(k, 1) / qz[b].rho;
    std::size_t  bz = 0;
    while (bz + 1 < qz.size() && qz[bz + 1].pos <= z) ++bz;
    row[k] = r0[bz] + qz[bz].clamp_index(z);
  }
  return row;
}

inline void band_frame_dft(std::size_t f0, std::size_t f1, const vvec<>& part, const vec<>& hann,
                           std::int64_t first, std::int64_t hop, std::int64_t frame_i0,
                           vvec<complex<>>& framed) {
  const std::size_t nc = part.size();
  const std::size_t nz = hann.size() / 2 + 1;
  for (std::size_t f = f0; f < f1; ++f) {
    const std::int64_t ff     = f;
    const std::int64_t centre = first + (frame_i0 + ff) * hop;
    for (std::size_t c = 0; c < nc; ++c) {
      const vcomplex<> dft = frame_dft(part[c], hann, centre);
      complex<>*       dst = framed[c].data() + f * nz;
      std::copy_n(dft.data(), nz, dst);
    }
  }
}

inline void
masked_band_range(std::size_t m0, std::size_t m1, std::span<const vvec<>> mask,
                  const vvec<complex<>>& framed, const vec<>& hann, const vec<>& coverage,
                  const Qtz& band_x, const Qtz& qx, const vec<std::size_t>& row, std::int64_t first,
                  std::int64_t hop, std::int64_t frame_i0, std::size_t n_frame, bool zero_dc,
                  bool keep_dc, vec<Signal<>>& total) {
  const std::size_t nc   = framed.size();
  const std::size_t nx   = coverage.size();
  const std::size_t w    = hann.size();
  const std::size_t hf   = w / 2;
  const std::size_t nz   = hf + 1;
  const double      last = qx.n - 1;

  for (std::size_t m = m0; m < m1; ++m) {
    bool active = zero_dc && keep_dc;
    for (std::size_t k = 0; k < nz && !active; ++k)
      for (double v : mask[m][row[k]])
        if (v != 0.0) {
          active = true;
          break;
        }
    if (!active) continue;

    vvec sum_ch(nc, vec<>(nx));
    vec  gain(nz);
    for (std::size_t f = 0; f < n_frame; ++f) {
      const std::int64_t ff     = f;
      const std::int64_t i      = frame_i0 + ff;
      const std::int64_t centre = first + i * hop;
      const double       u      = std::clamp(frame_position(band_x, i, qx), 0.0, last);
      const std::size_t  i0     = u;
      const std::size_t  i1     = std::min(i0 + 1, qx.n - 1);
      const double       i0_d   = i0;
      const double       t      = u - i0_d;
      double             top    = 0.0;

      for (std::size_t k = 0; k < nz; ++k) {
        gain[k] = (1.0 - t) * mask[m][row[k]][i0] + t * mask[m][row[k]][i1];
        top     = std::max(top, gain[k]);
      }

      if (zero_dc) {
        gain[0] = keep_dc ? 1.0 : 0.0;
        top     = std::max(top, gain[0]);
      }
      if (top == 0.0) continue;

      for (std::size_t c = 0; c < nc; ++c) {
        const complex<>* src = framed[c].data() + f * nz;
        vcomplex         dft(w);
        dft[0]  = src[0] * gain[0];
        dft[hf] = src[hf] * gain[hf];
        for (std::size_t k = 1; k < hf; ++k) {
          const complex v = src[k] * gain[k];
          dft[k]          = v;
          dft[w - k]      = std::conj(v);
        }
        overlap_add(sum_ch[c], std::move(dft), hann, centre);
      }
    }

    for (std::size_t c = 0; c < nc; ++c) {
      const std::span<double> dst = total[m].span(c);
      for (std::size_t s = 0; s < nx; ++s)
        if (coverage[s] > 0.0) dst[s] += sum_ch[c][s] / coverage[s];
    }
  }
}
}

inline Stft stft_forward(const Signal<>& spc) {
  const Signal    mono   = spc.n_ch() == 1 ? spc : spc.as(ch::mono);
  const Qtz&      qx_sig = mono.x_axis();
  vec<Stft::Band> native;
  for (const Qtz& qz : stft::axis_octave_bin(qx_sig)) {
    const Qtz qx = stft::axis_full_frame(qx_sig, stft::fft_size(qx_sig, qz));
    native.push_back(stft::frame_power(mono, qx, qz));
  }

  Qtz common_qx = native.front().qx;
  for (const Stft::Band& each : native)
    if (each.qx.rho > common_qx.rho) common_qx = each.qx;

  vec<Stft::Band> common;
  common.reserve(native.size());
  for (const Stft::Band& each : native) common.push_back(stft::resample_band(each, common_qx));

  return Stft{qx_sig, mono.bit_depth(), mono.y0()[db::pow], std::move(native), std::move(common)};
}

inline vec<> stft_row_weight(const Stft& stft) {
  const double rho1 = stft.common.back().qz.rho;
  vec          weight;
  weight.reserve(stft.n_freq());
  for (const Stft::Band& each : stft.common)
    for (std::size_t f = 0; f < each.qz.n; ++f) weight.push_back(rho1 / each.qz.rho);
  return weight;
}

inline double stft_effective_cells(const Stft& stft) {
  const vec    rw     = stft_row_weight(stft);
  const double frames = stft.n_frame();
  double       total  = 0.0;
  for (double each : rw) total += each * frames;
  return total;
}

inline vec<> stft_band_residual(const Stft& stft, std::span<const double> residual) {
  const std::size_t      nx = stft.n_frame();
  const vec<Qtz>         qz = stft::band_bin_axis(stft.common);
  const vec<std::size_t> r0 = stft::band_row_offset(qz);
  vec                    mean;
  mean.reserve(stft.common.size());
  for (std::size_t b = 0; b < stft.common.size(); ++b) {
    const std::size_t             nz  = stft.common[b].qz.n;
    const std::span<const double> row = residual.subspan(r0[b], nz);
    const double                  n   = nz * nx;
    mean.push_back(sum(row) / n);
  }
  return mean;
}

inline double stft_band_level_variance(const Stft& stft) {
  double total  = 0.0;
  double square = 0.0;
  for (const Stft::Band& band : stft.common) {
    const std::size_t nx = band.qx.n;
    const std::size_t nz = band.qz.n;
    vec               mean(nz, 0.0);
    for (std::size_t t = 0; t < nx; ++t)
      for (std::size_t k = 0; k < nz; ++k) mean[k] += band.pow[t * nz + k] / nx;

    const double infl = bin_inflation(periodic_hann(stft::fft_size(stft.sample, band.qz)));
    for (double each : mean) {
      total += each;
      square += infl * each * each;
    }
  }
  return k::DbPerLn * k::DbPerLn * square / (total * total);
}

inline opt<double> stft_window_edge(const Stft& stft) {
  const std::size_t nx  = stft.n_frame();
  double            hi  = 0.0;
  bool              any = false;
  for (std::size_t b = stft.common.size(); b-- > 0;) {
    const Stft::Band& band = stft.common[b];
    const std::size_t nz   = band.qz.n;
    for (std::size_t k = nz; k-- > 0;) {
      for (std::size_t t = 0; t < nx; ++t) {
        if (band.pow[t * nz + k] > stft.y0) {
          hi  = band.qz[k] + 0.5 * band.qz.step();
          any = true;
          break;
        }
      }
      if (any) break;
    }
    if (any) break;
  }
  if (!any) return std::nullopt;
  return hi;
}

inline std::pair<vec<>, vec<>> stft_table_axes(const Stft& stft) {
  const std::size_t nz = stft.n_freq();
  vec               z;
  vec               dz;
  z.reserve(nz);
  dz.reserve(nz);
  for (const Stft::Band& band : stft.common) {
    const double step = band.qz.step();
    for (std::size_t k = 0; k < band.qz.n; ++k) {
      z.push_back(band.qz[k]);
      dz.push_back(step);
    }
  }
  return {std::move(z), std::move(dz)};
}

inline Shape2D stft_shape(const Stft& stft, std::span<const double> spectrum, double gain) {
  auto [z, dz] = stft_table_axes(stft);
  vec pow;
  pow.reserve(z.size());
  for (std::size_t i = 0; i < z.size(); ++i) pow.push_back(spectrum[i] * gain);
  return {spectral::dim::Dim2<>::from_table_pow(std::move(z), std::move(dz), std::move(pow),
                                                stft.y0)};
}

inline Shape3D stft_pow_shape(const Stft& stft) {
  const std::size_t nx = stft.n_frame();
  const std::size_t nz = stft.n_freq();
  auto [z, dz]         = stft_table_axes(stft);

  vec         pow(nx * nz, 0.0);
  std::size_t row_off = 0;
  for (const Stft::Band& band : stft.common) {
    const std::size_t bnz = band.qz.n;
    for (std::size_t t = 0; t < nx; ++t)
      for (std::size_t k = 0; k < bnz; ++k) pow[t * nz + row_off + k] = band.pow[t * bnz + k];
    row_off += bnz;
  }

  return {spectral::dim::Dim3<double, 0>::from_table_pow(stft.common.front().qx, std::move(z),
                                                         std::move(dz), std::move(pow), stft.y0)};
}

inline std::pair<Qtz, vec<double>>
stft_oct_density(const Stft& stft, std::span<const double> spectrum) {
  const vec<Qtz>    qz    = stft::band_bin_axis(stft.common);
  const double      z_lo  = qz.front().lo();
  const double      z_hi  = qz.back().hi();
  const double      o0    = std::log2(z_lo);
  const double      o1    = std::log2(z_hi);
  const double      rho_z = k::semioct;
  const std::size_t n_o   = std::ceil(std::max(0.0, (o1 - o0) * rho_z));
  const Qtz         oct{std::max<std::size_t>(1, n_o), rho_z, o0};
  vec               density(oct.n, 0.0);
  std::size_t       idx = 0;

  for (const Stft::Band& band : stft.common) {
    const double dz = band.qz.step();
    for (std::size_t k = 0; k < band.qz.n; ++k) {
      const double c   = band.qz[k];
      const double lo  = std::max(c - 0.5 * dz, 0.5 * c);
      const double hi  = c + 0.5 * dz;
      const double a0  = std::log2(lo);
      const double a1  = std::log2(hi);
      const double w   = a1 - a0;
      const double lvl = w > 0.0 ? spectrum[idx] / w : 0.0;
      spectral::axis::Octave<double>::spread(a0, a1, lvl, oct, density);
      ++idx;
    }
  }

  return {oct, std::move(density)};
}

inline Stft stft_row_layer(const Stft& base, const vvec<>& row) {
  Stft layer{base.sample, base.bits, base.y0, base.native, {}};
  layer.common.reserve(base.common.size());
  std::size_t r0 = 0;
  for (const Stft::Band& each : base.common) {
    const std::size_t nx = each.qx.n;
    const std::size_t nz = each.qz.n;
    vec               pow(nx * nz, 0.0);
    for (std::size_t t = 0; t < nx; ++t)
      for (std::size_t k = 0; k < nz; ++k) pow[t * nz + k] = std::max(0.0, row[r0 + k][t]);
    layer.common.push_back(Stft::Band{each.qx, each.qz, std::move(pow)});
    r0 += nz;
  }
  return layer;
}

inline vec<Signal<>> stft_mask_signal(const Signal<>& signal, const Stft& stft,
                                      std::span<const vvec<>> mask, bool keep_dc) {
  const std::size_t nx = signal.size();
  const std::size_t nc = signal.n_ch();
  const std::size_t nm = mask.size();
  vec<Signal<>>     total;
  total.reserve(nm);
  for (std::size_t m = 0; m < nm; ++m) total.push_back(signal.blank());

  const Qtz&            qx    = stft.common.front().qx;
  const vec<Qtz>        qz    = stft::band_bin_axis(stft.native);
  const vvec<complex<>> whole = stft::signal_dft(signal);
  const double          sr    = signal.x_axis().rho;
  const std::int64_t    nx_i  = nx;

  for (std::size_t b = 0; b < stft.native.size(); ++b) {
    const Qtz&             band_x = stft.native[b].qx;
    const std::size_t      w      = stft::fft_size(stft.sample, qz[b]);
    const std::size_t      half   = w / 2;
    const std::int64_t     half_i = half;
    const std::size_t      nz     = half + 1;
    const vec              hann   = periodic_hann(w);
    const std::int64_t     i      = stft::frame_0(stft.sample, band_x);
    const std::int64_t     hop    = stft::frame_hop(stft.sample, band_x);
    const vec<std::size_t> row    = stft::mask_row(qz, b, nz);

    std::int64_t i0 = 0;
    while (i + (i0 - 1) * hop + half_i > 0) --i0;
    while (i + i0 * hop + half_i <= 0) ++i0;
    std::int64_t i1 = band_x.n;
    while (i + i1 * hop - half_i < nx_i) ++i1;
    while (i1 > i0 && i + (i1 - 1) * hop - half_i >= nx_i) --i1;
    if (i1 <= i0) continue;

    const std::size_t ni   = i1 - i0;
    const vvec        part = stft::band_part(whole, qz, b, nx, sr);
    vec               cov(nx, 0.0);
    for (std::int64_t f = i0; f < i1; ++f) stft::window_coverage(cov, hann, i + f * hop);

    vvec<complex<>> frame(nc, vcomplex(ni * nz));
    in_parallel(ni, ni * w * nc, stft::band_frame_dft, part, hann, i, hop, i0, frame);
    in_parallel(nm, nm * ni * w * nc, stft::masked_band_range, mask, frame, hann, cov, band_x, qx,
                row, i, hop, i0, ni, b == 0, keep_dc, total);
  }

  return total;
}

// ********************************************************
// *** [MEYER] C2 TIGHT-FRAME FILTERBANK ******************
// ********************************************************

struct Meyer {
  struct Spec {};

  struct Header {
    Qtz           sample{};
    Qtz           qx{};
    Qtz           qz{};
    std::int32_t  bits{};
    std::uint32_t pad{};
    double        y0{};
    std::size_t   block{};
    std::size_t   nz{};
    std::size_t   nx{};
    std::size_t   x{};
  };

  Header head{};

  std::shared_ptr<vcomplex<>> own{};
  std::span<const complex<>>  y{};

  std::size_t n_frame() const { return head.qx.n; }
  std::size_t n_audible() const { return head.qz.n; }

  spectral::dim::Dim3<double, 0> shape() const {
    spectral::axis::Axis<>                    axis{spectral::axis::OctaveHz<double>(head.qz, true)};
    spectral::dim::Dim3<double, 0>::Overlap3D o3d{y, head.block, head.nx, head.x, head.nz};
    return {head.qx, axis, o3d, head.y0, 0, head.qx.n, 0, head.nz, own};
  }

  spectral::dim::Dim3<double, 0> audible() const {
    spectral::axis::Axis<> axis{spectral::axis::OctaveHz<double>(head.qz, false)};
    spectral::dim::Dim3<double, 0>::Overlap3D o3d{y, head.block, head.nx, head.x, head.nz};
    return {head.qx, axis, o3d, head.y0, 0, head.qx.n, 1, head.nz, own};
  }

  void append_bytes(vec<std::byte>& dst) const {
    const std::span<const std::byte> h_b   = std::as_bytes(std::span{&head, 1});
    const std::span<const std::byte> y_b   = std::as_bytes(y);
    const std::size_t                start = dst.size();
    dst.resize(start + h_b.size() + y_b.size());
    std::byte* at = dst.data() + start;
    std::memcpy(at, h_b.data(), h_b.size());
    at += h_b.size();
    std::memcpy(at, y_b.data(), y_b.size());
  }

  static Meyer from_mapped(std::byte*& at) {
    Meyer grid{};
    std::memcpy(&grid.head, at, sizeof(Header));
    at += sizeof(Header);
    const std::size_t      tot = grid.head.block * grid.head.nx * grid.head.nz;
    const complex<>* const ptr = std::start_lifetime_as_array<complex<>>(at, tot);
    grid.y                     = std::span<const complex<>>(ptr, tot);
    at += tot * sizeof(complex<>);
    return grid;
  }
};

namespace meyer {
inline constexpr std::size_t max_nx = 16384;
inline constexpr std::size_t hop    = max_nx / 2;
inline constexpr std::size_t nz_dft = max_nx / 2 + 1;

constexpr std::size_t max_nz() {
  const std::size_t n_oct   = std::countr_zero(max_nx / 2);
  const std::size_t per_oct = k::semioct;
  return 2 + n_oct * per_oct;
}

constexpr std::size_t decimation() {
  const double exp  = (-2.0 / k::semioct) * std::numbers::ln2;
  double       rat  = 1.0;
  double       term = 1.0;
  for (std::size_t i = 1; i <= 18; ++i) {
    term *= exp / i;
    rat += term;
  }

  const std::size_t hf    = max_nx / 2;
  const double      width = hf * (1.0 - rat);
  const std::size_t whole = width;
  const std::size_t span  = whole + (width > whole) + 2;
  std::size_t       dec   = 1;
  while ((max_nx / (dec * 2)) >= span && (max_nx % (dec * 2)) == 0) dec *= 2;
  return dec;
}

inline constexpr std::size_t dec       = decimation();
inline constexpr std::size_t frame_nx  = max_nx / dec;
inline constexpr std::size_t hop_frame = hop / dec;
inline constexpr std::size_t cap_nz    = max_nz();

struct Codec {
  double                          sr{};
  std::size_t                     nz{};
  Qtz                             qz{};
  std::array<std::size_t, cap_nz> band_m0{};
  std::array<std::size_t, cap_nz> band_m1{};
  std::array<std::size_t, nz_dft> bin_b0{};
  std::array<std::size_t, nz_dft> bin_b1{};
  std::array<double, nz_dft>      bin_w0{};
  std::array<double, nz_dft>      bin_w1{};
  std::array<double, hop>         fade_in{};
  std::array<double, hop>         fade_out{};
  std::array<complex<>, max_nx>   twiddle{};
  std::array<complex<>, max_nx>   spec{};
  std::array<complex<>, frame_nx> frame_buf{};
  std::array<complex<>, max_nx>   rec{};

  static constexpr std::size_t block_count(std::size_t nx) {
    return nx <= max_nx ? 1 : (nx - max_nx + hop - 1) / hop + 1;
  }

  void dft_forward(std::span<complex<>> x) const {
    const std::size_t n = x.size();
    bit_reverse(x);
    for (std::size_t w = 2; w <= n; w <<= 1) {
      const std::size_t hf = w / 2;
      const complex<>*  tw = twiddle.data() + hf;
      for (std::size_t i = 0; i < n; i += w) {
        for (std::size_t j = 0; j < hf; ++j) {
          const complex even = x[i + j];
          const complex odd  = x[i + j + hf] * tw[j];
          x[i + j]           = even + odd;
          x[i + j + hf]      = even - odd;
        }
      }
    }
  }

  void dft_inverse(std::span<complex<>> x) const {
    for (complex<>& each : x) each = std::conj(each);
    dft_forward(x);
    const double scale = 1.0 / x.size();
    for (complex<>& each : x) each = std::conj(each) * scale;
  }

  void init_sr(double sample_rate) {
    sr                        = sample_rate;
    const double      df      = sr / max_nx;
    const double      z1      = 0.5 * sr;
    const double      z0      = std::min(z1, std::max(k::flooraud, df));
    const double      o0      = std::log2(z0);
    const double      rho_z   = k::semioct;
    const double      step    = 1.0 / rho_z;
    const std::size_t nz_step = std::ceil(std::max(0.0, std::log2(z1 / z0)) * rho_z);
    const std::size_t nz_oct  = nz_step + 1;

    nz = 1 + nz_oct;
    qz = Qtz{nz_oct, rho_z, o0};

    band_m0.fill(nz_dft);
    band_m1.fill(0);

    for (std::size_t m = 0; m < nz_dft; ++m) {
      std::size_t b0 = 0;
      std::size_t b1 = 0;
      double      w0 = 0.0;
      double      w1 = 0.0;

      if (m == 0) {
        b0 = 0;
        w0 = 1.0;
      }

      else {
        const double oct = std::log2(m * df);
        if (oct <= o0 - step) {
          b0 = 0;
          w0 = 1.0;
        }

        else if (oct < o0) {
          const double d = (o0 - oct) * rho_z;
          const double t = k::hfpi * meyer_transition(d);
          b0             = 0;
          w0             = std::sin(t);
          b1             = 1;
          w1             = std::cos(t);
        }

        else {
          const double      pos = (oct - o0) * rho_z;
          const std::size_t idx = std::floor(pos);
          if (idx + 1 >= nz_oct) {
            b0 = nz_oct;
            w0 = 1.0;
          }

          else {
            const double u = pos - idx;
            const double t = k::hfpi * meyer_transition(u);
            b0             = 1 + idx;
            w0             = std::cos(t);
            b1             = 2 + idx;
            w1             = std::sin(t);
          }
        }
      }

      bin_b0[m] = b0;
      bin_b1[m] = b1;
      bin_w0[m] = w0;
      bin_w1[m] = w1;

      if (w0 > 0.0) {
        band_m0[b0] = std::min(band_m0[b0], m);
        band_m1[b0] = std::max(band_m1[b0], m + 1);
      }

      if (w1 > 0.0) {
        band_m0[b1] = std::min(band_m0[b1], m);
        band_m1[b1] = std::max(band_m1[b1], m + 1);
      }
    }

    for (std::size_t j = 0; j < hop; ++j) {
      const double u = (j + 0.5) / hop;
      const double t = k::hfpi * meyer_transition(u);
      fade_in[j]     = std::sin(t);
      fade_out[j]    = std::cos(t);
    }

    for (std::size_t w = 2; w <= max_nx; w <<= 1) {
      const std::size_t hf = w / 2;
      for (std::size_t j = 0; j < hf; ++j) twiddle[hf + j] = std::polar(1.0, -k::tau * j / w);
    }
  }

  double window_gain(std::size_t j, bool first, bool last) const {
    if (j < hop) return first ? 1.0 : fade_in[j];
    return last ? 1.0 : fade_out[j - hop];
  }

  void forward_block(std::size_t b, std::size_t n_block, std::span<const double> ch_src,
                     std::span<complex<>> dst) {
    const std::size_t x0    = b * hop;
    const std::size_t nx    = std::min(max_nx, ch_src.size() - x0);
    const bool        first = b == 0;
    const bool        last  = b + 1 == n_block;

    for (std::size_t j = 0; j < nx; ++j)
      spec[j] = complex<>{ch_src[x0 + j] * window_gain(j, first, last), 0.0};
    for (std::size_t j = nx; j < max_nx; ++j) spec[j] = {0.0, 0.0};

    const double dec_scale = 1.0 / dec;
    dft_forward(spec);

    for (std::size_t k = 0; k < nz; ++k) {
      const std::size_t m0 = band_m0[k];
      const std::size_t m1 = band_m1[k];
      if (m0 >= m1) {
        for (std::size_t t = 0; t < frame_nx; ++t) dst[t * nz + k] = {0.0, 0.0};
        continue;
      }

      frame_buf.fill({0.0, 0.0});
      for (std::size_t m = m0; m < m1; ++m) {
        const double w = (bin_b0[m] == k) ? bin_w0[m] : ((bin_b1[m] == k) ? bin_w1[m] : 0.0);
        if (!(w > 0.0)) continue;
        const double scale      = (m > 0 && m + 1 < nz_dft) ? k::sqrt2 : 1.0;
        frame_buf[m % frame_nx] = spec[m] * (scale * w);
      }
      dft_inverse(frame_buf);
      for (std::size_t t = 0; t < frame_nx; ++t) dst[t * nz + k] = frame_buf[t] * dec_scale;
    }
  }

  void inverse_add_block(std::size_t b, std::size_t n_block, std::span<const complex<>> blk,
                         std::span<double> ch_dst) {
    const std::size_t x0        = b * hop;
    const std::size_t nx        = std::min(max_nx, ch_dst.size() - x0);
    const bool        first     = b == 0;
    const bool        last      = b + 1 == n_block;
    const double      dec_scale = dec;

    rec.fill({0.0, 0.0});
    for (std::size_t k = 0; k < nz; ++k) {
      const std::size_t m0 = band_m0[k];
      const std::size_t m1 = band_m1[k];
      if (m0 >= m1) continue;
      for (std::size_t t = 0; t < frame_nx; ++t) frame_buf[t] = blk[t * nz + k];
      dft_forward(frame_buf);
      for (std::size_t m = m0; m < m1; ++m) {
        const double w = (bin_b0[m] == k) ? bin_w0[m] : ((bin_b1[m] == k) ? bin_w1[m] : 0.0);
        if (!(w > 0.0)) continue;
        const double inv_scale = (m > 0 && m + 1 < nz_dft) ? (1.0 / k::sqrt2) : 1.0;
        rec[m] += frame_buf[m % frame_nx] * (inv_scale * w * dec_scale);
      }
    }

    for (std::size_t m = 1; m + 1 < nz_dft; ++m) rec[max_nx - m] = std::conj(rec[m]);

    dft_inverse(rec);

    for (std::size_t j = 0; j < nx; ++j)
      ch_dst[x0 + j] += rec[j].real() * window_gain(j, first, last);
  }
};

inline void quantize_range(std::size_t b0, std::size_t b1, std::size_t n_block, double sr,
                           std::span<const double> ch_src, std::size_t nz, vec<complex<>>& dst) {
  std::unique_ptr<Codec> worker = std::make_unique<Codec>();
  worker->init_sr(sr);
  const std::size_t b_step = frame_nx * nz;
  for (std::size_t b = b0; b < b1; ++b)
    worker->forward_block(b, n_block, ch_src,
                          std::span<complex<>>(dst.data() + b * b_step, b_step));
}
}

inline Meyer meyer_forward(const Signal<>& spc) {
  const Signal                  mono  = spc.n_ch() == 1 ? spc : spc.as(ch::mono);
  const Qtz&                    x     = mono.x_axis();
  const std::size_t             n     = meyer::Codec::block_count(x.n);
  std::unique_ptr<meyer::Codec> setup = std::make_unique<meyer::Codec>();
  setup->init_sr(x.rho);

  const std::size_t nx = (x.n + meyer::dec - 1) / meyer::dec;
  const Qtz         qx{nx, x.rho / meyer::dec, x.pos};
  const std::size_t total = n * meyer::frame_nx * setup->nz;

  std::shared_ptr<vcomplex<>> own = std::make_shared<vec<complex<>>>(total);
  in_parallel(n, n * meyer::max_nx * setup->nz, meyer::quantize_range, n, x.rho, mono.span(0),
              setup->nz, *own);

  const Meyer::Header head{
    .sample = x,
    .qx     = qx,
    .qz     = setup->qz,
    .bits   = mono.bit_depth(),
    .pad    = 0,
    .y0     = mono.y0()[db::pow],
    .block  = n,
    .nz     = setup->nz,
    .nx     = meyer::frame_nx,
    .x      = meyer::hop_frame,
  };
  return Meyer{head, own, *own};
}

inline Signal<> meyer_inverse(const Meyer& grid) {
  Signal                        dst{grid.head.sample, grid.head.bits, db::wave, 1};
  std::unique_ptr<meyer::Codec> exec = std::make_unique<meyer::Codec>();
  exec->init_sr(grid.head.sample.rho);
  const std::size_t       b_step = grid.head.nx * grid.head.nz;
  const std::span<double> ch_dst = dst.span(0);
  for (std::size_t b = 0; b < grid.head.block; ++b)
    exec->inverse_add_block(b, grid.head.block, grid.y.subspan(b * b_step, b_step), ch_dst);
  return dst;
}

inline Meyer meyer_mask_grid(const Meyer& src, const vvec<>& weight, bool keep_dc) {
  std::shared_ptr<vcomplex<>> buf    = std::make_shared<vec<complex<>>>(src.y.begin(), src.y.end());
  const std::size_t           nz     = src.head.nz;
  const std::size_t           na     = src.n_audible();
  const std::size_t           nf     = src.n_frame();
  const std::size_t           b_step = src.head.nx * nz;
  for (std::size_t b = 0; b < src.head.block; ++b) {
    complex<>*        blk = buf->data() + b * b_step;
    const std::size_t f0  = b * src.head.x;
    for (std::size_t t = 0; t < src.head.nx; ++t) {
      const std::size_t f = std::min(f0 + t, nf - 1);
      if (!keep_dc) blk[t * nz] = {0.0, 0.0};
      for (std::size_t k = 0; k < na; ++k) blk[t * nz + (1 + k)] *= weight[k][f];
    }
  }
  return Meyer{src.head, buf, *buf};
}

inline vec<> meyer_row_weight(const Meyer& grid) { return vec<>(grid.n_audible(), 1.0); }

inline double meyer_effective_cells(const Meyer& grid) {
  const double plane = grid.n_audible() * grid.n_frame();
  return plane / k::meyer_inf;
}

inline vec<> meyer_band_residual(const Meyer& grid, std::span<const double> residual) {
  const std::size_t nx      = grid.n_frame();
  const std::size_t nz      = residual.size();
  const std::size_t per_oct = k::semioct;
  vec               mean;
  for (std::size_t f0 = 0; f0 < nz; f0 += per_oct) {
    const std::size_t             f1   = std::min(nz, f0 + per_oct);
    const std::span<const double> rows = residual.subspan(f0, f1 - f0);
    const double                  n    = (f1 - f0) * nx;
    mean.push_back(sum(rows) / n);
  }
  return mean;
}

inline double meyer_band_level_variance(const Meyer& grid) {
  const SpectralShape sp{grid.audible()};
  const std::size_t   nx = sp.nx();
  const std::size_t   nz = sp.nz();
  vec                 mean(nz, 0.0);
  for (std::size_t t = 0; t < nx; ++t) {
    const SpectralShape frame = sp.xz0(t);
    for (std::size_t f = 0; f < nz; ++f) mean[f] += frame.bin_power(f) / nx;
  }
  double total  = 0.0;
  double square = 0.0;
  for (double each : mean) {
    total += each;
    square += k::meyer_inf * each * each;
  }
  return k::DbPerLn * k::DbPerLn * square / (total * total);
}

inline opt<double> meyer_window_edge(const Meyer& grid) {
  const SpectralShape sp{grid.audible()};
  const std::size_t   nx  = sp.nx();
  const std::size_t   nz  = sp.nz();
  const double        y0  = sp.y0();
  std::size_t         hi  = 0;
  bool                any = false;
  for (std::size_t t = 0; t < nx; ++t) {
    const SpectralShape frame = sp.xz0(t);
    for (std::size_t k = nz; k-- > hi;) {
      if (frame.bin_power(k) > y0) {
        hi  = k;
        any = true;
        break;
      }
    }
  }
  if (!any) return std::nullopt;
  const SpectralShape frame = sp.xz0(0);
  return frame.z(hi) + 0.5 * frame.dz(hi);
}

inline Shape2D meyer_shape(const Meyer& grid, std::span<const double> spectrum, double gain) {
  vec power(spectrum.size());
  for (std::size_t f = 0; f < spectrum.size(); ++f) power[f] = spectrum[f] * gain;
  return {spectral::dim::Dim2<double>::from_power(grid.head.qz, std::move(power), grid.head.y0)};
}

// ********************************************************
// *** [TIME-FREQUENCY] VARIANT & DISPATCH ****************
// ********************************************************
using Transform     = std::variant<Stft::Spec, Meyer::Spec>;
using TimeFrequency = std::variant<Stft, Meyer>;

inline Transform spec_of(const TimeFrequency& tf) {
  if (std::get_if<Stft>(&tf) != nullptr) return Transform{Stft::Spec{}};
  return Transform{Meyer::Spec{}};
}

inline TimeFrequency forward(const Signal<>& mono, const Transform& spec = {}) {
  if (std::get_if<Stft::Spec>(&spec) != nullptr) return TimeFrequency{stft_forward(mono)};
  return TimeFrequency{meyer_forward(mono)};
}

inline Qtz time_axis(const TimeFrequency& tf) {
  if (const Stft* s = std::get_if<Stft>(&tf)) return s->common.front().qx;
  return std::get<Meyer>(tf).head.qx;
}

inline Qtz sample_axis(const TimeFrequency& tf) {
  if (const Stft* s = std::get_if<Stft>(&tf)) return s->sample;
  return std::get<Meyer>(tf).head.sample;
}

inline std::int32_t bit_depth(const TimeFrequency& tf) {
  if (const Stft* s = std::get_if<Stft>(&tf)) return s->bits;
  return std::get<Meyer>(tf).head.bits;
}

inline double noise_floor(const TimeFrequency& tf) {
  if (const Stft* s = std::get_if<Stft>(&tf)) return s->y0;
  return std::get<Meyer>(tf).head.y0;
}

inline std::size_t n_freq(const TimeFrequency& tf) {
  if (const Stft* s = std::get_if<Stft>(&tf)) return s->n_freq();
  return std::get<Meyer>(tf).n_audible();
}

inline opt<double> window_edge(const TimeFrequency& tf) {
  if (const Stft* s = std::get_if<Stft>(&tf)) return stft_window_edge(*s);
  return meyer_window_edge(std::get<Meyer>(tf));
}

inline vec<> row_weight(const TimeFrequency& tf) {
  if (const Stft* s = std::get_if<Stft>(&tf)) return stft_row_weight(*s);
  return meyer_row_weight(std::get<Meyer>(tf));
}

inline double effective_cells(const TimeFrequency& tf) {
  if (const Stft* s = std::get_if<Stft>(&tf)) return stft_effective_cells(*s);
  return meyer_effective_cells(std::get<Meyer>(tf));
}

inline vec<> band_residual(const TimeFrequency& tf, std::span<const double> residual) {
  if (const Stft* s = std::get_if<Stft>(&tf)) return stft_band_residual(*s, residual);
  return meyer_band_residual(std::get<Meyer>(tf), residual);
}

inline double band_level_variance(const TimeFrequency& tf) {
  if (const Stft* s = std::get_if<Stft>(&tf)) return stft_band_level_variance(*s);
  return meyer_band_level_variance(std::get<Meyer>(tf));
}

inline Shape2D shape(const TimeFrequency& tf, std::span<const double> spectrum, double gain) {
  if (const Stft* s = std::get_if<Stft>(&tf)) return stft_shape(*s, spectrum, gain);
  return meyer_shape(std::get<Meyer>(tf), spectrum, gain);
}

inline Shape3D power_shape(const TimeFrequency& tf) {
  if (const Stft* s = std::get_if<Stft>(&tf)) return stft_pow_shape(*s);
  return {std::get<Meyer>(tf).audible()};
}

inline std::pair<Qtz, vec<double>>
oct_density(const TimeFrequency& tf, std::span<const double> spectrum) {
  if (const Stft* s = std::get_if<Stft>(&tf)) return stft_oct_density(*s, spectrum);
  const Meyer& m = std::get<Meyer>(tf);
  return {m.head.qz, vec<double>(spectrum.begin(), spectrum.end())};
}

inline vec<Signal<>> mask_signal(const Signal<>& mono, const TimeFrequency& tf,
                                 std::span<const vvec<>> masks, bool keep_dc = false) {
  if (const Stft* s = std::get_if<Stft>(&tf)) return stft_mask_signal(mono, *s, masks, keep_dc);
  const Meyer&  m = std::get<Meyer>(tf);
  vec<Signal<>> out;
  out.reserve(masks.size());
  for (const vvec<>& w : masks) out.push_back(meyer_inverse(meyer_mask_grid(m, w, keep_dc)));
  return out;
}

inline TimeFrequency
layer_tf(const TimeFrequency& tf, const vvec<>& row_pow, const vvec<>& meyer_weight, bool keep_dc) {
  if (const Stft* s = std::get_if<Stft>(&tf)) return TimeFrequency{stft_row_layer(*s, row_pow)};
  return TimeFrequency{meyer_mask_grid(std::get<Meyer>(tf), meyer_weight, keep_dc)};
}

inline void append_bytes(const TimeFrequency& tf, vec<std::byte>& dst) {
  const std::uint64_t              tag = std::get_if<Stft>(&tf) != nullptr ? 0 : 1;
  const std::span<const std::byte> t_b = std::as_bytes(std::span{&tag, 1});
  dst.insert(dst.end(), t_b.begin(), t_b.end());
  if (const Stft* s = std::get_if<Stft>(&tf)) {
    s->append_bytes(dst);
    return;
  }
  std::get<Meyer>(tf).append_bytes(dst);
}

inline TimeFrequency from_mapped_tf(std::byte*& at) {
  std::uint64_t tag{};
  std::memcpy(&tag, at, sizeof(tag));
  at += sizeof(tag);
  if (tag == 0) return TimeFrequency{Stft::from_mapped(at)};
  return TimeFrequency{Meyer::from_mapped(at)};
}

}
