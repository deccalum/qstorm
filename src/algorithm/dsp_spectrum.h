#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include "algorithm/axis_quantizer.h"
#include "algorithm/dsp_window.h"
#include "algorithm/math_constant.h"
#include "algorithm/math_scalar.h"
#include "algorithm/math_solver.h"

namespace qstorm::algorithm {
inline constexpr double hann_main_lobe = 4.0;

inline double crossover_step(const vec<Qtz>& qz, size_t boundary, double z) {
  const Qtz&   next = qz[boundary + 1];
  const double edge = next.pos;
  const double dz   = hann_main_lobe * next.step();
  const double t    = std::clamp((z - edge) / dz + 0.5, 0.0, 1.0);
  return 0.5 - 0.5 * std::cos(k::pi * t);
}

inline double band_weight(const vec<Qtz>& qz, size_t b, double z) {
  const double below = b == 0 ? 1.0 : crossover_step(qz, b - 1, z);
  const double above = b + 1 == qz.size() ? 0.0 : crossover_step(qz, b, z);
  return below - above;
}

template <typename X>
void fft(std::span<std::complex<X>> x) {
  const size_t n = x.size();
  for (size_t i = 1, j = 0; i < n; i++) {
    size_t bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) std::swap(x[i], x[j]);
  }

  for (size_t w = 2; w <= n; w <<= 1) {
    const size_t          hf    = w / 2;
    const X               angle = -2 * std::numbers::pi_v<X> / w;
    const std::complex<X> step  = std::polar(X{1}, angle);
    for (size_t i = 0; i < n; i += w) {
      std::complex<X> twiddle = 1;
      for (size_t j = 0; j < hf; j++) {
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
  const X n = x.size();
  for (std::complex<X>& each : x) each = std::conj(each) / n;
}

inline vcomplex<> pad_transform(const vec<>& row) {
  vcomplex<> x(std::bit_ceil(2 * row.size()));
  for (size_t n = 0; n < row.size(); ++n) x[n] = row[n];
  fft(std::span<std::complex<double>>(x));
  return x;
}

inline vec<> linear_corr(const vcomplex<>& a, const vcomplex<>& b) {
  const size_t n = a.size();
  vcomplex<>   sab(n);
  for (size_t i = 0; i < n; ++i) sab[i] = std::conj(a[i]) * b[i];
  inverse_fft(std::span<std::complex<double>>(sab));
  vec lag(n);
  for (size_t i = 0; i < n; ++i) lag[i] = sab[i].real();
  return lag;
}

inline vec<> circular_corr(const vcomplex<>& a, const vcomplex<>& b, size_t n) {
  const vec    lag = linear_corr(a, b);
  const size_t pad = lag.size();
  vec          circular(n);
  for (size_t i = 0; i < n; ++i) circular[i] = lag[i] + lag[pad + i - n];
  return circular;
}

inline size_t autocorr_width(const vec<>& autocorr) {
  size_t lag = 1;
  while (lag < autocorr.size() && autocorr[lag] > 0.0) ++lag;
  return lag;
}

inline double density_offset(const Qtz& qz) { return 10.0 * std::log10(qz.rho); }

inline k::pt<> spectral_peak(const zvec<>& band) {
  double arg = 0.0;
  double y1  = -k::INF<>;
  for (const Spectrum<>& each : band) {
    const double dy = density_offset(each.z_axis());

    for (auto [z, y] : each.frame(0)) {
      const double lvl = y + dy;
      if (lvl <= y1) continue;
      y1  = lvl;
      arg = z;
    }
  }

  return {arg, y1};
}

inline double spectral_centroid(const zvec<>& band) {
  vec freq;
  vec power;
  for (const Spectrum<>& each : band) {
    for (auto [z, y] : each.frame(0)) {
      freq.push_back(z);
      power.push_back(y[db::pow]);
    }
  }
  return weighted_average(freq, power);
}

inline double spectral_spread(const zvec<>& band, double centroid) {
  vec square;
  vec power;
  for (const Spectrum<>& each : band) {
    for (auto [z, y] : each.frame(0)) {
      const double dz = z - centroid;
      square.push_back(dz * dz);
      power.push_back(y[db::pow]);
    }
  }
  return std::sqrt(weighted_average(square, power));
}

inline double spectral_tilt(const zvec<>& band) {
  vec oct;
  vec lvl;
  for (const Spectrum<>& each : band) {
    const double y0 = each.y0();
    const double dy = density_offset(each.z_axis());
    for (auto [z, y] : each.frame(0)) {
      if (y <= y0) continue;
      oct.push_back(std::log2(z));
      lvl.push_back(y + dy);
    }
  }
  return slope(oct, lvl);
}

inline double spectral_flatness(const zvec<>& band) {
  double dz_tot  = 0.0;
  double log_tot = 0.0;
  double tot     = 0.0;
  for (const Spectrum<>& each : band) {
    const double y0 = each.y0();
    const double dz = each.z_axis().step();
    for (auto [z, y] : each.frame(0)) {
      (void)z;
      if (y <= y0) continue;
      const double power = y[db::pow];
      dz_tot += dz;
      log_tot += dz * std::log(power / dz);
      tot += power;
    }
  }
  const double geometric  = std::exp(log_tot / dz_tot);
  const double arithmetic = tot / dz_tot;
  return geometric / arithmetic;
}

inline std::optional<double> spectral_level(const zvec<>& band) {
  vec lvl;
  vec oct;
  for (const Spectrum<>& each : band) {
    const double y0 = each.y0();
    const double dz = each.z_axis().step();
    const double dy = density_offset(each.z_axis());
    for (auto [z, y] : each.frame(0)) {
      if (y <= y0) continue;
      lvl.push_back(y + dy);
      oct.push_back(std::log2((z + dz / 2.0) / (z - dz / 2.0)));
    }
  }
  return otsus_method(lvl, oct, k::Lin);
}

inline k::pt<> spectral_edge(const zvec<>& band, double level) {
  double z0 = k::INF<>;
  double z1 = 0.0;
  for (const Spectrum<>& each : band) {
    const double dy = density_offset(each.z_axis());
    for (auto [z, y] : each.frame(0)) {
      if (y + dy < level) continue;
      z0 = std::min<double>(z0, z);
      z1 = std::max<double>(z1, z);
    }
  }
  return {z0, z1};
}

inline Qtz octave_axis(const zvec<>& band) {
  double zmin = k::INF<>;
  double zmax = -k::INF<>;
  double rho  = 0.0;
  for (const Spectrum<>& each : band) {
    const Qtz&   qz = each.z_axis();
    const double dz = qz.step();
    const double z0 = std::log2(qz.pos - dz / 2.0);
    const double z1 = std::log2(qz.pos + (qz.n - 0.5) * dz);

    zmin = std::min(zmin, z0);
    zmax = std::max(zmax, z1);
    rho  = std::max(rho, qz.n / (z1 - z0));
  }
  const size_t n = static_cast<size_t>(std::ceil((zmax - zmin) * rho));
  return {n, rho, zmin};
}

inline vec<Qtz> band_bin_axis(const zvec<>& band) {
  vec<Qtz> qz;
  for (const Spectrum<>& each : band) qz.push_back(each.z_axis());
  return qz;
}

inline vec<size_t> band_row_offset(const vec<Qtz>& qz) {
  vec<size_t> r0{0};
  for (const Qtz& each : qz) r0.push_back(r0.back() + each.n);
  return r0;
}

inline vec<> row_frequency(const vec<Qtz>& qz) {
  vec freq;
  for (const Qtz& each : qz)
    for (double z : each) freq.push_back(z);
  return freq;
}

inline vec<> row_width(const vec<Qtz>& qz) {
  vec width;
  for (const Qtz& each : qz) {
    const double dz = each.step();
    for (size_t k = 0; k < each.n; ++k) width.push_back(dz);
  }
  return width;
}

inline vec<> band_row_weight(const zvec<>& stft) {
  const double rho1 = stft.back().z_axis().rho;
  vec          weight;
  for (const Spectrum<>& each : stft)
    for (size_t f = 0; f < each.n_bin(); ++f) weight.push_back(rho1 / each.z_axis().rho);
  return weight;
}

inline vec<> frequency_weight(const zvec<>& stft, const hzWht& zw, hz centre,
                              std::optional<double> octave_rho = std::nullopt) {
  vec<> weight;
  for (const Spectrum<>& each : stft) {
    const double rho = octave_rho.value_or(each.z_axis().rho);
    for (double z : each.z_axis()) weight.push_back(zw[hz{z}, centre, rho, octave_rho.has_value()]);
  }
  return weight;
}

inline vec<> frame_weight(const Qtz& qx, const msWht& xw, ms xc) {
  vec<> weight;
  for (double x : qx) weight.push_back(xw[ms{x}, xc, qx.rho]);
  return weight;
}

inline double
measured_cells(const vec<>& row_weight, const Qtz& qx, const msWht& weight, ms centre) {
  const double frames  = sum(frame_weight(qx, weight, centre));
  double       measure = 0.0;
  for (double each : row_weight) measure += each * frames;
  return measure;
}

inline vec<> band_freq_weight(const zvec<>& band, const hzWht& zw, hz zc) {
  const vec<> row = band_row_weight(band);
  const vec<> z   = frequency_weight(band, zw, zc);
  vec<>       weight;
  for (size_t r = 0; r < row.size(); ++r) weight.push_back(row[r] * z[r]);
  return weight;
}

inline vec<> row_mean_power(const zvec<>& band, const msWht& xw, ms xc) {
  const vec<> frame = frame_weight(band.front().x_axis(), xw, xc);
  vec<>       mean;
  for (const Spectrum<>& each : band)
    for (size_t k = 0; k < each.n_bin(); ++k) {
      vec<> power;
      for (auto [x, y] : each.bin(k)) {
        (void)x;
        power.push_back(y[db::pow]);
      }
      mean.push_back(weighted_average(power, frame));
    }
  return mean;
}

inline vec<> row_autocorr(const vec<>& z, const vec<>& power, const vec<>& weight,
                          const Qtz& sample, size_t order) {
  vec<> autocorr(order + 1);
  for (size_t r = 0; r < z.size(); ++r) {
    const double w = k::tau * z[r] / sample.rho;
    for (size_t lag = 0; lag <= order; ++lag)
      autocorr[lag] += weight[r] * power[r] * std::cos(w * lag);
  }
  return autocorr;
}

inline vec<> shape_gain(const zvec<>& band, const vvec<>& shape, const hzWht& zw, hz zc) {
  const vec<> R_w = band_freq_weight(band, zw, zc);
  vvec<>      ratio(band.front().size());
  for (size_t i = 0; i < band.size(); ++i) {
    const Spectrum<>& each = band[i];
    const double      rho  = each.z_axis().rho;

    for (size_t j = 0; j < each.size(); ++j) {
      size_t k = 0;

      for (auto [z, y] : each.frame(j)) {
        (void)z;
        ratio[j].push_back(y[db::pow] * rho / shape[i][k++]);
      }
    }
  }

  vec<> level;
  for (const vec<>& frame : ratio) level.push_back(db{weighted_average(frame, R_w), db::pow});
  return level;
}

inline vec<> row_mean_density(const zvec<>& band, const vvec<>& shape, const msWht& xw, ms xc,
                              const hzWht& zw, hz zc) {
  const vec<> y = shape_gain(band, shape, zw, zc);
  zvec<>      normalized;
  for (const Spectrum<>& each : band) {
    Spectrum<>   density = each.blank(db::pow);
    const double rho     = each.z_axis().rho;

    for (size_t i = 0; i < density.size(); ++i) {
      const double frame_level = db{y[i], db::log}[db::pow];
      auto         src_frame   = each.frame(i);
      auto         dst_frame   = density.frame(i);
      for (size_t k = 0; k < density.n_bin(); ++k)
        dst_frame[k].y = src_frame[k].y[db::pow] * rho / frame_level;
    }

    normalized.push_back(density);
  }

  return row_mean_power(normalized, xw, xc);
}

inline vvec<> band_frame_divergence(const zvec<>& band, const vvec<>& shape, const msWht& xw, ms xc,
                                    const hzWht& zw, hz zc) {
  const vec         yv       = shape_gain(band, shape, zw, zc);
  const vec         R_w      = band_freq_weight(band, zw, zc);
  const vec         frame    = frame_weight(band.front().x_axis(), xw, xc);
  const vec<Qtz>    bin_axis = band_bin_axis(band);
  const vec<size_t> r0       = band_row_offset(bin_axis);
  vvec<>            divergence;
  for (size_t i = 0; i < band.size(); ++i) {
    const Spectrum<>& each = band[i];
    const double      rho  = each.z_axis().rho;
    vec               band_divergence;

    for (size_t j = 0; j < each.size(); ++j) {
      const double y   = db{yv[j], db::log}[db::pow];
      double       tot = 0.0;
      size_t       k   = 0;
      for (auto [z, lvl] : each.frame(j)) {
        (void)z;
        const double density = lvl[db::pow] * rho;
        tot += R_w[r0[i] + k] * itakura_saito(density, y * shape[i][k]);
        ++k;
      }
      band_divergence.push_back(frame[j] * tot);
    }

    divergence.push_back(band_divergence);
  }

  return divergence;
}

inline double shape_divergence(const zvec<>& band, const vvec<>& shape, const msWht& xw, ms x,
                               const hzWht& zw, hz z) {
  const vvec<> divergence = band_frame_divergence(band, shape, xw, x, zw, z);
  double       tot        = 0.0;
  for (const vec<>& each : divergence) tot += sum(each);
  return tot;
}

inline void octave_spread(double z0, double z1, double level, const Qtz& octave, vec<>& density) {
  const double dz    = octave.step();
  const size_t i0    = static_cast<size_t>((z0 - octave.pos) * octave.rho);
  const size_t ceil1 = static_cast<size_t>(std::ceil((z1 - octave.pos) * octave.rho));
  const size_t i1    = std::min(octave.n, ceil1);
  for (size_t i = i0; i < i1; ++i) {
    const double z       = octave[i];
    const double overlap = std::min(z1, z + dz) - std::max(z0, z);
    if (overlap > 0.0) density[i] += overlap * level * octave.rho;
  }
}

inline vec<> octave_density(const zvec<>& band, const Qtz& octave, const vec<>& spectrum) {
  vec    density(octave.n);
  size_t row = 0;
  for (const Spectrum<>& each : band) {
    const Qtz&   qz = each.z_axis();
    const double dz = qz.step();

    for (double z : qz) {
      const double z0  = std::log2(z - dz / 2.0);
      const double z1  = std::log2(z + dz / 2.0);
      const double lvl = spectrum[row] / (z1 - z0);
      octave_spread(z0, z1, lvl, octave, density);
      ++row;
    }
  }

  return density;
}

inline Qtz octave_union(const vec<Qtz>& qz) {
  double zmin = k::INF<>;
  double zmax = -k::INF<>;
  double rho  = 0.0;
  for (const Qtz& each : qz) {
    zmin = std::min(zmin, each.lo());
    zmax = std::max(zmax, each.hi());
    rho  = std::max(rho, each.rho);
  }

  const size_t n = static_cast<size_t>(std::ceil((zmax - zmin) * rho));
  return {n, rho, zmin};
}

inline vvec<> octave_resample(const vec<Qtz>& qz, const vvec<>& density, const Qtz& octave) {
  vvec resample(density.size(), vec(octave.n));
  for (size_t s = 0; s < density.size(); ++s) {
    const double dz = qz[s].step();
    for (size_t i = 0; i < density[s].size(); ++i) {
      const double z0 = qz[s][i];
      octave_spread(z0, z0 + dz, density[s][i], octave, resample[s]);
    }
  }
  return resample;
}

inline double spectral_rolloff(const Spectrum<>& spc, double fraction) {
  const Qtz&   qz = spc.z_axis();
  const double y0 = spc.y0();
  vec          cumulative{0.0};
  for (auto [z, y] : spc.frame(0)) {
    (void)z;
    cumulative.push_back(cumulative.back() + (y - y0));
  }
  const double target      = fraction * cumulative.back();
  size_t       rolloff_bin = qz.n - 1;

  for (size_t k = 0; k < qz.n; ++k)
    if (cumulative[k + 1] >= target) {
      rolloff_bin = k;
      break;
    }

  return qz[rolloff_bin];
}

inline Spectrum<>
sum_spectrum(std::span<const Spectrum<>> part, const Qtz& sample, int bits, const Qtz& qz) {
  const size_t nc = part.empty() ? 1 : part.front().n_ch();
  Spectrum<>   mixed{sample, bits, db::wave, qz, nc};
  for (const Spectrum<>& each : part) {
    const Qtz&    src_x = each.x_axis();
    const int64_t shift = std::llround((src_x.pos - sample.pos) * sample.rho);

    for (size_t c = 0; c < nc; ++c) {
      const std::span<double>       dst = mixed.span(c);
      const std::span<const double> src = each.span(c < each.n_ch() ? c : 0);

      for (size_t i = 0; i < src.size(); ++i) {
        const int64_t at = shift + int64_t(i);
        if (at >= 0 && at < int64_t(sample.n)) dst[at] += src[i];
      }
    }
  }

  return mixed;
}
}
