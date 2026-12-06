#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <ranges>
#include <span>
#include <vector>

#include "algorithm/axis_quantizer.h"
#include "algorithm/dsp_envelope.h"
#include "algorithm/math_constant.h"
#include "algorithm/math_scalar.h"

namespace qstorm::algorithm {
struct FourierSeries {
  int  stride;
  int  power;
  bool alternative;
};

inline constexpr FourierSeries kSine{1, 0, false};
inline constexpr FourierSeries kSaw{1, 1, false};
inline constexpr FourierSeries kSquare{2, 1, false};
inline constexpr FourierSeries kTriangle{2, 2, true};

struct Arc {
  FourierSeries fourier;
  double        ms;
  int           low;
  int           high;
  double        amp;
  double        pos;
  double        phase;
};

struct Locus { vec<Arc> path; };

struct Sigmoid {
  double k;
  double x0;
};

struct Term {
  int    k;
  double weight;
  double phase;
};

struct Square {
  static constexpr Term term(int n) {
    return {
      2 * n - 1,
      1.0 / (2 * n - 1),
      0.0,
    };
  }
};

struct Saw {
  static constexpr Term term(int n) {
    return {
      n,
      1.0 / n,
      0.0,
    };
  }
};

struct Triangle {
  static constexpr Term term(int n) {
    return {
      2 * n - 1,
      1.0 / ((2 * n - 1) * (2 * n - 1)),
      k::pi * ((n + 1) % 2),
    };
  }
};

struct Sine {
  static constexpr Term term(int n) { return {n, 1.0, 0.0}; }
};

inline int harmonic(const FourierSeries& fourier, int i) { return 1 + fourier.stride * (i - 1); }

inline double weight(const FourierSeries& fourier, int i) {
  const int    j    = harmonic(fourier, i);
  const double sign = fourier.alternative && i % 2 == 0 ? -1.0 : 1.0;
  return sign / std::pow(j, fourier.power);
}

inline double wave(const Arc& a, double x) {
  double tot = 0.0;
  for (int i = a.low; i <= a.high; ++i)
    tot += weight(a.fourier, i) * std::sin(k::tau * harmonic(a.fourier, i) * (x + a.phase));
  return a.pos + a.amp * tot;
}

inline double sigmoid(const Sigmoid& s, double x) {
  return 1.0 / (1.0 + std::exp(-s.k * (x - s.x0)));
}

template <typename Y = double>
vcomplex<> coefficient(const Spectrum<Y>& spc) {
  const std::span<const Y> r    = spc.span();
  const double             mean = average(r);
  const size_t             nx   = spc.size();
  const double             n    = static_cast<double>(nx);

  vcomplex<> c(nx / 2 + 1);
  for (size_t i = 0; i < c.size(); i++) {
    std::complex<double> tot = 0.0;
    for (size_t j = 0; j < nx; j++) {
      const double phase = j / n;
      const double angle = k::tau * i * phase;
      tot += (r[j] - mean) * std::polar(1.0, angle);
    }
    c[i] = 2.0 * tot / n;
  }
  return c;
}

inline std::array<double, 2>
projection(std::span<const std::complex<double>> c, const FourierSeries& fourier, int i0, int i1,
           double phase) {
  double dot = 0.0;
  double nrg = 0.0;
  for (int i = i0; i <= i1; ++i) {
    const int    j = harmonic(fourier, i);
    const double w = weight(fourier, i);
    dot += w * std::imag(c[j] * std::polar(1.0, k::tau * j * phase));
    nrg += w * w;
  }
  return {dot / nrg, dot * dot / nrg};
}

inline vec<> arc_time(const Arc& a, const Qtz& qx) {
  vec    value(qx.n);
  size_t i = 0;
  for (double x : qx) {
    const double dx = x - qx.pos;
    value[i++]      = wave(a, dx / a.ms);
  }
  return value;
}

template <typename Y = double>
Arc arc_spectrum(const Spectrum<Y>& spc, std::span<const FourierSeries> fourier) {
  const int      nx  = static_cast<int>(spc.size());
  const double   n   = static_cast<double>(nx);
  const double   dx  = spc.x_axis().span();
  const double   pos = average(spc.span());
  const vcomplex c   = coefficient(spc);

  Arc    arc{fourier.front(), dx, 1, 1, 0.0, pos, 0.0};
  double y1 = -1.0;
  for (const FourierSeries each : fourier)
    for (int i = 1; harmonic(each, i) <= nx / 2; i++)
      for (int j = i; harmonic(each, j) <= nx / 2; j++)
        for (int m = 0; m < nx; m++) {
          const double                phase  = m / n;
          const std::array<double, 2> proj   = projection(c, each, i, j, phase);
          const double                amp    = proj[0];
          const double                energy = proj[1];
          if (energy > y1) {
            y1  = energy;
            arc = {each, dx, i, j, amp, pos, phase};
          }
        }
  return arc;
}

template <typename Y = double>
Locus locus(const Spectrum<Y>& spc, std::span<const FourierSeries> fourier, double smooth_ms,
            double tolerance) {
  const vec x_vertex = macro_point(spc, smooth_ms, tolerance);
  Locus     l;
  for (auto [prev, next] : x_vertex | std::views::adjacent<2>)
    l.path.push_back(arc_spectrum(spc[ms{prev}, ms{next}], fourier));
  return l;
}

double residual(auto wave, std::span<const double> t, int i0, int i1) {
  vec synth(t.size());
  arc(wave, synth, 1.0, i0, i1);
  double tot = 0.0;
  for (size_t i = 0; i < t.size(); ++i) {
    const double d = t[i] - synth[i];
    tot += d * d;
  }
  return tot;
}

template <typename Wave>
void sweep(Wave wave, std::span<const double> t, size_t peak, double& best_err, int& best_lo,
           int& best_hi) {
  const int highest = peak;
  for (int i = 1; i <= highest; ++i)
    for (int j = i; j <= highest; ++j) {
      const double err = residual(wave, t, i, j);
      if (err < best_err) {
        best_err = err;
        best_lo  = i;
        best_hi  = j;
      }
    }
}

template <typename T>
Arc wave_solution(std::span<const T> t) {
  const size_t peak     = centroid_index(t);
  double       best_err = k::INF<>;
  int          best_lo = 1, best_hi = 1;

  sweep(Square{}, t, peak, best_err, best_lo, best_hi);
  sweep(Saw{}, t, peak, best_err, best_lo, best_hi);
  sweep(Triangle{}, t, peak, best_err, best_lo, best_hi);

  return {0.0, *std::ranges::max_element(t), best_lo, best_hi};
}
}
