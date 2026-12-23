#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <utility>
#if defined(__SSE__) || defined(__x86_64__)
#  include <pmmintrin.h>
#  include <xmmintrin.h>
#endif

#include "algorithm/axis_quantizer.h"
#include "algorithm/axis_spectrum.h"
#include "algorithm/dsp_transform.h"
#include "algorithm/exec_threads.h"
#include "algorithm/math_constant.h"
#include "algorithm/math_scalar.h"

namespace qstorm::matrix {
using namespace algorithm;

inline constexpr std::size_t dot_lane   = 16;
inline constexpr std::size_t tile_col   = 64;
inline constexpr float       negligible = std::numeric_limits<float>::min();

struct FlushSubnormal {
#if defined(__SSE__) || defined(__x86_64__)
  unsigned saved = _mm_getcsr();
  FlushSubnormal() { _mm_setcsr(saved | _MM_FLUSH_ZERO_ON | _MM_DENORMALS_ZERO_ON); }
  ~FlushSubnormal() { _mm_setcsr(saved); }
#endif
};

struct Matrix {
  Qtz        row;
  Qtz        col;
  vec<float> cell;
};

// **ARD** - Automatic Relevance Determination
//
// Prior: λ_k ~ IG(a, b), shared by column k of W and row k of H (eq. 14).
//        b is set from the sample mean of V (eq. 38).
// IS: Itakura-Saito divergence, the β = 0 case of the β-divergence, used
//     on power spectrograms (Févotte, Bertin & Durrieu 2009).
struct Ard {
  std::uint32_t seed /* mt19937 seed for the starting W and H       */ = 1;
  bool          l1 /*   true: ℓ1 exponential, false: ℓ2 half-normal */ = true;
  int           K /*    starting components, W width and H height   */ = 64;
  float         tol /*  stop when max relative λ change is below    */ = 1e-5f;
  int           a /*    inverse-gamma shape of the λ_k prior        */ = 5;
};

struct Relevance {
  vec<float> lambda;      // λ_k per component
  double     floor;       // λ of a pruned component, b / shape
  double     divergence;  // IS divergence at convergence
  int        iteration;   // update passes until λ settled
  vec<>      trace;       // IS divergence before each pass, then at convergence
  vec<>      residual;    // IS divergence of each V row at convergence
  vec<>      removed;     // IS divergence gained when w_k h_k leaves WH
  vec<>      share;       // sum(W_k)·sum(H_k) / sum(V) per component
  vec<bool>  relevant;    // 2·removed > (F + N)·ln(measured cells), BIC
};

inline Matrix power_matrix(const TimeFrequency& tf) {
  if (const Stft* s = std::get_if<Stft>(&tf)) {
    const std::size_t nx = s->n_frame();
    const std::size_t nz = s->n_freq();

    Matrix V{Qtz(nz, 1.0, 0.0), s->common.front().qx, vec<float>(nz * nx)};

    std::size_t r0 = 0;
    for (const Stft::Band& band : s->common) {
      const std::size_t bnz = band.qz.n;
      for (std::size_t t = 0; t < nx; ++t)
        for (std::size_t k = 0; k < bnz; ++k) V.cell[(r0 + k) * nx + t] = band.pow[t * bnz + k];
      r0 += bnz;
    }
    return V;
  }

  const Meyer&        grid = std::get<Meyer>(tf);
  const SpectralShape sp{grid.audible()};
  const std::size_t   nx = sp.nx();
  const std::size_t   nz = sp.nz();

  Matrix V{grid.head.qz, grid.head.qx, vec<float>(nz * nx)};

  for (std::size_t t = 0; t < nx; ++t) {
    const SpectralShape frame = sp.xz0(t);
    for (std::size_t f = 0; f < nz; ++f) V.cell[f * nx + t] = frame.bin_power(f);
  }
  return V;
}

inline Matrix floored_power_matrix(const TimeFrequency& tf) {
  Matrix      V    = power_matrix(tf);
  const float y0_f = noise_floor(tf);
  const float flr  = std::max(k::min_normal<float>, y0_f);
  for (float& cell : V.cell)
    if (cell < flr) cell = flr;
  return V;
}

inline vec<> reconstruct_row(const vvec<>& spectrum, const vvec<>& activation, std::size_t f) {
  vec<> restruct(activation.front().size(), 0.0);
  for (std::size_t k = 0; k < spectrum.size(); ++k)
    for (std::size_t n = 0; n < restruct.size(); ++n)
      restruct[n] += spectrum[k][f] * activation[k][n];
  return restruct;
}

inline vvec<> reconstruct_power(const vvec<>& spectrum, const vvec<>& activation) {
  vvec<> restruct;
  restruct.reserve(spectrum.front().size());
  for (std::size_t f = 0; f < spectrum.front().size(); ++f)
    restruct.push_back(reconstruct_row(spectrum, activation, f));
  return restruct;
}

inline vvec<> mean_centered(const vvec<>& row) {
  vvec<> centered;
  for (const vec<>& each : row) {
    const double mean = average(each);
    vec<>        deviation;
    deviation.reserve(each.size());
    for (double value : each) deviation.push_back(value - mean);
    centered.push_back(std::move(deviation));
  }
  return centered;
}

inline vvec<> unit_length(const vvec<>& row) {
  vvec<> unit;
  for (const vec<>& each : row) {
    const double dot  = std::inner_product(each.begin(), each.end(), each.begin(), 0.0);
    const double norm = std::sqrt(dot);
    vec<>        scaled;
    scaled.reserve(each.size());
    for (double value : each) scaled.push_back(value / norm);
    unit.push_back(std::move(scaled));
  }
  return unit;
}

inline vec<> circular_corr(std::span<const double> a, std::span<const double> b) {
  const std::size_t n = a.size();
  vec<>             lag(n, 0.0);
  for (std::size_t s = 0; s < n; ++s) {
    double tot = 0.0;
    for (std::size_t i = 0; i < n; ++i) tot += a[i] * b[(i + s) % n];
    lag[s] = tot;
  }
  return lag;
}

inline std::size_t autocorr_width(std::span<const double> ac) {
  std::size_t lag = 1;
  while (lag < ac.size() && ac[lag] > 0.0) ++lag;
  return lag;
}

inline double linear_corr_lag(std::span<const double> a, std::span<const double> b, std::size_t gap,
                              bool forward) {
  const std::size_t n    = a.size();
  const std::size_t over = n - gap;
  const std::size_t a0   = forward ? 0 : gap;
  const std::size_t b0   = forward ? gap : 0;
  double            tot  = 0.0;
  for (std::size_t i = 0; i < over; ++i) tot += a[a0 + i] * b[b0 + i];
  return tot;
}

inline vvec<bool> shift_related(const vvec<>& row) {
  const vvec<>      unit = unit_length(mean_centered(row));
  const std::size_t nk   = unit.size();
  const std::size_t nx   = unit.front().size();
  vec<std::size_t>  width;
  width.reserve(nk);
  for (const vec<>& each : unit) width.push_back(autocorr_width(circular_corr(each, each)));

  vvec<bool> related(nk, vec<bool>(nk));
  for (std::size_t i = 0; i < nk; ++i)
    for (std::size_t j = i + 1; j < nk; ++j) {
      const vec<>       lag    = circular_corr(unit[i], unit[j]);
      const std::size_t near   = std::max(width[i], width[j]);
      bool              tested = false;
      bool              beaten = true;

      for (std::size_t shift = near; shift + near <= nx; ++shift) {
        tested = true;
        beaten = beaten && lag[0] > lag[shift];
      }

      related[i][j] = tested && beaten;
      related[j][i] = related[i][j];
    }

  return related;
}

inline vvec<bool> overlap_related(const vvec<>& row) {
  const vvec<>      unit = unit_length(mean_centered(row));
  const std::size_t nk   = row.size();
  const std::size_t nx   = row.front().size();
  vvec<>            tot;
  vvec<>            square;
  vec<std::size_t>  width;

  for (std::size_t i = 0; i < nk; ++i) {
    width.push_back(autocorr_width(circular_corr(unit[i], unit[i])));
    vec<> squared;
    squared.reserve(row[i].size());
    for (double value : row[i]) squared.push_back(value * value);

    tot.push_back(run_sum(row[i], std::identity{}));
    square.push_back(run_sum(squared, std::identity{}));
  }

  vvec<bool> related(nk, vec<bool>(nk));
  for (std::size_t i = 0; i < nk; ++i)
    for (std::size_t j = i + 1; j < nk; ++j) {
      const std::size_t near = std::max(width[i], width[j]);
      vec<>             corr;
      for (std::size_t gap = 0; gap + near <= nx; gap = gap == 0 ? near : gap + 1)
        for (const bool forward : {true, false}) {
          const std::size_t over = nx - gap;
          const std::size_t a    = forward ? 0 : gap;
          const std::size_t b    = forward ? gap : 0;
          const double      sab  = linear_corr_lag(row[i], row[j], gap, forward);
          const double      sa   = tot[i][a + over] - tot[i][a];
          const double      sb   = tot[j][b + over] - tot[j][b];
          const double      saa  = square[i][a + over] - square[i][a];
          const double      sbb  = square[j][b + over] - square[j][b];
          const double      cov  = sab - sa * sb / over;
          const double      var  = (saa - sa * sa / over) * (sbb - sb * sb / over);
          corr.push_back(cov / std::sqrt(var));
        }

      const double aligned = corr.front();
      bool         beaten  = corr.size() > 2;
      for (std::size_t m = 2; m < corr.size(); ++m) beaten = beaten && aligned > corr[m];
      related[i][j] = beaten;
      related[j][i] = related[i][j];
    }

  return related;
}

inline vvec<> cos_matrix(const vvec<>& row) {
  const std::size_t n = row.size();
  vvec<>            similarity(n, vec<>(n));
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) similarity[i][j] = cosine(row[i], row[j]);
  return similarity;
}

inline vvec<> corr_matrix(const vvec<>& row) { return cos_matrix(mean_centered(row)); }

inline vvec<>
component_mask(const vvec<>& spectrum, const vvec<>& activation, const vvec<>& restruct,
               const Matrix& power, const vec<std::size_t>& member) {
  const std::size_t nx = activation.front().size();
  vvec<>            mask(restruct.size(), vec<>(nx));
  for (std::size_t f = 0; f < restruct.size(); ++f)
    for (std::size_t n = 0; n < nx; ++n) {
      double share = 0.0;
      for (std::size_t k : member) share += spectrum[k][f] * activation[k][n];
      const double v     = power.cell[f * nx + n];
      const double whole = std::max(v, restruct[f][n]);
      mask[f][n]         = whole > 0.0 ? std::sqrt(share / whole) : 0.0;
    }
  return mask;
}

inline vvec<> residual_mask(const vvec<>& restruct, const Matrix& power) {
  const std::size_t nx = power.col.n;
  vvec<>            mask(restruct.size(), vec<>(nx));
  for (std::size_t f = 0; f < restruct.size(); ++f)
    for (std::size_t n = 0; n < nx; ++n) {
      const double v     = power.cell[f * nx + n];
      const double whole = std::max(v, restruct[f][n]);
      mask[f][n]         = whole > 0.0 ? std::sqrt(std::max(0.0, v - restruct[f][n]) / whole) : 0.0;
    }
  return mask;
}

inline TimeFrequency reconstruct_tf(const TimeFrequency& tf, const vvec<>& spectrum,
                                    const vvec<>& activation, const Matrix& power) {
  const vvec<> restruct = reconstruct_power(spectrum, activation);
  if (std::get_if<Stft>(&tf) != nullptr) return layer_tf(tf, restruct, {}, false);
  vec<std::size_t> all(spectrum.size());
  std::iota(all.begin(), all.end(), std::size_t{0});
  const vvec<> weight = component_mask(spectrum, activation, restruct, power, all);
  return layer_tf(tf, restruct, weight, false);
}

inline TimeFrequency residual_tf(const TimeFrequency& tf, const vvec<>& spectrum,
                                 const vvec<>& activation, const Matrix& power) {
  const std::size_t nx       = power.col.n;
  const vvec<>      restruct = reconstruct_power(spectrum, activation);
  if (std::get_if<Stft>(&tf) != nullptr) {
    vvec<> left(restruct.size(), vec<>(nx, 0.0));
    for (std::size_t f = 0; f < restruct.size(); ++f)
      for (std::size_t t = 0; t < nx; ++t)
        left[f][t] = std::max(0.0, power.cell[f * nx + t] - restruct[f][t]);
    return layer_tf(tf, left, {}, true);
  }
  const vvec<> weight = residual_mask(restruct, power);
  return layer_tf(tf, {}, weight, true);
}

inline std::pair<Matrix, Matrix> init_factorization(const Matrix& V, const Ard& ard) {
  const std::size_t nz = V.row.n;
  const std::size_t nx = V.col.n;
  const std::size_t nk = ard.K;

  const Qtz qz = V.row;
  const Qtz qx = V.col;
  const Qtz qk{nk, 1.0, 0.0};

  Matrix W{qz, qk, vec<float>(nz * nk)};
  Matrix H{qk, qx, vec<float>(nk * nx)};

  std::mt19937                          rng(ard.seed);
  std::uniform_real_distribution<float> uniform(0.1f, 1.0f);
  for (float& e : W.cell) e = uniform(rng);
  for (float& e : H.cell) e = uniform(rng);
  return {W, H};
}

inline void
matmul_range(std::size_t i0, std::size_t i1, const Matrix& A, const Matrix& B, Matrix& dst) {
  const FlushSubnormal flush;
  const std::size_t    pair = A.col.n;
  const std::size_t    col  = B.col.n;
  for (std::size_t i = i0; i < i1; ++i) {
    float*       out = dst.cell.data() + i * col;
    const float* a   = A.cell.data() + i * pair;
    std::fill(out, out + col, 0.0f);
    std::size_t k = 0;
    for (; k + 4 <= pair; k += 4) {
      const float  a0 = a[k];
      const float  a1 = a[k + 1];
      const float  a2 = a[k + 2];
      const float  a3 = a[k + 3];
      const float* f0 = B.cell.data() + k * col;
      const float* f1 = f0 + col;
      const float* f2 = f1 + col;
      const float* f3 = f2 + col;
      for (std::size_t j = 0; j < col; ++j)
        out[j] = out[j] + a0 * f0[j] + a1 * f1[j] + a2 * f2[j] + a3 * f3[j];
    }
    for (; k < pair; ++k) {
      const float  a0   = a[k];
      const float* from = B.cell.data() + k * col;
      for (std::size_t j = 0; j < col; ++j) out[j] += a0 * from[j];
    }
  }
}

inline void matmul(const Matrix& A, const Matrix& B, Matrix& dst) {
  const std::size_t row  = A.row.n;
  const std::size_t pair = A.col.n;
  const std::size_t col  = B.col.n;
  in_parallel(row, row * pair * col, matmul_range, A, B, dst);
}

inline void
matmul_row_range(std::size_t i0, std::size_t i1, const Matrix& A, const Matrix& B, Matrix& dst) {
  const FlushSubnormal flush;
  const std::size_t    pair = A.row.n;
  const std::size_t    row  = A.col.n;
  const std::size_t    col  = B.col.n;
  std::fill(dst.cell.data() + i0 * col, dst.cell.data() + i1 * col, 0.0f);
  std::size_t k = 0;
  for (; k + 4 <= pair; k += 4) {
    const float* f0 = B.cell.data() + k * col;
    const float* f1 = f0 + col;
    const float* f2 = f1 + col;
    const float* f3 = f2 + col;
    for (std::size_t i = i0; i < i1; ++i) {
      const float a0  = A.cell[k * row + i];
      const float a1  = A.cell[(k + 1) * row + i];
      const float a2  = A.cell[(k + 2) * row + i];
      const float a3  = A.cell[(k + 3) * row + i];
      float*      out = dst.cell.data() + i * col;
      for (std::size_t j = 0; j < col; ++j)
        out[j] = out[j] + a0 * f0[j] + a1 * f1[j] + a2 * f2[j] + a3 * f3[j];
    }
  }
  for (; k < pair; ++k) {
    const float* from = B.cell.data() + k * col;
    for (std::size_t i = i0; i < i1; ++i) {
      const float a0  = A.cell[k * row + i];
      float*      out = dst.cell.data() + i * col;
      for (std::size_t j = 0; j < col; ++j) out[j] += a0 * from[j];
    }
  }
}

inline void
matmul_col_range(std::size_t i0, std::size_t i1, const Matrix& A, const Matrix& B, Matrix& dst) {
  const FlushSubnormal flush;
  const std::size_t    col  = B.row.n;
  const std::size_t    pair = A.col.n;
  for (std::size_t i = i0; i < i1; ++i) {
    const float* a = A.cell.data() + i * pair;
    for (std::size_t j = 0; j < col; ++j) {
      const float* b = B.cell.data() + j * pair;
      float        lane[dot_lane]{};
      std::size_t  k = 0;
      for (; k + dot_lane <= pair; k += dot_lane)
        for (std::size_t m = 0; m < dot_lane; ++m) lane[m] += a[k + m] * b[k + m];
      float tot = 0.0f;
      for (float each : lane) tot += each;
      for (; k < pair; ++k) tot += a[k] * b[k];
      dst.cell[i * col + j] = tot;
    }
  }
}

inline void matmul_row(const Matrix& A, const Matrix& B, Matrix& dst) {
  const std::size_t pair = A.row.n;
  const std::size_t row  = A.col.n;
  const std::size_t col  = B.col.n;
  in_parallel(row, pair * row * col, matmul_row_range, A, B, dst);
}

inline void matmul_col(const Matrix& A, const Matrix& B, Matrix& dst) {
  const std::size_t row  = A.row.n;
  const std::size_t col  = B.row.n;
  const std::size_t pair = A.col.n;
  in_parallel(row, row * col * pair, matmul_col_range, A, B, dst);
}

inline void relevance_weight_range(std::size_t i0, std::size_t i1, const Matrix& W, const Matrix& H,
                                   const Ard& ard, double b, double shape, vec<float>& lambda) {
  const std::size_t nz = W.row.n;
  const std::size_t nk = W.col.n;
  const std::size_t nx = H.col.n;
  for (std::size_t k = i0; k < i1; ++k) {
    double mass = 0.0;
    for (std::size_t f = 0; f < nz; ++f) {
      const double w = W.cell[f * nk + k];
      mass += ard.l1 ? w : 0.5 * w * w;
    }
    for (std::size_t n = 0; n < nx; ++n) {
      const double h = H.cell[k * nx + n];
      mass += ard.l1 ? h : 0.5 * h * h;
    }
    lambda[k] = (mass + b) / shape;
  }
}

inline void relevance_weight(const Matrix& W, const Matrix& H, const Ard& ard, double b,
                             double shape, vec<float>& lambda) {
  const std::size_t nz   = W.row.n;
  const std::size_t nk   = W.col.n;
  const std::size_t nx   = H.col.n;
  const std::size_t work = nk * (nz + nx);
  in_parallel(nk, work, relevance_weight_range, W, H, ard, b, shape, lambda);
}

inline void cell_ratio(std::size_t i0, std::size_t i1, const Matrix& V, const Matrix& WH, Matrix& P,
                       Matrix& Q) {
  for (std::size_t i = i0; i < i1; ++i) {
    const float wh    = std::max(WH.cell[i], negligible);
    const float ratio = V.cell[i] / wh;
    P.cell[i]         = ratio / wh;
    Q.cell[i]         = 1.0f / wh;
  }
}

inline void cell_activation(std::size_t i0, std::size_t i1, const Matrix& WtP, const Matrix& WtQ,
                            const Ard& ard, const vec<float>& lambda, Matrix& H) {
  const std::size_t nx = H.col.n;
  for (std::size_t i = i0; i < i1; ++i) {
    const std::size_t k       = i / nx;
    const float       penalty = ard.l1 ? 1.0f / lambda[k] : H.cell[i] / lambda[k];
    const float       updated = H.cell[i] * std::sqrt(WtP.cell[i] / (WtQ.cell[i] + penalty));
    H.cell[i]                 = updated < negligible ? 0.0f : updated;
  }
}

inline void
row_divergence(std::size_t i0, std::size_t i1, const Matrix& V, const Matrix& WH, vec<>& residual) {
  const std::size_t nx = V.col.n;
  for (std::size_t f = i0; f < i1; ++f) {
    double row_tot = 0.0;
    for (std::size_t n = 0; n < nx; ++n) {
      const double observed = V.cell[f * nx + n];
      row_tot += itakura_saito(observed, WH.cell[f * nx + n]);
    }
    residual[f] = row_tot;
  }
}

inline void row_removal(std::size_t i0, std::size_t i1, const Matrix& V, const Matrix& W,
                        const Matrix& H, vec<>& residual, vec<>& removed_row) {
  const std::size_t nx = V.col.n;
  const std::size_t nk = W.col.n;
  vec<>             part(nk);
  for (std::size_t f = i0; f < i1; ++f) {
    double row_tot = 0.0;
    for (std::size_t n = 0; n < nx; ++n) {
      double restruct = 0.0;
      for (std::size_t k = 0; k < nk; ++k) {
        const double w = W.cell[f * nk + k];
        part[k]        = w * H.cell[k * nx + n];
        restruct += part[k];
      }
      const double value = V.cell[f * nx + n];
      const double kept  = itakura_saito(value, restruct);
      row_tot += kept;
      for (std::size_t k = 0; k < nk; ++k) {
        const double rest    = restruct - part[k];
        const double without = rest > 0.0 ? itakura_saito(value, rest) : k::INF<>;
        removed_row[f * nk + k] += without - kept;
      }
    }
    residual[f] = row_tot;
  }
}

inline void cell_spectrum(std::size_t i0, std::size_t i1, const Matrix& PHt, const Matrix& QHt,
                          const Ard& ard, const vec<float>& lambda, Matrix& W) {
  const std::size_t nk = W.col.n;
  for (std::size_t i = i0; i < i1; ++i) {
    const std::size_t k       = i % nk;
    const float       penalty = ard.l1 ? 1.0f / lambda[k] : W.cell[i] / lambda[k];
    const float       updated = W.cell[i] * std::sqrt(PHt.cell[i] / (QHt.cell[i] + penalty));
    W.cell[i]                 = updated < negligible ? 0.0f : updated;
  }
}

inline void
update_activation_range(std::size_t t0, std::size_t t1, const Matrix& V, const Matrix& W,
                        const Ard& ard, const vec<float>& lambda, Matrix& H, vec<>& tile_div) {
  const FlushSubnormal flush;
  const std::size_t    nz = V.row.n;
  const std::size_t    nx = V.col.n;
  const std::size_t    nk = W.col.n;

  vec<float> h_tile(nk * tile_col);
  vec<float> wtp(nk * tile_col);
  vec<float> wtq(nk * tile_col);
  float      wh[tile_col];
  float      p[tile_col];
  float      q[tile_col];

  for (std::size_t tile = t0; tile < t1; ++tile) {
    const std::size_t c0 = tile * tile_col;
    const std::size_t w  = std::min(tile_col, nx - c0);

    for (std::size_t k = 0; k < nk; ++k) {
      const float* h_src = H.cell.data() + k * nx + c0;
      float*       h_dst = h_tile.data() + k * w;
      for (std::size_t c = 0; c < w; ++c) h_dst[c] = h_src[c];
    }
    std::fill(wtp.data(), wtp.data() + nk * w, 0.0f);
    std::fill(wtq.data(), wtq.data() + nk * w, 0.0f);

    double div_acc = 0.0;
    for (std::size_t f = 0; f < nz; ++f) {
      const float* w_row = W.cell.data() + f * nk;
      for (std::size_t c = 0; c < w; ++c) wh[c] = 0.0f;
      for (std::size_t k = 0; k < nk; ++k) {
        const float wf = w_row[k];
        if (wf == 0.0f) continue;
        const float* hk = h_tile.data() + k * w;
        for (std::size_t c = 0; c < w; ++c) wh[c] += wf * hk[c];
      }

      const float* v_row = V.cell.data() + f * nx + c0;
      for (std::size_t c = 0; c < w; ++c) {
        const float whc   = std::max(wh[c], negligible);
        const float inv   = 1.0f / whc;
        const float vc    = v_row[c];
        const float ratio = vc * inv;
        q[c]              = inv;
        p[c]              = ratio * inv;
        div_acc += ratio - std::log(ratio) - 1.0f;
      }

      for (std::size_t k = 0; k < nk; ++k) {
        const float wf = w_row[k];
        if (wf == 0.0f) continue;
        float* pk = wtp.data() + k * w;
        float* qk = wtq.data() + k * w;
        for (std::size_t c = 0; c < w; ++c) {
          pk[c] += wf * p[c];
          qk[c] += wf * q[c];
        }
      }
    }
    tile_div[tile] = div_acc;

    for (std::size_t k = 0; k < nk; ++k) {
      const float  inv_lam = 1.0f / lambda[k];
      const float* pk      = wtp.data() + k * w;
      const float* qk      = wtq.data() + k * w;
      float*       h_dst   = H.cell.data() + k * nx + c0;
      for (std::size_t c = 0; c < w; ++c) {
        const float hc = h_dst[c];
        if (hc == 0.0f) continue;
        const float penalty = ard.l1 ? inv_lam : hc * inv_lam;
        const float updated = hc * std::sqrt(pk[c] / (qk[c] + penalty));
        h_dst[c]            = updated < negligible ? 0.0f : updated;
      }
    }
  }
}

inline void update_spectrum_range(std::size_t f0, std::size_t f1, const Matrix& V, const Matrix& H,
                                  const Ard& ard, const vec<float>& lambda, Matrix& W) {
  const FlushSubnormal flush;
  const std::size_t    nx = V.col.n;
  const std::size_t    nk = W.col.n;
  const std::size_t    nf = f1 - f0;

  vec<float> pht(nf * nk, 0.0f);
  vec<float> qht(nf * nk, 0.0f);
  vec<float> h_tile(nk * tile_col);
  float      wh[tile_col];
  float      p[tile_col];
  float      q[tile_col];

  for (std::size_t c0 = 0; c0 < nx; c0 += tile_col) {
    const std::size_t w = std::min(tile_col, nx - c0);
    for (std::size_t k = 0; k < nk; ++k) {
      const float* h_src = H.cell.data() + k * nx + c0;
      float*       h_dst = h_tile.data() + k * w;
      for (std::size_t c = 0; c < w; ++c) h_dst[c] = h_src[c];
    }

    for (std::size_t f = f0; f < f1; ++f) {
      const float* w_row = W.cell.data() + f * nk;
      for (std::size_t c = 0; c < w; ++c) wh[c] = 0.0f;
      for (std::size_t k = 0; k < nk; ++k) {
        const float wf = w_row[k];
        if (wf == 0.0f) continue;
        const float* hk = h_tile.data() + k * w;
        for (std::size_t c = 0; c < w; ++c) wh[c] += wf * hk[c];
      }

      const float* v_row = V.cell.data() + f * nx + c0;
      for (std::size_t c = 0; c < w; ++c) {
        const float whc = std::max(wh[c], negligible);
        const float inv = 1.0f / whc;
        q[c]            = inv;
        p[c]            = v_row[c] * inv * inv;
      }

      float* p_dst = pht.data() + (f - f0) * nk;
      float* q_dst = qht.data() + (f - f0) * nk;
      for (std::size_t k = 0; k < nk; ++k) {
        if (w_row[k] == 0.0f) continue;
        const float* hk = h_tile.data() + k * w;
        float        lp[dot_lane]{};
        float        lq[dot_lane]{};
        std::size_t  c = 0;

        for (; c + dot_lane <= w; c += dot_lane)
          for (std::size_t m = 0; m < dot_lane; ++m) {
            lp[m] += p[c + m] * hk[c + m];
            lq[m] += q[c + m] * hk[c + m];
          }

        float sp = 0.0f;
        float sq = 0.0f;
        for (std::size_t m = 0; m < dot_lane; ++m) {
          sp += lp[m];
          sq += lq[m];
        }

        for (; c < w; ++c) {
          sp += p[c] * hk[c];
          sq += q[c] * hk[c];
        }

        p_dst[k] += sp;
        q_dst[k] += sq;
      }
    }
  }

  for (std::size_t f = f0; f < f1; ++f) {
    float*       w_row = W.cell.data() + f * nk;
    const float* p_src = pht.data() + (f - f0) * nk;
    const float* q_src = qht.data() + (f - f0) * nk;
    for (std::size_t k = 0; k < nk; ++k) {
      const float wf = w_row[k];
      if (wf == 0.0f) continue;
      const float penalty = ard.l1 ? 1.0f / lambda[k] : wf / lambda[k];
      const float updated = wf * std::sqrt(p_src[k] / (q_src[k] + penalty));
      w_row[k]            = updated < negligible ? 0.0f : updated;
    }
  }
}

inline Relevance non_neg_matrix_factorization(const Matrix& V, Matrix& W, Matrix& H, const Ard& ard,
                                              std::span<const double> row_w, double eff_cells) {
  const std::size_t nz    = V.row.n;
  const std::size_t nx    = V.col.n;
  const std::size_t nk    = W.col.n;
  const std::size_t plane = nz * nx;

  const double tot  = sum(V.cell);
  const double mean = tot / plane;
  const double comp = nk;
  const double edge = nz + nx;

  const double l1_scale = (ard.a - 1.0) * (ard.a - 2.0);
  const double l1_shape = edge + ard.a + 1.0;
  const double l2_shape = edge / 2.0 + ard.a + 1.0;

  const double b     = ard.l1 ? std::sqrt(l1_scale * mean / comp)
                              : k::hfpi * (ard.a - 1.0) * mean / comp;
  const double shape = ard.l1 ? l1_shape : l2_shape;

  const std::size_t nzk    = nz * nk;
  const std::size_t n_tile = (nx + tile_col - 1) / tile_col;

  vec<float> lambda(nk);
  vec<float> prev(nk);
  relevance_weight(W, H, ard, b, shape, lambda);

  vec tile_div(n_tile);
  vec residual(nz);
  vec removed_row(nzk);
  vec trace;
  int iteration = 0;

  const double floor  = b / shape;
  float        change = ard.tol;
  while (change >= ard.tol) {
    prev = lambda;
    in_parallel(n_tile, plane * nk, update_activation_range, V, W, ard, lambda, H, tile_div);
    trace.push_back(sum(tile_div));
    in_parallel(nz, plane * nk, update_spectrum_range, V, H, ard, lambda, W);
    relevance_weight(W, H, ard, b, shape, lambda);
    change = 0.0f;
    for (std::size_t k = 0; k < nk; ++k) {
      const float step = std::fabs(lambda[k] - prev[k]) / prev[k];
      change           = std::max(change, step);
    }
    ++iteration;
  }

  in_parallel(nz, plane * nk, row_removal, V, W, H, residual, removed_row);
  const double divergence = sum(residual);
  trace.push_back(divergence);

  vec removed(nk, 0.0);
  vec share(nk, 0.0);
  for (std::size_t k = 0; k < nk; ++k) {
    double spectrum = 0.0;
    for (std::size_t f = 0; f < nz; ++f) {
      spectrum += W.cell[f * nk + k];
      removed[k] += removed_row[f * nk + k] * row_w[f];
    }
    double activation = 0.0;
    for (std::size_t n = 0; n < nx; ++n) activation += H.cell[k * nx + n];
    share[k] = spectrum * activation / tot;
  }

  const double penalty = edge * effective_penalty(eff_cells, eff_cells);
  vec<bool>    relevant(nk);
  for (std::size_t k = 0; k < nk; ++k) relevant[k] = 2.0 * removed[k] > penalty;

  return {lambda, floor, divergence, iteration, trace, residual, removed, share, relevant};
}
}
