#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <numbers>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>

#include "algorithm/math_constant.h"
#include "algorithm/math_scalar.h"

namespace qstorm::algorithm {
template <std::ranges::random_access_range X, std::ranges::random_access_range Y>
double chord_distance(X&& x, Y&& y, std::size_t i0, std::size_t i1, std::size_t i) {
  const double dx  = x[i1] - x[i0];
  const double dy  = y[i1] - y[i0];
  const double len = std::hypot(dx, dy);
  return std::abs(dx * (y[i] - y[i0]) - dy * (x[i] - x[i0])) / len;
}

template <std::ranges::random_access_range X, std::ranges::random_access_range Y>
std::size_t chord_peak(X&& x, Y&& y, std::size_t i0, std::size_t i1) {
  std::size_t arg = i0 + 1;
  double      y1  = 0.0;
  for (std::size_t i = i0 + 1; i < i1; i++) {
    const double distance = chord_distance(x, y, i0, i1, i);
    if (distance > y1) {
      y1  = distance;
      arg = i;
    }
  }
  return arg;
}

template <std::ranges::random_access_range X, std::ranges::random_access_range Y>
void rdp_split(X&& x, Y&& y, double tol, vec<std::size_t>& vertex, std::size_t i0, std::size_t i1) {
  if (i1 > i0 + 1) {
    const std::size_t peak     = chord_peak(x, y, i0, i1);
    const double      distance = chord_distance(x, y, i0, i1, peak);
    if (distance > tol) {
      vertex.push_back(peak);
      rdp_split(x, y, tol, vertex, i0, peak);
      rdp_split(x, y, tol, vertex, peak, i1);
    }
  }
}

template <std::ranges::random_access_range X, std::ranges::random_access_range Y>
vec<std::size_t> rdp(X&& x, Y&& y, double tol) {
  vec<std::size_t> vertex{0, std::ranges::size(x) - 1};
  rdp_split(x, y, tol, vertex, std::size_t{0}, vertex.back());
  std::ranges::sort(vertex);
  return vertex;
}

template <typename F, typename... A>
double bisect(F fn, double x0, double x1, double target, const A&... arg) {
  const double edge      = std::max(std::fabs(x0), std::fabs(x1));
  const double ulp       = std::nextafter(edge, k::INF<>) - edge;
  const int    iteration = std::ceil(std::log2((x1 - x0) / ulp));
  const bool   x0_above  = fn(arg..., x0) > target;
  for (int i = 0; i < iteration; ++i) {
    const double mid = std::midpoint(x0, x1);

    ((fn(arg..., mid) > target) == x0_above ? x0 : x1) = mid;
  }
  return std::midpoint(x0, x1);
}

template <typename F, typename... A>
std::array<double, 2> bracket_expand(F fn, double x0, double x1, double target, const A&... arg) {
  while (fn(arg..., x0) > target) x0 -= x1 - x0;
  while (fn(arg..., x1) < target) x1 += x1 - x0;
  return {x0, x1};
}

template <typename F, typename... A>
double section_peak_ref(F fn, double lo, double hi, const A&... arg) {
  const double ratio  = 1.0 / std::numbers::phi;
  double       c      = hi - ratio * (hi - lo);
  double       d      = lo + ratio * (hi - lo);
  double       c_poss = fn(arg..., c);
  double       d_poss = fn(arg..., d);

  while (lo < c && c < d && d < hi) {
    if (c_poss > d_poss) {
      hi     = d;
      d      = c;
      d_poss = c_poss;
      c      = hi - ratio * (hi - lo);
      c_poss = fn(arg..., c);
    }

    else {
      lo     = c;
      c      = d;
      c_poss = d_poss;
      d      = lo + ratio * (hi - lo);
      d_poss = fn(arg..., d);
    }
  }

  return (lo + hi) / 2.0;
}

template <typename M>
std::optional<double>
otsus_method(std::span<const double> value, std::span<const double> weight, M m) {
  vec<std::pair<double, double>> v;
  for (std::size_t i = 0; i < value.size(); ++i) {
    const double x = m.fwd(value[i]);
    if (!std::isfinite(x)) continue;
    v.emplace_back(x, weight[i]);
  }

  std::ranges::sort(v);
  const std::size_t     n = v.size();
  std::optional<double> result;
  if (n >= 4) {
    vec moment;
    for (const auto& [x, w] : v) moment.push_back(w * x);
    const vec    omega   = run_sum(v, &std::pair<double, double>::second);
    const vec    mu      = run_sum(moment, std::identity{});
    const double omega_t = omega.back();
    const double mu_t    = mu.back();

    std::size_t arg = 1;
    double      y1  = -1.0;
    for (std::size_t i = 1; i < n; ++i) {
      const double w0     = omega[i] / omega_t;
      const double m0     = mu[i] / omega[i];
      const double m1     = (mu_t - mu[i]) / (omega_t - omega[i]);
      const double delta  = m0 - m1;
      const double weight = w0 * (1.0 - w0);
      const double var_b  = weight * delta * delta;

      if (var_b > y1) {
        y1  = var_b;
        arg = i;
      }
    }

    result = m.inv(std::midpoint(v.at(arg - 1).first, v.at(arg).first));
  }

  return result;
}

inline std::optional<vec<>> cholesky_solve(const vvec<>& A, const vec<>& b) {
  const std::size_t n = b.size();
  vvec              L(n, vec<>(n));
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j <= i; ++j) {
      double dot = A[i][j];
      for (std::size_t k = 0; k < j; ++k) dot -= L[i][k] * L[j][k];

      if (i == j) {
        if (!(dot > 0.0)) return std::nullopt;
        L[i][i] = std::sqrt(dot);
      }
      else
        L[i][j] = dot / L[j][j];
    }

  vec y(n);
  for (std::size_t i = 0; i < n; ++i) {
    double dot = b[i];
    for (std::size_t k = 0; k < i; ++k) dot -= L[i][k] * y[k];
    y[i] = dot / L[i][i];
  }
  vec x(n);
  for (std::size_t i = n; i-- > 0;) {
    double dot = y[i];
    for (std::size_t k = i + 1; k < n; ++k) dot -= L[k][i] * x[k];
    x[i] = dot / L[i][i];
  }

  return x;
}

inline vec<> levinson_next(const vec<>& a, const vec<>& autocorr, double& error) {
  const std::size_t m   = a.size();
  double            acc = autocorr[m];
  for (std::size_t k = 1; k < m; ++k) acc += a[k] * autocorr[m - k];
  const double reflection = -acc / error;
  vec          next(m + 1);
  next[0] = 1.0;
  for (std::size_t k = 1; k < m; ++k) next[k] = a[k] + reflection * a[m - k];
  next[m] = reflection;
  error *= 1.0 - reflection * reflection;
  return next;
}

inline vec<std::size_t> complete_linkage(const vvec<>& similarity, const vvec<bool>& related) {
  const std::size_t n = similarity.size();
  vvec<std::size_t> member;
  for (std::size_t i = 0; i < n; ++i) member.push_back({i});

  bool merged = true;
  while (merged) {
    merged           = false;
    double      best = -k::INF<>;
    std::size_t into = 0;
    std::size_t from = 0;
    for (std::size_t a = 0; a < member.size(); ++a)
      for (std::size_t b = a + 1; b < member.size(); ++b) {
        bool   every = true;
        double least = k::INF<>;
        for (std::size_t i : member[a])
          for (std::size_t j : member[b]) {
            every = every && related[i][j];
            least = std::min(least, similarity[i][j]);
          }

        if (every && least > best) {
          best   = least;
          into   = a;
          from   = b;
          merged = true;
        }
      }

    if (merged) {
      member[into].insert(member[into].end(), member[from].begin(), member[from].end());
      member.erase(member.begin() + from);
    }
  }

  vec<std::size_t> set(n);
  for (const vec<std::size_t>& each : member) {
    const std::size_t first = *std::ranges::min_element(each);
    for (std::size_t i : each) set[i] = first;
  }

  return set;
}

inline vcomplex<> polynomial_root(std::span<const double> polynomial) {
  const std::size_t p       = polynomial.size() - 1;
  const double      round   = 2.0 * p * k::eps;
  const double      product = std::abs(polynomial[p] / polynomial[0]);
  const double      radius  = std::pow(product, 1.0 / p);
  vcomplex          root;
  for (std::size_t i = 0; i < p; ++i) {
    const double angle = k::tau * i / p + k::pi / (2.0 * p);
    root.push_back(std::polar(radius, angle));
  }

  for (std::size_t done = 0; done < p;) {
    done = 0;
    for (std::size_t i = 0; i < p; ++i) {
      const double size = std::abs(root[i]);
      complex      value{1.0, 0.0};
      complex      slope{0.0, 0.0};
      double       bound = 1.0;
      for (std::size_t k = 1; k <= p; ++k) {
        const double coefficient = polynomial[k] / polynomial[0];

        slope = slope * root[i] + value;
        value = value * root[i] + coefficient;
        bound = bound * size + std::abs(coefficient);
      }

      if (std::abs(value) <= round * bound) {
        ++done;
        continue;
      }

      complex repel{0.0, 0.0};
      for (std::size_t j = 0; j < p; ++j)
        if (j != i) repel += 1.0 / (root[i] - root[j]);
      const complex newton = value / slope;
      root[i] -= newton / (1.0 - newton * repel);
    }
  }

  return root;
}

inline vvec<> pole_polynomial(const vec<>& autocorr) {
  vvec<> polynomial{vec<>{1.0}};
  double error = autocorr[0];
  for (std::size_t m = 1; m < autocorr.size(); ++m) {
    double      next_error = error;
    const vec<> next       = levinson_next(polynomial.back(), autocorr, next_error);
    if (!(next_error > 0.0)) break;
    error = next_error;
    polynomial.push_back(next);
  }
  return polynomial;
}

// 2x2 Determinant
template <typename T>
constexpr T determinant(const std::array<std::array<T, 2>, 2>& M) {
  return M[0][0] * M[1][1] - M[0][1] * M[1][0];
}

// 3x3 Determinant
template <typename T>
constexpr T determinant(const std::array<std::array<T, 3>, 3>& M) {
  return M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
       - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
       + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
}

// TODO: Add a 4×4 determinant overload for 3D homogeneous transformations
// TODO: Adapt the solver to accept multiple constant vectors (AX = B) at once
template <typename T, std::size_t N>
std::array<T, N> cramers_rule(const std::array<std::array<T, N>, N>& A, const std::array<T, N>& b) {
  const T          a_det = determinant(A);
  std::array<T, N> x{};
  for (std::size_t col = 0; col < N; ++col) {
    std::array<std::array<T, N>, N> Ai = A;
    for (std::size_t row = 0; row < N; ++row) Ai[row][col] = b[row];
    x[col] = determinant(Ai) / a_det;
  }

  return x;
}

inline vec<int> hungarian_assign(const vvec<>& cost) {
  const int row_count = static_cast<int>(cost.size());
  const int col_count = row_count > 0 ? static_cast<int>(cost[0].size()) : 0;
  vec<int>  match(row_count, -1);
  if (row_count == 0 || col_count == 0) return match;

  const int dim = std::max(row_count, col_count);
  vec       u(dim + 1, 0.0), v(dim + 1, 0.0);
  vec<int>  p(dim + 1, 0), way(dim + 1, 0);
  for (int i = 1; i <= dim; ++i) {
    p[0]         = i;
    int       j0 = 0;
    vec       minv(dim + 1, k::INF<>);
    vec<bool> visited(dim + 1, false);

    do {
      visited[j0]     = true;
      const int i0    = p[j0];
      double    delta = k::INF<>;
      int       j1    = -1;

      for (int j = 1; j <= dim; ++j)
        if (!visited[j]) {
          const double entry = (i0 <= row_count && j <= col_count) ? cost[i0 - 1][j - 1] : 0.0;
          const double slack = entry - u[i0] - v[j];

          if (slack < minv[j]) {
            minv[j] = slack;
            way[j]  = j0;
          }

          if (minv[j] < delta) {
            delta = minv[j];
            j1    = j;
          }
        }

      for (int j = 0; j <= dim; ++j)
        if (visited[j]) {
          u[p[j]] += delta;
          v[j] -= delta;
        }
        else
          minv[j] -= delta;
      j0 = j1;
    }
    while (p[j0] != 0);

    do {
      const int j1 = way[j0];
      p[j0]        = p[j1];
      j0           = j1;
    }
    while (j0);
  }

  for (int j = 1; j <= dim; ++j) {
    const int row = p[j] - 1;
    const int col = j - 1;
    if (row < row_count && col < col_count && cost[row][col] < 0.0) match[row] = col;
  }
  return match;
}

inline vec<int> greedy_assign(const vvec<>& cost) {
  const std::size_t row_count = cost.size();
  const std::size_t col_count = row_count > 0 ? cost[0].size() : 0;
  vec<int>          match(row_count, -1);
  if (row_count == 0 || col_count == 0) return match;

  vec<bool> row_taken(row_count, false);
  vec<bool> col_taken(col_count, false);
  for (;;) {
    double      lowest_cost = 0.0;
    std::size_t lowest_row  = 0;
    int         lowest_col  = -1;

    for (std::size_t row = 0; row < row_count; ++row) {
      if (row_taken[row]) continue;
      for (std::size_t col = 0; col < col_count; ++col) {
        if (col_taken[col] || cost[row][col] >= lowest_cost) continue;
        lowest_cost = cost[row][col];
        lowest_row  = row;
        lowest_col  = static_cast<int>(col);
      }
    }

    if (lowest_col == -1) break;
    row_taken[lowest_row] = true;
    col_taken[lowest_col] = true;
    match[lowest_row]     = lowest_col;
  }

  return match;
}

inline void
open_track(vvec<int>& track, vec<std::size_t>& last_step, std::size_t n, std::size_t i, int item) {
  track.emplace_back(n, -1);
  track.back()[i] = item;
  last_step.push_back(i);
}

template <typename F>
inline vvec<int> cosine_track(const vvvec<>& step, double threshold, std::size_t gap, F assign) {
  if (step.empty()) return {};
  const std::size_t n = step.size();
  vvec<int>         track;
  vec<std::size_t>  last_step;
  for (int item = 0; item < static_cast<int>(step[0].size()); ++item)
    open_track(track, last_step, n, 0, item);

  for (std::size_t i = 1; i < n; ++i) {
    vec<std::size_t> active;
    for (std::size_t t = 0; t < track.size(); ++t)
      if (i - last_step[t] <= gap) active.push_back(t);

    const std::size_t item_count = step[i].size();
    vvec              cost(active.size(), vec<>(item_count, 0.0));
    for (std::size_t row = 0; row < active.size(); ++row) {
      const std::size_t prev_step = last_step[active[row]];
      const int         prev_item = track[active[row]][prev_step];
      const vec<>&      prev      = step[prev_step][prev_item];
      for (std::size_t col = 0; col < item_count; ++col) {
        const vec<>& curr = step[i][col];
        const double sim  = cosine(prev, curr);
        if (sim >= threshold) cost[row][col] = -sim;
      }
    }

    const vec<int> match = assign(cost);
    vec<bool>      taken(item_count, false);
    for (std::size_t row = 0; row < active.size(); ++row) {
      const int col = match[row];
      if (col >= 0) {
        track[active[row]][i]  = col;
        last_step[active[row]] = i;
        taken[col]             = true;
      }
    }

    for (int col = 0; col < static_cast<int>(item_count); ++col)
      if (!taken[col]) open_track(track, last_step, n, i, col);
  }

  return track;
}

template <typename X0, typename X1, typename N>
inline bool divergence_decreased(X0 x0, X1 x1, N n) {
  if (x0 == k::INF<>) return x1 < x0;
  const double round = x0 * n * k::eps;
  return x1 < x0 - round;
}

inline double meyer_transition(double u) { return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u); }
}
