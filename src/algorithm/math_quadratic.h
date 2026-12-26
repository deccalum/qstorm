#pragma once

#include <ranges>

#include "algorithm/math_solver.h"

namespace qstorm::algorithm {

/// - `a`: curvature (quadratic)
/// - `b`: initial slope at x=0 (linear)
/// - `c`: y-intercept (constant)
template <typename X = double, typename Y = double, typename S = double>
struct Quadratic {
  double a, b, c;

  double operator()(X x) const { return eval(x); }
  double eval(X x) const { return (a * x * x) + (b * x) + c; }
  double slope(X x) const { return (2 * a * x) + b; }
  double xslope(S s) const { return (s - b) / (2 * a); }

  struct Knot {
    X x;
    Y y;
    S slope;
  };

  struct Error {
    Quadratic curve;
    double    sse;
  };

  struct Merge {
    Error  merged;
    double delta_sse;
    double bend;
  };

  struct Cross {
    Knot      c0, c, c1;
    Quadratic qc0, qc1;

    double operator()(double x) const { return x <= c.x ? qc0(X{x - c0.x}) : qc1(X{x - c.x}); }
  };
};

/// Quadratic `ax² + bx + c`
///
/// `y = ax^2 + bx + c` across a range of `[x, y]`
/// - s1: x^1, x^2, x^3, x^4
/// - t0: y, x*y, x^2*y
template <typename X = double, typename Y = double, typename S = double, std::ranges::sized_range R>
Quadratic<X, Y, S> point_quadratic(R&& pt) {
  double s0 = std::ranges::size(pt);
  double s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0;
  double t0 = 0.0, t1 = 0.0, t2 = 0.0;

  for (auto&& [px, py] : pt) {
    double x  = px;
    double y  = py;
    double xx = x * x;

    s1 += x;
    s2 += xx;
    s3 += xx * x;
    s4 += xx * xx;

    t0 += y;
    t1 += x * y;
    t2 += xx * y;
  }

  std::array A1 = {s4, s3, s2};
  std::array A2 = {s3, s2, s1};
  std::array A3 = {s2, s1, s0};
  std::array A  = {A1, A2, A3};
  std::array b  = {t2, t1, t0};

  auto x = cramers_rule(A, b);
  return Quadratic<X, Y, S>{x[0], x[1], x[2]};
}

template <typename X = double, typename Y = double, typename S = double,
          std::ranges::forward_range R>
Quadratic<X, Y, S> point_quad_anchor(R&& pt, decltype(Quadratic<X, Y, S>::c) anchor) {
  double span = 0.0;
  for (auto&& [px, py] : pt) {
    (void)py;
    span = std::max<double>(span, std::abs(px));
  }

  double s2 = 0.0, s3 = 0.0, s4 = 0.0;
  double t1 = 0.0, t2 = 0.0;

  for (auto&& [px, py] : pt) {
    double x  = px / span;
    double y  = py - anchor;
    double xx = x * x;

    s2 += xx;
    s3 += xx * x;
    s4 += xx * xx;

    t1 += x * y;
    t2 += xx * y;
  }

  std::array A1 = {s4, s3};
  std::array A2 = {s3, s2};
  std::array A  = {A1, A2};
  std::array b  = {t2, t1};

  auto x = cramers_rule(A, b);

  return Quadratic<X, Y, S>{x[0] / (span * span), x[1] / span, anchor};
}

template <typename X = double, typename Y = double, typename S = double,
          std::ranges::forward_range R>
Quadratic<X, Y, S>
point_quad_anchor(R&& pt, decltype(Quadratic<X, Y, S>::c) y0, decltype(Quadratic<X, Y, S>::c) y1) {
  double span = 0.0;
  for (auto&& [px, py] : pt) {
    (void)py;
    span = std::max<double>(span, px);
  }
  if (!(span > 0.0)) return Quadratic<X, Y, S>{0.0, 0.0, y0};

  double num = 0.0, den = 0.0;
  for (auto&& [px, py] : pt) {
    const double u    = px / span;
    const double line = y0 + (y1 - y0) * u;
    const double w    = u * (u - 1.0);
    num += w * (py - line);
    den += w * w;
  }

  const double a_norm = den > 0.0 ? num / den : 0.0;
  const double a      = a_norm / (span * span);
  const double b      = (y1 - y0 - a_norm) / span;
  return Quadratic<X, Y, S>{a, b, y0};
}

template <typename X = double, typename Y = double, typename S = double,
          std::ranges::random_access_range R>
typename Quadratic<X, Y, S>::Error
quadratic_error(R&& source, std::size_t i0, std::size_t i1, std::optional<double> y0 = std::nullopt,
                std::optional<double> y1 = std::nullopt) {
  const auto i      = std::ranges::begin(source);
  const auto slice  = std::ranges::subrange(i + i0, i + i1 + 1);
  const auto [x, y] = i[i0];
  (void)y;

  const double x0 = x;
  vec<pt<>>    local;
  local.reserve(i1 - i0 + 1);
  for (auto&& [px, py] : slice) local.push_back({px - x0, py});

  Quadratic<X, Y, S> curve;
  if (y0 && y1)
    curve = point_quad_anchor<X, Y, S>(local, *y0, *y1);
  else if (y0)
    curve = point_quad_anchor<X, Y, S>(local, *y0);
  else
    curve = point_quadratic<X, Y, S>(local);

  return {curve, squared_error(slice, curve, x0)};
}

template <typename X = double, typename Y = double, typename S = double,
          std::ranges::random_access_range R>
vec<typename Quadratic<X, Y, S>::Knot>
linked_knot(R&& source, std::span<const std::size_t> breakpoint) {
  if (breakpoint.size() < 2) return {};

  const auto        i   = std::ranges::begin(source);
  const std::size_t m   = breakpoint.size() - 1;
  const std::size_t dim = 2 * m + 1;

  vvec<> A(dim, vec<>(dim, 0.0));
  vec<>  b(dim, 0.0);

  vec<> xk(m + 1);
  for (std::size_t k = 0; k <= m; ++k) {
    const auto [px, py] = i[breakpoint[k]];
    (void)py;
    xk[k] = px;
  }

  for (std::size_t k = 0; k < m; ++k) {
    const std::size_t i0  = k == 0 ? breakpoint[k] : breakpoint[k] + 1;
    const std::size_t i1  = breakpoint[k + 1];
    const double      len = xk[k + 1] - xk[k];

    const std::array<std::size_t, 3> idx = {k, k + 1, m + 1 + k};

    for (std::size_t j = i0; j <= i1; ++j) {
      const auto [px, py] = i[j];
      const double u      = (px - xk[k]) / len;

      const std::array<double, 3> phi = {1.0 - u, u, u * (u - 1.0)};

      for (std::size_t r = 0; r < 3; ++r) {
        b[idx[r]] += phi[r] * py;
        for (std::size_t c = 0; c < 3; ++c) A[idx[r]][idx[c]] += phi[r] * phi[c];
      }
    }

    if (A[m + 1 + k][m + 1 + k] == 0.0) A[m + 1 + k][m + 1 + k] = 1.0;
  }

  const std::optional<vec<>> coeff = cholesky_solve(A, b);
  if (!coeff) return {};

  vec<> s_l(m);
  vec<> s_r(m);
  for (std::size_t k = 0; k < m; ++k) {
    const double dy  = (*coeff)[k + 1] - (*coeff)[k];
    const double a   = (*coeff)[m + 1 + k];
    const double len = xk[k + 1] - xk[k];

    s_l[k] = (dy - a) / len;
    s_r[k] = (dy + a) / len;
  }

  vec<typename Quadratic<X, Y, S>::Knot> knot(m + 1);
  for (std::size_t k = 0; k <= m; ++k) {
    double slope = 0.0;
    if (k == 0)
      slope = s_l[0];
    else if (k == m)
      slope = s_r[m - 1];
    else if (s_r[k - 1] * s_l[k] > 0.0)
      slope = 2.0 * s_r[k - 1] * s_l[k] / (s_r[k - 1] + s_l[k]);

    knot[k] = {X{xk[k]}, Y{(*coeff)[k]}, S{slope}};
  }

  return knot;
}

template <typename X = double, typename Y = double, typename S = double>
typename Quadratic<X, Y, S>::Cross
cross_quadratic(typename Quadratic<X, Y, S>::Knot c0, typename Quadratic<X, Y, S>::Knot c1,
                double xc) {
  const double l0 = xc - c0.x;
  const double l1 = c1.x - xc;
  const double dy = c1.y - c0.y;
  const double s0 = c0.slope;
  const double s1 = c1.slope;
  const double sc = (2.0 * dy - s0 * l0 - s1 * l1) / (l0 + l1);
  const double yc = c0.y + 0.5 * (s0 + sc) * l0;

  const Quadratic<X, Y, S> qc0{(sc - s0) / (2.0 * l0), s0, c0.y};
  const Quadratic<X, Y, S> qc1{(s1 - sc) / (2.0 * l1), sc, yc};

  const typename Quadratic<X, Y, S>::Knot c{X{xc}, Y{yc}, S{sc}};
  return {c0, c, c1, qc0, qc1};
}

template <typename X = double, typename Y = double, typename S = double, std::ranges::input_range R>
double neg_cross_error(R slice, typename Quadratic<X, Y, S>::Knot c0,
                       typename Quadratic<X, Y, S>::Knot c1, double xc) {
  return -squared_error(slice, cross_quadratic<X, Y, S>(c0, c1, xc));
}

template <typename X = double, typename Y = double, typename S = double,
          std::ranges::random_access_range R>
typename Quadratic<X, Y, S>::Cross
span_crosspoint(R&& source, std::size_t i0, std::size_t i1, typename Quadratic<X, Y, S>::Knot c0,
                typename Quadratic<X, Y, S>::Knot c1) {
  const double x0 = c0.x;
  const double x1 = c1.x;
  if (i1 <= i0 + 1) return cross_quadratic<X, Y, S>(c0, c1, std::midpoint(x0, x1));

  const auto i            = std::ranges::begin(source);
  const auto slice        = std::ranges::subrange(i + i0, i + i1 + 1);
  const auto [x_lo, y_lo] = i[i0 + 1];
  const auto [x_hi, y_hi] = i[i1 - 1];
  (void)y_lo;
  (void)y_hi;

  const double lo = std::midpoint<double>(x0, x_lo);
  const double hi = std::midpoint<double>(x_hi, x1);
  using Slice     = std::remove_cvref_t<decltype(slice)>;
  const double xc = section_peak_ref(neg_cross_error<X, Y, S, Slice>, lo, hi, slice, c0, c1);
  return cross_quadratic<X, Y, S>(c0, c1, xc);
}

inline bool
lower_merge_step(const Quadratic<>::Merge& a, const Quadratic<>::Merge& b, double zero_tol) {
  const bool a_zero = a.delta_sse <= zero_tol;
  const bool b_zero = b.delta_sse <= zero_tol;
  if (a_zero && b_zero) return a.bend < b.bend;
  if (a_zero != b_zero) return a_zero;
  return a.delta_sse < b.delta_sse;
}

template <std::ranges::random_access_range R>
Quadratic<>::Merge span_merge_step(R&& source, const vec<std::size_t>& breakpt,
                                   const vec<Quadratic<>::Error>& span, std::size_t k) {
  const auto        i  = std::ranges::begin(source);
  const std::size_t ia = breakpt[k - 1];
  const std::size_t ib = breakpt[k];
  const std::size_t ic = breakpt[k + 1];

  const auto [xa, ya] = i[ia];
  const auto [xb, yb] = i[ib];
  const auto [xc, yc] = i[ic];

  const double ya_val = ya;
  const double yb_val = yb;
  const double yc_val = yc;

  const double dx      = xc - xa;
  const double u       = dx > 0.0 ? (xb - xa) / dx : 0.0;
  const double chord_y = ya_val + (yc_val - ya_val) * u;

  const Quadratic<>::Error merged = quadratic_error(source, ia, ic, ya_val, yc_val);

  const double split_sse = span[k - 1].sse + span[k].sse;
  const double delta_sse = std::max(0.0, merged.sse - split_sse);
  return {merged, delta_sse, std::abs(yb_val - chord_y)};
}

template <std::ranges::random_access_range R>
  requires std::ranges::sized_range<R>
vec<std::size_t> bic_quadratic_breakpoints(R&& source, double variance) {
  const std::size_t n = std::ranges::size(source);
  vec<std::size_t>  breakpt(n);
  for (std::size_t i = 0; i < n; ++i) breakpt[i] = i;
  if (n < 2 || breakpt.size() <= 2) return breakpt;

  const auto              it = std::ranges::begin(source);
  const std::size_t       m  = breakpt.size() - 1;
  vec<Quadratic<>::Error> span(m);
  for (std::size_t k = 0; k < m; ++k) {
    const auto [xa, ya] = it[breakpt[k]];
    const auto [xb, yb] = it[breakpt[k + 1]];
    (void)xa;
    (void)xb;
    span[k] = quadratic_error(source, breakpt[k], breakpt[k + 1], ya, yb);
  }

  vec<Quadratic<>::Merge> step(breakpt.size());
  for (std::size_t k = 1; k + 1 < breakpt.size(); ++k)
    step[k] = span_merge_step(source, breakpt, span, k);

  const double zero_tol = k::eps * std::max(variance, k::eps);
  while (breakpt.size() > 2) {
    std::size_t target = 1;
    for (std::size_t k = 2; k + 1 < breakpt.size(); ++k)
      if (lower_merge_step(step[k], step[target], zero_tol)) target = k;

    const double split_sse = span[target - 1].sse + span[target].sse;
    const bool   improves  = variance > 0.0 ? bic_cost(step[target].merged.sse, variance, 1.0, n)
                                                <= bic_cost(split_sse, variance, 4.0, n)
                                            : step[target].delta_sse <= zero_tol;
    if (!improves) break;

    breakpt.erase(breakpt.begin() + static_cast<std::ptrdiff_t>(target));
    span[target - 1] = step[target].merged;
    span.erase(span.begin() + static_cast<std::ptrdiff_t>(target));
    step.erase(step.begin() + static_cast<std::ptrdiff_t>(target));

    if (target > 1 && target < breakpt.size())
      step[target - 1] = span_merge_step(source, breakpt, span, target - 1);
    if (target + 1 < breakpt.size()) step[target] = span_merge_step(source, breakpt, span, target);
  }

  return breakpt;
}
}
