#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <numbers>
#include <span>
#include <type_traits>
#include <utility>
#include <variant>

#include "algorithm/math_constant.h"
#include "algorithm/math_scalar.h"

namespace qstorm::synth {

template <typename Spec = void, std::floating_point T = double>
struct Filter;

namespace filter {
template <std::size_t N, std::floating_point T = double>
struct Pass {
  std::array<T, N> m;

  constexpr T operator[](std::size_t i) const { return m[i]; }

  template <std::floating_point U>
    requires(!std::is_same_v<T, U>)
  constexpr operator Pass<N, U>() const {
    Pass<N, U> pass{};
    for (std::size_t i = 0; i < N; ++i) pass.m[i] = U(m[i]);
    return pass;
  }
};

template <std::size_t N, std::floating_point T>
constexpr std::array<T, N> to_column(const Pass<N, T>& p) {
  return p.m;
}

template <std::size_t N, std::floating_point T>
constexpr Pass<N, T> from_column(const std::array<T, N>& m, std::type_identity<Pass<N, T>>) {
  return {m};
}

template <std::size_t N, std::floating_point T>
constexpr Pass<N, T> morph(const Pass<N, T>& a, const Pass<N, T>& b, std::type_identity_t<T> t) {
  const T    u = std::clamp(t, T{0}, T{1});
  Pass<N, T> pass{};
  for (std::size_t i = 0; i < N; ++i) pass.m[i] = std::lerp(a[i], b[i], u);
  return pass;
}

template <std::size_t N, std::floating_point T>
constexpr Pass<N, T> scale(const Pass<N, T>& p, std::type_identity_t<T> gain) {
  Pass<N, T> scaled{};
  for (std::size_t i = 0; i < N; ++i) scaled.m[i] = p[i] * gain;
  return scaled;
}

template <std::size_t N, std::floating_point T>
constexpr T tap(const Pass<N, T>& p, const std::array<T, N>& node) {
  T total{};
  for (std::size_t i = 0; i < N; ++i) total += p[i] * node[i];
  return total;
}

template <std::floating_point T>
inline T cutoff_ratio(T fc, T rho) {
  if (!(rho > T{0}) || !(fc > T{0})) return k::min_normal<T>;
  return std::clamp(fc / rho, k::min_normal<T>, std::nextafter(T{0.5}, T{0}));
}

template <std::floating_point T>
inline complex<T> unit_z1(T f, T rho) {
  return std::polar(T{1}, -T{2} * k::pi_v<T> * (f / rho));
}

// ********************************************************
// *** [TPT] 1-pole 6 dB/oct 2 cutoff passes            ***
// *** G = g/(1+g), g = tan(pi*fc/rho)                  ***
// *** passes: bypass, lp, hp, all                      ***
// ********************************************************

namespace pole {
inline constexpr Pass<2> bypass{+1, +0};
inline constexpr Pass<2> lp{+0, +1};
inline constexpr Pass<2> hp{+1, -1};
inline constexpr Pass<2> all{+1, -2};

template <std::floating_point T = double>
struct State {
  T    ic{};
  void clear() { ic = T{0}; }
};

template <std::floating_point T = double>
struct Coeff {
  T          G{};
  Pass<2, T> pass = lp;

  State<T> state() const { return {}; }
  T        step(State<T>& st, T x) const {
    const T v = (x - st.ic) * G;
    const T y = v + st.ic;
    st.ic     = y + v;
    return tap(pass, std::array<T, 2>{x, y});
  }

  complex<T> response(T f, T rho) const {
    const complex<T> z1   = unit_z1(f, rho);
    const complex<T> h_lp = G * (T{1} + z1) / (T{1} - (T{1} - T{2} * G) * z1);
    return pass[0] + pass[1] * h_lp;
  }

  T mag2(T w_tan) const {
    const T g = G / (T{1} - G);
    if (w_tan <= g) {
      const T u   = w_tan / g;
      const T u2  = u * u;
      const T re  = (pass[0] + pass[1]) + pass[0] * u2;
      const T im  = -pass[1] * u;
      const T den = T{1} + u2;
      return (re * re + im * im) / (den * den);
    }
    const T v   = g / w_tan;
    const T v2  = v * v;
    const T re  = pass[0] + (pass[0] + pass[1]) * v2;
    const T im  = -pass[1] * v;
    const T den = T{1} + v2;
    return (re * re + im * im) / (den * den);
  }
};

template <std::floating_point T = double>
struct Spec {
  T          fc{};
  Pass<2, T> pass = lp;

  Coeff<T> tune(T rho) const {
    const T g = std::tan(k::pi_v<T> * cutoff_ratio(fc, rho));
    return {g / (T{1} + g), pass};
  }
};
}

// ********************************************************
// *** [TPT SVF] 12 dB/oct 3 cutoff passes              ***
// *** State Variable Filter                            ***
// *** passes: bypass, lp, band, hp, notch, all         ***
// *** q default 1/sqrt(2), k = 1/q                     ***
// ********************************************************

namespace svf {
inline constexpr Pass<3> bypass{+1, +0, +0};
inline constexpr Pass<3> lp{+0, +0, +1};
inline constexpr Pass<3> band{+0, +1, +0};
inline constexpr Pass<3> hp{+1, -1, -1};
inline constexpr Pass<3> notch{+1, -1, +0};
inline constexpr Pass<3> all{+1, -2, +0};

template <std::floating_point T = double>
struct State {
  T    ic1{}, ic2{};
  void clear() { ic1 = ic2 = T{0}; }
};

template <std::floating_point T = double>
struct Coeff {
  T          k{1}, a1{}, a2{}, a3{};
  Pass<3, T> pass = lp;

  State<T> state() const { return {}; }
  T        step(State<T>& st, T x) const {
    const T v3 = x - st.ic2;
    const T v1 = a1 * st.ic1 + a2 * v3;
    const T v2 = st.ic2 + a2 * st.ic1 + a3 * v3;
    st.ic1     = T{2} * v1 - st.ic1;
    st.ic2     = T{2} * v2 - st.ic2;
    return tap(pass, std::array<T, 3>{x, k * v1, v2});
  }

  complex<T> response(T f, T rho) const {
    const complex<T> z1   = unit_z1(f, rho);
    const T          g    = a2 / a1;
    const complex<T> cp   = T{1} + z1;
    const complex<T> dm   = T{1} - z1;
    const complex<T> den  = dm * dm + g * k * cp * dm + g * g * cp * cp;
    const complex<T> h_bp = (g * cp * dm) / den;
    const complex<T> h_lp = (g * g * cp * cp) / den;
    return pass[0] + pass[1] * (k * h_bp) + pass[2] * h_lp;
  }

  T mag2(T w_tan) const {
    const T g = a2 / a1;
    if (w_tan <= g) {
      const T u  = w_tan / g;
      const T d  = T{1} - u * u;
      const T ku = k * u;
      const T re = pass[0] * d + pass[2];
      const T im = (pass[0] + pass[1]) * ku;
      return (re * re + im * im) / (d * d + ku * ku);
    }
    const T v  = g / w_tan;
    const T v2 = v * v;
    const T d  = v2 - T{1};
    const T kv = k * v;
    const T re = pass[0] * d + pass[2] * v2;
    const T im = (pass[0] + pass[1]) * kv;
    return (re * re + im * im) / (d * d + kv * kv);
  }
};

template <std::floating_point T = double>
struct Spec {
  T          fc{};
  T          q{T{1} / std::numbers::sqrt2_v<T>};
  Pass<3, T> pass = lp;

  Coeff<T> tune(T rho) const {
    const T g  = std::tan(k::pi_v<T> * cutoff_ratio(fc, rho));
    const T k  = T{1} / std::max(q, std::sqrt(k::min_normal<T>));
    const T a1 = T{1} / (T{1} + g * (g + k));
    const T a2 = g * a1;
    const T a3 = g * a2;
    return {k, a1, a2, a3, pass};
  }
};
}

// ********************************************************
// *** [TPT ZDF] 6N dB/oct N-stage Ladder               ***
// *** Zero-Delay-Feedback                              ***
// *** lp/hp 6-24, bp6, bp12, notch, all2               ***
// *** N default 4, res in [0, 1)                       ***
// ********************************************************

namespace ladder {
inline constexpr Pass<5> bypass{+1, +0, +0, +0, +0};
inline constexpr Pass<5> lp6{+0, +1, +0, +0, +0};
inline constexpr Pass<5> lp12{+0, +0, +1, +0, +0};
inline constexpr Pass<5> lp18{+0, +0, +0, +1, +0};
inline constexpr Pass<5> lp24{+0, +0, +0, +0, +1};
inline constexpr Pass<5> hp6{+1, -1, +0, +0, +0};
inline constexpr Pass<5> hp12{+1, -2, +1, +0, +0};
inline constexpr Pass<5> hp18{+1, -3, +3, -1, +0};
inline constexpr Pass<5> hp24{+1, -4, +6, -4, +1};
inline constexpr Pass<5> bp6{+0, +2, -2, +0, +0};
inline constexpr Pass<5> bp12{+0, +0, +4, -8, +4};
inline constexpr Pass<5> notch{+1, -2, +2, +0, +0};
inline constexpr Pass<5> all2{+1, -4, +4, +0, +0};

template <std::size_t N, std::floating_point T = double>
constexpr Pass<N + 1, T> pass_lp() {
  Pass<N + 1, T> p{};
  p.m[N] = T{1};
  return p;
}

template <std::size_t N = 4, std::floating_point T = double>
struct State {
  std::array<T, N> s{};
  void             clear() { s.fill(T{0}); }
};

template <std::size_t N = 4, std::floating_point T = double>
struct Coeff {
  T              G{}, k{}, inv_fb{1};
  Pass<N + 1, T> pass = pass_lp<N, T>();
  T              comp{};

  State<N, T> state() const { return {}; }
  T           step(State<N, T>& st, T x) const {
    T sum{};
    for (std::size_t i = 0; i < N; ++i) sum = sum * G + st.s[i];
    const T S = (T{1} - G) * sum;

    std::array<T, N + 1> node{};
    node[0] = (x * (T{1} + comp * k) - k * S) * inv_fb;

    for (std::size_t i = 0; i < N; ++i) {
      const T v   = (node[i] - st.s[i]) * G;
      node[i + 1] = v + st.s[i];
      st.s[i]     = node[i + 1] + v;
    }
    return tap(pass, node);
  }

  complex<T> response(T f, T rho) const {
    const complex<T> z1 = unit_z1(f, rho);
    const complex<T> h1 = G * (T{1} + z1) / (T{1} - (T{1} - T{2} * G) * z1);
    complex<T>       hn{T{1}, T{0}};
    for (std::size_t i = 0; i < N; ++i) hn *= h1;
    const complex<T> h0  = (T{1} + comp * k) / (T{1} + k * hn);
    complex<T>       cur = h0;
    complex<T>       out = pass[0] * cur;
    for (std::size_t i = 1; i <= N; ++i) {
      cur *= h1;
      out += pass[i] * cur;
    }
    return out;
  }

  T mag2(T w_tan) const
    requires(N == 4)
  {
    const T g  = G / (T{1} - G);
    const T sc = T{1} + comp * k;
    if (w_tan <= g) {
      const T u   = w_tan / g;
      const T u2  = u * u;
      const T u3  = u2 * u;
      const T u4  = u2 * u2;
      const T r4r = T{1} - T{6} * u2 + u4;
      const T r4i = T{4} * u - T{4} * u3;
      const T r3r = T{1} - T{3} * u2;
      const T r3i = T{3} * u - u3;
      const T r2r = T{1} - u2;
      const T r2i = T{2} * u;
      const T nr  = pass[0] * r4r + pass[1] * r3r + pass[2] * r2r + pass[3] + pass[4];
      const T ni  = pass[0] * r4i + pass[1] * r3i + pass[2] * r2i + pass[3] * u;
      const T dr  = r4r + k;
      return (sc * sc) * (nr * nr + ni * ni) / (dr * dr + r4i * r4i);
    }
    const T v   = g / w_tan;
    const T v2  = v * v;
    const T v3  = v2 * v;
    const T v4  = v2 * v2;
    const T r4r = v4 - T{6} * v2 + T{1};
    const T r4i = T{4} * v3 - T{4} * v;
    const T r3r = v4 - T{3} * v2;
    const T r3i = T{3} * v3 - v;
    const T r2r = v4 - v2;
    const T r2i = T{2} * v3;
    const T nr  = pass[0] * r4r + pass[1] * r3r + pass[2] * r2r + pass[3] * v4 + pass[4] * v4;
    const T ni  = pass[0] * r4i + pass[1] * r3i + pass[2] * r2i + pass[3] * v3;
    const T dr  = r4r + k * v4;
    return (sc * sc) * (nr * nr + ni * ni) / (dr * dr + r4i * r4i);
  }
};

template <std::size_t N = 4, std::floating_point T = double>
struct Spec {
  T              fc{};
  T              res{};
  Pass<N + 1, T> pass = pass_lp<N, T>();
  T              comp{};

  Coeff<N, T> tune(T rho) const {
    static_assert(N >= 3);
    const T g = std::tan(k::pi_v<T> * cutoff_ratio(fc, rho));
    const T G = g / (T{1} + g);
    const T c = std::cos(k::pi_v<T> / T(N));

    T gn = T{1};
    T cn = T{1};
    for (std::size_t i = 0; i < N; ++i) {
      gn *= G;
      cn *= c;
    }

    const T k = (T{1} / cn) * std::clamp(res, T{0}, std::nextafter(T{1}, T{0}));
    return {G, k, T{1} / (T{1} + k * gn), pass, comp};
  }
};
}

// ********************************************************
// *** [DF-II T] Biquad 12 dB/oct 3 cutoff passes       ***
// *** Direct-Form II Transposed Biquad                 ***
// *** passes: bypass, lp, band, hp, notch, all         ***
// *** q default 1/sqrt(2)                              ***
// ********************************************************

namespace biquad {
inline constexpr Pass<3> bypass{+1, +1, +1};
inline constexpr Pass<3> lp{+0, +0, +1};
inline constexpr Pass<3> band{+0, +1, +0};
inline constexpr Pass<3> hp{+1, +0, +0};
inline constexpr Pass<3> notch{+1, +0, +1};
inline constexpr Pass<3> all{+1, -1, +1};

template <std::floating_point T = double>
struct State {
  T    s1{}, s2{};
  void clear() { s1 = s2 = T{0}; }
};

template <std::floating_point T = double>
struct Mag2Poly {
  T n0{}, n1{}, n2{};
  T d0{}, d1{}, d2{};

  T eval(T phi) const {
    const T num = n0 + phi * (n1 + phi * n2);
    const T den = d0 + phi * (d1 + phi * d2);
    return std::max(T{0}, num) / den;
  }
};

template <std::floating_point T = double>
struct Coeff {
  T b0{1}, b1{}, b2{}, a1{}, a2{};

  State<T> state() const { return {}; }
  T        step(State<T>& st, T x) const {
    const T y = b0 * x + st.s1;
    st.s1     = b1 * x - a1 * y + st.s2;
    st.s2     = b2 * x - a2 * y;
    return y;
  }

  complex<T> response(T f, T rho) const {
    const complex<T> z1 = unit_z1(f, rho);
    const complex<T> z2 = z1 * z1;
    return (b0 + b1 * z1 + b2 * z2) / (T{1} + a1 * z1 + a2 * z2);
  }

  Mag2Poly<T> mag2_poly() const {
    const T sb = b0 + b1 + b2;
    const T sa = T{1} + a1 + a2;
    return {
      sb * sb,
      -T{4} * (b0 * b1 + T{4} * b0 * b2 + b1 * b2),
      T{16} * b0 * b2,
      sa * sa,
      -T{4} * (a1 + T{4} * a2 + a1 * a2),
      T{16} * a2,
    };
  }

  T mag2(T phi) const { return mag2_poly().eval(phi); }
};

template <std::floating_point T = double>
struct Spec {
  T          fc{};
  T          q{T{1} / std::numbers::sqrt2_v<T>};
  Pass<3, T> pass = lp;

  Coeff<T> tune(T rho) const {
    const T w0  = T{2} * k::pi_v<T> * cutoff_ratio(fc, rho);
    const T c   = std::cos(w0);
    const T a   = std::sin(w0) / (T{2} * std::max(q, std::sqrt(k::min_normal<T>)));
    const T inv = T{1} / (T{1} + a);
    const T hi  = T{0.5} * (T{1} + c);
    const T lo  = T{0.5} * (T{1} - c);
    return {
      (+pass[0] * hi + pass[1] * a + pass[2] * lo) * inv,
      (-pass[0] * (T{1} + c) + pass[2] * (T{1} - c)) * inv,
      (+pass[0] * hi - pass[1] * a + pass[2] * lo) * inv,
      (-T{2} * c) * inv,
      (+T{1} - a) * inv,
    };
  }
};
}

// ********************************************************
// *** [IIR] Arbitrary-Order DF-II Transposed           ***
// *** Spec remaps b,a when rho changes                 ***
// *** PoleZero: bilinear map of s poles                ***
// ********************************************************

namespace iir {
template <std::floating_point T = double>
struct State {
  vec<T> s;
  void   clear() { std::ranges::fill(s, T{0}); }
};

template <std::floating_point T = double>
struct Coeff {
  vec<T> b, a;

  State<T> state() const {
    const std::size_t nb = b.empty() ? 0 : (b.size() - 1);
    const std::size_t n  = std::max(nb, a.size());
    return {vec<T>(n)};
  }

  T step(State<T>& st, T x) const {
    const std::size_t order = st.s.size();
    const T           b0    = b.empty() ? T{0} : b[0];
    const T           y     = b0 * x + (order > 0 ? st.s[0] : T{0});

    for (std::size_t i = 0; i < order; ++i) {
      const T bi   = (i + 1 < b.size()) ? b[i + 1] : T{0};
      const T ai   = (i < a.size()) ? a[i] : T{0};
      const T next = (i + 1 < order) ? st.s[i + 1] : T{0};
      st.s[i]      = bi * x - ai * y + next;
    }
    return y;
  }

  complex<T> response(T f, T rho) const {
    const complex<T> z = unit_z1(f, rho);
    complex<T>       num{T{0}, T{0}};
    complex<T>       den{T{1}, T{0}};
    complex<T>       zk{T{1}, T{0}};
    for (std::size_t i = 0; i < b.size(); ++i) {
      num += b[i] * zk;
      zk *= z;
    }
    zk = z;
    for (std::size_t i = 0; i < a.size(); ++i) {
      den += a[i] * zk;
      zk *= z;
    }
    return num / den;
  }
};

template <typename V>
inline vec<V> poly_mul(const vec<V>& p, V c0, V c1) {
  vec<V> prod(p.size() + 1, V{});
  for (std::size_t i = 0; i < p.size(); ++i) {
    prod[i] += p[i] * c0;
    prod[i + 1] += p[i] * c1;
  }
  return prod;
}

template <std::floating_point T = double>
struct Spec {
  vec<T> b, a;
  T      rho{};

  Coeff<T> tune(T target_rho) const {
    if (!(rho > T{0}) || !(target_rho > T{0}) || rho == target_rho) return {b, a};

    const std::size_t nb    = b.empty() ? 0 : (b.size() - 1);
    const std::size_t order = std::max(nb, a.size());
    const T           alpha = (target_rho - rho) / (target_rho + rho);

    vec<T> B(order + 1, T{0});
    vec<T> A(order + 1, T{0});
    for (std::size_t k = 0; k <= order; ++k) {
      const T bk = (k < b.size()) ? b[k] : T{0};
      const T ak = (k == 0) ? T{1} : ((k - 1 < a.size()) ? a[k - 1] : T{0});
      if (bk == T{0} && ak == T{0}) continue;

      vec<T> basis{T{1}};
      for (std::size_t i = 0; i < k; ++i) basis = poly_mul(basis, -alpha, T{1});
      for (std::size_t i = k; i < order; ++i) basis = poly_mul(basis, T{1}, -alpha);
      for (std::size_t i = 0; i <= order; ++i) {
        B[i] += bk * basis[i];
        A[i] += ak * basis[i];
      }
    }

    if (std::abs(A[0]) <= k::min_normal<T>) return {b, a};
    const T inv = T{1} / A[0];
    for (T& each : B) each *= inv;
    vec<T> a_tail(order);
    for (std::size_t i = 0; i < order; ++i) a_tail[i] = A[i + 1] * inv;
    return {std::move(B), std::move(a_tail)};
  }
};

template <std::floating_point T = double>
struct PoleZero {
  vec<complex<T>> pole;
  vec<complex<T>> zero;
  T               gain{1};

  Coeff<T> tune(T rho) const {
    const T         k = T{2} * std::max(rho, k::min_normal<T>);
    complex<T>      scale{gain, T{0}};
    const complex<T> one{T{1}, T{0}};
    vec<complex<T>> bc{one};
    vec<complex<T>> ac{one};

    std::size_t n_zero = 0;
    for (const auto& z : zero) {
      const complex<T> d = complex<T>{k, T{0}} - z;
      if (std::abs(d) <= k::min_normal<T>) continue;
      scale *= d;
      bc = poly_mul(bc, one, -(complex<T>{k, T{0}} + z) / d);
      ++n_zero;
    }
    std::size_t n_pole = 0;
    for (const auto& p : pole) {
      const complex<T> d = complex<T>{k, T{0}} - p;
      if (std::abs(d) <= k::min_normal<T>) continue;
      scale /= d;
      ac = poly_mul(ac, one, -(complex<T>{k, T{0}} + p) / d);
      ++n_pole;
    }

    for (std::size_t i = n_zero; i < n_pole; ++i) bc = poly_mul(bc, one, one);
    for (std::size_t i = n_pole; i < n_zero; ++i) ac = poly_mul(ac, one, one);

    vec<T> b(bc.size());
    for (std::size_t i = 0; i < bc.size(); ++i) b[i] = (bc[i] * scale).real();
    vec<T> a(ac.size() > 1 ? ac.size() - 1 : 0);
    for (std::size_t i = 1; i < ac.size(); ++i) a[i - 1] = ac[i].real();
    return {std::move(b), std::move(a)};
  }
};

template <std::floating_point T>
inline complex<T> response(const PoleZero<T>& sp, T fc) {
  const complex<T> s{T{0}, T{2} * k::pi_v<T> * fc};
  complex<T>       num{sp.gain, T{0}};
  complex<T>       den{T{1}, T{0}};
  for (const auto& z : sp.zero) num *= (s - z);
  for (const auto& p : sp.pole) den *= (s - p);
  return num / den;
}

}

// ********************************************************
// *** [Lattice] Gray-Markel ZDF Frequency-Warped       ***
// *** k reflection coefficients, v taps                ***
// *** lambda in (-1, 1), retuned with rho              ***
// ********************************************************

namespace lattice {
template <std::floating_point T = double>
struct State {
  vec<T> u;
  void   clear() { std::ranges::fill(u, T{0}); }
};

template <std::floating_point T = double>
struct Coeff {
  vec<T> k, v;
  T      lambda{}, inv_alpha{1};

  State<T> state() const { return {vec<T>(k.size())}; }

  T step(State<T>& st, T x) const {
    const std::size_t order = k.size();
    if (st.u.size() < order) return T{0};

    T f{};
    T g{};
    for (std::size_t i = 0; i < order; ++i) {
      const T d  = st.u[i] - lambda * g;
      const T fn = f + k[i] * d;
      const T gn = k[i] * f + d;
      f          = fn;
      g          = gn;
    }

    f   = (x - f) * inv_alpha;
    g   = f;
    T y = v.empty() ? T{0} : v[0] * g;

    for (std::size_t i = 0; i < order; ++i) {
      const T d  = st.u[i] - lambda * g;
      const T fn = f + k[i] * d;
      const T gn = k[i] * f + d;
      st.u[i]    = g + lambda * d;
      f          = fn;
      g          = gn;
      if (i + 1 < v.size()) y += v[i + 1] * g;
    }
    return y;
  }

  complex<T> response(T f, T rho) const {
    const complex<T> z1 = unit_z1(f, rho);
    const complex<T> ap = (z1 - lambda) / (T{1} - lambda * z1);
    complex<T>       fn{T{1}, T{0}};
    complex<T>       gn{T{1}, T{0}};
    complex<T>       y = v.empty() ? complex<T>{T{0}, T{0}} : v[0] * gn;
    for (std::size_t i = 0; i < k.size(); ++i) {
      const complex<T> d    = ap * gn;
      const complex<T> next = fn + k[i] * d;
      gn                    = k[i] * fn + d;
      fn                    = next;
      if (i + 1 < v.size()) y += v[i + 1] * gn;
    }
    return y / fn;
  }
};

template <std::floating_point T = double>
struct Spec {
  vec<T> k, v;
  T      lambda{};
  T      rho{};

  Coeff<T> tune(T target_rho) const {
    T lam = lambda;
    if (rho > T{0} && target_rho > T{0} && rho != target_rho) {
      const T alpha = (target_rho - rho) / (target_rho + rho);
      lam           = (lam + alpha) / (T{1} + lam * alpha);
    }
    lam = std::clamp(lam, std::nextafter(T{-1}, T{0}), std::nextafter(T{1}, T{0}));

    T f = T{1};
    T g = T{1};
    for (std::size_t i = 0; i < k.size(); ++i) {
      const T d  = -lam * g;
      const T fn = f + k[i] * d;
      const T gn = k[i] * f + d;
      f          = fn;
      g          = gn;
    }
    const T inv_alpha = std::abs(f) > k::min_normal<T> ? T{1} / f : T{1};
    return {k, v, lam, inv_alpha};
  }
};
}

// ********************************************************
// *** [FIR] Linear-Phase Windowed-Sinc & Kernel        ***
// *** Sinc: Hann window, duration in ms                ***
// *** Kernel: band-limited resample of h               ***
// *** passes: lp, hp, all                              ***
// ********************************************************

namespace fir {
inline constexpr Pass<2> lp{+0, +1};
inline constexpr Pass<2> hp{+1, -1};
inline constexpr Pass<2> all{+1, -2};

template <std::floating_point T = double>
struct State {
  vec<T>      delay;
  std::size_t pos{};

  void clear() {
    std::ranges::fill(delay, T{0});
    pos = 0;
  }
};

template <std::floating_point T = double>
struct Coeff {
  vec<T> h;

  State<T> state() const { return {vec<T>(h.size()), 0}; }

  T step(State<T>& st, T x) const {
    const std::size_t n = h.size();
    if (n == 0 || st.delay.size() < n) return T{0};

    st.delay[st.pos] = x;

    T           total{};
    std::size_t j = st.pos;
    for (std::size_t i = 0; i < n; ++i) {
      total += h[i] * st.delay[j];
      j = (j == 0) ? (n - 1) : (j - 1);
    }
    st.pos = (st.pos + 1 == n) ? 0 : (st.pos + 1);
    return total;
  }

  complex<T> response(T f, T rho) const {
    const complex<T> z1 = unit_z1(f, rho);
    complex<T>       zk{T{1}, T{0}};
    complex<T>       tot{T{0}, T{0}};
    for (T each : h) {
      tot += each * zk;
      zk *= z1;
    }
    return tot;
  }
};

template <std::floating_point T = double>
struct Sinc {
  T          fc{};
  T          duration{};
  Pass<2, T> pass = lp;

  Coeff<T> tune(T rho) const {
    Coeff<T>          c;
    const T           raw  = std::max(duration, T{0}) * std::max(rho, T{0});
    const std::size_t half = std::size_t(std::floor(T{0.5} * raw));
    const std::size_t m    = 2 * half;
    if (m == 0) {
      c.h.resize(1);
      c.h[0] = pass[0] + pass[1];
      return c;
    }

    const T fn = cutoff_ratio(fc, rho);
    c.h.resize(m + 1);
    T sum{};
    for (std::size_t n = 0; n <= m; ++n) {
      const T t = T(n) - T(half);
      const T w = T{0.5} * (T{1} - std::cos(T{2} * k::pi_v<T> * T(n) / T(m)));
      c.h[n]    = T{2} * fn * algorithm::sinc(T{2} * fn * t) * w;
      sum += c.h[n];
    }

    if (std::abs(sum) > k::min_normal<T>) {
      const T inv = pass[1] / sum;
      for (T& each : c.h) each *= inv;
    }

    c.h[half] += pass[0];
    return c;
  }
};

template <std::floating_point T = double>
struct Kernel {
  vec<T> h;
  T      rho{};

  Coeff<T> tune(T target_rho) const {
    if (h.empty() || !(rho > T{0}) || !(target_rho > T{0}) || rho == target_rho) return {h};

    const std::size_t n0 = h.size();
    const std::size_t n1
      = std::max<std::size_t>(1, std::size_t(std::llround(T(n0) * (target_rho / rho))));
    const T r     = std::min(T{1}, target_rho / rho);
    const T scale = std::min(rho / target_rho, T{1});
    const T ratio = rho / target_rho;

    vec<T> kernel(n1, T{0});
    for (std::size_t n = 0; n < n1; ++n) {
      const T u = T(n) * ratio;
      T       total{};
      for (std::size_t k = 0; k < n0; ++k) total += h[k] * algorithm::sinc(r * (u - T(k)));
      kernel[n] = scale * total;
    }
    return {std::move(kernel)};
  }
};
}

// ********************************************************
// *** [Comb] Fractional-Delay ZDF Universal Comb       ***
// *** feedforward, feedback, allpass                   ***
// *** delay in ms, linear fractional read              ***
// ********************************************************

namespace comb {
template <std::floating_point T = double>
struct State {
  vec<T>      ring;
  std::size_t pos{};

  void clear() {
    std::ranges::fill(ring, T{0});
    pos = 0;
  }
};

template <std::floating_point T = double>
struct Coeff {
  T b0{1}, bM{}, aM{};
  T delay{};

  State<T> state() const {
    const T           clamped = std::max(delay, T{0});
    const std::size_t cap     = std::size_t(std::floor(clamped)) + 2;
    return {vec<T>(cap), 0};
  }

  T step(State<T>& st, T x) const {
    const std::size_t cap = st.ring.size();
    if (cap < 2 || !(delay > T{0})) {
      const T    denom = T{1} + aM;
      const bool safe  = std::abs(denom) > k::min_normal<T>;
      const T    w     = safe ? x / denom : x;
      if (cap > 0) {
        st.ring[st.pos] = w;
        st.pos          = (st.pos + 1 == cap) ? 0 : (st.pos + 1);
      }
      return safe ? (b0 + bM) * w : b0 * x;
    }

    const T d = std::min(delay, std::nextafter(T(cap - 1), T{0}));
    if (d < T{1}) {
      const std::size_t read1 = (st.pos == 0) ? (cap - 1) : (st.pos - 1);
      const T           del1  = st.ring[read1];
      const T           denom = T{1} + aM * (T{1} - d);
      const T           w   = std::abs(denom) > k::min_normal<T> ? (x - aM * d * del1) / denom : x;
      const T           del = std::lerp(w, del1, d);
      st.ring[st.pos]       = w;
      st.pos                = (st.pos + 1 == cap) ? 0 : (st.pos + 1);
      return b0 * w + bM * del;
    }

    const std::size_t m     = std::size_t(std::floor(d));
    const T           frac  = d - T(m);
    const std::size_t read0 = (st.pos >= m) ? (st.pos - m) : (st.pos + cap - m);
    const std::size_t read1 = (read0 == 0) ? (cap - 1) : (read0 - 1);
    const T           del   = std::lerp(st.ring[read0], st.ring[read1], frac);
    const T           w     = x - aM * del;
    st.ring[st.pos]         = w;
    st.pos                  = (st.pos + 1 == cap) ? 0 : (st.pos + 1);
    return b0 * w + bM * del;
  }

  complex<T> response(T f, T rho) const {
    if (!(delay > T{0})) {
      const T denom = T{1} + aM;
      return std::abs(denom) > k::min_normal<T> ? complex<T>{(b0 + bM) / denom, T{0}}
                                                : complex<T>{b0, T{0}};
    }
    const T          m    = std::floor(delay);
    const T          frac = delay - m;
    const T          w    = -T{2} * k::pi_v<T> * (f / rho);
    const complex<T> dz
      = (T{1} - frac) * std::polar(T{1}, w * m) + frac * std::polar(T{1}, w * (m + T{1}));
    return (b0 + bM * dz) / (T{1} + aM * dz);
  }
};

template <std::floating_point T = double>
struct Spec {
  T b0{1}, bM{}, aM{};
  T delay{};

  Coeff<T> tune(T rho) const { return {b0, bM, aM, std::max(delay, T{0}) * std::max(rho, T{0})}; }
};

template <std::floating_point T = double>
inline constexpr Spec<T> feedforward(T g, T delay) {
  return {T{1}, g, T{0}, delay};
}

template <std::floating_point T = double>
inline constexpr Spec<T> feedback(T g, T delay) {
  return {T{1}, T{0}, -g, delay};
}

template <std::floating_point T = double>
inline constexpr Spec<T> allpass(T g, T delay) {
  return {-g, T{1}, -g, delay};
}
}

template <std::floating_point T = double>
inline T butterworth_q(std::size_t order, std::size_t stage) {
  const T n = order;
  const T k = stage;
  return T{0.5} / std::sin((T{2} * k + T{1}) * k::pi_v<T> / (T{2} * n));
}

template <std::floating_point T = double>
inline T butterworth_band_mag2(T g_lo, T g_hi, std::size_t order, T w_tan) {
  if (order == 0) return T{1};
  T hp = T{0};
  if (w_tan <= g_lo) {
    const T u2 = (w_tan / g_lo) * (w_tan / g_lo);
    T       p  = T{1};
    for (std::size_t k = 0; k < order; ++k) p *= u2;
    hp = p / (T{1} + p);
  }
  else {
    const T v2 = (g_lo / w_tan) * (g_lo / w_tan);
    T       p  = T{1};
    for (std::size_t k = 0; k < order; ++k) p *= v2;
    hp = T{1} / (T{1} + p);
  }

  T lp = T{0};
  if (w_tan <= g_hi) {
    const T u2 = (w_tan / g_hi) * (w_tan / g_hi);
    T       p  = T{1};
    for (std::size_t k = 0; k < order; ++k) p *= u2;
    lp = T{1} / (T{1} + p);
  }
  else {
    const T v2 = (g_hi / w_tan) * (g_hi / w_tan);
    T       p  = T{1};
    for (std::size_t k = 0; k < order; ++k) p *= v2;
    lp = p / (T{1} + p);
  }
  return hp * lp;
}

template <std::floating_point T = double>
using Variant = std::variant<Filter<vec<pole::Spec<T>>, T>, Filter<vec<svf::Spec<T>>, T>,
                             Filter<vec<ladder::Spec<4, T>>, T>, Filter<vec<biquad::Spec<T>>, T>,
                             Filter<vec<comb::Spec<T>>, T>, Filter<iir::Spec<T>, T>,
                             Filter<iir::PoleZero<T>, T>, Filter<lattice::Spec<T>, T>,
                             Filter<fir::Sinc<T>, T>, Filter<fir::Kernel<T>, T>>;

template <std::floating_point T = double>
using SpecVariant = std::variant<pole::Spec<T>, svf::Spec<T>, ladder::Spec<4, T>, biquad::Spec<T>,
                                 comb::Spec<T>, iir::Spec<T>, iir::PoleZero<T>, lattice::Spec<T>,
                                 fir::Sinc<T>, fir::Kernel<T>>;
}

// ********************************************************
// *** [Filter] Generic & Type-Erased Variant Wrapper   ***
// *** pole, svf, ladder, biquad, comb                  ***
// *** iir, pole-zero, lattice, fir                     ***
// ********************************************************
template <typename Spec, std::floating_point T>
struct Filter {
  using Coeff = decltype(std::declval<const Spec&>().tune(T{}));
  using State = decltype(std::declval<const Coeff&>().state());

  Spec  spec{};
  Coeff coeff{};
  State state{};

  void tune(T rho) { coeff = spec.tune(rho); }
  void reserve_delay(T, T) {}
  void sync_coeff(const Filter& ref) { coeff = ref.coeff; }

  T* fc(std::size_t i = 0) {
    if constexpr (std::same_as<Spec, filter::fir::Sinc<T>>) return i == 0 ? &spec.fc : nullptr;
    return nullptr;
  }

  void load(T rho) {
    coeff = spec.tune(rho);
    state = coeff.state();
  }

  // clang-format off
  T* q(std::size_t     = 0) { return nullptr; }
  T* res(std::size_t   = 0) { return nullptr; }
  T* comp(std::size_t  = 0) { return nullptr; }
  T* b0(std::size_t    = 0) { return nullptr; }
  T* bM(std::size_t    = 0) { return nullptr; }
  T* aM(std::size_t    = 0) { return nullptr; }
  T* delay(std::size_t = 0) { return nullptr; }

  using ST = std::span<T>;
  using CT = std::span<std::complex<T>>;

  ST a()      { if constexpr (std::same_as<Spec, filter::iir::    Spec<T>>) return spec.a;         return {};      }
  ST b()      { if constexpr (std::same_as<Spec, filter::iir::    Spec<T>>) return spec.b;         return {};      }
  CT pole()   { if constexpr (std::same_as<Spec, filter::iir::PoleZero<T>>) return spec.pole;      return {};      }
  CT zero()   { if constexpr (std::same_as<Spec, filter::iir::PoleZero<T>>) return spec.zero;      return {};      }
  T* gain()   { if constexpr (std::same_as<Spec, filter::iir::PoleZero<T>>) return &spec.gain;     return nullptr; }
  ST k()      { if constexpr (std::same_as<Spec, filter::lattice::Spec<T>>) return spec.k;         return {};      }
  ST v()      { if constexpr (std::same_as<Spec, filter::lattice::Spec<T>>) return spec.v;         return {};      }
  T* lambda() { if constexpr (std::same_as<Spec, filter::lattice::Spec<T>>) return &spec.lambda;   return nullptr; }
  T* dur()    { if constexpr (std::same_as<Spec, filter::fir::    Sinc<T>>) return &spec.duration; return nullptr; }
  ST h()      { if constexpr (std::same_as<Spec, filter::fir::  Kernel<T>>) return spec.h;         return {};      }

  ST         pass(std::size_t i = 0)     { if constexpr (std::same_as<Spec, filter::fir::Sinc<T>>) return i == 0 ? std::span<T>{spec.pass.m} : std::span<T>{}; return {};}
  T          step(T x)                   { return coeff.step(state, x); }
  void       step_buffer(std::span<T> b) { for (T& x : b) x = coeff.step(state, x);}
  void       reset()                     { state.clear(); }
  complex<T> response(T f, T rho) const  { return coeff.response(f, rho); }
  // clang-format on
};

template <typename Spec, std::floating_point T>
struct Filter<vec<Spec>, T> {
  using Coeff = decltype(std::declval<const Spec&>().tune(T{}));
  using State = decltype(std::declval<const Coeff&>().state());

  vec<Spec>  spec{};
  vec<Coeff> coeff{};
  vec<State> state{};

  void load(T rho) {
    tune(rho);
    state.clear();
    state.reserve(coeff.size());
    for (const Coeff& each : coeff) state.push_back(each.state());
  }

  void tune(T rho) {
    coeff.resize(spec.size());
    for (std::size_t i = 0; i < spec.size(); ++i) coeff[i] = spec[i].tune(rho);
  }

  void reserve_delay(T rho, T max_delay) {
    if constexpr (std::same_as<Spec, filter::comb::Spec<T>>) {
      const T           clamped = std::max(max_delay, T{0}) * std::max(rho, T{0});
      const std::size_t need    = std::size_t(std::floor(clamped)) + 2;
      for (State& st : state) {
        if (st.ring.size() < need) {
          st.ring.assign(need, T{0});
          st.pos = 0;
        }
      }
    }
  }

  void reset() {
    for (State& each : state) each.clear();
  }

  void sync_coeff(const Filter& ref) { coeff = ref.coeff; }

  T step(T x) {
    const std::size_t n = std::min(coeff.size(), state.size());
    for (std::size_t i = 0; i < n; ++i) x = coeff[i].step(state[i], x);
    return x;
  }

  void step_buffer(std::span<T> b) {
    const std::size_t n = std::min(coeff.size(), state.size());
    for (std::size_t i = 0; i < n; ++i)
      for (T& x : b) x = coeff[i].step(state[i], x);
  }

  complex<T> response(T f, T rho, bool sum_stages = false) const {
    if (coeff.empty()) return {T{1}, T{0}};
    if (sum_stages) {
      complex<T> tot{T{0}, T{0}};
      for (const Coeff& each : coeff) tot += each.response(f, rho);
      return tot;
    }
    complex<T> prod{T{1}, T{0}};
    for (const Coeff& each : coeff) prod *= each.response(f, rho);
    return prod;
  }

  using ST = std::span<T>;
  using CT = std::span<std::complex<T>>;

  ST pass(std::size_t i = 0) {
    if constexpr (std::same_as<Spec, filter::pole::Spec<T>>
                  || std::same_as<Spec, filter::svf::Spec<T>>
                  || std::same_as<Spec, filter::ladder::Spec<4, T>>
                  || std::same_as<Spec, filter::biquad::Spec<T>>)
      return i < spec.size() ? std::span<T>{spec[i].pass.m} : std::span<T>{};
    return {};
  }

  // clang-format off
  T* fc   (std::size_t i = 0) { if constexpr (std::same_as<Spec, filter::pole::Spec<T>> || std::same_as<Spec, filter::svf::Spec<T>> || std::same_as<Spec, filter::ladder::Spec<4, T>> || std::same_as<Spec, filter::biquad::Spec<T>>) return i < spec.size() ? &spec[i].fc                  : nullptr;        return nullptr; }
  T* q    (std::size_t i = 0) { if constexpr (std::same_as<Spec, filter::svf::Spec<T>>  || std::same_as<Spec, filter::biquad::Spec<T>>)                                                                                               return i < spec.size() ? &spec[i].q                   : nullptr;        return nullptr; }
  T* res  (std::size_t i = 0) { if constexpr (std::same_as<Spec, filter::ladder::Spec<4, T>>) return i < spec.size() ? &spec[i].res   : nullptr; return nullptr; }
  T* comp (std::size_t i = 0) { if constexpr (std::same_as<Spec, filter::ladder::Spec<4, T>>) return i < spec.size() ? &spec[i].comp  : nullptr; return nullptr; }
  T* b0   (std::size_t i = 0) { if constexpr (std::same_as<Spec, filter::comb::Spec<T>>)      return i < spec.size() ? &spec[i].b0    : nullptr; return nullptr; }
  T* bM   (std::size_t i = 0) { if constexpr (std::same_as<Spec, filter::comb::Spec<T>>)      return i < spec.size() ? &spec[i].bM    : nullptr; return nullptr; }
  T* aM   (std::size_t i = 0) { if constexpr (std::same_as<Spec, filter::comb::Spec<T>>)      return i < spec.size() ? &spec[i].aM    : nullptr; return nullptr; }
  T* delay(std::size_t i = 0) { if constexpr (std::same_as<Spec, filter::comb::Spec<T>>)      return i < spec.size() ? &spec[i].delay : nullptr; return nullptr; }

  ST b()      { return {};      }
  ST a()      { return {};      }
  CT pole()   { return {};      }
  CT zero()   { return {};      }
  T* gain()   { return nullptr; }
  ST k()      { return {};      }
  ST v()      { return {};      }
  T* lambda() { return nullptr; }
  T* dur()    { return nullptr; }
  ST h()      { return {};      }
  // clang-format on
};

template <std::floating_point T>
struct Filter<void, T> {
  filter::Variant<T> variant{};
  bool               parallel = false;

  using ST = std::span<T>;
  using CT = std::span<std::complex<T>>;

  // clang-format off
  T* fc(std::size_t i = 0)    { return std::visit(Fc{i},     variant); }
  T* q(std::size_t i = 0)     { return std::visit(Q{i},      variant); }
  T* res(std::size_t i = 0)   { return std::visit(Res{i},    variant); }
  T* comp(std::size_t i = 0)  { return std::visit(Comp{i},   variant); }
  ST pass(std::size_t i = 0)  { return std::visit(Pass{i},   variant); }
  T* b0(std::size_t i = 0)    { return std::visit(B0{i},     variant); }
  T* bM(std::size_t i = 0)    { return std::visit(BM{i},     variant); }
  T* aM(std::size_t i = 0)    { return std::visit(AM{i},     variant); }
  T* delay(std::size_t i = 0) { return std::visit(DelayM{i}, variant); }
  ST b()                      { return std::visit(B{},       variant); }
  ST a()                      { return std::visit(A{},       variant); }
  CT pole()                   { return std::visit(Pole{},    variant); }
  CT zero()                   { return std::visit(Zero{},    variant); }
  T* gain()                   { return std::visit(Gain{},    variant); }
  ST k()                      { return std::visit(K{},       variant); }
  ST v()                      { return std::visit(V{},       variant); }
  T* lambda()                 { return std::visit(Lambda{},  variant); }
  T* dur()                    { return std::visit(Dur{},     variant); }
  ST h()                      { return std::visit(H{},       variant); }

 private:
  struct SyncCoeff {
    const filter::Variant<T>& ref;
    template <typename F>
    void operator()(F& dst) const {
      dst.sync_coeff(std::get<F>(ref));
    }
  };

  struct Fc     { std::size_t i; T*           operator()(auto& f) const { return f.fc(i); } };
  struct Q      { std::size_t i; T*           operator()(auto& f) const { return f.q(i); } };
  struct Res    { std::size_t i; T*           operator()(auto& f) const { return f.res(i); } };
  struct Comp   { std::size_t i; T*           operator()(auto& f) const { return f.comp(i); } };
  struct Pass   { std::size_t i; std::span<T> operator()(auto& f) const { return f.pass(i); } };
  struct B0     { std::size_t i; T*           operator()(auto& f) const { return f.b0(i); } };
  struct BM     { std::size_t i; T*           operator()(auto& f) const { return f.bM(i); } };
  struct AM     { std::size_t i; T*           operator()(auto& f) const { return f.aM(i); } };
  struct DelayM { std::size_t i; T*           operator()(auto& f) const { return f.delay(i); } };
  struct B      { std::span<T>                operator()(auto& f) const { return f.b(); } };
  struct A      { std::span<T>                operator()(auto& f) const { return f.a(); } };
  struct K      { std::span<T>                operator()(auto& f) const { return f.k(); } };
  struct V      { std::span<T>                operator()(auto& f) const { return f.v(); } };
  struct H      { std::span<T>                operator()(auto& f) const { return f.h(); } };
  struct Pole   { std::span<complex<T>>       operator()(auto& f) const { return f.pole(); } };
  struct Zero   { std::span<complex<T>>       operator()(auto& f) const { return f.zero(); } };
  struct Gain   { T*                          operator()(auto& f) const { return f.gain(); } };
  struct Lambda { T*                          operator()(auto& f) const { return f.lambda(); } };
  struct Dur    { T*                          operator()(auto& f) const { return f.dur(); } };
  struct Step   { T x;                      T operator()(auto& f) const { return f.step(x); } };
  struct Reset  { void                        operator()(auto& f) const {        f.reset(); } };
  struct Buffer { std::span<T> b;        void operator()(auto& f) const {        f.step_buffer(b); } };
  struct Load   { T rho;                 void operator()(auto& f) const {        f.load(rho); } };
  struct Tune   { T rho;                 void operator()(auto& f) const {        f.tune(rho); } };
  struct Delay  { T rho, max_delay;      void operator()(auto& f) const {        f.reserve_delay(rho, max_delay); } };
  // clang-format on

  struct Response {
    T    f;
    T    rho;
    bool parallel;
    template <typename S>
    complex<T> operator()(const Filter<S, T>& flt) const {
      return flt.response(f, rho);
    }
    template <typename S>
    complex<T> operator()(const Filter<vec<S>, T>& flt) const {
      return flt.response(f, rho, parallel);
    }
  };

 public:
  Filter() = default;

  template <typename F>
    requires(!std::same_as<std::remove_cvref_t<F>, Filter>
             && std::constructible_from<filter::Variant<T>, F>)
  Filter(F&& f, bool parallel = false) : variant(std::forward<F>(f)), parallel(parallel) {}

  void load(T rho) { std::visit(Load{rho}, variant); }
  void tune(T rho) { std::visit(Tune{rho}, variant); }
  void reserve_delay(T rho, T max_delay) { std::visit(Delay{rho, max_delay}, variant); }
  void sync_coeff(const Filter& ref) {
    if (variant.index() == ref.variant.index()) std::visit(SyncCoeff{ref.variant}, variant);
  }

  void       reset() { std::visit(Reset{}, variant); }
  T          step(T x) { return std::visit(Step{x}, variant); }
  void       step_buffer(std::span<T> b) { std::visit(Buffer{b}, variant); }
  complex<T> response(T f, T rho) const { return std::visit(Response{f, rho, parallel}, variant); }
};

namespace filter {
template <std::floating_point T = double>
vec<Filter<void, T>> butterworth_lp(T fc, std::size_t order = 4) {
  vec<Filter<void, T>> chain;
  if (order % 2 == 1) {
    Filter<vec<pole::Spec<T>>, T> p{};
    p.spec.push_back(pole::Spec<T>{fc, pole::lp});
    chain.emplace_back(std::move(p));
  }
  const std::size_t n_stage = order / 2;
  if (n_stage > 0) {
    Filter<vec<svf::Spec<T>>, T> flt{};
    flt.spec.reserve(n_stage);
    for (std::size_t k = 0; k < n_stage; ++k)
      flt.spec.push_back(svf::Spec<T>{fc, butterworth_q<T>(order, k), svf::lp});
    chain.emplace_back(std::move(flt));
  }
  return chain;
}

template <std::floating_point T = double>
vec<Filter<void, T>> butterworth_band(T fc_lo, T fc_hi, std::size_t order = 4) {
  vec<Filter<void, T>> chain;
  if (order % 2 == 1) {
    Filter<vec<pole::Spec<T>>, T> p{};
    p.spec.reserve(2);
    p.spec.push_back(pole::Spec<T>{fc_lo, pole::hp});
    p.spec.push_back(pole::Spec<T>{fc_hi, pole::lp});
    chain.emplace_back(std::move(p));
  }
  const std::size_t n_stage = order / 2;
  if (n_stage > 0) {
    Filter<vec<svf::Spec<T>>, T> flt{};
    flt.spec.reserve(2 * n_stage);
    for (std::size_t k = 0; k < n_stage; ++k)
      flt.spec.push_back(svf::Spec<T>{fc_lo, butterworth_q<T>(order, k), svf::hp});
    for (std::size_t k = 0; k < n_stage; ++k)
      flt.spec.push_back(svf::Spec<T>{fc_hi, butterworth_q<T>(order, k), svf::lp});
    chain.emplace_back(std::move(flt));
  }
  return chain;
}

template <typename S, std::floating_point T>
void append_filter_specs(const Filter<S, T>& flt, vec<SpecVariant<T>>& out) {
  out.emplace_back(flt.spec);
}

template <typename S, std::floating_point T>
void append_filter_specs(const Filter<vec<S>, T>& flt, vec<SpecVariant<T>>& out) {
  for (const S& each : flt.spec) out.emplace_back(each);
}

template <std::size_t I = 0, std::floating_point T = double>
void collect_spec_stages(const Variant<T>& variant, vec<SpecVariant<T>>& out) {
  if constexpr (I + 1 < std::variant_size_v<Variant<T>>) {
    if (variant.index() != I) {
      collect_spec_stages<I + 1, T>(variant, out);
      return;
    }
  }
  append_filter_specs(std::get<I>(variant), out);
}

template <std::floating_point T = double>
vec<SpecVariant<T>> spec_stages(const Filter<void, T>& flt) {
  vec<SpecVariant<T>> out;
  collect_spec_stages<0, T>(flt.variant, out);
  return out;
}

template <typename S, std::floating_point T>
Filter<void, T> build_filter_from_spec(const S& spec, bool parallel) {
  if constexpr (std::same_as<S, pole::Spec<T>> || std::same_as<S, svf::Spec<T>>
                || std::same_as<S, ladder::Spec<4, T>> || std::same_as<S, biquad::Spec<T>>
                || std::same_as<S, comb::Spec<T>>) {
    Filter<vec<S>, T> flt{};
    flt.spec.push_back(spec);
    return Filter<void, T>{std::move(flt), parallel};
  }
  else {
    Filter<S, T> flt{};
    flt.spec = spec;
    return Filter<void, T>{std::move(flt), parallel};
  }
}

template <std::size_t I = 0, std::floating_point T = double>
Filter<void, T> from_spec(const SpecVariant<T>& spec, bool parallel = false) {
  if constexpr (I + 1 < std::variant_size_v<SpecVariant<T>>) {
    if (spec.index() != I) return from_spec<I + 1, T>(spec, parallel);
  }
  return build_filter_from_spec<std::variant_alternative_t<I, SpecVariant<T>>, T>(
    std::get<I>(spec), parallel);
}
}
}
