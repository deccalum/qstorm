#pragma once

#include <complex>
#include <limits>
#include <numbers>
#include <optional>
#include <vector>

// clang-format off
namespace qstorm {
template <typename T = double> using vec = std::vector<T>;
template <typename T = double> using vvec = std::vector<std::vector<T>>;
template <typename T = double> using vvvec = std::vector<std::vector<std::vector<T>>>;

template <typename T = double> using complex = std::complex<T>;
template <typename T = double> using vcomplex = std::vector<std::complex<T>>;
template <typename T = double> using vvcomplex = std::vector<std::vector<std::complex<T>>>;

template <typename T = double> using opt = std::optional<T>;

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
using u128 = unsigned __int128;
#pragma GCC diagnostic pop

template <typename X = double, typename Y = double>
struct pt { X x; Y y; };
}

namespace qstorm::k {
inline constexpr int    tick                                             = 705600;
inline constexpr double pi         /* π                               */ = std::numbers::pi;
inline constexpr double tau        /* τ = 2π                          */ = std::numbers::pi * 2.0;
inline constexpr double hfpi       /* π / 2                           */ = std::numbers::pi / 2;
inline constexpr double sqrt2      /*                                 */ = std::numbers::sqrt2;
inline constexpr double oct        /*                                 */ = 10.0 * std::numbers::ln2  * std::numbers::log10e;
inline constexpr double F          /* 20·log₁₀(DBL_MIN)               */ = -6153.053111371775;
inline constexpr double DbPerBit   /* 20·log₁₀(2)                     */ = 6.020599913279624;
inline constexpr double DbPerLn    /* 10 / ln(10)                     */ = 10.0 * std::numbers::log10e;
inline constexpr double DbToLn     /* ln(10) / 20                     */ = std::numbers::ln10 / 20.0;
inline constexpr double oct3rd     /* 2^(1/6) − 2^(−1/6)              */ = 0.23156343497416958;
inline constexpr double QuantNoise /* 10·log₁₀(3/2)                   */ = 1.760912590556813;
inline constexpr double ISvariance /* Var(r − ln r − 1), r ~ Exp(1)   */ = std::numbers::pi * std::numbers::pi / 6.0 - 1.0;
inline constexpr double ISmean     /* E[r − ln r − 1], r ~ Exp(1) = γ */ = std::numbers::egamma;
inline constexpr double eps        /* ε, convergence tolerance        */ = 1e-12;
inline constexpr double Tiny       /* ε₀, floor for Lentz divisors    */ = 1e-300;
inline constexpr double semioct    /* semitones per octave            */ = 12.0;
inline constexpr double flooraud   /* 20 Hz audible floor kHz         */ = 0.020;
inline constexpr double meyer_inf  /* 1 + 2·I_cs², C² Meyer           */ = 1.083051583825;
inline constexpr double hann_lobe  /* Hann main lobe (bins)           */ = 4.0;

template <typename T = double> inline constexpr T INF                    = std::numeric_limits<T>::infinity();
template <typename T = double> inline constexpr T min_normal             = std::numeric_limits<T>::min();
template <typename T = double> inline constexpr T pi_v                   = std::numbers::pi_v<T>;

struct Modifier { double (*fwd)(double); double (*inv)(double); };
inline constexpr Modifier Lin{[](double x) { return x; }, [](double x) { return x; }};
}
