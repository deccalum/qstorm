#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <type_traits>
#include <variant>

#include "algorithm/math_constant.h"
#include "algorithm/sim_distribution.h"

namespace qstorm::algorithm::rng {
template <typename Generator, typename Word>
struct BitGenerator {
  using bit_type = Word;
  static constexpr Word min() { return std::numeric_limits<Word>::min(); }
  static constexpr Word max() { return std::numeric_limits<Word>::max(); }

  Word operator()() { return bits(static_cast<Generator&>(*this)); }
};

// clang-format off
struct XORshift32             : BitGenerator<XORshift32,             std::uint32_t> { std::array<std::uint32_t, 1> state; };
struct LCG32_NumericalRecipes : BitGenerator<LCG32_NumericalRecipes, std::uint32_t> { std::array<std::uint32_t, 1> state; };
struct LCG32_Chamberlin       : BitGenerator<LCG32_Chamberlin,       std::uint32_t> { std::array<std::uint32_t, 1> state; };
struct LCG32_Pd               : BitGenerator<LCG32_Pd,               std::uint32_t> { std::array<std::uint32_t, 1> state; };
struct ParkMiller             : BitGenerator<ParkMiller,             std::uint32_t> { std::array<std::uint32_t, 1> state; static constexpr std::uint32_t min() { return 1; } static constexpr std::uint32_t max() { return 2147483646; } };
struct ParkMiller48271        : BitGenerator<ParkMiller48271,        std::uint32_t> { std::array<std::uint32_t, 1> state; static constexpr std::uint32_t min() { return 1; } static constexpr std::uint32_t max() { return 2147483646; } };
struct Mulberry32             : BitGenerator<Mulberry32,             std::uint32_t> { std::array<std::uint32_t, 1> state; };
struct LFSR32                 : BitGenerator<LFSR32,                 std::uint32_t> { std::array<std::uint32_t, 1> state; };
struct XORshift64             : BitGenerator<XORshift64,             std::uint64_t> { std::array<std::uint64_t, 1> state; };
struct XORshift64Star         : BitGenerator<XORshift64Star,         std::uint64_t> { std::array<std::uint64_t, 1> state; };
struct LCG64                  : BitGenerator<LCG64,                  std::uint64_t> { std::array<std::uint64_t, 1> state; };
struct LCG48                  : BitGenerator<LCG48,                  std::uint32_t> { std::array<std::uint64_t, 1> state; };
struct SplitMix64             : BitGenerator<SplitMix64,             std::uint64_t> { std::array<std::uint64_t, 1> state; };
struct Lehmer64               : BitGenerator<Lehmer64,               std::uint64_t> { std::array<u128,          1> state; };
struct XORshift96             : BitGenerator<XORshift96,             std::uint32_t> { std::array<std::uint32_t, 3> state; };
struct XORshift128            : BitGenerator<XORshift128,            std::uint32_t> { std::array<std::uint32_t, 4> state; };
struct XORwow                 : BitGenerator<XORwow,                 std::uint32_t> { std::array<std::uint32_t, 5> state; std::uint32_t counter = 0; };
struct XORshift128Plus        : BitGenerator<XORshift128Plus,        std::uint64_t> { std::array<std::uint64_t, 2> state; };
struct Xoroshiro128PlusPlus   : BitGenerator<Xoroshiro128PlusPlus,   std::uint64_t> { std::array<std::uint64_t, 2> state; };
struct Xoshiro128PlusPlus     : BitGenerator<Xoshiro128PlusPlus,     std::uint32_t> { std::array<std::uint32_t, 4> state; };
struct Xoshiro256StarStar     : BitGenerator<Xoshiro256StarStar,     std::uint64_t> { std::array<std::uint64_t, 4> state; };
struct PCG32                  : BitGenerator<PCG32,                  std::uint32_t> { std::array<std::uint64_t, 2> state; };
struct Taus88                 : BitGenerator<Taus88,                 std::uint32_t> { std::array<std::uint32_t, 3> state; };
struct SFC32                  : BitGenerator<SFC32,                  std::uint32_t> { std::array<std::uint32_t, 3> state; std::uint32_t counter = 0; };
struct SFC64                  : BitGenerator<SFC64,                  std::uint64_t> { std::array<std::uint64_t, 3> state; std::uint64_t counter = 0; };
struct JSF32                  : BitGenerator<JSF32,                  std::uint32_t> { std::array<std::uint32_t, 4> state; };
struct KISS                   : BitGenerator<KISS,                   std::uint32_t> { std::array<std::uint32_t, 4> state; };
struct WichmannHill                                                                 { std::array<std::uint32_t, 3> state; };
struct MT19937                : BitGenerator<MT19937,                std::uint32_t> { std::array<std::uint32_t, 624> state; std::size_t index = 624; };
struct MSWS32                 : BitGenerator<MSWS32,                 std::uint32_t> { std::array<std::uint64_t, 2> state; static constexpr std::uint64_t weyl = 0xb5ad4eceda1ce2a9; };
struct Squares32              : BitGenerator<Squares32,              std::uint32_t> { std::uint64_t counter; std::uint64_t key; };
using Source = std::variant<XORshift32, LCG32_NumericalRecipes, LCG32_Chamberlin, LCG32_Pd, ParkMiller, ParkMiller48271, Mulberry32, LFSR32, XORshift64, XORshift64Star, LCG64, LCG48, SplitMix64, Lehmer64, XORshift96, XORshift128, XORwow, XORshift128Plus, Xoroshiro128PlusPlus, Xoshiro128PlusPlus, Xoshiro256StarStar, PCG32, Taus88, SFC32, SFC64, JSF32, KISS, WichmannHill, MT19937, MSWS32, Squares32>;
// clang-format on

inline std::uint32_t bits(XORshift32& g) {
  std::uint32_t& x = g.state[0];
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  return x;
}

inline std::uint32_t bits(LCG32_NumericalRecipes& g) {
  g.state[0] = g.state[0] * 1664525u + 1013904223u;
  return g.state[0];
}

inline std::uint32_t bits(LCG32_Chamberlin& g) {
  g.state[0] = g.state[0] * 196314165u + 907633515u;
  return g.state[0];
}

inline std::uint32_t bits(LCG32_Pd& g) {
  g.state[0] = g.state[0] * 435898247u + 382842987u;
  return g.state[0];
}

inline std::uint32_t bits(ParkMiller& g) {
  g.state[0] = static_cast<std::uint32_t>(std::uint64_t{g.state[0]} * 16807u % 2147483647u);
  return g.state[0];
}

inline std::uint32_t bits(ParkMiller48271& g) {
  g.state[0] = static_cast<std::uint32_t>(std::uint64_t{g.state[0]} * 48271u % 2147483647u);
  return g.state[0];
}

inline std::uint32_t bits(Mulberry32& g) {
  g.state[0] += 0x6D2B79F5u;
  std::uint32_t z = g.state[0];
  z               = (z ^ (z >> 15)) * (z | 1u);
  z ^= z + (z ^ (z >> 7)) * (z | 61u);
  return z ^ (z >> 14);
}

inline std::uint32_t bits(LFSR32& g) {
  std::uint32_t&      x   = g.state[0];
  const std::uint32_t tap = 0u - (x & 1u);
  x                       = (x >> 1) ^ (tap & 0x80000062u);
  return x;
}

inline std::uint64_t bits(XORshift64& g) {
  std::uint64_t& x = g.state[0];
  x ^= x << 13;
  x ^= x >> 7;
  x ^= x << 17;
  return x;
}

inline std::uint64_t bits(XORshift64Star& g) {
  std::uint64_t& x = g.state[0];
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  return x * 0x2545F4914F6CDD1Dull;
}

inline std::uint64_t bits(LCG64& g) {
  g.state[0] = g.state[0] * 6364136223846793005ull + 1442695040888963407ull;
  return g.state[0];
}

inline std::uint32_t bits(LCG48& g) {
  g.state[0] = (g.state[0] * 0x5DEECE66Dull + 0xBull) & ((std::uint64_t{1} << 48) - 1);
  return static_cast<std::uint32_t>(g.state[0] >> 16);
}

inline std::uint64_t bits(SplitMix64& g) {
  g.state[0] += 0x9E3779B97F4A7C15ull;
  std::uint64_t z = g.state[0];
  z               = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z               = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

inline std::uint64_t bits(Lehmer64& g) {
  g.state[0] *= 0xda942042e4dd58b5ull;
  return static_cast<std::uint64_t>(g.state[0] >> 64);
}

inline std::uint32_t bits(XORshift96& g) {
  auto& [x, y, z]       = g.state;
  const std::uint32_t t = x ^ (x << 10);
  x                     = y;
  y                     = z;
  z                     = z ^ (z >> 26) ^ t ^ (t >> 5);
  return z;
}

inline std::uint32_t bits(XORshift128& g) {
  auto& [x, y, z, w]    = g.state;
  const std::uint32_t t = x ^ (x << 11);
  x                     = y;
  y                     = z;
  z                     = w;
  w                     = w ^ (w >> 19) ^ t ^ (t >> 8);
  return w;
}

inline std::uint32_t bits(XORwow& g) {
  auto& [x, y, z, w, v] = g.state;
  const std::uint32_t t = x ^ (x >> 2);
  x                     = y;
  y                     = z;
  z                     = w;
  w                     = v;
  v                     = v ^ (v << 4) ^ t ^ (t << 1);
  g.counter += 362437u;
  return g.counter + v;
}

inline std::uint64_t bits(XORshift128Plus& g) {
  std::uint64_t       t = g.state[0];
  const std::uint64_t u = g.state[1];
  g.state[0]            = u;
  t ^= t << 23;
  t ^= t >> 18;
  t ^= u ^ (u >> 5);
  g.state[1] = t;
  return t + u;
}

inline std::uint64_t bits(Xoroshiro128PlusPlus& g) {
  const std::uint64_t s0  = g.state[0];
  std::uint64_t       s1  = g.state[1];
  const std::uint64_t bit = std::rotl(s0 + s1, 17) + s0;
  s1 ^= s0;
  g.state[0] = std::rotl(s0, 49) ^ s1 ^ (s1 << 21);
  g.state[1] = std::rotl(s1, 28);
  return bit;
}

inline std::uint32_t bits(Xoshiro128PlusPlus& g) {
  std::array<std::uint32_t, 4>& s   = g.state;
  const std::uint32_t           bit = std::rotl(s[0] + s[3], 7) + s[0];
  const std::uint32_t           t   = s[1] << 9;
  s[2] ^= s[0];
  s[3] ^= s[1];
  s[1] ^= s[2];
  s[0] ^= s[3];
  s[2] ^= t;
  s[3] = std::rotl(s[3], 11);
  return bit;
}

inline std::uint64_t bits(Xoshiro256StarStar& g) {
  std::array<std::uint64_t, 4>& s   = g.state;
  const std::uint64_t           bit = std::rotl(s[1] * 5, 7) * 9;
  const std::uint64_t           t   = s[1] << 17;
  s[2] ^= s[0];
  s[3] ^= s[1];
  s[1] ^= s[2];
  s[0] ^= s[3];
  s[2] ^= t;
  s[3] = std::rotl(s[3], 45);
  return bit;
}

inline std::uint32_t bits(PCG32& g) {
  const std::uint64_t old      = g.state[0];
  g.state[0]                   = old * 6364136223846793005ull + (g.state[1] | 1u);
  const std::uint32_t xorshift = static_cast<std::uint32_t>(((old >> 18) ^ old) >> 27);
  const int           rotation = static_cast<int>(old >> 59);
  return std::rotr(xorshift, rotation);
}

inline std::uint32_t bits(Taus88& g) {
  auto& [s1, s2, s3]     = g.state;
  const std::uint32_t b1 = ((s1 << 13) ^ s1) >> 19;
  s1                     = ((s1 & 0xFFFFFFFEu) << 12) ^ b1;
  const std::uint32_t b2 = ((s2 << 2) ^ s2) >> 25;
  s2                     = ((s2 & 0xFFFFFFF8u) << 4) ^ b2;
  const std::uint32_t b3 = ((s3 << 3) ^ s3) >> 11;
  s3                     = ((s3 & 0xFFFFFFF0u) << 17) ^ b3;
  return s1 ^ s2 ^ s3;
}

inline std::uint32_t bits(SFC32& g) {
  auto& [a, b, c]       = g.state;
  const std::uint32_t t = a + b + g.counter++;
  a                     = b ^ (b >> 9);
  b                     = c + (c << 3);
  c                     = std::rotl(c, 21) + t;
  return t;
}

inline std::uint64_t bits(SFC64& g) {
  auto& [a, b, c]       = g.state;
  const std::uint64_t t = a + b + g.counter++;
  a                     = b ^ (b >> 11);
  b                     = c + (c << 3);
  c                     = std::rotl(c, 24) + t;
  return t;
}

inline std::uint32_t bits(JSF32& g) {
  auto& [a, b, c, d]    = g.state;
  const std::uint32_t e = a - std::rotl(b, 27);
  a                     = b ^ std::rotl(c, 17);
  b                     = c + d;
  c                     = d + e;
  d                     = e + a;
  return d;
}

inline std::uint32_t bits(KISS& g) {
  auto& [x, y, z, c] = g.state;
  x                  = 69069u * x + 12345u;
  y ^= y << 13;
  y ^= y >> 17;
  y ^= y << 5;
  const std::uint64_t t = 698769069ull * z + c;
  c                     = static_cast<std::uint32_t>(t >> 32);
  z                     = static_cast<std::uint32_t>(t);
  return x + y + z;
}

inline double bits(WichmannHill& g) {
  auto& [s1, s2, s3] = g.state;
  s1                 = 171u * s1 % 30269u;
  s2                 = 172u * s2 % 30307u;
  s3                 = 170u * s3 % 30323u;
  const double sum   = s1 / 30269.0 + s2 / 30307.0 + s3 / 30323.0;
  return sum - std::floor(sum);
}

inline std::uint32_t bits(MT19937& g) {
  const std::size_t n = g.state.size();
  if (g.index == n) {
    for (std::size_t i = 0; i < n; ++i) {
      const std::uint32_t y = (g.state[i] & 0x80000000u) | (g.state[(i + 1) % n] & 0x7FFFFFFFu);
      const std::uint32_t matrix = (y & 1u) * 0x9908B0DFu;
      g.state[i]                 = g.state[(i + 397) % n] ^ (y >> 1) ^ matrix;
    }
    g.index = 0;
  }
  std::uint32_t y = g.state[g.index++];
  y ^= y >> 11;
  y ^= (y << 7) & 0x9D2C5680u;
  y ^= (y << 15) & 0xEFC60000u;
  y ^= y >> 18;
  return y;
}

inline std::uint32_t bits(MSWS32& g) {
  auto& [x, w] = g.state;
  w += MSWS32::weyl;
  x = x * x + w;
  x = std::rotl(x, 32);
  return static_cast<std::uint32_t>(x);
}

inline std::uint32_t bits(Squares32& g) {
  const std::uint64_t y = g.counter * g.key;
  const std::uint64_t z = y + g.key;
  std::uint64_t       x = y;

  x = std::rotl(x * x + y, 32);
  x = std::rotl(x * x + z, 32);
  x = std::rotl(x * x + y, 32);
  ++g.counter;
  return static_cast<std::uint32_t>((x * x + z) >> 32);
}

template <typename T>
T seeded(std::type_identity<T>, std::uint64_t seed) {
  using Word           = typename decltype(T{}.state)::value_type;
  constexpr int digits = std::numeric_limits<Word>::digits;
  SplitMix64    expand{{}, {seed}};
  T             source{};
  for (Word& word : source.state) word = static_cast<Word>(bits(expand) >> (64 - digits));
  return source;
}

inline ParkMiller seeded(std::type_identity<ParkMiller>, std::uint64_t seed) {
  SplitMix64 expand{{}, {seed}};
  return {{}, {static_cast<std::uint32_t>(ParkMiller::min() + bits(expand) % ParkMiller::max())}};
}

inline ParkMiller48271 seeded(std::type_identity<ParkMiller48271>, std::uint64_t seed) {
  SplitMix64 expand{{}, {seed}};
  return {
    {}, {static_cast<std::uint32_t>(ParkMiller48271::min() + bits(expand) % ParkMiller48271::max())}
  };
}

inline LFSR32 seeded(std::type_identity<LFSR32>, std::uint64_t seed) {
  SplitMix64 expand{{}, {seed}};
  return {{}, {static_cast<std::uint32_t>(bits(expand) >> 32) | 1u}};
}

inline Lehmer64 seeded(std::type_identity<Lehmer64>, std::uint64_t seed) {
  SplitMix64 expand{{}, {seed}};
  const u128 high = bits(expand);
  const u128 low  = bits(expand);
  return {{}, {(high << 64) | low | 1u}};
}

inline Taus88 seeded(std::type_identity<Taus88>, std::uint64_t seed) {
  SplitMix64          expand{{}, {seed}};
  const std::uint32_t s1 = static_cast<std::uint32_t>(bits(expand) >> 32) | 2u;
  const std::uint32_t s2 = static_cast<std::uint32_t>(bits(expand) >> 32) | 8u;
  const std::uint32_t s3 = static_cast<std::uint32_t>(bits(expand) >> 32) | 16u;
  return {
    {},
    {s1, s2, s3}
  };
}

inline WichmannHill seeded(std::type_identity<WichmannHill>, std::uint64_t seed) {
  SplitMix64          expand{{}, {seed}};
  const std::uint32_t s1 = static_cast<std::uint32_t>(1 + bits(expand) % 30268u);
  const std::uint32_t s2 = static_cast<std::uint32_t>(1 + bits(expand) % 30306u);
  const std::uint32_t s3 = static_cast<std::uint32_t>(1 + bits(expand) % 30322u);
  return {
    {s1, s2, s3}
  };
}

inline JSF32 seeded(std::type_identity<JSF32>, std::uint64_t seed) {
  const std::uint32_t word = static_cast<std::uint32_t>(seed);
  JSF32               source{
    {},
    {0xf1ea5eedu, word, word, word}
  };
  for (int i = 0; i < 20; ++i) bits(source);
  return source;
}

inline MT19937 seeded(std::type_identity<MT19937>, std::uint64_t seed) {
  MT19937 source{};
  source.state[0] = static_cast<std::uint32_t>(seed);
  for (std::uint32_t i = 1; i < source.state.size(); ++i) {
    const std::uint32_t previous = source.state[i - 1];
    source.state[i]              = 1812433253u * (previous ^ (previous >> 30)) + i;
  }
  return source;
}

inline Squares32 seeded(std::type_identity<Squares32>, std::uint64_t seed) {
  SplitMix64 expand{{}, {seed}};
  return {{}, 0, bits(expand) | 1u};
}

template <std::size_t I = 0>
Source seeded_source(std::size_t index, std::uint64_t seed) {
  if constexpr (I + 1 < std::variant_size_v<Source>) {
    if (index != I) return seeded_source<I + 1>(index, seed);
  }
  return seeded(std::type_identity<std::variant_alternative_t<I, Source>>{}, seed);
}

inline std::uint64_t mix_seed(std::uint64_t a, std::uint64_t b) {
  SplitMix64 mix{{}, {a}};
  mix.state[0] ^= bits(mix) + b;
  return bits(mix);
}

template <typename T>
double bits_uniform(T& source) {
  const auto raw         = bits(source);
  using Raw              = std::remove_const_t<decltype(raw)>;
  constexpr int word     = std::numeric_limits<Raw>::digits;
  constexpr int mantissa = std::numeric_limits<double>::digits;
  if constexpr (std::is_floating_point_v<Raw>)
    return std::clamp(raw, std::ldexp(0.5, -mantissa), 1.0 - std::ldexp(0.5, -mantissa));
  else if constexpr (word > mantissa)
    return std::ldexp(static_cast<double>(raw >> (word - mantissa)) + 0.5, -mantissa);
  else {
    const double span = static_cast<double>(T::max() - T::min()) + 1.0;
    return (static_cast<double>(raw - T::min()) + 0.5) / span;
  }
}

template <std::size_t I = 0>
double uniform_open(Source& source) {
  if constexpr (I + 1 < std::variant_size_v<Source>) {
    if (source.index() != I) return uniform_open<I + 1>(source);
  }
  return bits_uniform(std::get<I>(source));
}

struct Unit {
  Source           source;
  Source           start;
  opt<std::size_t> period;
  std::size_t      drawn = 0;
};

struct Quantile {
  std::size_t  input;
  Distribution distribution;
};

template <typename T>
struct Constant {
  T value;
};

struct Sum { vec<std::size_t> input; };

struct Product { vec<std::size_t> input; };

enum class Unary : int { clip, power, square, absolute, sign, invert };

template <typename T>
struct Map {
  std::size_t input;
  Unary       op;
  T           a;
  T           b;
};

template <typename T>
struct Delay {
  std::size_t input;
  vec<T>      line;
  std::size_t pos = 0;
};

template <typename T>
struct Recurrence {
  std::size_t input;
  vec<T>      b;
  vec<T>      a;
  vec<T>      x;
  vec<T>      y;
  std::size_t pos_x = 0;
  std::size_t pos_y = 0;
};

template <typename T>
struct Hold {
  std::size_t input;
  std::size_t length;
  T           held{};
  std::size_t n = 0;
};

template <typename T>
struct Input {
  std::span<const T> signal;
};

template <typename T>
using Node = std::variant<Unit, Quantile, Constant<T>, Sum, Product, Map<T>, Delay<T>,
                          Recurrence<T>, Hold<T>, Input<T>>;

template <typename T>
struct Graph {
  vec<Node<T>>          node;
  vec<std::optional<T>> value;
  std::size_t           step = 0;
};

inline Unit source_unit(const Source& source, std::optional<std::size_t> period) {
  return {source, source, period};
}

template <typename T>
Delay<T> delay_line(std::size_t input, std::size_t length) {
  return {input, vec<T>(length)};
}

template <typename T>
Recurrence<T> recurrence_filter(std::size_t input, const vec<T>& b, const vec<T>& a) {
  return {input, b, a, vec<T>(b.size()), vec<T>(a.size())};
}

template <typename T>
Graph<T> node_graph(const vec<Node<T>>& node) {
  return {node, vec<std::optional<T>>(node.size())};
}

template <typename T>
T value_of(Unit& unit, const Graph<T>&) {
  const bool rewinds = unit.period && unit.drawn == *unit.period;
  if (rewinds) {
    unit.source = unit.start;
    unit.drawn  = 0;
  }
  ++unit.drawn;
  return static_cast<T>(uniform_open(unit.source));
}

template <typename T>
T value_of(Quantile& node, const Graph<T>& graph) {
  const double u = graph.value[node.input].value();
  return static_cast<T>(quantile(node.distribution, u));
}

template <typename T>
T value_of(Constant<T>& node, const Graph<T>&) {
  return node.value;
}

template <typename T>
T value_of(Sum& node, const Graph<T>& graph) {
  T total{};
  for (std::size_t i : node.input) total += graph.value[i].value();
  return total;
}

template <typename T>
T value_of(Product& node, const Graph<T>& graph) {
  T total{1};
  for (std::size_t i : node.input) total *= graph.value[i].value();
  return total;
}

template <typename T>
T value_of(Map<T>& node, const Graph<T>& graph) {
  const T v = graph.value[node.input].value();
  switch (node.op) {
  case Unary::clip:     return std::clamp(v, node.a, node.b);
  case Unary::power:    return std::copysign(std::pow(std::abs(v), node.a), v);
  case Unary::square:   return v * v;
  case Unary::absolute: return std::abs(v);
  case Unary::sign:     return std::copysign(T{1}, v);
  case Unary::invert:   return -v;
  }
}

template <typename T>
T value_of(Delay<T>& node, const Graph<T>&) {
  return node.line[node.pos];
}

template <typename T>
T value_of(Recurrence<T>& node, const Graph<T>& graph) {
  const std::size_t nb = node.b.size();
  const std::size_t na = node.a.size();
  T                 y{};

  if (nb > 0) {
    node.pos_x         = (node.pos_x + nb - 1) % nb;
    node.x[node.pos_x] = graph.value[node.input].value();
    for (std::size_t k = 0; k < nb; ++k) y += node.b[k] * node.x[(node.pos_x + k) % nb];
  }

  for (std::size_t k = 0; k < na; ++k) y -= node.a[k] * node.y[(node.pos_y + k) % na];

  if (na > 0) {
    node.pos_y         = (node.pos_y + na - 1) % na;
    node.y[node.pos_y] = y;
  }

  return y;
}

template <typename T>
T value_of(Hold<T>& node, const Graph<T>& graph) {
  if (node.n % node.length == 0) node.held = graph.value[node.input].value();
  ++node.n;
  return node.held;
}

template <typename T>
T value_of(Input<T>& node, const Graph<T>& graph) {
  return node.signal[graph.step];
}

template <typename T, std::size_t I = 0>
T node_value(Node<T>& node, const Graph<T>& graph) {
  if constexpr (I + 1 < std::variant_size_v<Node<T>>)
    if (node.index() != I) return node_value<T, I + 1>(node, graph);
  return value_of(std::get<I>(node), graph);
}

template <typename T>
T next(Graph<T>& graph) {
  std::ranges::fill(graph.value, std::nullopt);
  for (std::size_t i = 0; i < graph.node.size(); ++i)
    graph.value[i] = node_value(graph.node[i], graph);
  for (Node<T>& node : graph.node) {
    Delay<T>* delay = std::get_if<Delay<T>>(&node);
    if (delay == nullptr) continue;
    delay->line[delay->pos] = graph.value[delay->input].value();
    delay->pos              = (delay->pos + 1) % delay->line.size();
  }
  ++graph.step;
  return graph.value.back().value();
}

template <typename N> concept Generates = requires(N& node) { next(node); };

template <Generates N, std::ranges::range R>
void generate(N& node, R&& out) {
  using Value = std::ranges::range_value_t<R>;
  for (Value& element : out) element = static_cast<Value>(next(node));
}
}
