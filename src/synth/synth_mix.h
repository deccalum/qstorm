#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

#include "algorithm/axis_quantizer.h"
#include "algorithm/math_constant.h"
#include "synth/dsp_filter.h"
#include "synth/midi_control.h"
#include "synth/mod_driver.h"

namespace qstorm::synth {
using Ch       = std::span<double>;
using ChC      = std::span<const double>;
using BusGrid  = std::span<const Ch>;
using BusGridC = std::span<const BusGrid>;

inline void add_scaled_bus(BusGrid src, BusGrid dst, std::size_t n, double gain) {
  if (src.empty() || dst.empty()) return;
  const std::size_t src_nc = src.size();
  const std::size_t dst_nc = dst.size();
  for (std::size_t c = 0; c < dst_nc; ++c) {
    const ChC in_ch  = src[c < src_nc ? c : (src_nc - 1)];
    Ch        dst_ch = dst[c];
    for (std::size_t i = 0; i < n && i < in_ch.size() && i < dst_ch.size(); ++i)
      dst_ch[i] += gain * in_ch[i];
  }
}

inline void fold_mono(BusGrid bus, std::size_t n) {
  const std::size_t nc = bus.size();
  if (nc <= 1) return;
  const double inv_nc = 1.0 / double(nc);
  for (std::size_t i = 0; i < n; ++i) {
    double sum = 0.0;
    for (std::size_t c = 0; c < nc; ++c) sum += bus[c][i];
    const double avg = sum * inv_nc;
    for (std::size_t c = 0; c < nc; ++c) bus[c][i] = avg;
  }
}

struct Step {
  std::uint32_t frame{};
  midi::Msg     msg{};
};

using StepC = std::span<const Step>;

struct Transport {
  double bpm  = 120.0;
  bool   play = true;
  bool   loop = false;
  ms     loop_x0{0.0};
  ms     loop_x1{0.0};
};

inline std::array<double, 2> balance(double pan) {
  const double p = std::clamp(pan, -1.0, 1.0);
  if (p < 0.0) return {1.0, std::cos(-k::hfpi * p)};
  if (p > 0.0) return {std::cos(k::hfpi * p), 1.0};
  return {1.0, 1.0};
}

inline double pan(std::size_t c, std::size_t nc, const std::array<double, 2>& lr) {
  return (nc >= 2 && c < 2) ? lr[c] : 1.0;
}

inline std::uint32_t frame_offset(double dt, double rho, std::size_t n) {
  if (n <= 1) return 0u;
  const std::int64_t f = std::llround(std::max(0.0, dt) * rho);
  return std::uint32_t(std::clamp<std::int64_t>(f, 0, std::int64_t(n) - 1));
}

struct Buffer {
 private:
  std::size_t nc = 0;
  std::size_t n  = 0;
  vec<>       storage;
  vec<Ch>     ch_span;

 public:
  void allocate(std::size_t nc, std::size_t n) {
    this->nc = nc;
    this->n  = n;
    storage.assign(nc * n, 0.0);
    ch_span.resize(nc);
  }

  BusGrid slice(std::size_t n, bool clear = false) {
    if (n > this->n) n = this->n;
    for (std::size_t c = 0; c < nc; ++c) {
      Ch ch_buf{storage.data() + c * this->n, n};
      if (clear) std::ranges::fill(ch_buf, 0.0);
      ch_span[c] = ch_buf;
    }
    return BusGrid{ch_span.data(), ch_span.size()};
  }
};

void step_filter_chain(std::span<Filter<>> chain, double blend, Ch signal, Ch flt, Ch accum);

struct Send {
  std::size_t bus_i     = 0;
  double      gain      = 0.0;
  bool        pre_fader = false;
};

namespace dest {
inline constexpr std::uint8_t strip  = 0;
inline constexpr std::uint8_t bus    = 1;
inline constexpr std::uint8_t output = 2;
}

struct Passthrough {
  std::size_t  input_i  = 0;
  std::size_t  target_i = 0;
  double       gain     = 1.0;
  std::uint8_t dst      = synth::dest::output;
};

struct Fader {
  double gain = 1.0;
  double pan  = 0.0;
  double tau  = 5.0;
  bool   mute = false;
  bool   solo = false;

 private:
  mod::Lag lag{};
  vec<>    peak;

 public:
  void load(double rho, std::size_t nc);
  void reset();
  bool audible(bool any_solo) const { return !mute && (!any_solo || solo); }
  void step_muted(std::size_t n);
  void fade_pan(BusGrid grid, Ch ramp);
  ChC  meter() const { return peak; }
};

struct Strip {
  vec<Filter<>>    insert;
  vec<Send>        send;
  Fader            fader{};
  bool             mono = false;
  opt<std::size_t> bus_i{};
  std::size_t      output_i = 0;

 private:
  friend struct Console;
  Buffer         buffer;
  vvec<Filter<>> extra_insert;

 public:
  void load(double rho, std::size_t n, std::size_t nc);
  void reset();
  ChC  meter() const { return fader.meter(); }
};

struct Console {
  vec<Strip>       strip;
  vec<Strip>       bus;
  vec<Passthrough> passthrough;

 private:
  vec<BusGrid> strip_bus;
  vec<BusGrid> group_bus;
  vec<>        fader_buf;
  vec<>        flt_buf;
  vec<>        accum_buf;

  void mix_strip(Strip& ch, BusGrid grid, std::size_t n, std::size_t min_bus_i, bool audible,
                 bool to_output, BusGridC output_bus);

 public:
  BusGridC buffer_begin(std::size_t n);

  void load(double rho, std::size_t n, std::size_t nc);
  void reset();
  void route_input(std::size_t n, BusGridC input_bus, BusGridC output_bus);
  void buffer_mix(std::size_t n, BusGridC output_bus);
};
}
