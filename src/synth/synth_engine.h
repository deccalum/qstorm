#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include "algorithm/axis_quantizer.h"
#include "algorithm/axis_signal.h"
#include "synth/dsp_filter.h"
#include "synth/gen_noise.h"
#include "synth/gen_waveform.h"
#include "synth/midi_control.h"
#include "synth/mod_driver.h"
#include "synth/synth_mix.h"

namespace qstorm::synth {
struct Alloc {
  std::size_t slot{};
  bool        legato = false;
};

struct Voice {
  vec<Wave<>>      wave;
  vec<Noise<>>     noise;
  opt<std::size_t> input_i{};
  double           ext_gain = 1.0;
  vec<Filter<>>    filter;
  double           flt_mix = 0.0;

  mod::Adsr       amp;
  vec<mod::Adsr>  adsr;
  vec<mod::LFO>   lfo;
  vec<mod::Drift> drift;
  mod::Lag        glide;
  mod::Router<>   router;

  double      keytrack = 1.0;
  double      veltrack = 1.0;
  double      gain     = 1.0;
  double      pan      = 0.0;
  std::size_t strip_i  = 0;

  std::uint8_t            group{};
  std::uint8_t            ch{};
  std::uint8_t            note{};
  midi::Key               key{};
  std::array<double, 128> cc{};

  double ch_press = 0.0;
  double ch_bend  = 0.0;
  double note_oct = 0.0;
  double pitch    = 69.0;
  bool   held     = false;
  bool   sustain  = false;

 private:
  bool pitch_wired = false;

 public:
  Voice()                        = default;
  Voice(const Voice&)            = delete;
  Voice& operator=(const Voice&) = delete;
  Voice(Voice&&)                 = delete;
  Voice& operator=(Voice&&)      = delete;

  bool active() const { return held || sustain || amp.active(); }
  bool matches(std::uint8_t g, std::uint8_t c) const { return group == g && ch == c; }
  bool matches(std::uint8_t g, std::uint8_t c, std::uint8_t k) const {
    return group == g && ch == c && note == k;
  }

  void load(double rho, std::uint64_t slot_seed);
  void update_pitch(double bend_range);
  void note_on(std::uint8_t g, std::uint8_t c, std::uint8_t k, double base_p, double bend_range,
               const midi::Channel& ch, bool legato);
  void note_off(bool off);
  void release();
  void silence(double rho);
};

using VoiceC   = std::span<const Voice>;
using Allocate = Alloc (*)(VoiceC pool, std::size_t& pool_i, std::uint8_t group, std::uint8_t ch,
                           std::uint8_t note);

Alloc poly(VoiceC pool, std::size_t& pool_i, std::uint8_t group, std::uint8_t ch,
           std::uint8_t note);
Alloc round_robin(VoiceC pool, std::size_t& pool_i, std::uint8_t group, std::uint8_t ch,
                  std::uint8_t note);
Alloc mono_legato(VoiceC pool, std::size_t& pool_i, std::uint8_t group, std::uint8_t ch,
                  std::uint8_t note);
Alloc note_slot(VoiceC pool, std::size_t& pool_i, std::uint8_t group, std::uint8_t ch,
                std::uint8_t note);

struct Engine {
  midi::Group group{};
  Allocate    allocate   = poly;
  double      bend_range = 2.0;
  std::size_t pool_i     = 0;

 private:
  std::unique_ptr<Voice[]> mem_pool;
  std::size_t              n_pool = 0;

  vec<> mix_buf;
  vec<> part_buf;
  vec<> vca_buf;
  vec<> flt_buf;
  vec<> accum_buf;

  void resize_scratch(std::size_t n, bool clear);
  void dispatch(const midi::Msg& m, double rho);
  void
  render_slice(std::size_t pos, std::size_t n, double rho, BusGridC input_bus, BusGridC strip_bus);

 public:
  void             resize_pool(std::size_t polyphony);
  std::size_t      pool_size() const { return n_pool; }
  std::span<Voice> pool() { return {mem_pool.get(), n_pool}; }
  VoiceC           pool() const { return {mem_pool.get(), n_pool}; }
  Voice&           voice(std::size_t i) { return mem_pool[i]; }
  const Voice&     voice(std::size_t i) const { return mem_pool[i]; }

  void load(double rho, std::size_t n);
  bool active() const;
  void drop_all();
  void silence(double rho);
  void render(std::size_t n, double rho, StepC step, BusGridC input_bus, BusGridC strip_bus);
};

struct Instrument {
  Engine  engine{};
  Console console{};

 private:
  std::size_t n = 0;

 public:
  void load(double rho, std::size_t n, std::size_t nc);
  bool active() const { return engine.active(); }
  void drop_all() { engine.drop_all(); }
  void silence(double rho);
  void render(const Qtz& qx, const Transport& transport, StepC step, BusGridC input_bus,
              BusGridC output_bus);
};

Signal<> render(Instrument& inst, const Qtz& sample, std::span<const midi::Event> event,
                std::size_t nc = 2, int bits = 32, std::size_t n = 256);
}
