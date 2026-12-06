#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

#include "algorithm/axis_quantizer.h"
#include "synth/control.h"
#include "synth/source.h"

namespace qstorm::synth {
template <Source S>
struct Master {
  double           origin;
  size_t           nc;
  vec<MIDI::Event> event;
  size_t           next;
  MIDI::Chan       midi;
  vec<S>           voice;
  vec<uint8_t>     key;
  uint8_t          channel;
  vec<double>      voice_buf;

  Master(double origin, size_t nc, vec<MIDI::Event> event, vec<S> voice, vec<uint8_t> key,
         uint8_t mid_ch)
    : origin(origin)
    , nc(nc)
    , event(std::move(event))
    , next(0)
    , midi{}
    , voice(std::move(voice))
    , key(std::move(key))
    , channel(mid_ch)
    , voice_buf(nc, 0.0) {}

  double x0() const { return origin; }

  void prepare(double target_rho) {
    for (S& each : voice) each.prepare(target_rho);
  }

  bool audible() const {
    for (u_int8_t note : key) {
      const MIDI::Key& held = midi[channel].key[note];
      if (held.on && !held.off) return true;
    }
    return false;
  }

  bool done(ms) const { return next == event.size() && !audible(); }

  void amplitude_pos(ms x, std::span<double> dst) {
    while (next < event.size() && event[next].x <= x) {
      MIDI::msg_ch(midi, event[next].msg, event[next].x);
      ++next;
    }

    std::ranges::fill(dst, 0.0);
    for (size_t k = 0; k < voice.size(); ++k) {
      const MIDI::Key& held = midi[channel].key[key[k]];
      if (!held.on || held.off) continue;
      const ms at = voice[k].x0() + (x - *held.on);
      if (voice[k].done(at)) continue;
      voice_buf.resize(voice[k].nc);
      voice[k].amplitude_pos(at, voice_buf);
      const double gain = held.velocity / 127.0;
      for (size_t c = 0; c < voice_buf.size() && c < dst.size(); ++c) dst[c] += gain * voice_buf[c];
    }
  }
};
}
