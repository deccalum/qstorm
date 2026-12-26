#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

#include "algorithm/axis_quantizer.h"
#include "synth/midi_control.h"

namespace qstorm::synth::midi::ghost {
inline Event note_on(ms x, std::uint8_t note, std::uint8_t ch = 0, std::uint8_t vel = 127) {
  const std::uint8_t status = cmd::NoteOn | (ch & 0x0Fu);
  return {
    x, v1::Msg{status, std::uint8_t(note & 0x7Fu), std::uint8_t(vel & 0x7Fu)}
  };
}

inline Event note_off(ms x, std::uint8_t note, std::uint8_t ch = 0, std::uint8_t vel = 0) {
  const std::uint8_t status = cmd::NoteOff | (ch & 0x0Fu);
  return {
    x, v1::Msg{status, std::uint8_t(note & 0x7Fu), std::uint8_t(vel & 0x7Fu)}
  };
}

inline Event
note_on_v2(ms x, std::uint8_t note, std::uint8_t group = 0, std::uint8_t ch = 0,
           std::uint16_t vel16 = 0xFFFFu, std::uint8_t attr_id = 0, std::uint16_t attr16 = 0) {
  const std::uint8_t  b0 = (mt::Midi2Voice << 4) | (group & 0x0Fu);
  const std::uint8_t  on = cmd::NoteOn | (ch & 0x0Fu);
  const std::uint32_t w0 = pack_bytes_be(b0, on, note & 0x7Fu, attr_id);
  const std::uint32_t w1 = pack_halves_be(vel16, attr16);
  return {
    x, v2::Msg{{w0, w1, 0, 0}, 2}
  };
}

inline Event note_off_v2(ms x, std::uint8_t note, std::uint8_t group = 0, std::uint8_t ch = 0,
                         std::uint16_t vel16 = 0) {
  const std::uint8_t  b0  = (mt::Midi2Voice << 4) | (group & 0x0Fu);
  const std::uint8_t  off = cmd::NoteOff | (ch & 0x0Fu);
  const std::uint32_t w0  = pack_bytes_be(b0, off, note & 0x7Fu, 0);
  const std::uint32_t w1  = pack_halves_be(vel16, 0);
  return {
    x, v2::Msg{{w0, w1, 0, 0}, 2}
  };
}

inline void push_note_gate(vec<Event>& dst, ms on, ms off, std::uint8_t note, std::uint8_t ch = 0,
                           std::uint8_t vel = 127) {
  dst.push_back(note_on(on, note, ch, vel));
  dst.push_back(note_off(off, note, ch, 0));
}

inline void push_slot_gate(vec<Event>& dst, std::size_t slot, ms on, ms off,
                           std::uint8_t vel = 127) {
  const std::uint8_t group = (slot >> 11) & 0x0Fu;
  const std::uint8_t ch    = (slot >> 7) & 0x0Fu;
  const std::uint8_t note  = slot & 0x7Fu;
  const ms           t_off = off < on ? on : off;
  if (group == 0) {
    push_note_gate(dst, on, t_off, note, ch, vel);
  }
  else {
    const std::uint16_t vel16 = vel == 127 ? 0xFFFFu : vel * 516u;
    dst.push_back(note_on_v2(on, note, group, ch, vel16));
    dst.push_back(note_off_v2(t_off, note, group, ch, 0));
  }
}

inline vec<Event>
single_note(std::uint8_t note, ms on, ms off, std::uint8_t ch = 0, std::uint8_t vel = 127) {
  return {note_on(on, note, ch, vel), note_off(off, note, ch, 0)};
}

inline vec<Event> chord(std::span<const std::uint8_t> note, ms on, ms off, std::uint8_t ch = 0,
                        std::uint8_t vel = 127) {
  vec<Event> midi;
  midi.reserve(2 * note.size());
  for (std::uint8_t key : note) midi.push_back(note_on(on, key, ch, vel));
  for (std::uint8_t key : note) midi.push_back(note_off(off, key, ch, 0));
  return midi;
}

inline vec<Event> arpeggio(std::span<const std::uint8_t> note, ms step, ms gate,
                           std::uint8_t ch = 0, std::uint8_t vel = 127, ms start = ms{0.0}) {
  vec<Event> midi;
  midi.reserve(2 * note.size());
  for (std::size_t i = 0; i < note.size(); ++i) {
    const double t0 = double(start) + double(i) * double(step);
    push_note_gate(midi, ms{t0}, ms{t0 + double(gate)}, note[i], ch, vel);
  }
  std::ranges::stable_sort(midi, {}, &Event::x);
  return midi;
}

inline vec<Event> retrigger(std::uint8_t note, std::size_t n, ms step, ms gate, std::uint8_t ch = 0,
                            std::uint8_t vel = 127, ms start = ms{0.0}) {
  vec<Event> midi;
  midi.reserve(2 * n);
  for (std::size_t i = 0; i < n; ++i) {
    const double t0 = double(start) + double(i) * double(step);
    push_note_gate(midi, ms{t0}, ms{t0 + double(gate)}, note, ch, vel);
  }
  std::ranges::stable_sort(midi, {}, &Event::x);
  return midi;
}

inline vec<Event> velocity_ramp(std::uint8_t note, std::size_t n, ms step, ms gate,
                                std::uint8_t ch = 0, ms start = ms{0.0}) {
  vec<Event> midi;
  if (n == 0) return midi;
  midi.reserve(2 * n);
  for (std::size_t i = 0; i < n; ++i) {
    const double       frac = n == 1 ? 1.0 : double(i + 1) / double(n);
    const std::int64_t raw  = std::clamp<std::int64_t>(std::llround(frac * 127.0), 1, 127);
    const std::uint8_t vel  = raw & 0x7Fu;
    const double       t0   = double(start) + double(i) * double(step);
    push_note_gate(midi, ms{t0}, ms{t0 + double(gate)}, note, ch, vel);
  }
  std::ranges::stable_sort(midi, {}, &Event::x);
  return midi;
}
}
