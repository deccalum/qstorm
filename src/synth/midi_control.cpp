#include "synth/midi_control.h"

#include <cstdint>
#include <optional>
#include <variant>

namespace qstorm::synth::midi {

namespace v1 {
opt<Msg> ByteParser::feed(std::uint8_t b) {
  if (b >= 0xF8u) return Msg{b, 0, 0};
  if (b == 0xF0u) {
    running  = 0;
    active   = 0;
    need     = 0;
    have     = 0;
    in_sysex = true;
    return std::nullopt;
  }
  if (b == 0xF7u) {
    in_sysex = false;
    return std::nullopt;
  }
  if (b >= 0x80u) {
    in_sysex = false;
    have     = 0;
    if (b < 0xF0u) {
      running                   = b;
      active                    = b;
      const std::uint8_t opcode = b & 0xF0u;
      need = (opcode == cmd::ProgramChange || opcode == cmd::ChannelPressure) ? 1 : 2;
      return std::nullopt;
    }
    running = 0;
    if (b == 0xF1u || b == 0xF3u) {
      active = b;
      need   = 1;
      return std::nullopt;
    }
    if (b == 0xF2u) {
      active = b;
      need   = 2;
      return std::nullopt;
    }
    active = 0;
    need   = 0;
    if (b == 0xF6u) return Msg{b, 0, 0};
    return std::nullopt;
  }

  if (in_sysex) return std::nullopt;
  if (active == 0) {
    if (running == 0) return std::nullopt;
    active = running;
  }
  if (need == 0) return std::nullopt;

  byte[have++] = b;
  if (have < need) return std::nullopt;

  const std::uint8_t status = active;
  const std::uint8_t d1     = byte[0];
  const std::uint8_t d2     = need == 2 ? byte[1] : std::uint8_t{0};
  have                      = 0;
  if (running == 0) {
    active = 0;
    need   = 0;
  }
  return Msg{status, d1, d2};
}
}

namespace v2 {
opt<Msg> UmpParser::feed(std::uint32_t w) {
  if (have == 0) need = ump_word[u32_bytes_be(w)[0] >> 4];
  word[have++] = w;
  if (have < need) return std::nullopt;
  const Msg packet{word, need};
  word = {};
  have = 0;
  need = 0;
  return packet;
}
}

namespace {
void v1_ch(Channel& ch, const v1::Msg& msg, ms x) {
  const std::uint8_t opcode = msg.cmd();
  const bool         silent = opcode == cmd::NoteOn && msg.data2 == 0;
  const std::uint8_t index  = msg.data1 & 0x7Fu;

  if (opcode == cmd::NoteOff || silent) {
    Key& key   = ch.key[index];
    key.off    = x;
    key.keyoff = (msg.data2 & 0x7Fu) / 127.0;
    return;
  }
  if (opcode == cmd::NoteOn) {
    Key& key     = ch.key[index];
    key.on       = x;
    key.off      = std::nullopt;
    key.velocity = (msg.data2 & 0x7Fu) / 127.0;
    key.pitch79  = 0.0;
    return;
  }
  if (opcode == cmd::PolyPressure) {
    ch.key[index].pressure = (msg.data2 & 0x7Fu) / 127.0;
    return;
  }
  if (opcode == cmd::ControlChange) {
    ch.cc[index] = (msg.data2 & 0x7Fu) / 127.0;
    return;
  }
  if (opcode == cmd::ChannelPressure) {
    ch.pressure = (msg.data1 & 0x7Fu) / 127.0;
    return;
  }
  if (opcode == cmd::PitchBend) {
    const std::uint32_t bend14
      = (std::uint32_t{msg.data2 & 0x7Fu} << 7) | std::uint32_t{msg.data1 & 0x7Fu};
    ch.bend = bipolar_u14(bend14);
    return;
  }
}
}

void msg(Group& grp, const v1::Msg& m, ms x) {
  if (m.status < 0x80u || m.status >= 0xF0u) return;
  v1_ch(grp[0][m.ch()], m, x);
}

void msg(Group& grp, const v2::Msg& m, ms x) {
  if (m.n == 0) return;
  const std::uint8_t mtype = m.mt();
  if (mtype == mt::Midi1Voice) {
    const v1::Msg m1{m.status(), m.byte2(), m.byte3()};
    if (m1.status >= 0x80u && m1.status < 0xF0u) v1_ch(grp[m.group()][m1.ch()], m1, x);
    return;
  }
  if (mtype != mt::Midi2Voice || m.n < 2) return;

  Channel&           channel = grp[m.group()][m.ch()];
  const std::uint8_t cmd     = m.cmd();
  const std::uint8_t index   = m.byte2() & 0x7Fu;

  if (cmd == cmd::NoteOff) {
    Key& key   = channel.key[index];
    key.off    = x;
    key.keyoff = m.hi16() / 65535.0;
    return;
  }
  if (cmd == cmd::NoteOn) {
    Key& key     = channel.key[index];
    key.on       = x;
    key.off      = std::nullopt;
    key.velocity = m.hi16() / 65535.0;
    if (m.byte3() == attr::Pitch79) {
      const std::uint16_t p79 = m.lo16();
      key.pitch79             = (p79 >> 9) + (p79 & 0x1FFu) / 512.0;
    }
    else { key.pitch79 = 0.0; }
    return;
  }
  if (cmd == cmd::PolyPressure) {
    channel.key[index].pressure = m.word[1] / 4294967295.0;
    return;
  }
  if (cmd == cmd::ControlChange) {
    channel.cc[index] = m.word[1] / 4294967295.0;
    return;
  }
  if (cmd == cmd::ChannelPressure) {
    channel.pressure = m.word[1] / 4294967295.0;
    return;
  }
  if (cmd == cmd::PitchBend) {
    channel.bend = bipolar_u32(m.word[1]);
    return;
  }
  if (cmd == cmd::PerNotePitchBend) {
    channel.key[index].bend = bipolar_u32(m.word[1]);
    return;
  }
  if (cmd == cmd::PerNoteMgmt && (m.byte3() & 0x01u)) {
    channel.key[index].bend     = 0.0;
    channel.key[index].pressure = 0.0;
    channel.key[index].pitch79  = 0.0;
    return;
  }
}

void msg(Group& grp, const Msg& m, ms x) {
  if (const auto* m1 = std::get_if<v1::Msg>(&m))
    msg(grp, *m1, x);
  else
    msg(grp, std::get<v2::Msg>(m), x);
}

}
