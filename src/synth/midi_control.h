#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <variant>

#include "algorithm/axis_quantizer.h"

namespace qstorm::synth::midi {

namespace mt {
inline constexpr std::uint8_t Utility    = 0x0;
inline constexpr std::uint8_t System     = 0x1;
inline constexpr std::uint8_t Midi1Voice = 0x2;
inline constexpr std::uint8_t Data64     = 0x3;
inline constexpr std::uint8_t Midi2Voice = 0x4;
inline constexpr std::uint8_t Data128    = 0x5;
inline constexpr std::uint8_t FlexData   = 0xD;
inline constexpr std::uint8_t Stream     = 0xF;
}

namespace cmd {
inline constexpr std::uint8_t PerNoteRcc       = 0x00;
inline constexpr std::uint8_t PerNoteAcc       = 0x10;
inline constexpr std::uint8_t Rpn              = 0x20;
inline constexpr std::uint8_t Nrpn             = 0x30;
inline constexpr std::uint8_t RelativeRpn      = 0x40;
inline constexpr std::uint8_t RelativeNrpn     = 0x50;
inline constexpr std::uint8_t PerNotePitchBend = 0x60;
inline constexpr std::uint8_t NoteOff          = 0x80;
inline constexpr std::uint8_t NoteOn           = 0x90;
inline constexpr std::uint8_t PolyPressure     = 0xA0;
inline constexpr std::uint8_t ControlChange    = 0xB0;
inline constexpr std::uint8_t ProgramChange    = 0xC0;
inline constexpr std::uint8_t ChannelPressure  = 0xD0;
inline constexpr std::uint8_t PitchBend        = 0xE0;
inline constexpr std::uint8_t PerNoteMgmt      = 0xF0;
inline constexpr std::uint8_t SystemMessage    = 0xF0;
}

namespace attr {
inline constexpr std::uint8_t None         = 0x00;
inline constexpr std::uint8_t Manufacturer = 0x01;
inline constexpr std::uint8_t Profile      = 0x02;
inline constexpr std::uint8_t Pitch79      = 0x03;
}

namespace cc {
inline constexpr std::uint8_t BankSelect          = 0x00;
inline constexpr std::uint8_t ModWheel            = 0x01;
inline constexpr std::uint8_t Breath              = 0x02;
inline constexpr std::uint8_t FootPedal           = 0x04;
inline constexpr std::uint8_t PortamentoTime      = 0x05;
inline constexpr std::uint8_t DataEntry           = 0x06;
inline constexpr std::uint8_t Volume              = 0x07;
inline constexpr std::uint8_t Balance             = 0x08;
inline constexpr std::uint8_t Pan                 = 0x0A;
inline constexpr std::uint8_t Expression          = 0x0B;
inline constexpr std::uint8_t EffectControl1      = 0x0C;
inline constexpr std::uint8_t EffectControl2      = 0x0D;
inline constexpr std::uint8_t GeneralPurpose1     = 0x10;
inline constexpr std::uint8_t GeneralPurpose2     = 0x11;
inline constexpr std::uint8_t GeneralPurpose3     = 0x12;
inline constexpr std::uint8_t GeneralPurpose4     = 0x13;
inline constexpr std::uint8_t BankSelectLSB       = 0x20;
inline constexpr std::uint8_t ModWheelLSB         = 0x21;
inline constexpr std::uint8_t BreathLSB           = 0x22;
inline constexpr std::uint8_t FootPedalLSB        = 0x24;
inline constexpr std::uint8_t PortamentoTimeLSB   = 0x25;
inline constexpr std::uint8_t DataEntryLSB        = 0x26;
inline constexpr std::uint8_t VolumeLSB           = 0x27;
inline constexpr std::uint8_t BalanceLSB          = 0x28;
inline constexpr std::uint8_t PanLSB              = 0x2A;
inline constexpr std::uint8_t ExpressionLSB       = 0x2B;
inline constexpr std::uint8_t EffectControl1LSB   = 0x2C;
inline constexpr std::uint8_t EffectControl2LSB   = 0x2D;
inline constexpr std::uint8_t GeneralPurpose1LSB  = 0x30;
inline constexpr std::uint8_t GeneralPurpose2LSB  = 0x31;
inline constexpr std::uint8_t GeneralPurpose3LSB  = 0x32;
inline constexpr std::uint8_t GeneralPurpose4LSB  = 0x33;
inline constexpr std::uint8_t Sustain             = 0x40;
inline constexpr std::uint8_t Portamento          = 0x41;
inline constexpr std::uint8_t Sostenuto           = 0x42;
inline constexpr std::uint8_t SoftPedal           = 0x43;
inline constexpr std::uint8_t Legato              = 0x44;
inline constexpr std::uint8_t Hold2               = 0x45;
inline constexpr std::uint8_t SoundVariation      = 0x46;
inline constexpr std::uint8_t Timbre              = 0x47;
inline constexpr std::uint8_t ReleaseTime         = 0x48;
inline constexpr std::uint8_t AttackTime          = 0x49;
inline constexpr std::uint8_t Brightness          = 0x4A;
inline constexpr std::uint8_t DecayTime           = 0x4B;
inline constexpr std::uint8_t VibratoRate         = 0x4C;
inline constexpr std::uint8_t VibratoDepth        = 0x4D;
inline constexpr std::uint8_t VibratoDelay        = 0x4E;
inline constexpr std::uint8_t SoundController10   = 0x4F;
inline constexpr std::uint8_t GeneralPurpose5     = 0x50;
inline constexpr std::uint8_t GeneralPurpose6     = 0x51;
inline constexpr std::uint8_t GeneralPurpose7     = 0x52;
inline constexpr std::uint8_t GeneralPurpose8     = 0x53;
inline constexpr std::uint8_t PortamentoControl   = 0x54;
inline constexpr std::uint8_t VelocityLSB         = 0x58;
inline constexpr std::uint8_t Reverb              = 0x5B;
inline constexpr std::uint8_t Tremolo             = 0x5C;
inline constexpr std::uint8_t Chorus              = 0x5D;
inline constexpr std::uint8_t Detune              = 0x5E;
inline constexpr std::uint8_t Phaser              = 0x5F;
inline constexpr std::uint8_t DataIncrement       = 0x60;
inline constexpr std::uint8_t DataDecrement       = 0x61;
inline constexpr std::uint8_t NRPNLSB             = 0x62;
inline constexpr std::uint8_t NRPNMSB             = 0x63;
inline constexpr std::uint8_t RPNLSB              = 0x64;
inline constexpr std::uint8_t RPNMSB              = 0x65;
inline constexpr std::uint8_t AllSoundOff         = 0x78;
inline constexpr std::uint8_t ResetAllControllers = 0x79;
inline constexpr std::uint8_t LocalControl        = 0x7A;
inline constexpr std::uint8_t AllNotesOff         = 0x7B;
inline constexpr std::uint8_t OmniOff             = 0x7C;
inline constexpr std::uint8_t OmniOn              = 0x7D;
inline constexpr std::uint8_t MonoOn              = 0x7E;
inline constexpr std::uint8_t PolyOn              = 0x7F;
}

constexpr std::array<std::uint8_t, 4> u32_bytes_be(std::uint32_t w) {
  if constexpr (std::endian::native == std::endian::little) w = std::byteswap(w);
  return std::bit_cast<std::array<std::uint8_t, 4>>(w);
}

constexpr std::array<std::uint16_t, 2> u32_halves_be(std::uint32_t w) {
  const auto h = std::bit_cast<std::array<std::uint16_t, 2>>(w);
  if constexpr (std::endian::native == std::endian::little) return {h[1], h[0]};
  return h;
}

constexpr std::uint32_t
pack_bytes_be(std::uint8_t b0, std::uint8_t b1, std::uint8_t b2, std::uint8_t b3) {
  std::uint32_t w = std::bit_cast<std::uint32_t>(std::array<std::uint8_t, 4>{b0, b1, b2, b3});
  if constexpr (std::endian::native == std::endian::little) w = std::byteswap(w);
  return w;
}

constexpr std::uint32_t pack_halves_be(std::uint16_t hi, std::uint16_t lo) {
  if constexpr (std::endian::native == std::endian::little)
    return std::bit_cast<std::uint32_t>(std::array<std::uint16_t, 2>{lo, hi});
  return std::bit_cast<std::uint32_t>(std::array<std::uint16_t, 2>{hi, lo});
}

constexpr double bipolar(std::uint32_t v, std::uint32_t mid) {
  const double d = mid;
  if (v < mid) return -((mid - v) / d);
  return (v - mid) / (d - 1.0);
}

constexpr double bipolar_u14(std::uint32_t v) { return bipolar(v, 0x2000u); }
constexpr double bipolar_u32(std::uint32_t v) { return bipolar(v, 0x80000000u); }

namespace v1 {
struct Msg {
  std::uint8_t status{}, data1{}, data2{};

  constexpr std::uint8_t cmd() const { return status & 0xF0u; }
  constexpr std::uint8_t ch() const { return status & 0x0Fu; }
};

struct ByteParser {
  std::uint8_t running  = 0;
  std::uint8_t active   = 0;
  std::uint8_t need     = 0;
  std::uint8_t have     = 0;
  bool         in_sysex = false;

  std::array<std::uint8_t, 2> byte{};

  opt<Msg> feed(std::uint8_t b);
};
}

namespace v2 {
inline constexpr std::array<std::uint8_t, 16> ump_word{
  1, 1, 1, 2, 2, 4, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4,
};

struct Msg {
  std::array<std::uint32_t, 4> word{};
  std::uint8_t                 n = 0;

  constexpr std::uint8_t  mt() const { return u32_bytes_be(word[0])[0] >> 4; }
  constexpr std::uint8_t  group() const { return u32_bytes_be(word[0])[0] & 0x0Fu; }
  constexpr std::uint8_t  status() const { return u32_bytes_be(word[0])[1]; }
  constexpr std::uint8_t  cmd() const { return status() & 0xF0u; }
  constexpr std::uint8_t  ch() const { return status() & 0x0Fu; }
  constexpr std::uint8_t  byte2() const { return u32_bytes_be(word[0])[2]; }
  constexpr std::uint8_t  byte3() const { return u32_bytes_be(word[0])[3]; }
  constexpr std::uint16_t hi16() const { return u32_halves_be(word[1])[0]; }
  constexpr std::uint16_t lo16() const { return u32_halves_be(word[1])[1]; }
  constexpr std::int32_t  delta32() const { return std::bit_cast<std::int32_t>(word[1]); }
};

struct UmpParser {
  std::array<std::uint32_t, 4> word{};
  std::uint8_t                 need = 0;
  std::uint8_t                 have = 0;
  opt<Msg>                     feed(std::uint32_t w);
};
}

using Msg = std::variant<v1::Msg, v2::Msg>;

struct Event {
  ms  x;
  Msg msg;
};

struct Key {
  opt<ms> on, off;
  double  velocity = 0.0;
  double  keyoff   = 0.0;
  double  pressure = 0.0;
  double  bend     = 0.0;
  double  pitch79  = 0.0;
};

struct Channel {
  std::array<Key, 128>    key{};
  std::array<double, 128> cc{};
  double                  pressure = 0.0;
  double                  bend     = 0.0;
};

using Group = std::array<std::array<Channel, 16>, 16>;

void msg(Group& grp, const v1::Msg& m, ms x);
void msg(Group& grp, const v2::Msg& m, ms x);
void msg(Group& grp, const Msg& m, ms x);

constexpr std::uint8_t group(const v1::Msg&) { return 0; }
constexpr std::uint8_t group(const v2::Msg& m) { return m.group(); }

constexpr std::uint8_t ch(const v1::Msg& m) { return m.ch(); }
constexpr std::uint8_t ch(const v2::Msg& m) { return m.ch(); }

constexpr std::uint8_t note(const v1::Msg& m) { return m.data1 & 0x7Fu; }
constexpr std::uint8_t note(const v2::Msg& m) { return m.byte2() & 0x7Fu; }

constexpr bool note_on(const v1::Msg& m) { return m.cmd() == cmd::NoteOn && m.data2 > 0; }
constexpr bool note_off(const v1::Msg& m) {
  return m.cmd() == cmd::NoteOff || (m.cmd() == cmd::NoteOn && m.data2 == 0);
}

constexpr bool note_on(const v2::Msg& m) {
  const std::uint8_t type = m.mt();
  if (type == mt::Midi2Voice) return m.cmd() == cmd::NoteOn;
  if (type == mt::Midi1Voice) return m.cmd() == cmd::NoteOn && m.byte3() > 0;
  return false;
}

constexpr bool note_off(const v2::Msg& m) {
  const std::uint8_t type = m.mt();
  if (type == mt::Midi2Voice) return m.cmd() == cmd::NoteOff;
  if (type == mt::Midi1Voice)
    return m.cmd() == cmd::NoteOff || (m.cmd() == cmd::NoteOn && m.byte3() == 0);
  return false;
}

constexpr std::uint8_t group(const Msg& m) {
  if (const auto* m1 = std::get_if<v1::Msg>(&m)) return group(*m1);
  return group(std::get<v2::Msg>(m));
}

constexpr std::uint8_t ch(const Msg& m) {
  if (const auto* m1 = std::get_if<v1::Msg>(&m)) return ch(*m1);
  return ch(std::get<v2::Msg>(m));
}

constexpr std::uint8_t note(const Msg& m) {
  if (const auto* m1 = std::get_if<v1::Msg>(&m)) return note(*m1);
  return note(std::get<v2::Msg>(m));
}

constexpr bool note_on(const Msg& m) {
  if (const auto* m1 = std::get_if<v1::Msg>(&m)) return note_on(*m1);
  return note_on(std::get<v2::Msg>(m));
}

constexpr bool note_off(const Msg& m) {
  if (const auto* m1 = std::get_if<v1::Msg>(&m)) return note_off(*m1);
  return note_off(std::get<v2::Msg>(m));
}

constexpr std::uint8_t voice_cmd(const Msg& m) {
  if (const auto* m1 = std::get_if<v1::Msg>(&m)) return m1->cmd();
  const auto& m2 = std::get<v2::Msg>(m);
  if (m2.mt() == mt::Midi2Voice || m2.mt() == mt::Midi1Voice) return m2.cmd();
  return 0;
}

constexpr bool is_midi2_voice(const Msg& m) {
  if (const auto* m2 = std::get_if<v2::Msg>(&m)) return m2->mt() == mt::Midi2Voice;
  return false;
}

constexpr opt<std::uint8_t> cc_number(const Msg& m) {
  if (const auto* m1 = std::get_if<v1::Msg>(&m)) {
    if (m1->cmd() != cmd::ControlChange) return std::nullopt;
    return std::uint8_t(m1->data1 & 0x7Fu);
  }
  const auto& m2 = std::get<v2::Msg>(m);
  if ((m2.mt() == mt::Midi2Voice || m2.mt() == mt::Midi1Voice) && m2.cmd() == cmd::ControlChange)
    return std::uint8_t(m2.byte2() & 0x7Fu);
  return std::nullopt;
}

}
