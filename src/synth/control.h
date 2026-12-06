#pragma once

#include <array>
#include <cstdint>
#include <optional>

#include "algorithm/axis_quantizer.h"

namespace qstorm::synth::MIDI {
namespace Cmd {
inline constexpr uint8_t NoteOff         = 0x80;
inline constexpr uint8_t NoteOn          = 0x90;
inline constexpr uint8_t PolyPressure    = 0xA0;
inline constexpr uint8_t ControlChange   = 0xB0;
inline constexpr uint8_t ProgramChange   = 0xC0;
inline constexpr uint8_t ChannelPressure = 0xD0;
inline constexpr uint8_t PitchBend       = 0xE0;
inline constexpr uint8_t SystemMessage   = 0xF0;
}

namespace CC {
inline constexpr uint8_t BankSelect          = 0x00;
inline constexpr uint8_t ModWheel            = 0x01;
inline constexpr uint8_t Breath              = 0x02;
inline constexpr uint8_t FootPedal           = 0x04;
inline constexpr uint8_t PortamentoTime      = 0x05;
inline constexpr uint8_t DataEntry           = 0x06;
inline constexpr uint8_t Volume              = 0x07;
inline constexpr uint8_t Balance             = 0x08;
inline constexpr uint8_t Pan                 = 0x0A;
inline constexpr uint8_t Expression          = 0x0B;
inline constexpr uint8_t EffectControl1      = 0x0C;
inline constexpr uint8_t EffectControl2      = 0x0D;
inline constexpr uint8_t GeneralPurpose1     = 0x10;
inline constexpr uint8_t GeneralPurpose2     = 0x11;
inline constexpr uint8_t GeneralPurpose3     = 0x12;
inline constexpr uint8_t GeneralPurpose4     = 0x13;
inline constexpr uint8_t BankSelectLSB       = 0x20;
inline constexpr uint8_t ModWheelLSB         = 0x21;
inline constexpr uint8_t BreathLSB           = 0x22;
inline constexpr uint8_t FootPedalLSB        = 0x24;
inline constexpr uint8_t PortamentoTimeLSB   = 0x25;
inline constexpr uint8_t DataEntryLSB        = 0x26;
inline constexpr uint8_t VolumeLSB           = 0x27;
inline constexpr uint8_t BalanceLSB          = 0x28;
inline constexpr uint8_t PanLSB              = 0x2A;
inline constexpr uint8_t ExpressionLSB       = 0x2B;
inline constexpr uint8_t EffectControl1LSB   = 0x2C;
inline constexpr uint8_t EffectControl2LSB   = 0x2D;
inline constexpr uint8_t GeneralPurpose1LSB  = 0x30;
inline constexpr uint8_t GeneralPurpose2LSB  = 0x31;
inline constexpr uint8_t GeneralPurpose3LSB  = 0x32;
inline constexpr uint8_t GeneralPurpose4LSB  = 0x33;
inline constexpr uint8_t Sustain             = 0x40;
inline constexpr uint8_t Portamento          = 0x41;
inline constexpr uint8_t Sostenuto           = 0x42;
inline constexpr uint8_t SoftPedal           = 0x43;
inline constexpr uint8_t Legato              = 0x44;
inline constexpr uint8_t Hold2               = 0x45;
inline constexpr uint8_t SoundVariation      = 0x46;
inline constexpr uint8_t Timbre              = 0x47;
inline constexpr uint8_t ReleaseTime         = 0x48;
inline constexpr uint8_t AttackTime          = 0x49;
inline constexpr uint8_t Brightness          = 0x4A;
inline constexpr uint8_t DecayTime           = 0x4B;
inline constexpr uint8_t VibratoRate         = 0x4C;
inline constexpr uint8_t VibratoDepth        = 0x4D;
inline constexpr uint8_t VibratoDelay        = 0x4E;
inline constexpr uint8_t SoundController10   = 0x4F;
inline constexpr uint8_t GeneralPurpose5     = 0x50;
inline constexpr uint8_t GeneralPurpose6     = 0x51;
inline constexpr uint8_t GeneralPurpose7     = 0x52;
inline constexpr uint8_t GeneralPurpose8     = 0x53;
inline constexpr uint8_t PortamentoControl   = 0x54;
inline constexpr uint8_t VelocityLSB         = 0x58;
inline constexpr uint8_t Reverb              = 0x5B;
inline constexpr uint8_t Tremolo             = 0x5C;
inline constexpr uint8_t Chorus              = 0x5D;
inline constexpr uint8_t Detune              = 0x5E;
inline constexpr uint8_t Phaser              = 0x5F;
inline constexpr uint8_t DataIncrement       = 0x60;
inline constexpr uint8_t DataDecrement       = 0x61;
inline constexpr uint8_t NRPNLSB             = 0x62;
inline constexpr uint8_t NRPNMSB             = 0x63;
inline constexpr uint8_t RPNLSB              = 0x64;
inline constexpr uint8_t RPNMSB              = 0x65;
inline constexpr uint8_t AllSoundOff         = 0x78;
inline constexpr uint8_t ResetAllControllers = 0x79;
inline constexpr uint8_t LocalControl        = 0x7A;
inline constexpr uint8_t AllNotesOff         = 0x7B;
inline constexpr uint8_t OmniOff             = 0x7C;
inline constexpr uint8_t OmniOn              = 0x7D;
inline constexpr uint8_t MonoOn              = 0x7E;
inline constexpr uint8_t PolyOn              = 0x7F;
}

struct Msg {
  uint8_t           status, data1, data2;
  constexpr uint8_t command() const { return status & 0xF0; }
  constexpr uint8_t channel() const { return status & 0x0F; }
};

struct Event {
  ms  x;
  Msg msg;
};

template <typename T>
struct Level {
  double T::* field;
  uint8_t     command;
  uint8_t     number;
};

template <typename T>
struct Gate {
  ms T::* on;
  ms T::* off;
};

struct Key {
  std::optional<ms> on, off;

  uint8_t velocity, keyoff, pressure;
};
using MKey = std::array<Key, 128>;

struct Channel {
  MKey                     key;
  std::array<uint8_t, 128> cc;
  uint8_t                  pressure;
  uint16_t                 bend;
};

using Chan = std::array<Channel, 16>;
void msg_ch(Chan& ch, const Msg& msg, ms x);

template <typename T>
vec<Event>
gate(const T& val, const Gate<T>& gate, uint8_t note, uint8_t ch = 0, uint8_t vel = 127) {
  const ms on  = val.*gate.on;
  const ms off = val.*gate.off;

  const uint8_t on_cmd  = Cmd::NoteOn | ch;
  const uint8_t off_cmd = Cmd::NoteOff | ch;

  const Msg note_on  = {on_cmd, note, vel};
  const Msg note_off = {off_cmd, note, 0};

  return {
    { on,  note_on},
    {off, note_off}
  };
}
}
