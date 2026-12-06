#include "synth/control.h"

#include <utility>

namespace qstorm::synth::MIDI {
void msg_ch(Chan& ch, const Msg& msg, ms x) {
  Channel&      channel = ch[msg.channel()];
  const uint8_t command = msg.command();
  const bool    silent  = command == Cmd::NoteOn && msg.data2 == 0;
  if (command == Cmd::NoteOff || silent) {
    Key& key   = channel.key[msg.data1];
    key.off    = x;
    key.keyoff = msg.data2;
    return;
  }
  if (command == Cmd::NoteOn) {
    Key& key     = channel.key[msg.data1];
    key.on       = x;
    key.off      = std::nullopt;
    key.velocity = msg.data2;
    return;
  }
  if (command == Cmd::PolyPressure) {
    channel.key[msg.data1].pressure = msg.data2;
    return;
  }
  if (command == Cmd::ControlChange) {
    channel.cc[msg.data1] = msg.data2;
    return;
  }
  if (command == Cmd::ChannelPressure) {
    channel.pressure = msg.data1;
    return;
  }
  if (command == Cmd::PitchBend) {
    const uint16_t lsb = msg.data1;
    const uint16_t msb = msg.data2;
    channel.bend       = msb << 7 | lsb;
    return;
  }
  std::unreachable();
}
}
