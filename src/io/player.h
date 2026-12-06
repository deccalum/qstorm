#pragma once
#include <poll.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <concepts>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <format>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <thread>
#include <utility>

#include "algorithm/axis_quantizer.h"
#include "io/bridge.h"
#include "synth/source.h"

namespace qstorm::io::player {
struct Sink {
  SinkSpec         spec;
  mutable int      fd     = -1;
  mutable uint32_t ch     = env::pulse::control;
  mutable size_t   credit = 0;

  void open() const {
    fd = linux::pulse_connect().value();
    ch = linux::pulse_create_playback(fd, spec, credit).value();
  }

  void write(pcmspan block) const {
    const std::span<const std::byte> byte = std::as_bytes(block);
    linux::pulse_write(fd, ch, byte, credit);
  }

  void close() const {
    linux::pulse_delete(fd, ch, credit).value();
    ::close(fd);
  }

  void   pause() const { linux::pulse_cork(fd, ch, true, credit).value(); }
  void   resume() const { linux::pulse_cork(fd, ch, false, credit).value(); }
  void   flush() const { linux::pulse_flush(fd, ch, credit).value(); }
  double delay() const { return linux::pulse_output_delay(fd, ch, spec, credit).value(); }
};

inline std::optional<Sink> sink;

inline void create_sink() {
#if defined(__linux__)
  const SinkSpec spec = linux::pipewire_pulse().value();
#else
  static_assert(false);
#endif
  sink.emplace(spec);
  sink->open();
}

template <typename D, typename T>
concept Device = requires(const D& d, std::span<const T> block) {
  d.open();
  d.write(block);
  d.close();
  d.pause();
  d.resume();
  d.flush();
  { d.spec } -> std::convertible_to<SinkSpec>;
};

using synth::Source;

struct Recording {
  Pcm            pcm;
  size_t         nc;
  Pcm::Resampler reader;

  explicit Recording(Pcm source) : pcm(std::move(source)), nc(pcm.n_ch()) {}

  double x0() const { return pcm.x0(); }
  bool   done(ms x) const { return x >= pcm.x1(); }
  void   prepare(double target_rho) { reader = pcm.resampler(target_rho); }
  void   amplitude_pos(ms x, std::span<double> dst) const { reader.sample(x, dst); }
};

struct Wave {
  Spectrum<>            spc;
  size_t                nc;
  Spectrum<>::Resampler reader;

  explicit Wave(Spectrum<> source) : spc(std::move(source)), nc(spc.n_ch()) {}

  double x0() const { return spc.x0(); }
  bool   done(ms x) const { return x >= spc.x1(); }
  void   prepare(double target_rho) { reader = spc.resampler(target_rho); }
  void   amplitude_pos(ms x, std::span<double> dst) const { reader.sample(x, dst); }
};

inline std::mutex                            order_lock;
inline std::condition_variable_any           order_ready;
inline std::deque<std::string>               pending_order;
inline std::mutex                            level_lock;
inline std::string                           reported_level;
inline double                                reported_x = 0;
inline std::chrono::steady_clock::time_point reported_pos;
inline bool                                  advancing = false;
inline std::mutex                            voice_lock;
inline std::jthread                          voice;
inline std::atomic<bool>                     playing = false;

inline void send_order(std::string order) {
  {
    const std::scoped_lock hold(order_lock);
    pending_order.push_back(std::move(order));
  }
  order_ready.notify_all();
}

inline bool order_waiting() { return !pending_order.empty(); }

inline bool ready() {
  const std::scoped_lock hold(order_lock);
  return order_waiting();
}

inline std::string next_order() {
  const std::scoped_lock hold(order_lock);
  std::string            order = std::move(pending_order.front());
  pending_order.pop_front();
  return order;
}

inline std::optional<std::string> wait_order(std::stop_token stop) {
  std::unique_lock hold(order_lock);
  const bool       arrived = order_ready.wait(hold, stop, order_waiting);
  hold.unlock();
  if (!arrived) return std::nullopt;
  return next_order();
}

inline void report(const vec<db>& level, double heard_x) {
  std::string text;
  for (const db& each : level) text += std::format(" {:.1f}", static_cast<double>(each));
  const std::scoped_lock hold(level_lock);
  reported_level = std::move(text);
  reported_x     = heard_x;
  reported_pos   = std::chrono::steady_clock::now();
  advancing      = true;
}

inline double elapsed_ms() {
  const std::chrono::duration<double, std::milli> since
    = std::chrono::steady_clock::now() - reported_pos;
  return advancing ? since.count() : 0;
}

inline void hold_clock() {
  const std::scoped_lock hold(level_lock);
  reported_x += elapsed_ms();
  advancing = false;
}

inline void run_clock() {
  const std::scoped_lock hold(level_lock);
  reported_pos = std::chrono::steady_clock::now();
  advancing    = true;
}

inline std::string current_level() {
  const std::scoped_lock hold(level_lock);
  if (reported_level.empty()) return reported_level;
  const double heard_x = reported_x + elapsed_ms();
  return std::format("{} {:.3f}{}", env::control::level, heard_x, reported_level);
}

inline std::string stdin_line() {
  std::string text;
  char        each;
  while (::read(STDIN_FILENO, &each, 1) == 1 && each != '\n') text += each;
  return text;
}

inline vec<std::string> words(const std::string& order) {
  vec<std::string> found;
  size_t           i0 = 0;
  while (i0 < order.size()) {
    const size_t space = order.find(' ', i0);
    const size_t i1    = space == std::string::npos ? order.size() : space;
    if (i1 > i0) found.push_back(order.substr(i0, i1 - i0));
    i0 = i1 + 1;
  }
  return found;
}

inline double volume_gain(size_t i, size_t n) {
  const double i1 = static_cast<double>(n - 1);
  return static_cast<double>(i) / i1;
}

template <size_t... i>
std::array<db, sizeof...(i)> gain_step(std::index_sequence<i...>) {
  return {db(volume_gain(i, sizeof...(i)), db::lin)...};
}

template <Device<env::pcm::shifted> D>
struct PlaybackControl {
  const D&    device;
  size_t      master;
  vec<size_t> step;
  bool        mono;

  std::array<db, env::gain_step> volume = gain_step(std::make_index_sequence<env::gain_step>{});

  double linear(size_t at) const { return volume[at][db::lin]; }

  double gain(size_t c) const { return linear(master) * linear(step[c]); }

  vec<double> gains() const {
    vec<double> each;
    for (size_t c = 0; c < step.size(); ++c) each.push_back(gain(c));
    return each;
  }

  bool apply(const std::string& order) {
    const vec<std::string> word = words(order);
    if (word.empty()) return false;
    if (word[0] == env::control::master) {
      master = std::min<size_t>(std::stoul(word[1]), env::gain_step - 1);
      return true;
    }
    if (word[0] == env::control::volume) {
      const size_t c = std::stoul(word[1]);
      step[c]        = std::min<size_t>(std::stoul(word[2]), env::gain_step - 1);
      return true;
    }
    if (word[0] == env::control::mono) {
      mono = word[1] == env::control::on;
      return true;
    }
    return false;
  }

  bool held(std::stop_token stop) {
    device.pause();
    hold_clock();
    while (true) {
      const std::optional<std::string> order = wait_order(stop);
      if (!order || *order == env::control::stop) {
        device.flush();
        device.resume();
        return true;
      }
      if (*order == env::control::pause) {
        device.resume();
        run_clock();
        return false;
      }
      if (!apply(*order)) {
        device.flush();
        device.resume();
        return true;
      }
    }
  }

  bool interrupted(std::stop_token stop) {
    if (stop.stop_requested()) {
      device.flush();
      return true;
    }
    while (ready()) {
      const std::string order = next_order();
      if (order == env::control::stop) {
        device.flush();
        return true;
      }
      if (order == env::control::pause) {
        if (held(stop)) return true;
        continue;
      }
      if (!apply(order)) {
        device.flush();
        return true;
      }
    }
    return false;
  }
};

template <Source S>
void playback(std::stop_token stop, S source) {
  const Sink&           device = *sink;
  const size_t          full   = env::gain_step - 1;
  PlaybackControl<Sink> control{device, full, vec<size_t>(source.nc, full), false};

  const size_t nc         = source.nc;
  const size_t nd         = device.spec.ch;
  const double rate       = device.spec.hz;
  const int    bit_device = std::numeric_limits<env::pcm::shifted>::digits + 1;
  const size_t n_block    = static_cast<size_t>(std::round(env::play_block * rate));
  const double start_x    = source.x0();
  source.prepare(rate);

  vec<double> frame(nc);
  size_t      written = 0;
  while (!source.done(ms{start_x + static_cast<double>(written) / rate})) {
    if (control.interrupted(stop)) break;

    const vec<double> gain = control.gains();
    vvec<double>      buf(nc);
    for (vec<double>& ch_buf : buf) ch_buf.reserve(n_block);
    size_t nx = 0;
    for (; nx < n_block; ++nx) {
      const ms x{start_x + static_cast<double>(written + nx) / rate};
      if (source.done(x)) break;
      source.amplitude_pos(x, frame);
      for (size_t c = 0; c < nc; ++c) buf[c].push_back(frame[c]);
    }
    if (nx == 0) break;

    const Qtz  block_qx{nx, rate, start_x + static_cast<double>(written) / rate};
    Spectrum<> block{buf, block_qx, bit_device, db::wave, Qtz::nyquist(rate)};
    if (control.mono && nc > 1) {
      const Spectrum<> mono_spc = block.as(ch::mono, db::wave);
      for (size_t c = 0; c < nc; ++c) std::ranges::copy(mono_spc.span(0), block.span(c).begin());
    }

    vec<db> peak_db;
    for (size_t c = 0; c < nc; ++c) {
      const double g   = gain[c];
      double       top = 0.0;
      for (double& s : block.span(c)) {
        s *= g;
        top = std::max(top, std::abs(s));
      }
      peak_db.push_back(db{top, db::lin, static_cast<uint8_t>(bit_device)});
    }

    const Spectrum<env::pcm::shifted> shifted = block.as<env::pcm::shifted>(db::wave, bit_device);
    const pcmvec                      mix     = shifted.interleaved(nd);
    device.write(mix);
    written += nx;
    const double heard_x = start_x + static_cast<double>(written) / rate - device.delay();
    report(peak_db, heard_x);
  }

  {
    const std::scoped_lock hold(level_lock);
    reported_level.clear();
  }
  playing = false;
}

inline void stop_playback() {
  const std::scoped_lock hold(voice_lock);
  voice = std::jthread();
}

template <Source S>
void start_playback(S source) {
  const std::scoped_lock hold(voice_lock);
  voice = std::jthread();
  {
    const std::scoped_lock pending(order_lock);
    pending_order.clear();
  }
  playing = true;
  voice   = std::jthread(playback<S>, std::move(source));
}

inline void forward_stdin_orders() {
  pollfd watch{STDIN_FILENO, POLLIN, 0};
  while (playing)
    if (::poll(&watch, 1, static_cast<int>(env::play_block)) > 0) send_order(stdin_line());
}
}
