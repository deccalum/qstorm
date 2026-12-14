#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stop_token>
#include <thread>

#include "io/bridge.h"
#include "synth/synth_mix.h"

namespace qstorm::io {
struct Sink {
 private:
  struct Impl;
  std::unique_ptr<Impl> impl;

 public:
  std::string       name;
  std::string       description;
  double            rho       = 0.0;
  std::size_t       nc        = 0;
  int               bit_depth = 0;
  vec<std::uint8_t> pos;
  ms                buffer{0.0};
  ms                latency{0.0};
  std::size_t       volume_step = 0;

  Sink();
  ~Sink();

  Sink(const Sink&)            = delete;
  Sink& operator=(const Sink&) = delete;
  Sink(Sink&&) noexcept;
  Sink& operator=(Sink&&) noexcept;

  exp<void>   open();
  void        close();
  bool        in_use() const noexcept { return impl != nullptr; }
  void        write(pcmspan buf) const;
  exp<void>   pause() const;
  exp<void>   resume() const;
  exp<void>   flush() const;
  exp<double> delay() const;
};

exp<Sink> default_sink();

template <typename D, typename T>
concept Device = requires(D& d, std::span<const T> buf) {
  d.open();
  d.write(buf);
  d.close();
  d.pause();
  d.resume();
  d.flush();
  d.rho;
  d.nc;
  d.buffer;
};

static_assert(Device<Sink, env::pcm::shifted>);

using RenderCallback
  = bool (*)(void* owner, std::size_t n, double rho, double delay, synth::BusGrid master_bus);

struct AudioDevice {
 private:
  Sink                       dev_sink{};
  RenderCallback             callback = nullptr;
  void*                      owner    = nullptr;
  std::atomic<std::uint32_t> wake_seq{0};
  std::atomic<bool>          flush_flag{false};
  std::atomic<bool>          active_flag{false};
  std::jthread               pump;

  void        pump_loop(std::stop_token stop);
  static void run_pump(std::stop_token stop, AudioDevice* self) { self->pump_loop(stop); }

 public:
  AudioDevice() = default;
  ~AudioDevice() { close(); }
  AudioDevice(const AudioDevice&)            = delete;
  AudioDevice& operator=(const AudioDevice&) = delete;
  AudioDevice(AudioDevice&&)                 = delete;
  AudioDevice& operator=(AudioDevice&&)      = delete;

  exp<void>   open(RenderCallback render, void* ctx, opt<Sink> desired = std::nullopt);
  void        close();
  void        wake() noexcept;
  void        request_flush() noexcept;
  bool        in_use() const noexcept { return active_flag.load(std::memory_order_acquire); }
  const Sink& sink() const noexcept { return dev_sink; }
};
}
