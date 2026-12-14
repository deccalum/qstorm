#pragma once

#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <variant>

#include "algorithm/axis_quantizer.h"
#include "algorithm/axis_signal.h"
#include "io/audio_device.h"
#include "io/bridge.h"
#include "synth/midi_control.h"
#include "synth/mod_driver.h"
#include "synth/synth_engine.h"
#include "synth/synth_mix.h"

namespace qstorm::io::native {

template <typename T, std::size_t Cap>
  requires(std::has_single_bit(Cap))
struct AtomicQueue {
 private:
  static constexpr std::size_t mask = Cap - 1;
  std::array<T, Cap>           slot{};
  std::atomic<std::size_t>     head{0};
  std::atomic<std::size_t>     tail{0};

 public:
  bool push(T item) noexcept {
    const std::size_t h    = head.load(std::memory_order_relaxed);
    const std::size_t next = (h + 1) & mask;
    if (next == tail.load(std::memory_order_acquire)) return false;
    slot[h] = std::move(item);
    head.store(next, std::memory_order_release);
    return true;
  }

  bool pop(T& item) noexcept {
    const std::size_t t = tail.load(std::memory_order_relaxed);
    if (t == head.load(std::memory_order_acquire)) return false;
    item = std::move(slot[t]);
    tail.store((t + 1) & mask, std::memory_order_release);
    return true;
  }
};

template <typename Y>
struct Resampler {
  const Signal<Y>* src        = nullptr;
  double           target_rho = 0.0;
  const vvec<>*    phase      = nullptr;
  std::int64_t     np         = 1;
  std::int64_t     reach      = 0;
  Qtz              fine{};

  Resampler() = default;
  Resampler(const Signal<Y>* sig, double dst_rho, opt<double> z1 = std::nullopt);
  void sample(ms x, std::span<double> dst) const;
};

struct AudioRegion {
  std::variant<Pcm, Signal<>> clip;
  ms                          pos{0.0};
  bool                        in_use = false;
  opt<double>                 z1{};

 private:
  std::variant<std::monostate, Resampler<std::int32_t>, Resampler<double>> reader{};
  vec<double>                                                              buffer;

  double native_x0() const;
  double native_x1() const;

 public:
  AudioRegion() = default;
  explicit AudioRegion(Pcm source);
  AudioRegion(Pcm source, ms timeline);
  explicit AudioRegion(Signal<> source);
  AudioRegion(Signal<> source, ms timeline);

  std::size_t nc() const;
  double      x0() const;
  double      x1() const;
  void        load(double rho);
  void        render_add(const Qtz& qx, synth::BusGrid dst);
};

struct AudioTrack {
  vec<AudioRegion> region;
  std::size_t      nc = 2;
  synth::Fader     fader{};
  bool             mono   = false;
  bool             master = true;
  opt<std::size_t> synth_track_i{};
  std::size_t      input_i = 0;

 private:
  friend struct Mixer;
  synth::Buffer buffer;

 public:
  void       load(double rho, std::size_t n);
  synth::ChC meter() const { return fader.meter(); }
};

struct Automation {
  vec<synth::midi::Event> midi;
  ms                      pos{0.0};
  void                    sort();
};

struct MidiInput {
  void* port                                                   = nullptr;
  std::size_t (*poll_fn)(void*, std::span<synth::midi::Event>) = nullptr;

  template <midi::EventSource E>
  static MidiInput bind(E& src) {
    return {&src, &poll_source<E>};
  }

  explicit    operator bool() const noexcept { return port != nullptr && poll_fn != nullptr; }
  std::size_t poll(std::span<synth::midi::Event> dst) const {
    return poll_fn ? poll_fn(port, dst) : 0;
  }

 private:
  template <midi::EventSource E>
  static std::size_t poll_source(void* p, std::span<synth::midi::Event> dst) {
    return static_cast<E*>(p)->poll(dst);
  }
};

struct InstrumentTrack {
  synth::Instrument instrument{};
  vec<Automation>   clip;
  MidiInput         midi{};
  std::size_t       nc        = 2;
  std::size_t       n_inp_bus = 0;
  std::size_t       n_aux_bus = 0;
  synth::Fader      fader{};
  bool              mono = false;

 private:
  friend struct Mixer;
  vec<synth::Buffer>                  inp_storage;
  vec<synth::BusGrid>                 inp_bus;
  vec<synth::Buffer>                  out_storage;
  vec<synth::BusGrid>                 out_bus;
  synth::Buffer                       mix_storage;
  vec<synth::Step>                    step_buf;
  std::array<synth::midi::Event, 128> midi_buf{};

  void collect_steps(const Qtz& qx, ms clock, bool x0_bound);

 public:
  InstrumentTrack()                                  = default;
  InstrumentTrack(const InstrumentTrack&)            = delete;
  InstrumentTrack& operator=(const InstrumentTrack&) = delete;
  InstrumentTrack(InstrumentTrack&&)                 = delete;
  InstrumentTrack& operator=(InstrumentTrack&&)      = delete;

  void       load(double rho, std::size_t n);
  synth::ChC meter() const { return fader.meter(); }
};

struct Mixer {
  vec<AudioTrack>                       audio_track;
  vec<std::unique_ptr<InstrumentTrack>> instr_track;
  double                                bpm = 120.0;

 private:
  vec<double> fader_buf;
  double      span_x0 = 0.0;
  double      span_x1 = 0.0;
  bool        open    = false;

 public:
  AudioTrack&      add_audio(std::size_t nc = 2);
  InstrumentTrack& add_instrument(std::size_t nc = 2);

  std::size_t nc() const;
  double      x0() const { return span_x0; }
  double      x1() const { return span_x1; }

  bool bound() const { return open; }
  bool tail_active() const;

  void load(double rho, std::size_t n);
  void drop_all();
  void silence(double rho);
  void render_slice(const Qtz& qx, const synth::Transport& transport, ms clock, bool x0_bound,
                    synth::BusGrid master_bus);
};

struct Meter {
  double        x       = 0.0;
  std::uint64_t nano    = 0;
  bool          play    = false;
  bool          advance = false;
  vec<float>    peak;
};

struct Session {
 private:
  struct Cmd {
    static constexpr std::uint8_t init       = 0;
    static constexpr std::uint8_t play       = 1;
    static constexpr std::uint8_t pause      = 2;
    static constexpr std::uint8_t resume     = 3;
    static constexpr std::uint8_t toggle     = 4;
    static constexpr std::uint8_t stop       = 5;
    static constexpr std::uint8_t seek       = 6;
    static constexpr std::uint8_t loop_range = 7;
    static constexpr std::uint8_t bpm        = 8;
    static constexpr std::uint8_t audio_gain = 9;
    static constexpr std::uint8_t audio_mute = 10;
    static constexpr std::uint8_t audio_solo = 11;
    static constexpr std::uint8_t instr_gain = 12;
    static constexpr std::uint8_t inst_mute  = 13;
    static constexpr std::uint8_t inst_solo  = 14;

    std::uint8_t verb     = stop;
    Mixer*       mixer    = nullptr;
    double       a        = 0.0;
    double       b        = 0.0;
    std::size_t  idx      = 0;
    bool         flag     = false;
    bool         autostop = true;
  };

  AudioDevice             device{};
  AtomicQueue<Cmd, 64>    cmd_queue{};
  AtomicQueue<Mixer*, 64> retire_queue{};

  std::size_t                            nc = 0;
  std::atomic<double>                    master_gain_target{1.0};
  std::unique_ptr<std::atomic<double>[]> ch_gain_target;
  std::atomic<bool>                      master_mono_flag{false};
  std::atomic<bool>                      play_flag{false};
  std::atomic<std::uint32_t>             state_seq{0};
  std::atomic<std::uint64_t>             seqlock{0};

  double        tele_x       = 0.0;
  std::uint64_t tele_nano    = 0;
  bool          tele_play    = false;
  bool          tele_advance = false;
  vec<float>    tele_peak;

  Mixer*               rt_mixer     = nullptr;
  double               rt_x_origin  = 0.0;
  std::uint64_t        rt_x_pos     = 0;
  double               rt_bpm       = 120.0;
  bool                 rt_play      = false;
  bool                 rt_auto_stop = true;
  bool                 rt_loop      = false;
  ms                   rt_loop_x0{0.0};
  ms                   rt_loop_x1{0.0};
  bool                 rt_start = false;
  vec<synth::mod::Lag> rt_lag_ch;
  vec<synth::Ch>       rt_slice_view;
  vec<float>           rt_peak;

  void push_cmd(Cmd ord);
  void
  push_meter(double x, std::uint64_t ns, bool play, bool adv, std::span<const float> peak) noexcept;
  void notify_state(bool active) noexcept;
  void drain_commands(double rho);

  bool rt_render(std::size_t n, double rho, double delay, synth::BusGrid master_bus);
  static bool
  rt_entry(void* ctx, std::size_t n, double rho, double delay, synth::BusGrid master_bus) {
    return static_cast<Session*>(ctx)->rt_render(n, rho, delay, master_bus);
  }

 public:
  Session() = default;
  ~Session();
  Session(const Session&)            = delete;
  Session& operator=(const Session&) = delete;
  Session(Session&&)                 = delete;
  Session& operator=(Session&&)      = delete;

  exp<void>   open(opt<Sink> desired = std::nullopt);
  void        close();
  bool        in_use() const noexcept { return device.in_use(); }
  const Sink& sink() const noexcept { return device.sink(); }

  void drain() noexcept;
  void init(std::unique_ptr<Mixer> mixer, opt<ms> x = std::nullopt, bool auto_stop = true);
  void play_pcm(Pcm source, opt<ms> x = std::nullopt);
  void play_wave(Signal<> source, opt<ms> x = std::nullopt);

  void play();
  void pause();
  void resume();
  void toggle();
  void stop();
  void seek(ms x);
  void loop(bool enabled, ms x0, ms x1);
  void bpm(double bpm);

  void set_master_gain(double lin_gain) noexcept;
  void set_channel_gain(std::size_t c, double lin_gain) noexcept;
  void set_master_mono(bool enabled) noexcept;
  void set_audio_track_gain(std::size_t i, double gain);
  void set_audio_track_mute(std::size_t i, bool mute);
  void set_audio_track_solo(std::size_t i, bool solo);
  void set_instrument_track_gain(std::size_t i, double gain);
  void set_instrument_track_mute(std::size_t i, bool mute);
  void set_instrument_track_solo(std::size_t i, bool solo);

  bool  active() const noexcept { return play_flag.load(std::memory_order_acquire); }
  void  wait() const noexcept;
  Meter meter() const noexcept;
};

Signal<> bounce(Mixer& mixer, const Qtz& qx, int bit_depth = 32, std::size_t n = 256);
Session& session();
}
