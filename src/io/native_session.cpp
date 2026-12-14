#include "io/native_session.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <thread>

namespace qstorm::io {

namespace {
std::uint64_t nano() noexcept {
  const auto time = std::chrono::steady_clock::now().time_since_epoch();
  return std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(time).count());
}

exp<Sink> resolve_sink(opt<Sink> desired) {
  if (desired) return std::move(*desired);
  return default_sink();
}

void expand_span(bool& bound, double& lo, double& hi, double x0, double x1) {
  if (!bound) {
    lo    = x0;
    hi    = x1;
    bound = true;
  }
  else {
    lo = std::min(lo, x0);
    hi = std::max(hi, x1);
  }
}

void slice_bus_list(vec<synth::Buffer>& storage, vec<synth::BusGrid>& bus, std::size_t n,
                    bool clear) {
  for (std::size_t b = 0; b < storage.size(); ++b) bus[b] = storage[b].slice(n, clear);
}
}

exp<void> AudioDevice::open(RenderCallback render, void* ctx, opt<Sink> desired) {
  if (active_flag.load(std::memory_order_acquire))
    return std::unexpected(std::make_error_code(std::errc::device_or_resource_busy));

  exp<Sink> resolved = resolve_sink(std::move(desired));
  if (!resolved) return std::unexpected(resolved.error());
  dev_sink = std::move(*resolved);

  if (exp<void> opened = dev_sink.open(); !opened) return opened;

  callback = render;
  owner    = ctx;
  flush_flag.store(false, std::memory_order_relaxed);
  wake_seq.store(1, std::memory_order_relaxed);
  active_flag.store(true, std::memory_order_release);
  pump = std::jthread(&AudioDevice::run_pump, this);
  return {};
}

void AudioDevice::close() {
  if (!active_flag.exchange(false, std::memory_order_acq_rel)) return;
  if (pump.joinable()) {
    pump.request_stop();
    wake();
    pump.join();
  }
  dev_sink.close();
  callback = nullptr;
  owner    = nullptr;
}

void AudioDevice::wake() noexcept {
  wake_seq.fetch_add(1, std::memory_order_acq_rel);
  wake_seq.notify_all();
}

void AudioDevice::request_flush() noexcept {
  flush_flag.store(true, std::memory_order_release);
  wake();
}

void AudioDevice::pump_loop(std::stop_token stop) {
  const std::size_t nc  = dev_sink.nc;
  const double      rho = dev_sink.rho;
  const std::size_t n
    = std::max<std::size_t>(1, std::size_t(std::lround(double(dev_sink.buffer) * rho)));

  synth::Buffer master_buf;
  master_buf.allocate(nc, n);
  pcmvec interleaved(n * nc);

  const double pcm_scale  = double(std::numeric_limits<env::pcm::shifted>::max());
  double       last_delay = std::max(0.0, double(dev_sink.latency));
  bool         cork       = false;

  while (!stop.stop_requested()) {
    if (flush_flag.exchange(false, std::memory_order_acq_rel)) {
      [[maybe_unused]] const exp<void> flushed = dev_sink.flush();
    }

    const std::uint32_t  awake  = wake_seq.load(std::memory_order_acquire);
    const synth::BusGrid bus    = master_buf.slice(n, true);
    const bool           in_use = callback && callback(owner, n, rho, last_delay, bus);

    if (!in_use) {
      if (!cork) {
        [[maybe_unused]] const exp<void> flushed = dev_sink.flush();
        [[maybe_unused]] const exp<void> paused  = dev_sink.pause();
        cork = true;
      }
      if (stop.stop_requested()) break;
      wake_seq.wait(awake, std::memory_order_acquire);
      continue;
    }

    if (cork) {
      [[maybe_unused]] const exp<void> resumed = dev_sink.resume();
      cork = false;
    }

    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t c = 0; c < nc; ++c) {
        const double s          = std::clamp(bus[c][i], -1.0, 1.0);
        interleaved[i * nc + c] = env::pcm::shifted(std::llround(s * pcm_scale));
      }
    }

    dev_sink.write(interleaved);
    if (const exp<double> d = dev_sink.delay()) last_delay = std::max(0.0, *d);
  }

  if (cork) {
    [[maybe_unused]] const exp<void> resumed = dev_sink.resume();
  }
  [[maybe_unused]] const exp<void> flushed = dev_sink.flush();
}

namespace native {
namespace {
struct Kaiser {
  double cutoff;
  double beta;
  double radius;
  double gain;
  double norm;
};

constexpr double kaiser_length_offset     = 8.0;
constexpr double kaiser_length_scale      = 2.285;
constexpr double kaiser_beta_floor        = 21.0;
constexpr double kaiser_beta_ceil         = 50.0;
constexpr double kaiser_beta_steep        = 0.1102;
constexpr double kaiser_beta_steep_offset = 8.7;
constexpr double kaiser_beta_mid          = 0.5842;
constexpr double kaiser_beta_mid_power    = 0.4;
constexpr double kaiser_beta_mid_slope    = 0.07886;
constexpr double kaiser_edge_margin       = 0.45;

double kaiser_beta(double atten) {
  const double over = atten - kaiser_beta_floor;
  if (atten > kaiser_beta_ceil) return kaiser_beta_steep * (atten - kaiser_beta_steep_offset);
  if (atten >= kaiser_beta_floor)
    return kaiser_beta_mid * std::pow(over, kaiser_beta_mid_power) + kaiser_beta_mid_slope * over;
  return 0.0;
}

Kaiser kaiser_shape(const Qtz& qx, double target_rho, double hi, double atten) {
  const double density    = std::min(qx.rho, target_rho);
  const double cutoff     = density * 0.5;
  const double edge       = std::min(hi, kaiser_edge_margin * density);
  const double transition = std::abs(density - 2.0 * edge);
  const double beta       = kaiser_beta(atten);
  const double extent     = qx.span();
  const double radius
    = std::min(extent, (atten - kaiser_length_offset)
                         / (2.0 * kaiser_length_scale * k::tau * transition));
  const double gain = 2.0 * cutoff / qx.rho;
  const double norm = std::cyl_bessel_i(0, beta);
  return {cutoff, beta, radius, gain, norm};
}

double kaiser_weight(const Kaiser& k_shape, double t) {
  const double r = t / k_shape.radius;
  if (std::abs(r) > 1.0) return 0.0;
  const double u      = 2.0 * k_shape.cutoff * t;
  const double sinc   = u == 0.0 ? 1.0 : std::sin(k::pi * u) / (k::pi * u);
  const double window = std::cyl_bessel_i(0, k_shape.beta * std::sqrt(1.0 - r * r)) / k_shape.norm;
  return k_shape.gain * sinc * window;
}

vvec<> kaiser_phase(const Qtz& qx, double target_rho, double hi, double atten) {
  const Kaiser       k_shape = kaiser_shape(qx, target_rho, hi, atten);
  const std::int64_t src_hz  = std::lround(qx.rho * 1000.0);
  const std::int64_t dst_hz  = std::lround(target_rho * 1000.0);
  const std::int64_t np      = dst_hz / std::gcd(src_hz, dst_hz);
  const std::int64_t reach   = std::ceil(k_shape.radius * qx.rho);
  const std::size_t  n_phase = np;
  vvec<>             phase(n_phase);
  const double       np_d = np;
  for (std::int64_t p = 0; p < np; ++p) {
    const double      p_d = p;
    const std::size_t pi  = p;
    for (std::int64_t j = -reach; j <= reach; ++j) {
      const double j_d = j;
      const double t   = (j_d - p_d / np_d) / qx.rho;
      phase[pi].push_back(kaiser_weight(k_shape, t));
    }
  }
  return phase;
}

const vvec<>& kaiser_table(const Qtz& qx, double target_rho, double hi, double atten) {
  static std::mutex                              lock;
  static std::map<std::array<double, 4>, vvec<>> table;
  const std::array<double, 4>                    key{qx.rho, target_rho, hi, atten};
  const std::scoped_lock                         hold(lock);
  const auto [at, fresh] = table.try_emplace(key);
  if (fresh) at->second = kaiser_phase(qx, target_rho, hi, atten);
  return at->second;
}

template <typename Y>
double wave_value(Y raw, int bits, db::Scale s) {
  const std::uint8_t depth = bits;
  const double       raw_d = raw;
  if constexpr (std::integral<Y>) {
    const double w = raw_d / std::ldexp(1.0, bits - 1);
    if (s == db::wave || s == db::lin) return w;
    return db{db{w, db::wave, depth}[s], s, depth}[db::wave];
  }
  else { return db{raw_d, s, depth}[db::wave]; }
}

template <typename S>
std::unique_ptr<Mixer> single_track_mixer(S source) {
  auto        mixer = std::make_unique<Mixer>();
  AudioTrack& trk   = mixer->add_audio(source.n_ch());
  trk.region.emplace_back(std::move(source));
  return mixer;
}
}

template <typename Y>
Resampler<Y>::Resampler(const Signal<Y>* sig, double dst_rho, opt<double> z1)
  : src(sig), target_rho(dst_rho) {
  const Qtz& qx = src->x_axis();
  if (!src->empty() && target_rho != qx.rho
      && (src->scale() == db::wave || src->scale() == db::lin)) {
    const double density = std::min(qx.rho, target_rho);
    const double hi      = std::min(z1.value_or(kaiser_edge_margin * density),
                                    kaiser_edge_margin * density);
    const double bits_d  = src->bit_depth();
    const double atten   = bits_d * k::DbPerBit;
    phase                = &kaiser_table(qx, target_rho, hi, atten);
    np                   = phase->size();
    reach                = phase->front().size() / 2;
    const std::size_t un = np;
    fine                 = Qtz{qx.n * un, qx.rho * np, qx.pos};
  }
}

template <typename Y>
void Resampler<Y>::sample(ms x, std::span<double> dst) const {
  const Qtz&        qx    = src->x_axis();
  const std::size_t nc    = src->n_ch();
  const int         bits  = src->bit_depth();
  const db::Scale   scale = src->scale();

  if (phase) {
    const std::int64_t s     = fine.index(x);
    const std::int64_t p     = (s % np + np) % np;
    const std::int64_t i     = (s - p) / np;
    const std::size_t  pi    = p;
    const vec<>&       w     = (*phase)[pi];
    const std::int64_t last  = qx.n - 1;
    const std::int64_t j0    = std::max(-reach, -i);
    const std::int64_t j1    = std::min(reach, last - i);
    for (std::size_t c = 0; c < nc; ++c) {
      const std::span<const Y> ch    = src->span(c);
      double                   total = 0.0;
      for (std::int64_t j = j0; j <= j1; ++j) {
        const std::size_t idx = i + j;
        const std::size_t wi  = j + reach;
        total += wave_value(ch[idx], bits, scale) * w[wi];
      }
      dst[c] = total;
    }
    return;
  }

  if (target_rho == qx.rho) {
    const std::size_t idx = qx.clamp_index(x);
    for (std::size_t c = 0; c < nc; ++c) dst[c] = wave_value(src->span(c)[idx], bits, scale);
    return;
  }

  const double       last = qx.n - 1;
  const double       u    = std::clamp((x - qx.pos) * qx.rho, 0.0, last);
  const std::size_t  i0   = u;
  const std::size_t  i1   = std::min(i0 + 1, qx.n - 1);
  const double       i0_d = i0;
  const double       t    = u - i0_d;
  for (std::size_t c = 0; c < nc; ++c) {
    const std::span<const Y> ch = src->span(c);
    const double             a  = wave_value(ch[i0], bits, scale);
    const double             b  = wave_value(ch[i1], bits, scale);
    dst[c]                      = (1.0 - t) * a + t * b;
  }
}

template struct Resampler<std::int32_t>;
template struct Resampler<double>;

AudioRegion::AudioRegion(Pcm source) : clip(std::move(source)), in_use(false) {}
AudioRegion::AudioRegion(Pcm source, ms timeline)
  : clip(std::move(source)), pos(timeline), in_use(true) {}
AudioRegion::AudioRegion(Signal<> source) : clip(std::move(source)), in_use(false) {}
AudioRegion::AudioRegion(Signal<> source, ms timeline)
  : clip(std::move(source)), pos(timeline), in_use(true) {}

double AudioRegion::native_x0() const {
  if (const auto* pcm = std::get_if<Pcm>(&clip)) return pcm->x0();
  return std::get<Signal<>>(clip).x0();
}

double AudioRegion::native_x1() const {
  if (const auto* pcm = std::get_if<Pcm>(&clip)) return pcm->x1();
  return std::get<Signal<>>(clip).x1();
}

std::size_t AudioRegion::nc() const {
  if (const auto* pcm = std::get_if<Pcm>(&clip)) return pcm->n_ch();
  return std::get<Signal<>>(clip).n_ch();
}

double AudioRegion::x0() const { return in_use ? double(pos) : native_x0(); }
double AudioRegion::x1() const { return x0() + (native_x1() - native_x0()); }

void AudioRegion::load(double rho) {
  buffer.assign(nc(), 0.0);
  if (const auto* pcm = std::get_if<Pcm>(&clip))
    reader = Resampler<std::int32_t>{pcm, rho, z1};
  else
    reader = Resampler<double>{&std::get<Signal<>>(clip), rho, z1};
}

void AudioRegion::render_add(const Qtz& qx, synth::BusGrid dst) {
  if (qx.n == 0 || dst.empty()) return;
  const double reg_x0 = x0();
  const double reg_x1 = x1();
  if (qx.hi() <= reg_x0 || qx.lo() >= reg_x1) return;

  const double      clip_x0 = native_x0();
  const double      clip_x1 = native_x1();
  const std::size_t nc_src  = nc();
  if (nc_src == 0) return;

  for (std::size_t i = 0; i < qx.n; ++i) {
    const double t = qx[i];
    if (t < reg_x0 || t >= reg_x1) continue;
    const ms local_x{clip_x0 + (t - reg_x0)};
    if (double(local_x) >= clip_x1) continue;

    if (const auto* pcm_r = std::get_if<Resampler<std::int32_t>>(&reader))
      pcm_r->sample(local_x, buffer);
    else if (const auto* sig_r = std::get_if<Resampler<double>>(&reader))
      sig_r->sample(local_x, buffer);
    else
      continue;

    for (std::size_t c = 0; c < dst.size(); ++c) {
      const double s = buffer[c < nc_src ? c : (nc_src - 1)];
      dst[c][i] += s;
    }
  }
}

void AudioTrack::load(double rho, std::size_t n) {
  for (AudioRegion& reg : region) {
    reg.load(rho);
    nc = std::max(nc, reg.nc());
  }
  buffer.allocate(nc, n);
  fader.load(rho, nc);
}

void Automation::sort() { std::ranges::stable_sort(midi, {}, &synth::midi::Event::x); }

void InstrumentTrack::load(double rho, std::size_t n) {
  std::size_t n_step = midi ? midi_buf.size() : 0;
  for (Automation& each : clip) {
    each.sort();
    n_step += each.midi.size();
  }

  inp_storage.resize(n_inp_bus);
  inp_bus.resize(n_inp_bus);
  for (std::size_t b = 0; b < n_inp_bus; ++b) inp_storage[b].allocate(nc, n);

  const std::size_t n_out = 1 + n_aux_bus;
  out_storage.resize(n_out);
  out_bus.resize(n_out);
  for (std::size_t b = 0; b < n_out; ++b) out_storage[b].allocate(nc, n);

  mix_storage.allocate(nc, n);
  fader.load(rho, nc);
  step_buf.reserve(n_step);

  instrument.load(rho, n, nc);
}

void InstrumentTrack::collect_steps(const Qtz& qx, ms clock, bool x0_bound) {
  step_buf.clear();
  const double x0  = qx.lo();
  const double x1  = qx.hi();
  const double buf = double(qx.n) / qx.rho;
  const double t0  = double(clock) - buf;

  for (const Automation& mc : clip) {
    const double off = double(mc.pos);
    for (const synth::midi::Event& ev : mc.midi) {
      const double x_midi = off + double(ev.x);
      if (x0_bound && x_midi < x0) {
        if (!synth::midi::note_on(ev.msg) && !synth::midi::note_off(ev.msg))
          step_buf.push_back({0u, ev.msg});
        continue;
      }

      if (x_midi < x0) continue;
      if (x_midi >= x1) break;
      step_buf.push_back({synth::frame_offset(x_midi - x0, qx.rho, qx.n), ev.msg});
    }
  }

  while (midi) {
    const std::size_t n = midi.poll(midi_buf);
    if (n == 0) break;
    for (std::size_t i = 0; i < n; ++i) {
      const double dt = std::clamp(double(midi_buf[i].x) - t0, 0.0, buf);
      step_buf.push_back({synth::frame_offset(dt, qx.rho, qx.n), midi_buf[i].msg});
    }
    if (n < midi_buf.size()) break;
  }

  std::ranges::stable_sort(step_buf, {}, &synth::Step::frame);
}

AudioTrack& Mixer::add_audio(std::size_t nc) {
  audio_track.emplace_back();
  audio_track.back().nc = nc;
  return audio_track.back();
}

InstrumentTrack& Mixer::add_instrument(std::size_t nc) {
  instr_track.push_back(std::make_unique<InstrumentTrack>());
  instr_track.back()->nc = nc;
  return *instr_track.back();
}

std::size_t Mixer::nc() const {
  std::size_t nc = 1;
  for (const AudioTrack& t : audio_track) nc = std::max(nc, t.nc);
  for (const std::unique_ptr<InstrumentTrack>& t : instr_track) nc = std::max(nc, t->nc);
  return nc;
}

bool Mixer::tail_active() const {
  for (const std::unique_ptr<InstrumentTrack>& t : instr_track)
    if (t->instrument.active()) return true;
  return false;
}

void Mixer::load(double rho, std::size_t n) {
  fader_buf.assign(n, 1.0);

  for (const AudioTrack& pos : audio_track) {
    if (pos.synth_track_i && *pos.synth_track_i < instr_track.size()) {
      InstrumentTrack& target = *instr_track[*pos.synth_track_i];
      target.n_inp_bus        = std::max(target.n_inp_bus, pos.input_i + 1);
    }
  }

  bool   bound = false;
  double lo    = 0.0;
  double hi    = 0.0;
  open         = false;

  for (AudioTrack& a : audio_track) {
    a.load(rho, n);
    for (const AudioRegion& reg : a.region) expand_span(bound, lo, hi, reg.x0(), reg.x1());
  }

  for (std::unique_ptr<InstrumentTrack>& i : instr_track) {
    i->load(rho, n);
    if (i->midi) open = true;
    for (const Automation& aut : i->clip) {
      if (aut.midi.empty()) continue;
      const double c0 = double(aut.pos) + double(aut.midi.front().x);
      const double c1 = double(aut.pos) + double(aut.midi.back().x);
      expand_span(bound, lo, hi, bound ? c0 : std::min(0.0, c0), c1);
    }
  }

  span_x0 = bound ? lo : 0.0;
  span_x1 = bound ? hi : 0.0;
}

void Mixer::drop_all() {
  for (std::unique_ptr<InstrumentTrack>& i : instr_track) i->instrument.drop_all();
}

void Mixer::silence(double rho) {
  for (std::unique_ptr<InstrumentTrack>& i : instr_track) i->instrument.silence(rho);
}

void Mixer::render_slice(const Qtz& qx, const synth::Transport& transport, ms clock, bool x0_bound,
                         synth::BusGrid master_bus) {
  if (qx.n == 0 || master_bus.empty()) return;
  if (qx.n > fader_buf.size()) fader_buf.resize(qx.n, 1.0);
  bool solo = false;
  for (const AudioTrack& a : audio_track)
    if (a.fader.solo) solo = true;
  for (const std::unique_ptr<InstrumentTrack>& i : instr_track)
    if (i->fader.solo) solo = true;
  for (std::unique_ptr<InstrumentTrack>& i : instr_track)
    slice_bus_list(i->inp_storage, i->inp_bus, qx.n, true);

  synth::Ch ramp{fader_buf.data(), qx.n};
  for (AudioTrack& a : audio_track) {
    const synth::BusGrid bus = a.buffer.slice(qx.n, true);
    if (!a.fader.audible(solo)) {
      a.fader.step_muted(qx.n);
      continue;
    }

    for (AudioRegion& aud : a.region) aud.render_add(qx, bus);
    if (a.mono) synth::fold_mono(bus, qx.n);
    a.fader.fade_pan(bus, ramp);
    if (a.synth_track_i && *a.synth_track_i < instr_track.size()) {
      InstrumentTrack& dst_inst = *instr_track[*a.synth_track_i];
      if (a.input_i < dst_inst.inp_bus.size())
        synth::add_scaled_bus(bus, dst_inst.inp_bus[a.input_i], qx.n, 1.0);
    }

    if (a.master) synth::add_scaled_bus(bus, master_bus, qx.n, 1.0);
  }

  for (std::unique_ptr<InstrumentTrack>& ptr : instr_track) {
    InstrumentTrack& instr = *ptr;
    instr.collect_steps(qx, clock, x0_bound);
    slice_bus_list(instr.out_storage, instr.out_bus, qx.n, true);
    instr.instrument.render(qx, transport, instr.step_buf, instr.inp_bus, instr.out_bus);

    if (!instr.fader.audible(solo)) {
      instr.fader.step_muted(qx.n);
      continue;
    }

    const synth::BusGrid mix_bus = instr.mix_storage.slice(qx.n, true);
    for (const synth::BusGrid& stem : instr.out_bus)
      synth::add_scaled_bus(stem, mix_bus, qx.n, 1.0);
    if (instr.mono) synth::fold_mono(mix_bus, qx.n);
    instr.fader.fade_pan(mix_bus, ramp);
    synth::add_scaled_bus(mix_bus, master_bus, qx.n, 1.0);
  }
}

Session::~Session() { close(); }

exp<void> Session::open(opt<Sink> desired) {
  exp<Sink> resolved = resolve_sink(std::move(desired));
  if (!resolved) return std::unexpected(resolved.error());
  nc             = resolved->nc;
  ch_gain_target = std::make_unique<std::atomic<double>[]>(nc);
  rt_lag_ch.resize(nc);
  rt_slice_view.resize(nc);
  rt_peak.assign(nc, 0.0f);
  tele_peak.assign(nc, 0.0f);
  const double m_g = master_gain_target.load(std::memory_order_acquire);
  for (std::size_t c = 0; c < nc; ++c) {
    ch_gain_target[c].store(1.0, std::memory_order_relaxed);
    rt_lag_ch[c] = synth::mod::Lag{5.0, 5.0};
    rt_lag_ch[c].load(resolved->rho, m_g);
  }

  return device.open(&Session::rt_entry, this, std::move(*resolved));
}

void Session::close() {
  device.close();
  drain();
  Cmd cmd{};
  while (cmd_queue.pop(cmd)) delete cmd.mixer;
  delete rt_mixer;
  rt_mixer = nullptr;
  notify_state(false);
}

void Session::drain() noexcept {
  Mixer* old = nullptr;
  while (retire_queue.pop(old)) delete old;
}

void Session::push_cmd(Cmd cmd) {
  drain();
  while (!cmd_queue.push(cmd)) {
    drain();
    std::this_thread::yield();
  }
  device.wake();
}

void Session::push_meter(double x, std::uint64_t ns, bool play, bool adv,
                         std::span<const float> peak) noexcept {
  seqlock.fetch_add(1, std::memory_order_acq_rel);
  tele_x       = x;
  tele_nano    = ns;
  tele_play    = play;
  tele_advance = adv;
  std::copy_n(peak.data(), std::min(peak.size(), tele_peak.size()), tele_peak.data());
  seqlock.fetch_add(1, std::memory_order_release);
}

void Session::notify_state(bool active) noexcept {
  play_flag.store(active, std::memory_order_release);
  state_seq.fetch_add(1, std::memory_order_acq_rel);
  state_seq.notify_all();
}

void Session::init(std::unique_ptr<Mixer> mixer, opt<ms> x, bool auto_stop) {
  if (!mixer) return;
  const Sink&       sp = device.sink();
  const std::size_t n
    = std::max<std::size_t>(1, std::size_t(std::lround(double(sp.buffer) * sp.rho)));
  mixer->load(sp.rho, n);
  const double x0 = x ? double(*x) : mixer->x0();
  notify_state(true);
  device.request_flush();
  push_cmd({.verb = Cmd::init, .mixer = mixer.release(), .a = x0, .autostop = auto_stop});
}
// clang-format off
void Session::play_pcm(Pcm source, opt<ms> x)                           { init(single_track_mixer(std::move(source)), x, true);    }
void Session::play_wave(Signal<> source, opt<ms> x)                     { init(single_track_mixer(std::move(source)), x, true);    }
void Session::play()                                                    { notify_state(true);     push_cmd({.verb = Cmd::play});   }
void Session::resume()                                                  { notify_state(true);     push_cmd({.verb = Cmd::resume}); }
void Session::stop()                                                    { device.request_flush(); push_cmd({.verb = Cmd::stop});   }
void Session::seek(ms x)                                                { device.request_flush(); push_cmd({.verb = Cmd::seek, .a = double(x)}); }
void Session::pause()                                                   { push_cmd({.verb = Cmd::pause});  }
void Session::toggle()                                                  { push_cmd({.verb = Cmd::toggle}); }
void Session::set_audio_track_mute(std::size_t i, bool mute)            { push_cmd({.verb = Cmd::audio_mute, .idx = i, .flag = mute}); }
void Session::set_audio_track_solo(std::size_t i, bool solo)            { push_cmd({.verb = Cmd::audio_solo, .idx = i, .flag = solo}); }
void Session::set_instrument_track_mute(std::size_t i, bool mute)       { push_cmd({.verb = Cmd::inst_mute,  .idx = i, .flag = mute}); }
void Session::set_instrument_track_solo(std::size_t i, bool solo)       { push_cmd({.verb = Cmd::inst_solo,  .idx = i, .flag = solo}); }
void Session::bpm(double bpm)                                           { push_cmd({.verb = Cmd::bpm,        .a = bpm});               }
void Session::set_audio_track_gain(std::size_t i, double gain)          { push_cmd({.verb = Cmd::audio_gain, .a = std::max(0.0, gain), .idx = i}); }
void Session::set_instrument_track_gain(std::size_t i, double gain)     { push_cmd({.verb = Cmd::instr_gain, .a = std::max(0.0, gain), .idx = i}); }
void Session::loop(bool loop, ms x0, ms x1)                             { push_cmd({.verb = Cmd::loop_range, .a = double(x0), .b = double(x1), .flag = loop}); }
void Session::set_master_gain(double lin_gain)                 noexcept { master_gain_target           .store(std::max(0.0, lin_gain), std::memory_order_release); }
void Session::set_channel_gain(std::size_t c, double lin_gain) noexcept { if (c < nc) ch_gain_target[c].store(std::max(0.0, lin_gain), std::memory_order_release); }
void Session::set_master_mono(bool mono)                       noexcept { master_mono_flag             .store(mono,                    std::memory_order_release); }
// clang-format on

void Session::wait() const noexcept {
  while (play_flag.load(std::memory_order_acquire)) {
    const std::uint32_t observed = state_seq.load(std::memory_order_acquire);
    if (!play_flag.load(std::memory_order_acquire)) break;
    state_seq.wait(observed, std::memory_order_acquire);
  }
}

Meter Session::meter() const noexcept {
  Meter snap{};
  snap.peak.resize(nc, 0.0f);
  while (true) {
    const std::uint64_t s0 = seqlock.load(std::memory_order_acquire);
    if ((s0 & 1u) != 0) continue;
    snap.x       = tele_x;
    snap.nano    = tele_nano;
    snap.play    = tele_play;
    snap.advance = tele_advance;
    std::copy_n(tele_peak.data(), nc, snap.peak.data());
    const std::uint64_t s1 = seqlock.load(std::memory_order_acquire);
    if (s0 == s1) break;
  }

  if (snap.advance && snap.nano > 0) {
    const std::uint64_t x_nano = nano();
    if (x_nano > snap.nano) snap.x += double(x_nano - snap.nano) * 1e-6;
  }

  return snap;
}

void Session::drain_commands(double rho) {
  Cmd cmd{};
  while (cmd_queue.pop(cmd)) {
    switch (cmd.verb) {
    case Cmd::init:
      if (rt_mixer) (void)retire_queue.push(rt_mixer);
      rt_mixer     = cmd.mixer;
      rt_x_origin  = cmd.a;
      rt_x_pos     = 0;
      rt_auto_stop = cmd.autostop;
      rt_bpm       = rt_mixer ? rt_mixer->bpm : 120.0;
      rt_play      = (rt_mixer != nullptr);
      rt_start     = true;
      notify_state(rt_play);
      break;
    case Cmd::play:
    case Cmd::resume:
      if (rt_mixer) {
        rt_play = true;
        notify_state(true);
      }
      break;
    case Cmd::pause:
      rt_play = false;
      push_meter(tele_x, tele_nano, tele_play, false, tele_peak);
      break;
    case Cmd::toggle:
      if (rt_mixer) {
        rt_play = !rt_play;
        push_meter(tele_x, nano(), tele_play, rt_play, tele_peak);
      }
      break;
    case Cmd::stop:
      rt_play = false;
      if (rt_mixer) rt_mixer->silence(rho);
      std::ranges::fill(rt_peak, 0.0f);
      push_meter(0.0, 0, false, false, rt_peak);
      notify_state(false);
      break;
    case Cmd::seek:
      rt_x_origin = cmd.a;
      rt_x_pos    = 0;
      rt_start    = true;
      if (rt_mixer) rt_mixer->silence(rho);
      break;
    case Cmd::loop_range:
      rt_loop    = cmd.flag && (cmd.b > cmd.a);
      rt_loop_x0 = ms{cmd.a};
      rt_loop_x1 = ms{cmd.b};
      break;
    case Cmd::bpm:
      if (cmd.a > 0.0) rt_bpm = cmd.a;
      break;
    case Cmd::audio_gain:
      if (rt_mixer && cmd.idx < rt_mixer->audio_track.size())
        rt_mixer->audio_track[cmd.idx].fader.gain = cmd.a;
      break;
    case Cmd::audio_mute:
      if (rt_mixer && cmd.idx < rt_mixer->audio_track.size())
        rt_mixer->audio_track[cmd.idx].fader.mute = cmd.flag;
      break;
    case Cmd::audio_solo:
      if (rt_mixer && cmd.idx < rt_mixer->audio_track.size())
        rt_mixer->audio_track[cmd.idx].fader.solo = cmd.flag;
      break;
    case Cmd::instr_gain:
      if (rt_mixer && cmd.idx < rt_mixer->instr_track.size())
        rt_mixer->instr_track[cmd.idx]->fader.gain = cmd.a;
      break;
    case Cmd::inst_mute:
      if (rt_mixer && cmd.idx < rt_mixer->instr_track.size())
        rt_mixer->instr_track[cmd.idx]->fader.mute = cmd.flag;
      break;
    case Cmd::inst_solo:
      if (rt_mixer && cmd.idx < rt_mixer->instr_track.size())
        rt_mixer->instr_track[cmd.idx]->fader.solo = cmd.flag;
      break;
    }
  }
}

bool Session::rt_render(std::size_t n, double rho, double delay, synth::BusGrid master_bus) {
  drain_commands(rho);
  if (!rt_play || !rt_mixer || n == 0 || master_bus.empty()) return false;

  const ms               time = monotonic();
  const synth::Transport transport{rt_bpm, true, rt_loop, rt_loop_x0, rt_loop_x1};
  const std::size_t      bus_nc = master_bus.size();
  std::size_t            done   = 0;
  while (done < n) {
    const double x_cur   = rt_x_origin + double(rt_x_pos) / rho;
    std::size_t  n_slice = n - done;

    if (rt_loop && double(rt_loop_x1) > double(rt_loop_x0) && x_cur < double(rt_loop_x1)) {
      const double      rem   = double(rt_loop_x1) - x_cur;
      const std::size_t n_rem = std::size_t(std::llround(rem * rho));
      if (n_rem > 0 && n_rem <= n_slice) n_slice = n_rem;
    }

    for (std::size_t c = 0; c < bus_nc; ++c)
      rt_slice_view[c] = master_bus[c].subspan(done, n_slice);
    const synth::BusGrid sub_master{rt_slice_view.data(), bus_nc};
    const Qtz            qx{n_slice, rho, x_cur};

    rt_mixer->render_slice(qx, transport, time, rt_start, sub_master);
    rt_start = false;
    rt_x_pos += n_slice;
    done += n_slice;

    const double next_x = rt_x_origin + double(rt_x_pos) / rho;
    if (rt_loop && double(rt_loop_x1) > double(rt_loop_x0) && next_x >= double(rt_loop_x1)) {
      rt_mixer->drop_all();
      rt_x_origin = double(rt_loop_x0);
      rt_x_pos    = 0;
      rt_start    = true;
    }
  }

  if (master_mono_flag.load(std::memory_order_acquire) && bus_nc > 1)
    synth::fold_mono(master_bus, n);

  const double m_gain = master_gain_target.load(std::memory_order_acquire);
  for (std::size_t c = 0; c < bus_nc; ++c) {
    const double target = m_gain * ch_gain_target[c].load(std::memory_order_acquire);
    double       top    = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      const double g = rt_lag_ch[c].step(target);
      master_bus[c][i] *= g;
      top = std::max(top, std::abs(master_bus[c][i]));
    }
    rt_peak[c] = float(top);
  }

  const double        end_x = rt_x_origin + double(rt_x_pos) / rho;
  const double        pos_x = std::max(rt_mixer->x0(), end_x - delay);
  const std::uint64_t ts    = nano();
  if (rt_auto_stop && !rt_loop && !rt_mixer->bound() && end_x >= rt_mixer->x1()
      && !rt_mixer->tail_active()) {
    rt_play = false;
    push_meter(pos_x, ts, false, false, rt_peak);
    notify_state(false);
    return true;
  }

  push_meter(pos_x, ts, true, true, rt_peak);
  return true;
}

Signal<> bounce(Mixer& mixer, const Qtz& qx, int bit_depth, std::size_t n) {
  const std::size_t nc = mixer.nc();
  if (qx.n == 0 || !(qx.rho > 0.0)) return Signal<>{qx, bit_depth, db::wave, nc};

  mixer.load(qx.rho, n);

  vvec<double>           plane(nc, vec<double>(qx.n, 0.0));
  vec<synth::Ch>         master_ch(nc);
  const synth::Transport transport{mixer.bpm, true, false, ms{0.0}, ms{0.0}};

  for (std::size_t pos = 0; pos < qx.n; pos += n) {
    const Qtz sub_qx{std::min(n, qx.n - pos), qx.rho, qx[pos]};
    for (std::size_t c = 0; c < nc; ++c) master_ch[c] = synth::Ch{plane[c].data() + pos, sub_qx.n};
    const synth::BusGrid master_bus{master_ch.data(), master_ch.size()};
    mixer.render_slice(sub_qx, transport, ms{sub_qx.hi()}, pos == 0, master_bus);
  }

  return Signal<>{std::move(plane), qx, bit_depth, db::wave};
}

Session& session() {
  static Session instance;
  return instance;
}
}

}
