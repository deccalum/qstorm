#include "synth/synth_engine.h"

#include <algorithm>
#include <cmath>

#include "algorithm/sim_random.h"

namespace qstorm::synth {
namespace {
bool voice_idle(const Voice& v) { return !v.active(); }
bool voice_released(const Voice& v) { return !v.held; }

opt<std::size_t> find_voice(VoiceC pool, std::size_t& pool_i, bool (*match)(const Voice&)) {
  const std::size_t n = pool.size();
  for (std::size_t step = 0; step < n; ++step) {
    const std::size_t idx = (pool_i + step) % n;
    if (match(pool[idx])) {
      pool_i = (idx + 1) % n;
      return idx;
    }
  }
  return std::nullopt;
}

void step_voice_mod(Voice& v, std::size_t n, Ch vca, double bend_range, double rho) {
  for (std::size_t s = 0; s < n; ++s) v.glide.step(v.pitch);
  for (mod::Adsr& e : v.adsr)
    for (std::size_t s = 0; s < n; ++s) e.step();
  for (mod::LFO& l : v.lfo)
    for (std::size_t s = 0; s < n; ++s) l.step();
  for (mod::Drift& d : v.drift)
    for (std::size_t s = 0; s < n; ++s) d.step();

  v.amp.step_buffer(vca);
  v.update_pitch(bend_range);
  v.router.step(rho);
}

template <typename R>
void add_gen_buffers(R& gens, Ch part, Ch mix) {
  const std::size_t n = mix.size();
  for (auto& g : gens) {
    g.step_buffer(part);
    for (std::size_t i = 0; i < n; ++i) mix[i] += part[i];
  }
}

void add_panned_mono(ChC src, BusGrid dst, std::size_t pos, double p) {
  const std::array<double, 2> lr     = balance(p);
  const std::size_t           dst_nc = dst.size();
  const std::size_t           n      = src.size();
  for (std::size_t c = 0; c < dst_nc; ++c) {
    const double p_gain = pan(c, dst_nc, lr);
    Ch           ch_dst = dst[c];
    for (std::size_t i = 0; i < n; ++i) ch_dst[pos + i] += p_gain * src[i];
  }
}
}

void Voice::load(double rho, std::uint64_t slot_seed) {
  for (Wave<>& w : wave) w.load(rho);
  for (std::size_t i = 0; i < noise.size(); ++i) {
    if (slot_seed != 0) noise[i].reseed(algorithm::rng::mix_seed(slot_seed, i + 1));
    noise[i].load(rho);
  }
  for (Filter<>& f : filter) f.load(rho);

  amp.load(rho);
  for (mod::Adsr& e : adsr) e.load(rho);
  for (mod::LFO& l : lfo) l.load(rho);
  for (std::size_t i = 0; i < drift.size(); ++i) {
    if (slot_seed != 0) drift[i].reseed(algorithm::rng::mix_seed(slot_seed, 0x9E37u + i));
    drift[i].load(rho);
  }
  glide.load(rho, pitch);

  if (!pitch_wired && keytrack != 0.0 && !wave.empty()) {
    for (Wave<>& w : wave) router.assign_tuned(note_oct, w, w.fc(), keytrack, mod::oct);
    pitch_wired = true;
  }
  router.reset(rho);

  held    = false;
  sustain = false;
}

void Voice::update_pitch(double bend_range) {
  const double bend_semi = (ch_bend + key.bend) * bend_range;
  note_oct               = (glide.value() + bend_semi - 69.0) / 12.0;
}

void Voice::note_on(std::uint8_t g, std::uint8_t c, std::uint8_t k, double base_p,
                    double bend_range, const midi::Channel& channel, bool legato) {
  const bool in_use = active();
  group             = g;
  ch                = c;
  note              = k;
  key               = channel.key[k];
  cc                = channel.cc;
  ch_press          = channel.pressure;
  ch_bend           = channel.bend;
  pitch             = base_p;
  held              = true;
  sustain           = false;

  if (!legato || !in_use) {
    glide.snap(base_p);
    for (Wave<>& w : wave) w.reset();
    for (Filter<>& f : filter) f.reset();
    amp.gate_on();
    for (mod::Adsr& e : adsr) e.gate_on();
    for (mod::LFO& l : lfo)
      if (l.retrigger) l.reset();
  }

  update_pitch(bend_range);
}

void Voice::note_off(bool off) {
  if (!held) return;
  held = false;
  if (off) {
    sustain = true;
    return;
  }
  release();
}

void Voice::release() {
  held    = false;
  sustain = false;
  amp.gate_off();
  for (mod::Adsr& e : adsr) e.gate_off();
}

void Voice::silence(double rho) {
  held    = false;
  sustain = false;
  amp.reset();
  for (mod::Adsr& e : adsr) e.reset();
  for (mod::LFO& l : lfo) l.reset();
  for (mod::Drift& d : drift) d.reset();
  for (Filter<>& f : filter) f.reset();
  router.reset(rho);
}

namespace {
Alloc steal_next(VoiceC pool, std::size_t& pool_i) {
  const std::size_t slot = pool_i % pool.size();
  pool_i                 = (slot + 1) % pool.size();
  return {slot, false};
}
}

Alloc poly(VoiceC pool, std::size_t& pool_i, std::uint8_t, std::uint8_t, std::uint8_t) {
  if (pool.empty()) return {0, false};
  if (const opt<std::size_t> slot = find_voice(pool, pool_i, voice_idle)) return {*slot, false};
  if (const opt<std::size_t> slot = find_voice(pool, pool_i, voice_released)) return {*slot, false};
  return steal_next(pool, pool_i);
}

Alloc round_robin(VoiceC pool, std::size_t& pool_i, std::uint8_t, std::uint8_t, std::uint8_t) {
  if (pool.empty()) return {0, false};
  if (const opt<std::size_t> slot = find_voice(pool, pool_i, voice_idle)) return {*slot, false};
  return steal_next(pool, pool_i);
}

Alloc mono_legato(VoiceC pool, std::size_t&, std::uint8_t, std::uint8_t, std::uint8_t) {
  if (pool.empty()) return {0, false};
  return {0, pool[0].active()};
}

Alloc note_slot(VoiceC pool, std::size_t&, std::uint8_t group, std::uint8_t ch, std::uint8_t note) {
  if (pool.empty()) return {0, false};
  const std::size_t idx = (std::size_t(group & 0x0Fu) << 11) | (std::size_t(ch & 0x0Fu) << 7)
                        | std::size_t(note & 0x7Fu);
  return {idx < pool.size() ? idx : (idx % pool.size()), false};
}

void Engine::resize_pool(std::size_t polyphony) {
  n_pool   = polyphony;
  mem_pool = polyphony > 0 ? std::make_unique<Voice[]>(polyphony) : nullptr;
}

void Engine::resize_scratch(std::size_t n, bool clear) {
  for (vec<>* buf : {&mix_buf, &part_buf, &vca_buf, &flt_buf, &accum_buf})
    if (clear)
      buf->assign(n, 0.0);
    else
      buf->resize(n);
}

void Engine::load(double rho, std::size_t n) {
  resize_scratch(n, true);

  group  = {};
  pool_i = 0;

  for (std::size_t i = 0; i < n_pool; ++i) {
    const std::uint64_t salt = n_pool > 1 ? (i + 1) : 0;
    mem_pool[i].load(rho, salt);
  }
}

bool Engine::active() const {
  for (std::size_t i = 0; i < n_pool; ++i)
    if (mem_pool[i].active()) return true;
  return false;
}

void Engine::drop_all() {
  for (std::size_t i = 0; i < n_pool; ++i)
    if (mem_pool[i].active()) mem_pool[i].release();
}

void Engine::silence(double rho) {
  for (std::size_t i = 0; i < n_pool; ++i) mem_pool[i].silence(rho);
}

void Engine::dispatch(const midi::Msg& msg, double rho) {
  midi::msg(group, msg, ms{0.0});
  const std::uint8_t   g  = midi::group(msg);
  const std::uint8_t   c  = midi::ch(msg);
  const midi::Channel& gc = group[g][c];

  if (midi::note_on(msg)) {
    if (n_pool == 0) return;
    const std::uint8_t k = midi::note(msg);
    const double       p = gc.key[k].pitch79 > 0.0 ? gc.key[k].pitch79 : double(k);
    const Alloc        a = allocate(pool(), pool_i, g, c, k);
    mem_pool[a.slot].note_on(g, c, k, p, bend_range, gc, a.legato);
    return;
  }

  if (midi::note_off(msg)) {
    const std::uint8_t k   = midi::note(msg);
    const bool         off = gc.cc[midi::cc::Sustain] >= 0.5;
    for (Voice& v : pool()) {
      if (v.held && v.matches(g, c, k)) {
        v.key.keyoff = gc.key[k].keyoff;
        v.note_off(off);
      }
    }
    return;
  }

  const std::uint8_t cmd = midi::voice_cmd(msg);
  if (cmd == midi::cmd::PitchBend) {
    for (Voice& v : pool())
      if (v.active() && v.matches(g, c)) v.ch_bend = gc.bend;
    return;
  }

  if (cmd == midi::cmd::ChannelPressure) {
    for (Voice& v : pool())
      if (v.active() && v.matches(g, c)) v.ch_press = gc.pressure;
    return;
  }

  if (cmd == midi::cmd::PolyPressure) {
    const std::uint8_t k = midi::note(msg);
    for (Voice& v : pool())
      if (v.active() && v.matches(g, c, k)) v.key.pressure = gc.key[k].pressure;
    return;
  }

  if (midi::is_midi2_voice(msg)
      && (cmd == midi::cmd::PerNotePitchBend || cmd == midi::cmd::PerNoteMgmt)) {
    const std::uint8_t k = midi::note(msg);
    for (Voice& v : pool()) {
      if (v.active() && v.matches(g, c, k)) {
        v.key.bend     = gc.key[k].bend;
        v.key.pressure = gc.key[k].pressure;
      }
    }
    return;
  }

  if (const opt<std::uint8_t> cc = midi::cc_number(msg)) {
    for (Voice& v : pool())
      if (v.active() && v.matches(g, c)) v.cc[*cc] = gc.cc[*cc];
    if (*cc == midi::cc::Sustain && gc.cc[*cc] < 0.5) {
      for (Voice& v : pool())
        if (v.sustain && v.matches(g, c)) v.release();
    }
    else if (*cc == midi::cc::AllNotesOff) {
      for (Voice& v : pool())
        if (v.active() && v.matches(g, c)) v.release();
    }
    else if (*cc == midi::cc::AllSoundOff) {
      for (Voice& v : pool())
        if (v.matches(g, c)) v.silence(rho);
    }
  }
}

void Engine::render_slice(std::size_t pos, std::size_t n, double rho, BusGridC input_bus,
                          BusGridC strip_bus) {
  if (strip_bus.empty()) return;
  const std::size_t ctrl_step = std::max<std::size_t>(1, std::size_t(std::llround(0.25 * rho)));
  for (Voice& v : pool()) {
    if (!v.active()) continue;
    const BusGrid dst_strip = v.strip_i < strip_bus.size() ? strip_bus[v.strip_i] : strip_bus[0];
    if (dst_strip.empty()) continue;

    for (std::size_t s0 = 0; s0 < n; s0 += ctrl_step) {
      const std::size_t chunk = std::min(ctrl_step, n - s0);
      Ch                vca{vca_buf.data(), chunk};
      Ch                mix{mix_buf.data(), chunk};
      Ch                part{part_buf.data(), chunk};
      Ch                flt{flt_buf.data(), chunk};
      Ch                accum{accum_buf.data(), chunk};
      step_voice_mod(v, chunk, vca, bend_range, rho);
      std::fill_n(mix.data(), chunk, 0.0);
      add_gen_buffers(v.wave, part, mix);
      add_gen_buffers(v.noise, part, mix);

      if (v.input_i && *v.input_i < input_bus.size() && !input_bus[*v.input_i].empty()) {
        const ChC         ext_ch = input_bus[*v.input_i][0];
        const std::size_t off    = pos + s0;
        if (off < ext_ch.size()) {
          const std::size_t avail = std::min(chunk, ext_ch.size() - off);
          for (std::size_t i = 0; i < avail; ++i) mix[i] += v.ext_gain * ext_ch[off + i];
        }
      }

      step_filter_chain(v.filter, v.flt_mix, mix, flt, accum);
      const double vel_scale = std::lerp(1.0, v.key.velocity, std::clamp(v.veltrack, 0.0, 1.0));
      const double amp_scale = v.gain * vel_scale;
      for (std::size_t i = 0; i < chunk; ++i) mix[i] *= amp_scale * vca[i];
      add_panned_mono(mix, dst_strip, pos + s0, v.pan);
    }
  }
}

void Engine::render(std::size_t n, double rho, StepC step, BusGridC input_bus, BusGridC strip_bus) {
  if (n == 0) return;
  if (n > mix_buf.size()) resize_scratch(n, false);

  std::size_t x_pos = 0;
  std::size_t i     = 0;
  while (i < step.size()) {
    const std::size_t x_step = std::min<std::size_t>(step[i].frame, n);
    if (x_step > x_pos) {
      render_slice(x_pos, x_step - x_pos, rho, input_bus, strip_bus);
      x_pos = x_step;
    }

    while (i < step.size() && std::min<std::size_t>(step[i].frame, n) == x_pos) {
      dispatch(step[i].msg, rho);
      ++i;
    }
  }

  if (x_pos < n) render_slice(x_pos, n - x_pos, rho, input_bus, strip_bus);
}

void Instrument::load(double rho, std::size_t n, std::size_t nc) {
  this->n = n;
  console.load(rho, this->n, nc);
  engine.load(rho, this->n);
}

void Instrument::silence(double rho) {
  engine.silence(rho);
  console.reset();
}

void Instrument::render(const Qtz& qx, const Transport&, StepC step, BusGridC input_bus,
                        BusGridC output_bus) {
  if (qx.n == 0 || output_bus.empty() || output_bus[0].empty()) return;
  if (qx.n > n) {
    n = qx.n;
    console.load(qx.rho, n, output_bus[0].size());
  }
  const BusGridC s_bus = console.buffer_begin(qx.n);
  console.route_input(qx.n, input_bus, output_bus);
  engine.render(qx.n, qx.rho, step, input_bus, s_bus);
  console.buffer_mix(qx.n, output_bus);
}

Signal<> render(Instrument& inst, const Qtz& sample, std::span<const midi::Event> ev,
                std::size_t nc, int bits, std::size_t n) {
  inst.load(sample.rho, n, nc);
  vec<midi::Event> v_midi(ev.begin(), ev.end());
  std::ranges::stable_sort(v_midi, {}, &midi::Event::x);
  vvec      grid(nc, vec(sample.n, 0.0));
  vec<Ch>   master(nc);
  vec<Step> buf;
  buf.reserve(ev.size());
  const Transport transport{120.0, true, false, ms{0.0}, ms{0.0}};
  std::size_t     x_midi = 0;
  while (x_midi < v_midi.size() && double(v_midi[x_midi].x) < sample.lo()) {
    buf.push_back({0u, v_midi[x_midi].msg});
    ++x_midi;
  }

  for (std::size_t pos = 0; pos < sample.n; pos += n) {
    const Qtz    qx{std::min(n, sample.n - pos), sample.rho, sample[pos]};
    const double x0 = qx.lo();
    const double x1 = qx.hi();

    while (x_midi < v_midi.size() && double(v_midi[x_midi].x) < x1) {
      double dt = v_midi[x_midi].x - x0;
      buf.push_back({frame_offset(dt, sample.rho, qx.n), v_midi[x_midi].msg});
      ++x_midi;
    }

    for (std::size_t c = 0; c < nc; ++c) master[c] = Ch{grid[c].data() + pos, qx.n};
    const BusGrid                bus{master.data(), master.size()};
    const std::array<BusGrid, 1> grid_arr{bus};
    inst.render(qx, transport, buf, {}, grid_arr);
    buf.clear();
  }

  return Signal{std::move(grid), sample, bits, db::wave};
}

}
