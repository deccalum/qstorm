#include "synth/synth_mix.h"

namespace qstorm::synth {
namespace {
BusGrid route_output_bus(BusGridC output_bus, std::size_t output_i) {
  return output_i < output_bus.size() ? output_bus[output_i] : output_bus[0];
}

void step_inserts(vec<Filter<>>& primary, vvec<Filter<>>& extra, BusGrid bus, std::size_t n, Ch flt,
                  Ch accum) {
  step_filter_chain(primary, 0.0, bus[0].first(n), flt, accum);
  const std::size_t nk = primary.size();
  for (std::size_t c = 1; c < bus.size(); ++c) {
    vec<Filter<>>& chain = extra[c - 1];
    for (std::size_t k = 0; k < nk; ++k) {
      chain[k].sync_coeff(primary[k]);
      chain[k].parallel = primary[k].parallel;
    }

    step_filter_chain(chain, 0.0, bus[c].first(n), flt, accum);
  }
}

void route_sends(std::span<const Send> sends, BusGrid src, BusGridC group_bus, std::size_t n,
                 bool pre_fader, std::size_t min_bus_i) {
  for (const Send& snd : sends)
    if (snd.pre_fader == pre_fader && snd.bus_i >= min_bus_i && snd.bus_i < group_bus.size())
      add_scaled_bus(src, group_bus[snd.bus_i], n, snd.gain);
}

bool any_solo(std::span<const Strip> channels) {
  for (const Strip& ch : channels)
    if (ch.fader.solo) return true;
  return false;
}
}

void step_filter_chain(std::span<Filter<>> chain, double blend, Ch signal, Ch flt, Ch accum) {
  const std::size_t n = signal.size();
  if (chain.size() == 2 && !chain[0].parallel && !chain[1].parallel && blend > 0.0) {
    const double b = std::clamp(blend, 0.0, 1.0);
    std::copy_n(signal.data(), n, flt.data());
    chain[0].step_buffer(signal);
    for (std::size_t i = 0; i < n; ++i) flt[i] = (1.0 - b) * signal[i] + b * flt[i];
    chain[1].step_buffer(flt.first(n));
    for (std::size_t i = 0; i < n; ++i) signal[i] = b * signal[i] + flt[i];
    return;
  }

  std::size_t k = 0;
  while (k < chain.size()) {
    if (!chain[k].parallel) {
      chain[k].step_buffer(signal);
      ++k;
      continue;
    }

    std::fill_n(accum.data(), n, 0.0);
    while (k < chain.size() && chain[k].parallel) {
      std::copy_n(signal.data(), n, flt.data());
      chain[k].step_buffer(flt.first(n));
      for (std::size_t i = 0; i < n; ++i) accum[i] += flt[i];
      ++k;
    }

    std::copy_n(accum.data(), n, signal.data());
  }
}

void Fader::load(double rho, std::size_t nc) {
  lag = mod::Lag{tau, tau};
  lag.load(rho, gain);
  peak.assign(nc, 0.0);
}

void Fader::reset() {
  lag.snap(gain);
  std::ranges::fill(peak, 0.0);
}

void Fader::step_muted(std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) lag.step(gain);
  std::ranges::fill(peak, 0.0);
}

void Fader::fade_pan(BusGrid grid, Ch ramp) {
  const std::size_t n = ramp.size();
  for (std::size_t i = 0; i < n; ++i) ramp[i] = lag.step(gain);

  const std::array<double, 2> lr = balance(pan);
  for (std::size_t c = 0; c < grid.size(); ++c) {
    const double p_gain = synth::pan(c, grid.size(), lr);
    double       top    = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      grid[c][i] *= ramp[i] * p_gain;
      top = std::max(top, std::abs(grid[c][i]));
    }
    if (c < peak.size()) peak[c] = top;
  }
}

void Strip::load(double rho, std::size_t n, std::size_t nc) {
  buffer.allocate(nc, n);
  fader.load(rho, nc);

  for (Filter<>& flt : insert) flt.load(rho);
  const std::size_t n_extra = nc > 1 ? (nc - 1) : 0;
  extra_insert.assign(n_extra, insert);
}

void Strip::reset() {
  fader.reset();
  for (Filter<>& flt : insert) flt.reset();
  for (vec<Filter<>>& row : extra_insert)
    for (Filter<>& flt : row) flt.reset();
}

void Console::load(double rho, std::size_t n, std::size_t nc) {
  if (strip.empty()) strip.resize(1);

  for (Strip& each : strip) each.load(rho, n, nc);
  for (Strip& each : bus) each.load(rho, n, nc);

  strip_bus.resize(strip.size());
  group_bus.resize(bus.size());
  fader_buf.assign(n, 1.0);
  flt_buf.assign(n, 0.0);
  accum_buf.assign(n, 0.0);
}

void Console::reset() {
  for (Strip& each : strip) each.reset();
  for (Strip& each : bus) each.reset();
}

BusGridC Console::buffer_begin(std::size_t n) {
  for (std::size_t i = 0; i < strip.size(); ++i) strip_bus[i] = strip[i].buffer.slice(n, true);
  for (std::size_t i = 0; i < bus.size(); ++i) group_bus[i] = bus[i].buffer.slice(n, true);
  return strip_bus;
}

void Console::route_input(std::size_t n, BusGridC input_bus, BusGridC output_bus) {
  for (const Passthrough& pt : passthrough) {
    if (pt.input_i >= input_bus.size()) continue;
    const BusGrid src = input_bus[pt.input_i];
    if (pt.dst == dest::strip && pt.target_i < strip_bus.size())
      add_scaled_bus(src, strip_bus[pt.target_i], n, pt.gain);
    else if (pt.dst == dest::bus && pt.target_i < group_bus.size())
      add_scaled_bus(src, group_bus[pt.target_i], n, pt.gain);
    else if (pt.dst == dest::output)
      add_scaled_bus(src, route_output_bus(output_bus, pt.target_i), n, pt.gain);
  }
}

void Console::mix_strip(Strip& ch, BusGrid grid, std::size_t n, std::size_t min_bus_i, bool audible,
                        bool to_output, BusGridC output_bus) {
  if (!audible) {
    ch.fader.step_muted(n);
    return;
  }

  Ch ramp{fader_buf.data(), n};
  Ch flt{flt_buf.data(), n};
  Ch accum{accum_buf.data(), n};

  step_inserts(ch.insert, ch.extra_insert, grid, n, flt, accum);
  if (ch.mono) fold_mono(grid, n);
  route_sends(ch.send, grid, group_bus, n, true, min_bus_i);
  ch.fader.fade_pan(grid, ramp);
  route_sends(ch.send, grid, group_bus, n, false, min_bus_i);

  if (ch.bus_i && *ch.bus_i >= min_bus_i && *ch.bus_i < group_bus.size())
    add_scaled_bus(grid, group_bus[*ch.bus_i], n, 1.0);
  else if (to_output)
    add_scaled_bus(grid, route_output_bus(output_bus, ch.output_i), n, 1.0);
}

void Console::buffer_mix(std::size_t n, BusGridC output_bus) {
  const bool strip_solo = any_solo(strip);
  const bool bus_solo   = any_solo(bus);

  for (std::size_t s = 0; s < strip.size(); ++s) {
    const bool audible = strip[s].fader.audible(strip_solo);
    mix_strip(strip[s], strip_bus[s], n, 0, audible, !bus_solo, output_bus);
  }

  for (std::size_t b = 0; b < bus.size(); ++b) {
    const bool audible   = !bus[b].fader.mute;
    const bool to_output = !bus_solo || bus[b].fader.solo;
    mix_strip(bus[b], group_bus[b], n, b + 1, audible, to_output, output_bus);
  }
}
}
