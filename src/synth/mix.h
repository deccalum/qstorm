#pragma once

#include <algorithm>
#include <cstddef>
#include <span>

#include "algorithm/axis_quantizer.h"
#include "algorithm/dsp_spectrum.h"
#include "algorithm/exec_threads.h"
#include "synth/source.h"

namespace qstorm::synth {
template <Source S>
struct Mix {
  vec<S> voice;
  size_t nc     = 1;
  double origin = 0.0;
  double limit  = 0.0;
  vec<>  buf;

  double x0() const { return origin; }
  bool   done(ms x) const { return x >= limit; }

  void prepare(double target_rho) {
    for (S& each : voice) each.prepare(target_rho);
    buf.assign(nc, 0.0);
  }

  void amplitude_pos(ms x, std::span<double> dst) {
    std::ranges::fill(dst, 0.0);
    for (S& each : voice) {
      if (x < each.x0() || each.done(x)) continue;
      buf.resize(each.nc);
      each.amplitude_pos(x, buf);
      for (size_t c = 0; c < dst.size(); ++c) dst[c] += buf[c < buf.size() ? c : 0];
    }
  }
};

template <Source S>
Spectrum<> render(S& source, const Qtz& sample, int bits, const Qtz& qz) {
  Spectrum<> wave{sample, bits, db::wave, qz, source.nc};
  if (sample.n == 0) return wave;
  source.prepare(sample.rho);
  vec<> frame(source.nc);
  for (size_t i = 0; i < sample.n; ++i) {
    source.amplitude_pos(ms{sample[i]}, frame);
    for (size_t c = 0; c < source.nc; ++c) wave.span(c)[i] = frame[c];
  }
  return wave;
}

template <Source S>
void render_voice_range(size_t i0, size_t i1, vec<S>& voice, const Qtz& sample, int bits,
                        const Qtz& qz, vec<Spectrum<>>& part) {
  for (size_t v = i0; v < i1; ++v) part[v] = render(voice[v], sample, bits, qz);
}

template <Source S>
Spectrum<> render(Mix<S>& mix, const Qtz& sample, int bits, const Qtz& qz) {
  if (mix.voice.empty() || sample.n == 0) return Spectrum<>{sample, bits, db::wave, qz, mix.nc};
  vec<Spectrum<>> part(mix.voice.size());
  algorithm::in_parallel(mix.voice.size(), mix.voice.size() * sample.n, render_voice_range<S>,
                         mix.voice, sample, bits, qz, part);
  return algorithm::sum_spectrum(part, sample, bits, qz);
}
}
