#pragma once

#include <span>

#include "algorithm/dsp_envelope.h"
#include "synth/synth_engine.h"

namespace qstorm::synth {
struct BandVoice {
  algorithm::ADSR<ms, db>      amp;
  opt<algorithm::ADSR<ms, hz>> z;
  Noise<>                      noise;
  vec<Filter<>>                filter;
  opt<>                        centroid;
  opt<>                        spread;
  double                       drift_tau   = 0.0;
  double                       drift_sigma = 0.0;
};

struct Preset {
  vec<BandVoice> band;
  Allocate       allocate = note_slot;
  double         headroom = 0.25;
};

double voice_noise_power(Noise<>& noise, std::span<Filter<>> chain, double rho, double rel_tol = 1e-5);
void   apply_voice(Voice& v, const BandVoice& spec, double rho);
double apply_preset(Engine& engine, const Preset& preset, double rho);
}
