#include "commands.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <print>
#include <span>
#include <string>
#include <vector>

#include "algorithm/axis_quantizer.h"
#include "algorithm/dsp_decode.h"
#include "algorithm/dsp_spectrum.h"
#include "algorithm/dsp_stft.h"
#include "algorithm/math_constant.h"
#include "algorithm/plot_waveform.h"
#include "algorithm/sim_matrix.h"
#include "atom/atom_constant.h"
#include "atom/atom_extractor.h"
#include "io/bridge.h"
#include "io/database.h"
#include "io/interpret_file.h"
#include "io/player.h"
#include "synth/mix.h"
#include "synth/noise_generator.h"
#include "synth/voice.h"

namespace qstorm::cli {
using Stft = algorithm::stft::Stft;
using mtrx = matrix::Matrix;

namespace {
struct CachedWave {
  int64_t                           atom_id = -1;
  std::string                       shape;
  std::shared_ptr<const Spectrum<>> wave;
};

std::mutex wave_lock;
CachedWave wave_cache;

void drop_cached_wave(int64_t atom_id) {
  const std::scoped_lock hold(wave_lock);
  if (wave_cache.atom_id == atom_id) wave_cache = {};
}
}

// ********************************************************
// *** [ LIBRARY ] ****************************************
// ********************************************************

namespace library {
void ingest_source(const char* directory) {
  const std::filesystem::path folder(directory);
  const std::string           origin = folder.parent_path().filename().string();
  const std::string           domain = folder.filename().string();
  vec<std::filesystem::path>  file(std::filesystem::directory_iterator(folder), {});
  std::ranges::sort(file);
  for (const std::filesystem::path& each : file) {
    if (!io::audio(each)) continue;
    const std::string stem = each.stem().string();
    const int64_t     id   = std::stoll(stem.substr(0, stem.find(env::described)));

    const std::expected<io::Probe, int> probed = io::probe(each);
    if (!probed) {
      std::fprintf(stderr, "%s: %s exit %d\n", each.c_str(),
                   env::require(env::var::ffprobe).c_str(), probed.error());
      return;
    }
    const std::expected<Pcm, int> transcoded = io::transcode(each, *probed);
    if (!transcoded) {
      std::fprintf(stderr, "%s: %s exit %d\n", each.c_str(), env::require(env::var::ffmpeg).c_str(),
                   transcoded.error());
      return;
    }
    const vec<std::byte> audio  = io::flac_encode(*transcoded, env::ingest_bit).value();
    const Spectrum<>     signal = transcoded->as<double>();
    const double         z1     = algorithm::signal_edge(signal);

    table::write_audio(id, domain, origin, *probed, env::ingest_bit, z1, stem, audio);
    decode_source(id);
    std::println(io::output, "{} -> {} bytes flac, {} ch @ {} kHz", id, audio.size(), probed->ch,
                 probed->hz);
  }
}

void decode_source(int64_t source_id) {
  const table::source source        = table::find<table::source>(source_id);
  const std::string   sample_file   = io::path(source_id, ".sample");
  const std::string   log_mono_file = io::path(source_id, ".log_mono");
  const std::string   lin_mono_file = io::path(source_id, ".lin_mono");
  const std::string   waveform_file = io::path(source_id, ".waveform");

  std::generator<Spectrum<>> sam_chunk
    = io::sample_chunk(*source.audio, source.bit_depth, *source.z1);
  std::generator<Spectrum<>> log_chunk
    = io::log_mono_chunk(*source.audio, source.bit_depth, *source.z1);
  std::generator<Spectrum<>> lin_chunk
    = io::lin_mono_chunk(*source.audio, source.bit_depth, *source.z1);
  std::generator<vec<Level>> lvl_chunk = io::level_chunk(*source.audio, source.bit_depth);

  io::write_cache<Spectrum<>>(sample_file, sam_chunk);
  io::write_cache<Spectrum<>>(log_mono_file, log_chunk);
  io::write_cache<Spectrum<>>(lin_mono_file, lin_chunk);
  io::write_cache<vec<Level>>(waveform_file, lvl_chunk);

  table::write_decoded(source_id, sample_file, log_mono_file, lin_mono_file, waveform_file);
}
}

// ********************************************************
// *** [ EXTRACT ] ****************************************
// ********************************************************

namespace extract {
void root_atom(int64_t source_id, int64_t dna_id) {
  const table::decoded dcode  = table::find<table::decoded>(source_id);
  const table::dna     dna    = table::find<table::dna>(dna_id);
  const table::source  source = table::find<table::source>(source_id);

  const Spectrum<>      window = *dcode.log_mono;
  const vec<atom::Atom> atom   = atom::extract_root_atom(window, dna.factor);
  const Pcm             pcm    = io::flac_decode(*source.audio, 0.0, dcode.sample.qz);

  vvec<std::byte> audio;
  vec<Stft>       root_stft;
  vec<Stft>       root_common;
  for (const atom::Atom& each : atom) {
    const atom::ADSR&    adsr   = std::get<atom::ADSR>(each.component.front());
    const vec<std::byte> part   = io::span_flac(pcm, adsr.x0, adsr.x1, source.bit_depth);
    const Spectrum<>     signal = io::flac_decode(part, adsr.x0, dcode.sample.qz).as<double>();
    audio.push_back(part);
    root_stft.push_back(algorithm::stft::octave_stft(signal));
    root_common.push_back(algorithm::stft::common_frame(root_stft.back()));
  }

  table::write_root_extraction(dcode, dna, window, atom, audio, root_stft, root_common);
}

// TODO: test with different ARDs, Weights - let it be insertable in studio
void atomize(int64_t root_id, int64_t index, int64_t ard_id, int ch) {
  using namespace qstorm::matrix;
  const table::root r    = table::latest<table::root>(root_id, index);
  const table::stft stft = table::find<table::stft>(r.extraction, r.index, r.revision);
  const table::ard  ard  = table::find<table::ard>(ard_id);

  const Stft& cmn        = *stft.common;
  const mtrx  V          = power_matrix(cmn.band);
  auto [W, H]            = init_factorization(V, ard.factor);
  const vec        R_wht = band_row_weight(cmn.band);
  const Relevance  rel   = non_neg_matrix_factorization(V, W, H, ard.factor, R_wht, {}, {});
  const vec        resid = band_residual(cmn.band, rel.residual);
  const atom::Atom atom  = atom::matrix::extract_component_atom(cmn.band, W, H, rel);
  table::write_atomization(r, ard, ch, rel, resid, atom);
}

void group_component(int64_t atom_id) {
  using namespace qstorm::matrix;
  const table::atomization    a     = table::find<table::atomization>(atom_id);
  const vec<table::component> live  = table::select_live_component(atom_id);
  const auto [spectrum, activation] = table::split_spectrum_activation(live);

  const vvec pair_cos  = cos_matrix(spectrum);
  const vvec pair_corr = corr_matrix(activation);
  vvec       density;

  for (const table::component& each : live) density.push_back(each.density);
  const vvec<bool>  pair_rel     = shift_related(activation);
  const vec<size_t> spectrum_set = complete_linkage(pair_cos, overlap_related(density));
  const vec<size_t> event_set    = complete_linkage(pair_corr, pair_rel);
  table::write_group(a, live, pair_cos, pair_corr, pair_rel, spectrum_set, event_set);
}

void link_component_density(const char* domain, const char* source, const char* atomization) {
  const table::linking          scope  = table::link_scope(domain, source, atomization);
  const vec<table::atomization> window = table::select_link_window(scope);

  vec<std::pair<int64_t, int64_t>> member;
  vec<Qtz>                         axis;
  vvec<>                           density;

  for (const table::atomization& each_a : window)
    for (const table::component& each : table::select_live_component(each_a.id)) {
      member.emplace_back(each_a.id, each.index);
      axis.push_back(each.octave);
      density.push_back(each.density);
    }

  const Qtz         oct      = algorithm::octave_union(axis);
  const vvec        oct_den  = algorithm::octave_resample(axis, density, oct);
  const vvec        pair_cos = matrix::cos_matrix(oct_den);
  const vvec<bool>  pair_rel = matrix::overlap_related(oct_den);
  const vec<size_t> link_set = matrix::complete_linkage(pair_cos, pair_rel);
  table::write_link(scope, member, link_set);
}

void subtract_reconstruction(int64_t atom_id) {
  const table::atomization    a     = table::find<table::atomization>(atom_id);
  const table::stft           stft  = table::find<table::stft>(a.extraction, a.index, a.revision);
  const vec<table::component> comp  = table::select<table::component>(atom_id);
  const Stft&                 cmn   = *stft.common;
  const auto [spectrum, activation] = table::split_spectrum_activation(comp);

  const Stft layer = matrix::residual_layer(cmn, spectrum, activation);
  table::write_residual(a, layer);
}

void extract_band(int64_t atom_id, int64_t ard_id) {
  const table::atomization    a     = table::find<table::atomization>(atom_id);
  const table::root           root  = table::find<table::root>(a.extraction, a.index, a.revision);
  const table::decoded        dcode = table::follow<table::decoded>(root);
  const table::ard            ard   = table::find<table::ard>(ard_id);
  const vec<table::component> live  = table::select_live_component(atom_id);

  vec<Qtz>        sample_axis;
  vec<atom::Atom> extracted;
  sample_axis.reserve(live.size());
  extracted.reserve(live.size());
  for (const table::component& each : live) {
    const double     offset = each.offset.value_or(root.offset);
    const Spectrum<> signal
      = io::flac_decode(*each.audio, offset, dcode.sample.qz).as<double>().as(ch::mono);
    const Stft cmn = algorithm::stft::common_frame(algorithm::stft::octave_stft(signal));
    sample_axis.push_back(cmn.sample);
    extracted.push_back(atom::spectral::extract_band(cmn));
  }

  table::write_band(a, live, ard, sample_axis, extracted);
  drop_cached_wave(atom_id);
}

void extract_filter(int64_t atom_id) {
  const table::atomization    a    = table::find<table::atomization>(atom_id);
  const table::stft           stft = table::find<table::stft>(a.extraction, a.index, a.revision);
  const vec<table::component> live = table::select_live_component(atom_id);
  const vec<table::component_band> R_band = table::select_component_band(atom_id);

  const Stft&    cmn   = *stft.common;
  const vec<Qtz> broad = algorithm::band_bin_axis(cmn.band);

  vec<int64_t>                     comp_idx;
  vec<opt<int64_t>>                band_idx;
  vec<opt<atom::Spectral::Band>>   band;
  vec<algorithm::filter::PoleZero> filter;
  for (const table::component& each : live) {
    comp_idx.push_back(each.index);
    band_idx.push_back(std::nullopt);
    band.push_back(std::nullopt);
    filter.push_back(atom::noise::extract_component_filter(broad, cmn.sample, each.spectrum));

    for (const table::component_band& each_band : R_band) {
      if (each_band.component != each.index) continue;
      const vec<Qtz> qz = algorithm::stft::axis_octave_bin(each_band.sample);
      comp_idx.push_back(each.index);
      band_idx.push_back(each_band.band_index);
      band.push_back(each_band.band);
      filter.push_back(
        atom::noise::extract_component_filter(qz, each_band.sample, each_band.spectrum));
    }
  }

  table::write_filter(a, comp_idx, band_idx, band, filter);
  drop_cached_wave(atom_id);
}

void extract_adsr(int64_t atom_id) {
  const table::atomization    a    = table::find<table::atomization>(atom_id);
  const table::stft           stft = table::find<table::stft>(a.extraction, a.index, a.revision);
  const vec<table::component> live = table::select_live_component(atom_id);
  const vec<table::component_band> R_band = table::select_component_band(atom_id);

  const Stft& cmn                   = *stft.common;
  const auto [spectrum, activation] = table::split_spectrum_activation(live);
  const double variance             = algorithm::stft::band_level_variance(cmn);

  vec<int64_t>             comp_idx;
  vec<opt<int64_t>>        band_idx;
  vec<atom::ADSR::Contour> contour;
  for (size_t i = 0; i < live.size(); ++i) {
    const Spectrum<> spc = atom::matrix::activation_envelope(cmn.band, spectrum[i], activation[i]);
    const double     energy = live[i].adsr ? live[i].adsr->energy : 0.0;
    comp_idx.push_back(live[i].index);
    band_idx.push_back(std::nullopt);
    contour.push_back(atom::movement::extract_adsr(spc, variance, energy));
  }

  for (const table::component_band& each_band : R_band) {
    const atom::Raw raw{each_band.activation, each_band.qx};
    comp_idx.push_back(each_band.component);
    band_idx.push_back(each_band.band_index);
    contour.push_back(
      atom::movement::extract_adsr(raw, variance, each_band.energy, each_band.band));
  }

  table::write_adsr(a, comp_idx, band_idx, variance, contour);
  drop_cached_wave(atom_id);
}

void reconstruct(int64_t atom_id, int64_t ard_id) {
  extract_band(atom_id, ard_id);
  extract_filter(atom_id);
  extract_adsr(atom_id);
}
}

// ********************************************************
// *** [ PLAY ] *******************************************
// ********************************************************

namespace play {
namespace {
vec<algorithm::Quadratic<ms, db>::Cross> level_curve(const atom::ADSR::Contour& contour) {
  vec<algorithm::Quadratic<ms, db>::Cross> curve;
  curve.reserve(contour.stage.size());
  for (const atom::ADSR::Stage& each : contour.stage) curve.push_back(each.level);
  return curve;
}

const table::component_adsr* matching_adsr(std::span<const table::component_adsr> table_row,
                                           int64_t comp_idx, opt<int64_t> band_idx) {
  for (const table::component_adsr& each : table_row)
    if (each.component == comp_idx && each.band_index == band_idx) return &each;
  return nullptr;
}

const table::component_filter* matching_filter(std::span<const table::component_filter> table_row,
                                               int64_t comp_idx, opt<int64_t> band_idx) {
  for (const table::component_filter& each : table_row)
    if (each.component == comp_idx && each.band_index == band_idx) return &each;
  return nullptr;
}

bool has_band_adsr(std::span<const table::component_band> band_row,
                   std::span<const table::component_adsr> adsr_row, int64_t comp_idx) {
  for (const table::component_band& each : band_row)
    if (each.component == comp_idx && matching_adsr(adsr_row, comp_idx, each.band_index))
      return true;
  return false;
}
}

synth::Mix<synth::Voice> batch_mix(int64_t atom_id, const char* shape) {
  const bool                  use_band = std::string_view(shape) == "band";
  const table::atomization    a        = table::find<table::atomization>(atom_id);
  const table::stft           stft = table::find<table::stft>(a.extraction, a.index, a.revision);
  const vec<table::component> live = table::select_live_component(atom_id);
  const vec<table::component_adsr>   R_adsr = table::select_component_adsr(atom_id);
  const vec<table::component_band>   R_band = table::select_component_band(atom_id);
  const vec<table::component_filter> R_flt  = use_band ? vec<table::component_filter>{}
                                                       : table::select_component_filter(atom_id);

  const Stft&              cmn      = *stft.common;
  const vec<Qtz>           broad_qz = algorithm::band_bin_axis(cmn.band);
  synth::Mix<synth::Voice> mix;
  mix.origin = cmn.sample.pos;
  mix.limit  = cmn.sample.pos + cmn.sample.span();

  auto add_voice
    = [&](const vec<Qtz>& qz, double rho, std::span<const double> spectrum, bool peak_norm,
          const atom::ADSR::Contour& contour, int64_t comp_idx, opt<int64_t> band_idx) {
    if (contour.stage.empty()) return;

    synth::Voice voice;
    if (use_band) {
      voice.generator.variant.shape = synth::noise::spectral_from_power(qz, spectrum);
    }
    else {
      const table::component_filter* flt_row = matching_filter(R_flt, comp_idx, band_idx);
      if (!flt_row && band_idx) flt_row = matching_filter(R_flt, comp_idx, std::nullopt);
      voice.generator.variant.shape = flt_row ? table::filter_from_row(*flt_row)
                                              : algorithm::filter::PoleZero{};
    }
    const uint64_t band_salt = band_idx ? static_cast<uint64_t>(*band_idx + 1) : 0ull;
    voice.generator.seed = algorithm::rng::mix_seed(static_cast<uint64_t>(comp_idx + 1), band_salt);
    voice.curve          = level_curve(contour);
    voice.origin         = contour.bound.x0;
    voice.limit          = contour.bound.x1;
    voice.gain           = algorithm::stft::parseval_scale(qz, rho, spectrum, peak_norm);
    mix.voice.push_back(std::move(voice));
  };

  for (const table::component& comp : live) {
    if (has_band_adsr(R_band, R_adsr, comp.index)) {
      for (const table::component_band& b : R_band) {
        if (b.component != comp.index) continue;
        const table::component_adsr* adsr_row = matching_adsr(R_adsr, comp.index, b.band_index);
        if (!adsr_row) continue;
        const vec<Qtz> qz = algorithm::stft::axis_octave_bin(b.sample);
        add_voice(qz, b.sample.rho, b.spectrum, false, table::adsr_from_row(*adsr_row), comp.index,
                  b.band_index);
      }
    }
    else {
      const table::component_adsr* adsr_row = matching_adsr(R_adsr, comp.index, std::nullopt);
      if (!adsr_row) continue;
      add_voice(broad_qz, cmn.sample.rho, comp.spectrum, true, table::adsr_from_row(*adsr_row),
                comp.index, std::nullopt);
    }
  }
  return mix;
}

Spectrum<> batch_wave(int64_t atom_id, const char* shape) {
  const table::atomization a     = table::find<table::atomization>(atom_id);
  const table::root        root  = table::find<table::root>(a.extraction, a.index, a.revision);
  const table::source      src   = table::follow<table::source>(root);
  const table::decoded     dcode = table::follow<table::decoded>(root);
  const table::stft        stft  = table::find<table::stft>(a.extraction, a.index, a.revision);
  const Stft&              cmn   = *stft.common;

  synth::Mix<synth::Voice> mix = batch_mix(atom_id, shape);
  return synth::render(mix, cmn.sample, src.bit_depth, dcode.sample.qz);
}

static std::shared_ptr<const Spectrum<>> cached_batch_wave(int64_t atom_id, const char* shape) {
  {
    const std::scoped_lock hold(wave_lock);
    if (wave_cache.wave && wave_cache.atom_id == atom_id && wave_cache.shape == shape)
      return wave_cache.wave;
  }
  const std::shared_ptr<const Spectrum<>> built
    = std::make_shared<Spectrum<>>(batch_wave(atom_id, shape));
  const std::scoped_lock hold(wave_lock);
  wave_cache = {atom_id, std::string(shape), built};
  return built;
}

void play_batch(int64_t atom_id, const char* shape) {
  synth::Mix<synth::Voice> mix = batch_mix(atom_id, shape);
  io::player::start_playback(std::move(mix));
}

void play_batch_pos(int64_t atom_id, const char* shape, double pos) {
  const std::shared_ptr<const Spectrum<>> mixed = cached_batch_wave(atom_id, shape);
  const double     start = std::clamp<double>(mixed->x0() + pos, mixed->x0(), mixed->x1());
  io::player::Wave wave{(*mixed)[ms{start}, mixed->x1()]};
  io::player::start_playback(std::move(wave));
}

void play_component_set(int64_t atom_id, const char* comp_list) {
  const table::atomization    a     = table::find<table::atomization>(atom_id);
  const table::root           root  = table::find<table::root>(a.extraction, a.index, a.revision);
  const table::stft           stft  = table::find<table::stft>(a.extraction, a.index, a.revision);
  const table::decoded        dcode = table::follow<table::decoded>(root);
  const vec<table::component> comp  = table::select<table::component>(atom_id);
  const vec<int64_t>          idx   = table::comma_number(comp_list);
  const auto [spectrum, activation] = table::split_spectrum_activation(comp);

  vec<size_t> member;
  for (int64_t each : idx)
    member.push_back(std::ranges::find(comp, each, &table::component::index) - comp.begin());

  const Stft&      cmn    = *stft.common;
  const mtrx       V      = matrix::power_matrix(cmn.band);
  const Spectrum<> signal = io::flac_decode(*root.audio, root.offset, dcode.sample.qz).as<double>();
  const vec<Spectrum<>> set_audio = matrix::component_audio(
    signal, *stft.stft, cmn.band.front().x_axis(), spectrum, activation, V, {member});

  io::player::Recording rec{set_audio.front().as<int32_t>()};
  io::player::start_playback(std::move(rec));
}

void play_residual(int64_t atom_id) {
  const table::atomization    a     = table::find<table::atomization>(atom_id);
  const table::root           root  = table::find<table::root>(a.extraction, a.index, a.revision);
  const table::stft           stft  = table::find<table::stft>(a.extraction, a.index, a.revision);
  const table::decoded        dcode = table::follow<table::decoded>(root);
  const vec<table::component> comp  = table::select<table::component>(atom_id);
  const auto [spectrum, activation] = table::split_spectrum_activation(comp);

  const Stft&      cmn    = *stft.common;
  const mtrx       V      = matrix::power_matrix(cmn.band);
  const Spectrum<> signal = io::flac_decode(*root.audio, root.offset, dcode.sample.qz).as<double>();
  const Spectrum<> signal_res = matrix::residual_audio(
    signal, *stft.stft, cmn.band.front().x_axis(), spectrum, activation, V);

  io::player::Recording recording{signal_res.as<int32_t>()};
  io::player::start_playback(std::move(recording));
}

void play_audio(int64_t audio, double offset, double pos) {
  const qr::oid        id{audio};
  const table::source  source = table::audio_source(id);
  const table::decoded dcode  = table::find<table::decoded>(source.id);

  const table::blob<std::span<const std::byte>> flac{id, {}};
  const Pcm pcm = io::flac_decode(*flac, offset, dcode.sample.qz);

  io::player::Recording rec{pcm[ms{offset + pos}, pcm.x1()]};
  io::player::start_playback(std::move(rec));
}
}

// ********************************************************
// *** [ RENDER ] *****************************************
// ********************************************************

namespace render {
static void write_axis(const Qtz& axis) {
  std::fwrite(&axis.n, sizeof axis.n, 1, io::output);
  std::fwrite(&axis.rho, sizeof axis.rho, 1, io::output);
  std::fwrite(&axis.pos, sizeof axis.pos, 1, io::output);
}

static void render_band(const Stft& common) {
  const Qtz      qx         = common.band.front().x_axis();
  const uint64_t band_count = common.band.size();
  write_axis(qx);
  std::fwrite(&band_count, sizeof band_count, 1, io::output);

  for (const Spectrum<>& each : common.band) write_axis(each.z_axis());
  for (const Spectrum<>& each : common.band) {
    const size_t cell = each.size() * each.n_bin();
    vec<float>   level;
    level.reserve(cell);
    for (size_t i = 0; i < each.size(); ++i)
      for (auto [z, y] : each.frame(i)) {
        (void)z;
        level.push_back(static_cast<float>(static_cast<double>(y)));
      }
    std::fwrite(level.data(), sizeof(float), cell, io::output);
  }
}

void render_comp_list(int64_t atom_id, int64_t width) {
  const table::atomization    a     = table::find<table::atomization>(atom_id);
  const table::stft           stft  = table::find<table::stft>(a.extraction, a.index, a.revision);
  const Stft&                 cmn   = *stft.common;
  const Spectrum<>&           b     = cmn.band.front();
  const vec<table::component> comp  = table::select<table::component>(atom_id);
  const uint64_t              col   = width;
  const double                ncomp = comp.size();
  const std::array<double, 4> header{b.x0(), b.x1(), a.floor, ncomp};

  std::fwrite(header.data(), sizeof(double), header.size(), io::output);
  std::fwrite(&col, sizeof(uint64_t), 1, io::output);
  const double absent = std::numeric_limits<double>::quiet_NaN();

  for (const table::component& each : comp) {
    const double peak  = each.spectral ? static_cast<double>(each.spectral->peak.x) : absent;
    const double x0    = each.offset ? static_cast<double>(*each.offset) : absent;
    const double index = static_cast<double>(each.index);

    const std::array<double, 4> key{index, each.lambda, peak, x0};
    std::fwrite(key.data(), sizeof(double), key.size(), io::output);
  }

  const double band_x0 = b.x0();
  const double band_x1 = b.x1();

  for (const table::component& each : comp) {
    const Spectrum activation{each.activation, b.x_axis(), b.bit_depth(), b.scale(), Qtz::unit()};
    const Spectrum lane    = algorithm::sample_peak(activation, 2);
    const Spectrum reduced = algorithm::column_peak(lane, band_x0, band_x1, col, 2);

    const std::span<const double> top = reduced.span(1);
    const vec<float>              peak(top.begin(), top.end());
    std::fwrite(peak.data(), sizeof(float), col, io::output);
  }
}

void render_component_batch(int64_t atom_id, const char* shape) {
  const std::shared_ptr<const Spectrum<>> mixed = play::cached_batch_wave(atom_id, shape);
  const Stft layer = algorithm::stft::common_frame(algorithm::stft::octave_stft(*mixed));
  render_band(layer);
}

void render_waveform(int64_t source_id, double x0, double x1, int64_t width) {
  const table::decoded dcode   = table::find<table::decoded>(source_id);
  const vec<Level>&    level   = *dcode.waveform;
  const Level&         sample  = level.front();
  const double         src_x0  = sample.x0();
  const double         src_x1  = sample.x1();
  const double         view_x0 = std::max(x0, src_x0);
  const double         view_x1 = std::min(x1, src_x1);
  const size_t         col     = static_cast<size_t>(width);
  const Level          view    = algorithm::view_wave(level, view_x0, view_x1, col, 2);
  const double         dx      = sample.x_axis().step();
  const size_t         nx      = sample[ms{view_x0}, ms{view_x1}].size();
  const double         f_p_C   = algorithm::ratio<double>(nx, col);

  const std::array<double, 5> header{src_x0, src_x1, dx, sample.y0(), f_p_C};
  vec<>                       lane_x;
  for (double x : view.x_axis()) lane_x.push_back(x);

  const std::array<uint64_t, 2> shape{view.n_ch() / 2, lane_x.size()};
  std::fwrite(header.data(), sizeof(double), header.size(), io::output);
  std::fwrite(shape.data(), sizeof(uint64_t), shape.size(), io::output);
  std::fwrite(lane_x.data(), sizeof(double), lane_x.size(), io::output);

  for (size_t c = 0; c < view.n_ch(); ++c) {
    const std::span<const float> row = view.span(c);
    std::fwrite(row.data(), sizeof(float), row.size(), io::output);
  }
}

void render_stft(int64_t root_id, int64_t index) {
  const table::root root = table::latest<table::root>(root_id, index);
  const table::stft stft = table::find<table::stft>(root.extraction, root.index, root.revision);
  render_band(*stft.common);
}

void render_residual(int64_t atom_id) {
  const table::residual residual = table::find<table::residual>(atom_id);
  render_band(*residual.layer);
}

void render_component_set(int64_t atom_id, const char* comp_list) {
  const table::atomization    a    = table::find<table::atomization>(atom_id);
  const table::stft           stft = table::find<table::stft>(a.extraction, a.index, a.revision);
  const vec<table::component> comp = table::select<table::component>(atom_id);
  const vec<int64_t>          idx  = table::comma_number(comp_list);
  const Stft&                 cmn  = *stft.common;

  vec<table::component> member;
  for (int64_t each : idx)
    member.push_back(*std::ranges::find(comp, each, &table::component::index));
  const auto [spectrum, activation] = table::split_spectrum_activation(member);

  const Stft layer = matrix::reconstruct_layer(cmn, spectrum, activation);
  render_band(layer);
}
}

// ********************************************************
// *** [ SYNTH ] ******************************************
// ********************************************************

namespace synthesizer { using namespace synth; }

// ********************************************************
// *** [ QUERIES ] ****************************************
// ********************************************************

namespace query {
void read_table(const char* table, const char* parent) { table::read(table, parent); }
void edit_root(int64_t root_id, int64_t index, const char* column, double value) {
  table::root          root   = table::edit_root(root_id, index, column, value);
  const table::source  source = table::follow<table::source>(root);
  const table::decoded dcode  = table::follow<table::decoded>(root);
  const Pcm            pcm    = io::flac_decode(*source.audio, -root.offset, dcode.sample.qz);

  const vec<std::byte> audio  = io::span_flac(pcm, root.adsr.x0, root.adsr.x1, source.bit_depth);
  const Spectrum<>     signal = io::flac_decode(audio, root.offset, dcode.sample.qz).as<double>();
  const Stft           stft   = algorithm::stft::octave_stft(signal);
  const Stft           common = algorithm::stft::common_frame(stft);

  root.audio = table::write_blob(std::span<const std::byte>(audio));
  table::write(root);
  table::write_stft(root, stft, common);
}
void restore_root(int64_t root_id, int64_t index) { table::restore_root(root_id, index); }
void edit_dna(int64_t dna_id, const char* column, const char* value) {
  table::edit_dna(dna_id, column, value);
}
void copy_dna(int64_t dna_id) { std::println(io::output, "{}", table::copy_dna(dna_id)); }
void clear_cache(const char* table, const char* parent) { table::clear_cache(table, parent); }
void clear_root_extraction() {
  const size_t removed = table::clear_root_extraction();
  std::println(io::output, "{} extractions removed", removed);
}
}

}
