#include "cli/commands.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <filesystem>
#include <generator>
#include <limits>
#include <memory>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <utility>

#include "algorithm/axis_quantizer.h"
#include "algorithm/axis_signal.h"
#include "algorithm/axis_spectrum.h"
#include "algorithm/dsp_transform.h"
#include "algorithm/math_scalar.h"
#include "algorithm/sim_matrix.h"
#include "atom/atom_constant.h"
#include "atom/atom_extractor.h"
#include "io/audio_device.h"
#include "io/bridge.h"
#include "io/database.h"
#include "io/interpret_file.h"
#include "io/native_session.h"
#include "io/plot_waveform.h"

namespace qstorm::cli {
using TF      = algorithm::TimeFrequency;
using Shape3D = algorithm::Shape3D;
using mtrx    = matrix::Matrix;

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
    const std::string  stem = each.stem().string();
    const std::int64_t id   = std::stoll(stem.substr(0, stem.find(env::described)));

    const std::expected<io::Probe, int> probed = io::probe(each);
    const int device_bits = io::native::session().in_use() ? io::native::session().sink().bit_depth
                                                           : io::default_sink().value().bit_depth;
    const int bits        = std::clamp(probed->org.bit_depth.value_or(device_bits), 4, 24);
    const std::expected<Pcm, int> transcoded = io::transcode(each, *probed, bits);
    const vec<std::byte>          audio      = io::flac_encode(*transcoded, bits).value();

    table::write_audio(id, domain, origin, *probed, bits, stem, audio);
    decode_source(id);
    std::println(io::output, "{}", id);
  }
}

void decode_source(std::int64_t source_id) {
  const table::source source        = table::find<table::source>(source_id);
  const std::string   sample_file   = io::path(source_id, ".sample");
  const std::string   log_mono_file = io::path(source_id, ".log_mono");
  const std::string   lin_mono_file = io::path(source_id, ".lin_mono");
  const std::string   waveform_file = io::path(source_id, ".waveform");

  std::generator<Signal<>>   sam_chunk = io::sample_chunk(*source.audio, source.bit_depth);
  std::generator<Signal<>>   log_chunk = io::log_mono_chunk(*source.audio, source.bit_depth);
  std::generator<Signal<>>   lin_chunk = io::lin_mono_chunk(*source.audio, source.bit_depth);
  std::generator<vec<Level>> lvl_chunk = io::level_chunk(*source.audio, source.bit_depth);

  io::write_cache<Signal<>>(sample_file, sam_chunk);
  io::write_cache<Signal<>>(log_mono_file, log_chunk);
  io::write_cache<Signal<>>(lin_mono_file, lin_chunk);
  io::write_cache<vec<Level>>(waveform_file, lvl_chunk);

  table::write_decoded(source_id, sample_file, log_mono_file, lin_mono_file, waveform_file);
}
}

// ********************************************************
// *** [ EXTRACT ] ****************************************
// ********************************************************

namespace extract {
void extract_window(std::int64_t source_id, std::int64_t dna_id) {
  const table::decoded dcode  = table::find<table::decoded>(source_id);
  const table::dna     dna    = table::find<table::dna>(dna_id);
  const table::source  source = table::find<table::source>(source_id);

  const Signal            env_win  = *dcode.log_mono;
  const Pcm               pcm_mono = io::flac_decode(*source.audio, 0.0).as(ch::mono);
  const atom::WindowBatch batch    = atom::extract_window(env_win, pcm_mono, dna.factor);

  table::write_window_extraction(dcode, dna, env_win, batch);
}

void atomize(std::int64_t window_id, std::int64_t index, std::int64_t ard_id, int ch) {
  const table::window    w      = table::latest<table::window>(window_id, index);
  const table::transform tf_row = table::find<table::transform>(w.extraction, w.index, w.revision);
  const table::ard       ard    = table::find<table::ard>(ard_id);

  const TF&            tf       = *tf_row.data;
  const matrix::Matrix V        = matrix::floored_power_matrix(tf);
  auto [W, H]                   = init_factorization(V, ard.factor);
  const vec               rw    = algorithm::row_weight(tf);
  double                  ce    = algorithm::effective_cells(tf);
  const matrix::Relevance rel   = non_neg_matrix_factorization(V, W, H, ard.factor, rw, ce);
  const vec               resid = algorithm::band_residual(tf, rel.residual);
  const vec<atom::Atom>   atoms = atom::matrix::extract_atom(tf, W, H, rel);
  table::write_atomization(w, ard, ch, rel, resid, atoms);
}

void group_atom(std::int64_t atom_id) {
  using namespace qstorm::matrix;
  const table::atomization a        = table::find<table::atomization>(atom_id);
  const vec<table::atom>   live     = table::select_live_atom(atom_id);
  const auto [spectrum, activation] = table::split_spectrum_activation(live);

  const vvec pair_cos  = cos_matrix(spectrum);
  const vvec pair_corr = corr_matrix(activation);
  vvec       density;
  for (const table::atom& each : live) density.push_back(each.density);

  const vvec<bool>       pair_rel     = shift_related(activation);
  const vec<std::size_t> spectrum_set = complete_linkage(pair_cos, overlap_related(density));
  const vec<std::size_t> event_set    = complete_linkage(pair_corr, pair_rel);
  table::write_group(a, live, pair_cos, pair_corr, pair_rel, spectrum_set, event_set);
}

void link_atom_density(const char* domain, const char* source, const char* atomization) {
  const table::link             scope  = table::link_scope(domain, source, atomization);
  const vec<table::atomization> window = table::select_link_window(scope);

  vec<std::pair<std::int64_t, std::int64_t>> member;
  vec<Qtz>                                   axis;
  vvec                                       density;

  for (const table::atomization& each_a : window)
    for (const table::atom& each : table::select_live_atom(each_a.id)) {
      member.emplace_back(each_a.id, each.index);
      axis.push_back(each.octave);
      density.push_back(each.density);
    }

  const Qtz  oct      = algorithm::spectral::axis::Octave<double>::combine(axis);
  const vvec oct_den  = algorithm::spectral::axis::Octave<double>::resample(axis, density, oct);
  const vvec pair_cos = matrix::cos_matrix(oct_den);
  const vvec<bool>       pair_rel = matrix::overlap_related(oct_den);
  const vec<std::size_t> link_set = matrix::complete_linkage(pair_cos, pair_rel);
  table::write_link(scope, member, link_set);
}

void subtract_reconstruction(std::int64_t atom_id) {
  const table::atomization a    = table::find<table::atomization>(atom_id);
  const table::transform tf_row = table::find<table::transform>(a.extraction, a.index, a.revision);
  const vec<table::atom> atom   = table::select<table::atom>(atom_id);
  const auto [spectrum, activation] = table::split_spectrum_activation(atom);

  const TF& tf    = *tf_row.data;
  const TF  layer = matrix::residual_tf(tf, spectrum, activation, matrix::power_matrix(tf));
  table::write_residual(a, layer);
}

static void extract_band_with(std::int64_t atom_id, std::int64_t ard_id, double bands_per_octave) {
  const table::atomization a    = table::find<table::atomization>(atom_id);
  const table::transform tf_row = table::find<table::transform>(a.extraction, a.index, a.revision);
  const table::ard       ard    = table::find<table::ard>(ard_id);
  const vec<table::atom> live   = table::select_live_atom(atom_id);
  const algorithm::Transform spec = algorithm::spec_of(*tf_row.data);

  vec<Qtz>                 sample_axis;
  vec<vec<atom::BandAtom>> extracted;
  sample_axis.reserve(live.size());
  extracted.reserve(live.size());
  for (const table::atom& each : live) {
    const double off = each.offset ? *each.offset : ms{0.0};
    const Signal sig = io::flac_decode(*each.audio, off).as<double>();
    const TF     tf  = algorithm::forward(sig, spec);
    sample_axis.push_back(algorithm::sample_axis(tf));
    extracted.push_back(atom::spectral::extract_band(tf, bands_per_octave));
  }

  table::write_band(a, live, ard, sample_axis, extracted);
}

void extract_band(std::int64_t atom_id, std::int64_t ard_id) {
  extract_band_with(atom_id, ard_id, 3.0);
}

void extract_band_octave(std::int64_t atom_id, std::int64_t ard_id, double bands_per_octave) {
  extract_band_with(atom_id, ard_id, bands_per_octave);
}

void extract_filter(std::int64_t atom_id) {
  const table::atomization    a        = table::find<table::atomization>(atom_id);
  const vec<table::atom>      live     = table::select_live_atom(atom_id);
  const vec<table::atom_band> band_row = table::select_atom_band(atom_id);
  (void)live;
  (void)band_row;

  vec<std::int64_t>              atom_idx;
  vec<opt<std::int64_t>>         band_idx;
  vec<opt<atom::Spectral::Band>> band;
  vec<vec<atom::Filter>>         filter_chain;
  table::write_filter(a, atom_idx, band_idx, band, filter_chain);
}

void extract_adsr(std::int64_t atom_id) {
  const table::atomization a    = table::find<table::atomization>(atom_id);
  const table::transform tf_row = table::find<table::transform>(a.extraction, a.index, a.revision);
  const vec<table::atom> live   = table::select_live_atom(atom_id);
  const vec<table::atom_band> band_row = table::select_atom_band(atom_id);

  const double               variance = algorithm::band_level_variance(*tf_row.data);
  const algorithm::Transform spec     = algorithm::spec_of(*tf_row.data);

  vec<std::int64_t>              atom_idx;
  vec<opt<std::int64_t>>         band_idx;
  vec<opt<atom::Spectral::Band>> band;
  vec<atom::ADSR>                contour;
  vec<k::pt<>>                   drift_ou;
  for (const table::atom& each : live) {
    const double  energy = each.adsr ? each.adsr->energy : 0.0;
    const double  off    = each.offset ? *each.offset : ms{0.0};
    const Signal  sig    = io::flac_decode(*each.audio, off).as<double>();
    const TF      tf     = algorithm::forward(sig, spec);
    const Shape3D sp     = algorithm::power_shape(tf);
    auto [adsr, ou]      = atom::movement::extract_moving_adsr(sp, energy);

    atom_idx.push_back(each.index);
    band_idx.push_back(std::nullopt);
    band.push_back(std::nullopt);
    contour.push_back(std::move(adsr));
    drift_ou.push_back(ou);
  }

  for (const table::atom_band& each_band : band_row) {
    const atom::Raw raw{each_band.activation, each_band.qx};
    auto [adsr, ou] = atom::movement::extract_moving_adsr(raw, {}, each_band.energy);
    atom_idx.push_back(each_band.atom);
    band_idx.push_back(each_band.band_index);
    band.push_back(each_band.band);
    contour.push_back(std::move(adsr));
    drift_ou.push_back(ou);
  }

  table::write_adsr(a, atom_idx, band_idx, band, variance, contour, drift_ou);
}

void reconstruct(std::int64_t atom_id, std::int64_t ard_id) {
  extract_band(atom_id, ard_id);
  extract_filter(atom_id);
  extract_adsr(atom_id);
}

void reconstruct_octave(std::int64_t atom_id, std::int64_t ard_id, double bands_per_octave) {
  extract_band_octave(atom_id, ard_id, bands_per_octave);
  extract_filter(atom_id);
  extract_adsr(atom_id);
}
}

// ********************************************************
// *** [ PLAY ] *******************************************
// ********************************************************

namespace play {
void play_batch_pos(std::int64_t atom_id, const char*, double pos) {
  const table::atomization a    = table::find<table::atomization>(atom_id);
  const table::transform tf_row = table::find<table::transform>(a.extraction, a.index, a.revision);

  auto                         mixer = std::make_unique<io::native::Mixer>();
  io::native::InstrumentTrack& track = mixer->add_instrument(2);
  io::native::Automation       clip;
  track.clip.push_back(std::move(clip));

  const double start_x = algorithm::sample_axis(*tf_row.data).pos + pos;
  io::native::session().init(std::move(mixer), ms{start_x}, true);
}

void play_batch(std::int64_t atom_id, const char* shape) { play_batch_pos(atom_id, shape, 0.0); }

static void play_masked(std::int64_t atom_id, const char* atom_list) {
  const table::atomization a     = table::find<table::atomization>(atom_id);
  const table::window      w     = table::find<table::window>(a.extraction, a.index, a.revision);
  const table::transform  tf_row = table::find<table::transform>(a.extraction, a.index, a.revision);
  const vec<table::atom>  atom   = table::select<table::atom>(atom_id);
  const auto [spectrum, activation] = table::split_spectrum_activation(atom);

  const TF&    tf       = *tf_row.data;
  const mtrx   V        = matrix::power_matrix(tf);
  const vvec   restruct = matrix::reconstruct_power(spectrum, activation);
  const bool   residual = atom_list == nullptr;
  vec<vvec<>>  mask;
  if (residual) {
    mask.push_back(matrix::residual_mask(restruct, V));
  } else {
    vec<std::size_t> member;
    for (std::int64_t each : table::comma_number(atom_list))
      member.push_back(std::ranges::find(atom, each, &table::atom::index) - atom.begin());
    mask.push_back(matrix::component_mask(spectrum, activation, restruct, V, member));
  }
  const Signal pcm   = io::flac_decode(*w.audio, w.offset).as<double>();
  const Signal audio = algorithm::mask_signal(pcm, tf, mask, residual).front();

  io::native::session().play_pcm(audio.as<std::int32_t>());
}

void play_atom_set(std::int64_t atom_id, const char* atom_list) { play_masked(atom_id, atom_list); }

void play_residual(std::int64_t atom_id) { play_masked(atom_id, nullptr); }

void play_audio(std::int64_t audio, double offset, double pos) {
  const qr::oid id{audio};
  const Pcm     pcm = table::decode_audio_blob(id, offset);
  io::native::session().play_pcm(pcm[ms{offset + pos}, pcm.x1()]);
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

static void write_spectrum_header(const Qtz& qx, std::uint64_t n_band, std::uint8_t log_freq) {
  write_axis(qx);
  std::fwrite(&n_band, sizeof n_band, 1, io::output);
  std::fwrite(&log_freq, sizeof log_freq, 1, io::output);
}

static float floor_db_f(double p, double y0_db) {
  return p > 0.0 ? std::max(db{p, db::pow}[db::log], y0_db) : y0_db;
}

static void render_spectrum(const TF& tf) {
  if (const algorithm::Stft* s = std::get_if<algorithm::Stft>(&tf)) {
    const double y0_db = db{s->y0, db::pow}[db::log];
    write_spectrum_header(s->common.front().qx, s->common.size(), 0);
    for (const algorithm::Stft::Band& each : s->common) write_axis(each.qz);
    for (const algorithm::Stft::Band& each : s->common) {
      vec<float> level;
      level.reserve(each.pow.size());
      for (double p : each.pow) level.push_back(floor_db_f(p, y0_db));
      std::fwrite(level.data(), sizeof(float), level.size(), io::output);
    }
    return;
  }

  const algorithm::Meyer& m = std::get<algorithm::Meyer>(tf);
  const Shape3D           sp{m.audible()};
  write_spectrum_header(sp.x_axis(), 1, 1);
  write_axis(m.head.qz);

  const std::size_t nx    = sp.nx();
  const std::size_t nz    = sp.nz();
  const double      y0_db = db{sp.y0(), db::pow}[db::log];
  vec<float>        level;
  level.reserve(nx * nz);
  for (std::size_t t = 0; t < nx; ++t) {
    const algorithm::SpectralShape frame = sp.xz0(t);
    for (std::size_t f = 0; f < nz; ++f) level.push_back(floor_db_f(frame.bin_power(f), y0_db));
  }
  std::fwrite(level.data(), sizeof(float), level.size(), io::output);
}

void render_atom_list(std::int64_t atom_id, std::int64_t width) {
  const table::atomization a    = table::find<table::atomization>(atom_id);
  const table::transform tf_row = table::find<table::transform>(a.extraction, a.index, a.revision);
  const TF&              tf     = *tf_row.data;
  const Qtz              qx     = algorithm::time_axis(tf);
  const int              bits   = algorithm::bit_depth(tf);
  const vec<table::atom> atom   = table::select<table::atom>(atom_id);
  const std::uint64_t    col    = width;
  const double           n      = atom.size();
  const std::array<double, 4> header{qx.lo(), qx.hi(), a.floor, n};

  std::fwrite(header.data(), sizeof(double), header.size(), io::output);
  std::fwrite(&col, sizeof(std::uint64_t), 1, io::output);
  const double absent = std::numeric_limits<double>::quiet_NaN();

  for (const table::atom& each : atom) {
    double peak = absent;
    if (each.spectral) peak = each.spectral->peak.x;
    double x0 = absent;
    if (each.offset) x0 = *each.offset;
    const double                index = each.index;
    const std::array<double, 4> key{index, each.lambda, peak, x0};
    std::fwrite(key.data(), sizeof(double), key.size(), io::output);
  }

  const double band_x0 = qx.lo();
  const double band_x1 = qx.hi();

  for (const table::atom& each : atom) {
    const Signal                  activation{each.activation, qx, bits, db::pow};
    const Signal                  lane    = io::sample_peak(activation, 2);
    const Signal                  reduced = io::column_peak(lane, band_x0, band_x1, col, 2);
    const std::span<const double> top     = reduced.span(1);
    const vec<float>              peak(top.begin(), top.end());
    std::fwrite(peak.data(), sizeof(float), col, io::output);
  }
}

void render_atom_batch(std::int64_t, const char*) {}

void render_waveform(std::int64_t source_id, double x0, double x1, std::int64_t width) {
  const table::decoded dcode   = table::find<table::decoded>(source_id);
  const vec<Level>&    level   = *dcode.waveform;
  const Level&         sample  = level.front();
  const double         src_x0  = sample.x0();
  const double         src_x1  = sample.x1();
  const double         view_x0 = std::max(x0, src_x0);
  const double         view_x1 = std::min(x1, src_x1);
  const std::size_t    col     = width;
  const Level          view    = io::view_wave(level, view_x0, view_x1, col, 2);
  const double         dx      = sample.x_axis().step();
  const std::size_t    nx      = sample[ms{view_x0}, ms{view_x1}].size();
  const double         f_p_C   = algorithm::ratio<double>(nx, col);

  const std::array<double, 5> header{src_x0, src_x1, dx, sample.y0(), f_p_C};
  vec                         lane_x;
  for (double x : view.x_axis()) lane_x.push_back(x);

  const std::array<std::uint64_t, 2> shape{view.n_ch() / 2, lane_x.size()};
  std::fwrite(header.data(), sizeof(double), header.size(), io::output);
  std::fwrite(shape.data(), sizeof(std::uint64_t), shape.size(), io::output);
  std::fwrite(lane_x.data(), sizeof(double), lane_x.size(), io::output);

  for (std::size_t c = 0; c < view.n_ch(); ++c) {
    const std::span<const float> row = view.span(c);
    std::fwrite(row.data(), sizeof(float), row.size(), io::output);
  }
}

void render_window(std::int64_t window_id, std::int64_t index) {
  const table::window    w      = table::latest<table::window>(window_id, index);
  const table::transform tf_row = table::find<table::transform>(w.extraction, w.index, w.revision);
  render_spectrum(*tf_row.data);
}

void render_residual(std::int64_t atom_id) {
  const table::residual residual = table::find<table::residual>(atom_id);
  render_spectrum(*residual.layer);
}

void render_atom_set(std::int64_t atom_id, const char* atom_list) {
  const table::atomization a     = table::find<table::atomization>(atom_id);
  const table::transform  tf_row = table::find<table::transform>(a.extraction, a.index, a.revision);
  const vec<table::atom>  atom   = table::select<table::atom>(atom_id);
  const vec<std::int64_t> idx    = table::comma_number(atom_list);

  vec<table::atom> member;
  for (std::int64_t each : idx)
    member.push_back(*std::ranges::find(atom, each, &table::atom::index));
  const auto [spectrum, activation] = table::split_spectrum_activation(member);

  const TF& tf    = *tf_row.data;
  const TF  layer = matrix::reconstruct_tf(tf, spectrum, activation, matrix::power_matrix(tf));
  render_spectrum(layer);
}
}

// ********************************************************
// *** [ SYNTH ] ******************************************
// ********************************************************

namespace synthesizer {
void voice_atom_set(std::int64_t, const char*, std::uint8_t, double) {}
}

// ********************************************************
// *** [ QUERIES ] ****************************************
// ********************************************************

namespace query {
void read_table(const char* table, const char* parent) { table::read(table, parent); }

void edit_window(std::int64_t window_id, std::int64_t index, const char* column, double value) {
  const table::window    prev = table::latest<table::window>(window_id, index);
  const table::transform prev_tf
    = table::find<table::transform>(prev.extraction, prev.index, prev.revision);
  const algorithm::Transform spec     = algorithm::spec_of(*prev_tf.data);
  table::window              w        = table::edit_window(window_id, index, column, value);
  const table::source        source   = table::follow<table::source>(w);
  const Pcm                  pcm_mono = io::flac_decode(*source.audio, 0.0).as(ch::mono);
  const double               x0       = w.offset;
  const double               x1       = std::min<double>(w.offset + w.adsr.x1, pcm_mono.x1());
  const Pcm                  clip     = pcm_mono[ms{x0}, ms{x1}];
  const vec<std::byte>       flac     = io::flac_encode(clip, source.bit_depth).value();
  const TF                   tf       = algorithm::forward(clip.as<double>(), spec);

  table::write_window_audio(w, std::span<const std::byte>(flac), tf);
}

void restore_window(std::int64_t window_id, std::int64_t index) {
  table::restore_window(window_id, index);
}

void edit_dna(std::int64_t dna_id, const char* column, const char* value) {
  table::edit_dna(dna_id, column, value);
}

void copy_dna(std::int64_t dna_id) { std::println(io::output, "{}", table::copy_dna(dna_id)); }
void clear_cache(const char* table, const char* parent) { table::clear_cache(table, parent); }

void clear_window_extraction() {
  const std::size_t removed = table::clear_window_extraction();
  std::println(io::output, "{} extractions removed", removed);
}
}

}
