#include "cli/commands.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <generator>
#include <limits>
#include <map>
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
#include "algorithm/sim_matrix.h"
#include "atom/atom_constant.h"
#include "atom/atom_extractor.h"
#include "atom/atom_sweeper.h"
#include "io/audio_device.h"
#include "io/bridge.h"
#include "io/database.h"
#include "io/interpret_file.h"
#include "io/native_session.h"
#include "synth/midi_ghost.h"
#include "synth/synth_preset.h"

namespace qstorm::cli {
using TFreq   = algorithm::TimeFrequency;
using Shape3D = algorithm::Shape3D;

// ********************************************************
// *** [ LIBRARY ] ****************************************
// ********************************************************

namespace library {
void ingest_source(const char* directory) {
  const std::filesystem::path folder(directory);
  vec<std::filesystem::path>  file(std::filesystem::directory_iterator(folder), {});
  std::ranges::sort(file);
  for (const std::filesystem::path& each : file) {
    if (!io::audio(each)) continue;
    const std::expected<io::Probe, int> probed = io::probe(each);
    const int device_bits = io::native::session().in_use() ? io::native::session().sink().bit_depth
                                                           : io::default_sink().value().bit_depth;
    const int bits        = std::clamp(probed->original.bit_depth.value_or(device_bits), 4, 24);
    const std::expected<Pcm, int> transcoded = io::transcode(each, *probed, bits);
    const vec<std::byte>          audio      = io::flac_encode(*transcoded, bits).value();

    table::Transaction tx;
    table::upsert_from<table::source>(*probed, bits, audio);
    table::prune_blobs();
    tx.commit();
    decode_source(probed->id);
    std::println(io::output, "{}", probed->id);
  }
}

void decode_source(std::int64_t source_id) {
  const table::source source   = table::find<table::source>(source_id);
  const std::string   sample   = io::path(source_id, ".sample");
  const std::string   log_mono = io::path(source_id, ".log_mono");
  const std::string   lin_mono = io::path(source_id, ".lin_mono");
  const std::string   waveform = io::path(source_id, ".waveform");

  std::generator<Signal<>>   sam_chunk = io::sample_chunk(*source.audio, source.bit_depth);
  std::generator<Signal<>>   log_chunk = io::log_mono_chunk(*source.audio, source.bit_depth);
  std::generator<Signal<>>   lin_chunk = io::lin_mono_chunk(*source.audio, source.bit_depth);
  std::generator<vec<Level>> lvl_chunk = io::level_chunk(*source.audio, source.bit_depth);

  io::write_cache<Signal<>>(sample, sam_chunk);
  io::write_cache<Signal<>>(log_mono, log_chunk);
  io::write_cache<Signal<>>(lin_mono, lin_chunk);
  io::write_cache<vec<Level>>(waveform, lvl_chunk);
  std::string level = std::filesystem::path(waveform).filename().string();

  table::upsert(table::decoded{source_id, io::filesignal(sample), io::filesignal(log_mono),
                               io::filesignal(lin_mono), io::cache<vec<Level>>(level, {})});
}

void cache_health() {
  for (const table::decoded& row : table::select<table::decoded>())
    if (!row.sample.ok() || !row.log_mono.ok() || !row.lin_mono.ok() || !row.waveform.valid())
      decode_source(row.source_id);
}
}

// ********************************************************
// *** [ EXTRACT ] ****************************************
// ********************************************************

namespace extract {
void extract_window(std::int64_t source_id, std::int64_t dna_id) {
  table::decoded dcode = table::find<table::decoded>(source_id);
  if (!dcode.log_mono.ok()) {
    library::decode_source(source_id);
    dcode = table::find<table::decoded>(source_id);
  }
  const table::dna    dna    = table::find<table::dna>(dna_id);
  const table::source source = table::find<table::source>(source_id);

  const Signal       env_win  = *dcode.log_mono;
  const Pcm          pcm_mono = io::flac_decode(*source.audio, 0.0).as(ch::mono);
  const atom::Window batch    = atom::extract_window(env_win, pcm_mono, dna.factor);

  table::Transaction tx;
  if (batch.z1) {
    table::source row = source;
    row.z1            = row.z1 ? std::max(*row.z1, *batch.z1) : *batch.z1;
    table::upsert(row);
  }

  const table::extraction ext
    = table::insert_from<table::extraction>(dcode, dna, env_win.x_bound());
  table::insert_batch<table::window>(ext, batch, io::flac_encode(batch.pcm, source.bit_depth));
  table::insert_batch<table::transform>(ext, batch);
  tx.commit();
}

void atomize(std::int64_t window_id, std::int64_t index, std::int64_t ard_id, int ch) {
  const table::window    w      = table::latest<table::window>(window_id, index);
  const table::transform tf_row = table::find<table::transform>(w.extraction, w.index, w.revision);
  const table::ard       ard    = table::find<table::ard>(ard_id);
  const table::source    src    = table::follow<table::source>(w);
  table::Transaction     tx;

  const TFreq&                      tf = *tf_row.data;
  const atom::matrix::Factorization f  = atom::matrix::atomize(tf, ard.factor);

  const Signal         pcm      = io::flac_decode(*w.audio, w.offset).as<double>();
  const std::size_t    n_atom   = f.atom.spectrum.size();
  const matrix::Matrix V        = matrix::power_matrix(tf);
  const vvec           restruct = matrix::reconstruct_power(f.atom.spectrum, f.atom.activation);
  vec<vvec<>>          mask;
  mask.reserve(n_atom);
  for (std::size_t k = 0; k < n_atom; ++k)
    mask.push_back(matrix::component_mask(f.atom.spectrum, f.atom.activation, restruct, V, {k}));

  const vec<Signal<>> audio = algorithm::mask_signal(pcm, tf, mask, false);
  const double        x0    = algorithm::sample_axis(tf).pos;

  const table::atomization atm = table::insert_from<table::atomization>(w, ard, f, f.relevance, ch);
  vec<opt<atom::ADSR::Bound>> shifted_adsr;
  shifted_adsr.reserve(n_atom);
  for (const opt<atom::ADSR>& each : f.atom.adsr)
    shifted_adsr.push_back(each ? opt<atom::ADSR::Bound>{each->bound.shifted(-x0)} : std::nullopt);
  vec<vec<std::byte>> au = io::flac_encode(audio, src.bit_depth);

  table::insert_batch<table::atom>(atm, f.relevance, f.atom, ms{x0}, shifted_adsr, au);
  tx.commit();
}

void group_atom(std::int64_t atom_id) {
  const table::atomization a = table::find<table::atomization>(atom_id);
  const vec<table::atom>   live
    = table::select_where<table::atom, &table::atom::relevant>(atom_id, true);
  const vec<std::int64_t>   live_idx = qr::pluck(live, &table::atom::index);
  const atom::Atom          soa      = qr::to_soa<atom::Atom>(live);
  const atom::matrix::Group g = atom::matrix::group_atom(soa.spectrum, soa.activation, soa.density);

  table::Transaction    tx;
  const table::grouping grp = table::insert_from<table::grouping>(a);
  table::insert_upper_triangle<table::atom_pair, &table::atom_pair::atom, &table::atom_pair::other>(
    live_idx, grp, g);

  vec<table::atom_group> member;
  member.reserve(live.size());
  for (std::size_t i = 0; i < live.size(); ++i)
    member.push_back({grp.id, live[i].index, live[g.spectrum[i]].index, live[g.event[i]].index});
  table::insert(member);
  tx.commit();
}

void link_atom_density(const vec<std::string>& domain, const vec<std::int64_t>& src_ids,
                       const vec<std::int64_t>& atm_ids) {
  table::Transaction      tx;
  vec<table::atomization> window;
  if (!atm_ids.empty()) {
    for (const table::atomization& each :
         table::select_in<table::atomization, &table::atomization::id>(atm_ids)) {
      const table::source src = table::follow<table::source>(each);
      if (!domain.empty() && (!src.domain || !std::ranges::contains(domain, *src.domain))) continue;
      if (!src_ids.empty() && !std::ranges::contains(src_ids, src.id)) continue;
      window.push_back(each);
    }
  }
  else {
    for (const table::source& src : table::select<table::source>()) {
      if (!domain.empty() && (!src.domain || !std::ranges::contains(domain, *src.domain))) continue;
      if (!src_ids.empty() && !std::ranges::contains(src_ids, src.id)) continue;
      const vec<table::extraction> exts = table::select<table::extraction>(src.id);
      if (exts.empty()) continue;
      std::map<std::int64_t, table::atomization> latest_by_idx;
      for (const table::atomization& each : table::select<table::atomization>(exts.back().id))
        latest_by_idx.insert_or_assign(each.index, each);
      for (const auto& [idx, each] : latest_by_idx) window.push_back(each);
    }
  }

  vec<std::pair<std::int64_t, std::int64_t>> member;
  vec<Qtz>                                   axis;
  vvec                                       density;
  for (const table::atomization& each_a : window) {
    for (const table::atom& each :
         table::select_where<table::atom, &table::atom::relevant>(each_a.id, true)) {
      member.emplace_back(each_a.id, each.index);
      axis.push_back(each.octave);
      density.push_back(each.density);
    }
  }

  const vec<std::size_t> link_set = atom::matrix::link_density(axis, density);
  const table::link lnk = table::insert_returning(table::link{0, {}, domain, src_ids, atm_ids});

  vec<table::atom_link> rows;
  rows.reserve(member.size());
  for (std::size_t i = 0; i < member.size(); ++i)
    rows.push_back({lnk.id, member[i].first, member[i].second, member[link_set[i]].first,
                    member[link_set[i]].second});

  table::insert(rows);
  tx.commit();
}

void subtract_reconstruction(std::int64_t atom_id) {
  table::Transaction       tx;
  const table::atomization a    = table::find<table::atomization>(atom_id);
  const table::transform tf_row = table::find<table::transform>(a.extraction, a.index, a.revision);
  const vec<table::atom> atoms  = table::select<table::atom>(atom_id);
  const atom::Atom       soa    = qr::to_soa<atom::Atom>(atoms);

  const TFreq& tf = *tf_row.data;
  const TFreq  layer
    = matrix::residual_tf(tf, soa.spectrum, soa.activation, matrix::power_matrix(tf));

  table::upsert_from<table::residual>(a, layer);
  table::prune_blobs();
  tx.commit();
}

void extract_band(std::int64_t atom_id, std::int64_t ard_id) {
  extract_band_octave(atom_id, ard_id, 3.0);
}

void extract_band_octave(std::int64_t atom_id, std::int64_t ard_id, double bands_per_octave) {
  const table::atomization a    = table::find<table::atomization>(atom_id);
  const table::transform tf_row = table::find<table::transform>(a.extraction, a.index, a.revision);
  const table::ard       ard    = table::find<table::ard>(ard_id);
  const vec<table::atom> live
    = table::select_where<table::atom, &table::atom::relevant>(atom_id, true);
  const algorithm::Transform spec = algorithm::spec_of(*tf_row.data);

  table::Transaction tx;
  table::remove<table::atom_band>(a.id);
  for (const table::atom& each : live) {
    const TFreq tf = algorithm::forward(
      io::flac_decode(*each.audio, each.offset.value_or(ms{0.0})).as<double>(), spec);
    const Qtz             sample      = algorithm::sample_axis(tf);
    const atom::BroadBand child_batch = atom::spectral::static_bands(tf, bands_per_octave);
    double                tot_pow     = 0.0;
    for (const atom::field::Power& p : child_batch.power) tot_pow += p[db::pow];
    vec<double> energy;
    energy.reserve(child_batch.power.size());
    for (const atom::field::Power& p : child_batch.power)
      energy.push_back(tot_pow > 0.0 ? p[db::pow] / tot_pow : 0.0);

    table::insert_batch<table::atom_band>(a, ard, child_batch, each.index, sample, energy);
  }
  tx.commit();
}

void extract_moving_bands(std::int64_t atom_id) { extract_moving_bands_octave(atom_id, 3.0); }

void extract_moving_bands_octave(std::int64_t atom_id, double bands_per_octave) {
  const table::atomization a    = table::find<table::atomization>(atom_id);
  const table::transform tf_row = table::find<table::transform>(a.extraction, a.index, a.revision);
  const vec<table::atom> live
    = table::select_where<table::atom, &table::atom::relevant>(atom_id, true);
  const double               variance = algorithm::band_level_variance(*tf_row.data);
  const algorithm::Transform spec     = algorithm::spec_of(*tf_row.data);

  table::Transaction tx;
  table::remove_scoped<table::atom_adsr, &table::atom_adsr::band_index>(a.id, false, true);
  for (const table::atom& each : live) {
    const TFreq tf = algorithm::forward(
      io::flac_decode(*each.audio, each.offset.value_or(ms{0.0})).as<double>(), spec);
    atom::movement::Contour contour;
    atom::movement::moving_bands(algorithm::power_shape(tf), contour, {}, bands_per_octave);
    for (std::size_t b = 0; b < contour.adsr.size(); ++b) {
      if (contour.adsr[b].stage.empty()) continue;
      const atom::movement::BandSummary sum    = atom::movement::band_summary(contour, b);
      const std::int64_t                bi_val = b;
      const opt<std::int64_t>           bi{bi_val};
      const pt<>                        ou = b < contour.ou.size() ? contour.ou[b] : pt<>{0.0, 0.0};
      const table::atom_adsr            adsr_row = table::insert_from<table::atom_adsr>(
        a, each.index, bi, variance, contour.adsr[b], ou, sum);
      table::insert_batch<table::adsr_stage>(adsr_row, contour.adsr[b].relative_stages());
      if (b < contour.center.size() && !contour.center[b].stage.empty()) {
        const table::atom_center ctr
          = table::insert_from<table::atom_center>(adsr_row, contour.center[b]);
        table::insert_batch<table::center_stage>(ctr, contour.center[b].relative_stages());
      }
      if (b < contour.spread.size() && !contour.spread[b].stage.empty()) {
        const table::atom_spread spr
          = table::insert_from<table::atom_spread>(adsr_row, contour.spread[b]);
        table::insert_batch<table::spread_stage>(spr, contour.spread[b].relative_stages());
      }
    }
  }
  tx.commit();
}

void extract_adsr(std::int64_t atom_id) {
  const table::atomization a    = table::find<table::atomization>(atom_id);
  const table::transform tf_row = table::find<table::transform>(a.extraction, a.index, a.revision);
  const vec<table::atom> live
    = table::select_where<table::atom, &table::atom::relevant>(atom_id, true);
  const vec<table::atom_band> band_row = table::select<table::atom_band>(atom_id);

  const double               variance = algorithm::band_level_variance(*tf_row.data);
  const int                  bits     = algorithm::bit_depth(*tf_row.data);
  const algorithm::Transform spec     = algorithm::spec_of(*tf_row.data);

  table::Transaction tx;
  table::remove_scoped<table::atom_adsr, &table::atom_adsr::band_index>(a.id, true, true);
  for (const table::atom& each : live) {
    const TFreq tf = algorithm::forward(
      io::flac_decode(*each.audio, each.offset.value_or(ms{0.0})).as<double>(), spec);
    atom::movement::Contour contour;
    atom::movement::extract_moving_adsr(algorithm::power_shape(tf), contour);
    if (contour.adsr.empty() || contour.adsr.front().stage.empty()) continue;
    const pt<>             ou = contour.ou.empty() ? pt<>{0.0, 0.0} : contour.ou.front();
    const table::atom_adsr adsr_row
      = table::insert_from<table::atom_adsr>(a, each.index, variance, contour.adsr.front(), ou);
    table::insert_batch<table::adsr_stage>(adsr_row, contour.adsr.front().relative_stages());
    if (!contour.center.empty() && !contour.center.front().stage.empty()) {
      const table::atom_center ctr
        = table::insert_from<table::atom_center>(adsr_row, contour.center.front());
      table::insert_batch<table::center_stage>(ctr, contour.center.front().relative_stages());
    }
    if (!contour.spread.empty() && !contour.spread.front().stage.empty()) {
      const table::atom_spread spr
        = table::insert_from<table::atom_spread>(adsr_row, contour.spread.front());
      table::insert_batch<table::spread_stage>(spr, contour.spread.front().relative_stages());
    }
  }

  for (const table::atom_band& each_band : band_row) {
    atom::movement::Contour contour;
    atom::movement::extract_moving_adsr(Signal{each_band.activation, each_band.qx, bits, db::log},
                                        contour);
    if (contour.adsr.empty() || contour.adsr.front().stage.empty()) continue;
    const pt<>                        ou = contour.ou.empty() ? pt<>{0.0, 0.0} : contour.ou.front();
    const atom::movement::BandSummary sum{each_band.centroid, each_band.spread, each_band.power};
    const table::atom_adsr            adsr_row
      = table::insert_from<table::atom_adsr>(each_band, variance, contour.adsr.front(), ou, sum);
    table::insert_batch<table::adsr_stage>(adsr_row, contour.adsr.front().relative_stages());
  }
  tx.commit();
}

void extract_filter(std::int64_t atom_id) {
  const table::atomization a    = table::find<table::atomization>(atom_id);
  const table::transform tf_row = table::find<table::transform>(a.extraction, a.index, a.revision);
  const vec<table::atom_band> band_row = table::select<table::atom_band>(atom_id);
  const TFreq&                tf       = *tf_row.data;
  const Shape3D               sp       = algorithm::power_shape(tf);
  const double                rho      = algorithm::sample_axis(tf).rho;

  atom::BroadBand mb = qr::to_soa<atom::BroadBand>(band_row);
  mb.axis.reserve(band_row.size());
  for (const table::atom_band& each : band_row) {
    const std::size_t k0 = each.k0 ? *each.k0 : 0;
    const std::size_t k1 = each.k1 ? *each.k1 : each.spectrum.size();
    mb.axis.push_back(std::get<atom::Axis>(sp.d.z_axis.band(k0, k1).variant));
  }

  atom::Sweeper swept = atom::filter::sweep_filters(mb, rho);

  table::Transaction tx;
  table::remove_scoped<table::atom_filter, &table::atom_filter::band_index>(a.id, false, true);
  for (std::size_t i = 0; i < swept.filter.size(); ++i) {
    if (swept.filter[i].empty()) continue;
    opt<synth::noise::Config<double>> noise;
    if (i < swept.noise.size()) noise = synth::noise::config_of(swept.noise[i]);
    const atom::movement::BandSummary sum{band_row[i].centroid, band_row[i].spread,
                                          band_row[i].power};
    const table::atom_filter flt = table::insert_from<table::atom_filter>(band_row[i], sum, noise);

    vec<bool>                               parallel;
    vec<synth::filter::SpecVariant<double>> specs;
    for (const atom::Filter& stage_flt : swept.filter[i]) {
      for (const synth::filter::SpecVariant<double>& spec : synth::filter::spec_stages(stage_flt)) {
        parallel.push_back(stage_flt.parallel);
        specs.push_back(spec);
      }
    }
    table::insert_batch<table::filter_stage>(flt, parallel, specs);
  }
  tx.commit();
}

void extract_atom_filter(std::int64_t atom_id) {
  const table::atomization a    = table::find<table::atomization>(atom_id);
  const table::transform tf_row = table::find<table::transform>(a.extraction, a.index, a.revision);
  const vec<table::atom> live
    = table::select_where<table::atom, &table::atom::relevant>(atom_id, true);
  const TFreq& tf  = *tf_row.data;
  const double rho = algorithm::sample_axis(tf).rho;

  vec<algorithm::Shape2D> shape_target;
  shape_target.reserve(live.size());
  for (const table::atom& each : live)
    shape_target.push_back(algorithm::shape(tf, each.spectrum, 1.0));

  atom::Sweeper swept = atom::filter::sweep_filters(shape_target, rho);

  table::Transaction tx;
  table::remove_scoped<table::atom_filter, &table::atom_filter::band_index>(a.id, true, false);
  for (std::size_t i = 0; i < swept.filter.size(); ++i) {
    if (swept.filter[i].empty()) continue;
    opt<synth::noise::Config<double>> noise;
    if (i < swept.noise.size()) noise = synth::noise::config_of(swept.noise[i]);
    const atom::field::Centroid       centroid = live[i].spectral ? live[i].spectral->centroid
                                                                  : shape_target[i].centroid();
    const atom::field::Spread         spread   = live[i].spectral ? live[i].spectral->spread
                                                                  : shape_target[i].spread();
    const atom::movement::BandSummary sum{centroid, spread, shape_target[i].power()};
    const table::atom_filter          flt
      = table::insert_from<table::atom_filter>(a, live[i].index, sum, noise);

    vec<bool>                               parallel;
    vec<synth::filter::SpecVariant<double>> specs;
    for (const atom::Filter& stage_flt : swept.filter[i]) {
      for (const synth::filter::SpecVariant<double>& spec : synth::filter::spec_stages(stage_flt)) {
        parallel.push_back(stage_flt.parallel);
        specs.push_back(spec);
      }
    }
    table::insert_batch<table::filter_stage>(flt, parallel, specs);
  }
  tx.commit();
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
void play_atom_set(std::int64_t atom_id, const vec<std::int64_t>& atoms) {
  const table::atomization a    = table::find<table::atomization>(atom_id);
  const table::window      w    = table::find<table::window>(a.extraction, a.index, a.revision);
  const table::transform tf_row = table::find<table::transform>(a.extraction, a.index, a.revision);
  const vec<table::atom> all_atoms = table::select<table::atom>(atom_id);
  const atom::Atom       soa       = qr::to_soa<atom::Atom>(all_atoms);

  const TFreq&         tf       = *tf_row.data;
  const matrix::Matrix V        = matrix::power_matrix(tf);
  const vvec           restruct = matrix::reconstruct_power(soa.spectrum, soa.activation);
  const bool           residual = atoms.empty();
  vec<vvec<>>          mask;
  if (residual) { mask.push_back(matrix::residual_mask(restruct, V)); }
  else {
    vec<std::size_t> member;
    for (std::int64_t each : atoms)
      member.push_back(std::ranges::find(all_atoms, each, &table::atom::index) - all_atoms.begin());
    mask.push_back(matrix::component_mask(soa.spectrum, soa.activation, restruct, V, member));
  }
  const Signal pcm   = io::flac_decode(*w.audio, w.offset).as<double>();
  const Signal audio = algorithm::mask_signal(pcm, tf, mask, residual).front();

  io::native::session().play_pcm(audio.as<std::int32_t>());
}

void play_residual(std::int64_t atom_id) { play_atom_set(atom_id, {}); }

void play_audio(std::int64_t audio, double offset, double pos) {
  const table::blob<std::span<const std::byte>> flac{qr::oid{audio}, {}};
  const Pcm                                     pcm = io::flac_decode(*flac, offset);
  io::native::session().play_pcm(pcm[ms{offset + pos}, pcm.x1()]);
}
}

// ********************************************************
// *** [ RENDER ] *****************************************
// ********************************************************

namespace render {
void render_atom_list(std::int64_t atom_id, std::int64_t width) {
  const table::atomization a    = table::find<table::atomization>(atom_id);
  const table::transform tf_row = table::find<table::transform>(a.extraction, a.index, a.revision);
  const TFreq&           tf     = *tf_row.data;
  const vec<table::atom> atoms  = table::select<table::atom>(atom_id);
  const double           absent = std::numeric_limits<double>::quiet_NaN();

  vec<std::array<double, 4>> key;
  vvec                       activation;
  key.reserve(atoms.size());
  activation.reserve(atoms.size());
  for (const table::atom& each : atoms) {
    const double peak  = each.spectral ? each.spectral->peak.x : absent;
    const double x0    = each.offset ? *each.offset : absent;
    const double index = each.index;
    key.push_back({index, each.lambda, peak, x0});
    activation.push_back(each.activation);
  }

  io::write_atom_list(algorithm::time_axis(tf), a.floor, algorithm::bit_depth(tf), width, key,
                      activation);
}

void render_waveform(std::int64_t source_id, double x0, double x1, std::int64_t width) {
  table::decoded dcode = table::find<table::decoded>(source_id);
  if (!dcode.waveform.valid()) {
    library::decode_source(source_id);
    dcode = table::find<table::decoded>(source_id);
  }
  io::write_waveform(*dcode.waveform, x0, x1, width);
}

void render_window(std::int64_t window_id, std::int64_t index) {
  const table::window    w      = table::latest<table::window>(window_id, index);
  const table::transform tf_row = table::find<table::transform>(w.extraction, w.index, w.revision);
  io::write_spectrum(*tf_row.data);
}

void render_residual(std::int64_t atom_id) {
  const table::residual residual = table::find<table::residual>(atom_id);
  io::write_spectrum(*residual.layer);
}

void render_atom_set(std::int64_t atom_id, const vec<std::int64_t>& atoms) {
  const table::atomization a    = table::find<table::atomization>(atom_id);
  const table::transform tf_row = table::find<table::transform>(a.extraction, a.index, a.revision);
  const vec<table::atom> member
    = table::select_in<table::atom, &table::atom::index>(atom_id, atoms);
  const atom::Atom soa = qr::to_soa<atom::Atom>(member);

  const TFreq& tf = *tf_row.data;
  const TFreq  layer
    = matrix::reconstruct_tf(tf, soa.spectrum, soa.activation, matrix::power_matrix(tf));
  io::write_spectrum(layer);
}
}

// ********************************************************
// *** [ SYNTH ] ******************************************
// ********************************************************

namespace synthesizer {
void synth_batch(std::int64_t atom_id, double pos) {
  const vec<table::atom_adsr>   adsrs   = table::select<table::atom_adsr>(atom_id);
  const vec<table::atom_filter> filters = table::select<table::atom_filter>(atom_id);

  synth::Preset preset{};
  preset.band.reserve(adsrs.size());
  for (const table::atom_adsr& row : adsrs) {
    if (!row.band_index) continue;
    synth::BandVoice       bv{};
    vec<atom::ADSR::Stage> amp_stages;
    for (const table::adsr_stage& s : table::select<table::adsr_stage>(row.id))
      amp_stages.push_back(s.stage.shifted(row.offset));
    bv.amp = atom::ADSR{row.bound.shifted(row.offset), std::move(amp_stages)};
    if (row.band) {
      bv.centroid = row.band->centroid;
      bv.spread   = row.band->spread;
    }
    bv.drift_tau   = row.drift_tau;
    bv.drift_sigma = row.drift_sigma;

    const vec<table::atom_center> center = table::select<table::atom_center>(row.id);
    if (!center.empty()) {
      vec<algorithm::ADSR<ms, hz>::Stage> c_stages;
      for (const table::center_stage& s : table::select<table::center_stage>(row.id))
        c_stages.push_back(s.stage.shifted(center.front().offset));
      bv.z = algorithm::ADSR<ms, hz>{center.front().bound.shifted(center.front().offset),
                                     std::move(c_stages)};
    }
    for (const table::atom_filter& fr : filters) {
      if (fr.atom == row.atom && fr.band_index == row.band_index) {
        bv.noise = fr.noise ? synth::noise::from_config(*fr.noise)
                            : synth::Noise<synth::noise::white::Spec<double>, double>{};
        for (const table::filter_stage& fs : table::select<table::filter_stage>(fr.id))
          bv.filter.push_back(synth::filter::from_spec(fs.spec, fs.parallel));
        break;
      }
    }
    preset.band.push_back(std::move(bv));
  }

  io::native::Automation       clip;
  auto                         mixer = std::make_unique<io::native::Mixer>();
  io::native::InstrumentTrack& track = mixer->add_instrument(2);
  const double                 rho   = io::native::session().sink().rho;
  track.fader.gain                   = synth::apply_preset(track.instrument.engine, preset, rho);

  clip.midi.reserve(preset.band.size() * 2);
  double start_x = k::INF<>;
  for (std::size_t i = 0; i < preset.band.size(); ++i) {
    const algorithm::ADSR<ms, db>::Bound& b = preset.band[i].amp.bound;
    synth::midi::ghost::push_slot_gate(clip.midi, i, b.x0, b.sustain);
    start_x = std::min<double>(start_x, b.x0);
  }

  const double base   = start_x < k::INF<> ? start_x : 0.0;
  const double origin = base + (pos > 0.0 ? pos : 0.0);

  clip.sort();
  track.clip.push_back(std::move(clip));
  io::native::session().init(std::move(mixer), ms{origin}, true);
}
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
  const algorithm::Transform spec = algorithm::spec_of(*prev_tf.data);
  table::window              w  = table::edit_field<table::window>(column, value, window_id, index);
  w.adsr                        = w.adsr.shifted(prev.offset - w.offset);
  w.adsr.x0                     = prev.adsr.x0;
  w.revision                    = prev.revision + 1;
  const table::source  source   = table::follow<table::source>(w);
  const Pcm            pcm_mono = io::flac_decode(*source.audio, 0.0).as(ch::mono);
  const double         x0       = w.offset;
  const double         x1       = std::min<double>(w.offset + w.adsr.x1, pcm_mono.x1());
  const Pcm            clip     = pcm_mono[ms{x0}, ms{x1}];
  const vec<std::byte> flac     = io::flac_encode(clip, source.bit_depth).value();
  const TFreq          tf       = algorithm::forward(clip.as<double>(), spec);

  table::Transaction tx;
  w.audio = table::write_blob(std::span<const std::byte>(flac));
  table::upsert(w);
  table::upsert_from<table::transform>(w, tf);
  table::prune_blobs();
  tx.commit();
}

void restore_window(std::int64_t window_id, std::int64_t index) {
  const table::window    original = table::find<table::window>(window_id, index, std::int64_t{0});
  const table::transform original_tf
    = table::find<table::transform>(window_id, index, std::int64_t{0});
  const table::window w0 = table::latest<table::window>(window_id, index);
  table::window       w1 = w0;
  w1.floor               = original.floor;
  w1.peak                = original.peak;
  w1.root                = original.root;
  w1.offset              = original.offset;
  w1.adsr                = original.adsr;
  w1.audio               = original.audio;
  w1.revision            = w0.revision + 1;
  table::transform tf1   = original_tf;
  tf1.revision           = w1.revision;
  table::Transaction tx;
  table::insert(w1);
  table::insert(tf1);
  tx.commit();
}

void edit_dna(std::int64_t dna_id, const char* column, const char* value) {
  table::edit_text<table::dna>(column, value, dna_id);
}

void copy_dna(std::int64_t dna_id) {
  table::dna copy = table::clone<table::dna>(dna_id);
  copy.name       = std::nullopt;
  std::println(io::output, "{}", table::insert_returning(copy).id);
}

void clear_cache(const char* table, const char* parent) { table::clear_cache(table, parent); }

void clear_window_extraction() {
  table::Transaction tx;
  const std::size_t  removed = table::remove<table::extraction>();
  table::remove_unreferenced<table::link, table::atom_link, &table::atom_link::link>();
  table::prune_blobs();
  tx.commit();
  std::println(io::output, "{} extractions removed", removed);
}
}

}
