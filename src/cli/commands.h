#pragma once

#include <cstdint>
#include <string>

#include "algorithm/math_constant.h"

namespace qstorm::cli {

namespace library {
void ingest_source(const char* directory);
void decode_source(std::int64_t source_id);
void cache_health();
}

namespace extract {
void extract_window(std::int64_t source_id, std::int64_t dna_id);
void atomize(std::int64_t window_id, std::int64_t index, std::int64_t ard_id, int ch);
void group_atom(std::int64_t atom_id);
void link_atom_density(const vec<std::string>& domain, const vec<std::int64_t>& source,
                       const vec<std::int64_t>& atomization);
void subtract_reconstruction(std::int64_t atom_id);
void extract_band(std::int64_t atom_id, std::int64_t ard_id);
void extract_band_octave(std::int64_t atom_id, std::int64_t ard_id, double bands_per_octave);
void extract_moving_bands(std::int64_t atom_id);
void extract_moving_bands_octave(std::int64_t atom_id, double bands_per_octave);
void extract_adsr(std::int64_t atom_id);
void extract_filter(std::int64_t atom_id);
void extract_atom_filter(std::int64_t atom_id);
void reconstruct(std::int64_t atom_id, std::int64_t ard_id);
void reconstruct_octave(std::int64_t atom_id, std::int64_t ard_id, double bands_per_octave);
}

namespace play {
void play_audio(std::int64_t audio, double offset, double pos);
void play_atom_set(std::int64_t atom_id, const vec<std::int64_t>& atoms);
void play_residual(std::int64_t atom_id);
}

namespace render {
void render_atom_list(std::int64_t atom_id, std::int64_t width);
void render_waveform(std::int64_t source_id, double x0, double x1, std::int64_t width);
void render_window(std::int64_t window_id, std::int64_t index);
void render_residual(std::int64_t atom_id);
void render_atom_set(std::int64_t atom_id, const vec<std::int64_t>& atoms);
}

namespace synthesizer {
void synth_batch(std::int64_t atom_id, double pos);
}

namespace query {
void read_table(const char* table, const char* parent);
void edit_window(std::int64_t window_id, std::int64_t index, const char* column, double value);
void restore_window(std::int64_t window_id, std::int64_t index);
void edit_dna(std::int64_t dna_id, const char* column, const char* value);
void copy_dna(std::int64_t dna_id);
void clear_cache(const char* table, const char* parent);
void clear_window_extraction();
}

}
