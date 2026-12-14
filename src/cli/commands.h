#pragma once

#include <cstdint>

namespace qstorm::cli {

namespace library {
void ingest_source(const char* directory);
void decode_source(std::int64_t source_id);
}

namespace extract {
void extract_window(std::int64_t source_id, std::int64_t dna_id);
void atomize(std::int64_t window_id, std::int64_t index, std::int64_t ard_id, int ch);
void group_atom(std::int64_t atom_id);
void link_atom_density(const char* domain, const char* source, const char* atomization);
void subtract_reconstruction(std::int64_t atom_id);
void extract_band(std::int64_t atom_id, std::int64_t ard_id);
void extract_band_octave(std::int64_t atom_id, std::int64_t ard_id, double bands_per_octave);
void extract_filter(std::int64_t atom_id);
void extract_adsr(std::int64_t atom_id);
void reconstruct(std::int64_t atom_id, std::int64_t ard_id);
void reconstruct_octave(std::int64_t atom_id, std::int64_t ard_id, double bands_per_octave);
}

namespace play {
void play_audio(std::int64_t audio, double offset, double pos);
void play_atom_set(std::int64_t atom_id, const char* atom_list);
void     play_residual(std::int64_t atom_id);
void     play_batch(std::int64_t atom_id, const char* shape);
void     play_batch_pos(std::int64_t atom_id, const char* shape, double pos);
}

namespace render {
void render_atom_list(std::int64_t atom_id, std::int64_t width);
void render_atom_batch(std::int64_t atom_id, const char* shape);
void render_waveform(std::int64_t source_id, double x0, double x1, std::int64_t width);
void render_window(std::int64_t window_id, std::int64_t index);
void render_residual(std::int64_t atom_id);
void render_atom_set(std::int64_t atom_id, const char* atom_list);
}

namespace synthesizer {
void voice_atom_set(std::int64_t atom_id, const char* atom_list, std::uint8_t mid_ch, double pos);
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
