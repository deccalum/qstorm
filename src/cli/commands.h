#pragma once

#include <cstdint>

#include "algorithm/axis_quantizer.h"
#include "synth/mix.h"
#include "synth/voice.h"

namespace qstorm::cli {

namespace library {
void ingest_source(const char* directory);
void decode_source(int64_t source_id);
}

namespace extract {
void root_atom(int64_t source_id, int64_t dna_id);
void atomize(int64_t root_id, int64_t index, int64_t ard_id, int ch);
void group_component(int64_t atom_id);
void link_component_density(const char* domain, const char* source, const char* atomization);
void subtract_reconstruction(int64_t atom_id);
void extract_band(int64_t atom_id, int64_t ard_id);
void extract_filter(int64_t atom_id);
void extract_adsr(int64_t atom_id);
void reconstruct(int64_t atom_id, int64_t ard_id);
}

namespace play {
synth::Mix<synth::Voice> batch_mix(int64_t atom_id, const char* shape);
Spectrum<>               batch_wave(int64_t atom_id, const char* shape);
void                     play_audio(int64_t audio, double offset, double pos);
void                     play_component_set(int64_t atom_id, const char* comp_list);
void                     play_residual(int64_t atom_id);
void                     play_batch(int64_t atom_id, const char* shape);
void                     play_batch_pos(int64_t atom_id, const char* shape, double pos);
}

namespace render {
void render_comp_list(int64_t atom_id, int64_t width);
void render_component_batch(int64_t atom_id, const char* shape);
void render_waveform(int64_t source_id, double x0, double x1, int64_t width);
void render_stft(int64_t root_id, int64_t index);
void render_residual(int64_t atom_id);
void render_component_set(int64_t atom_id, const char* comp_list);
}

namespace synthesizer {
void voice_component_set(int64_t atom_id, const char* comp_list, uint8_t mid_ch, double pos);
}

namespace query {
void read_table(const char* table, const char* parent);
void edit_root(int64_t root_id, int64_t index, const char* column, double value);
void restore_root(int64_t root_id, int64_t index);
void edit_dna(int64_t dna_id, const char* column, const char* value);
void copy_dna(int64_t dna_id);
void clear_cache(const char* table, const char* parent);
void clear_root_extraction();
}

}
