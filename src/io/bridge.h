#pragma once

#include <sys/types.h>
#include <unistd.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <filesystem>
#include <initializer_list>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>

#include "algorithm/axis_quantizer.h"

namespace qstorm {
namespace env {

namespace var {
inline constexpr const char* python    = "PYTHON";
inline constexpr const char* cache_dir = "CACHE_DIR";
inline constexpr const char* ffmpeg    = "FFMPEG";
inline constexpr const char* ffprobe   = "FFPROBE";
inline constexpr const char* studio    = "STUDIO";
inline constexpr const char* db_url    = "DATABASE_URL";
inline constexpr const char* runtime   = "XDG_RUNTIME_DIR";
}

void        load(const std::filesystem::path& dotenv = ".env");
std::string require(const char* key);

inline constexpr float  play_block = 100;
inline constexpr size_t gain_step  = 500;
inline constexpr int    ingest_bit = 24;

inline constexpr std::string_view pipe_end  = "-";
inline constexpr std::string_view null      = "null";
inline constexpr std::string_view module    = "-m";
inline constexpr std::string_view freesound = "https://freesound.org/s/";
inline constexpr std::string_view described = "__";

namespace control {
inline constexpr std::string_view master = "master";
inline constexpr std::string_view volume = "volume";
inline constexpr std::string_view level  = "level";
inline constexpr std::string_view mono   = "mono";
inline constexpr std::string_view pause  = "pause";
inline constexpr std::string_view stop   = "stop";
inline constexpr std::string_view on     = "1";
}

namespace ffmpeg {
inline constexpr std::string_view log_level      = "-loglevel";
inline constexpr std::string_view error          = "error";
inline constexpr std::string_view hide_banner    = "-hide_banner";
inline constexpr std::string_view select_streams = "-select_streams";
inline constexpr std::string_view first_audio    = "a:0";
inline constexpr std::string_view show_entries   = "-show_entries";
inline constexpr std::string_view stream_section = "stream=";
inline constexpr std::string_view fmt_section    = ":format=";
inline constexpr std::string_view entry_sep      = ",";
inline constexpr std::string_view rate           = "sample_rate";
inline constexpr std::string_view channels       = "channels";
inline constexpr std::string_view codec_name     = "codec_name";
inline constexpr std::string_view sample_fmt     = "sample_fmt";
inline constexpr std::string_view bps            = "bits_per_sample";
inline constexpr std::string_view bprs           = "bits_per_raw_sample";
inline constexpr std::string_view bit_rate       = "bit_rate";
inline constexpr std::string_view ch_layout      = "channel_layout";
inline constexpr std::string_view fmt_name       = "format_name";
inline constexpr std::string_view duration       = "duration";
inline constexpr std::string_view size           = "size";
inline constexpr std::string_view output_fmt     = "-of";
inline constexpr std::string_view flat           = "flat";
inline constexpr std::string_view stream_prefix  = "streams.stream.0.";
inline constexpr std::string_view fmt_prefix     = "format.";
inline constexpr std::string_view absent         = "N/A";
inline constexpr std::string_view input          = "-i";
inline constexpr std::string_view force_fmt      = "-f";
}

namespace pulse {
inline constexpr std::string_view    socket                 = "/pulse/native";
inline constexpr std::string_view    default_sink           = "@DEFAULT_SINK@";
inline constexpr std::string_view    client_key             = "application.name";
inline constexpr std::string_view    client_name            = "qstorm";
inline constexpr std::string_view    media_key              = "media.name";
inline constexpr uint32_t            error                  = 0;
inline constexpr uint32_t            reply                  = 2;
inline constexpr uint32_t            create_playback_stream = 3;
inline constexpr uint32_t            delete_playback_stream = 4;
inline constexpr uint32_t            auth                   = 8;
inline constexpr uint32_t            set_client_name        = 9;
inline constexpr uint32_t            get_sink_info          = 21;
inline constexpr uint32_t            get_playback_latency   = 14;
inline constexpr uint32_t            cork_playback_stream   = 41;
inline constexpr uint32_t            flush_playback_stream  = 42;
inline constexpr uint32_t            request                = 61;
inline constexpr uint32_t            version                = 32;
inline constexpr uint32_t            volume_norm            = 0x10000;
inline constexpr uint8_t             pcm_format             = 7;
inline constexpr uint32_t            control                = 0xFFFFFFFF;
inline constexpr size_t              cookie                 = 256;
inline constexpr size_t              header                 = 20;
inline constexpr size_t              channel_field          = 4;
inline constexpr size_t              error_at               = 11;
inline constexpr size_t              channel_at             = 11;
inline constexpr size_t              request_at             = 16;
inline constexpr size_t              missing_at             = 21;
inline constexpr size_t              name_at                = 15;
inline constexpr size_t              sink_usec_at           = 11;
inline constexpr size_t              write_index_at         = 48;
inline constexpr size_t              read_index_at          = 57;
inline constexpr std::array<int, 13> format_bits            = {
  8, 13, 14, 16, 16, 24, 24, 32, 32, 24, 24, 24, 24,
};

inline constexpr std::array<std::string_view, 27> error_text = {
  "OK",
  "Access denied",
  "Unknown command",
  "Invalid argument",
  "Entity exists",
  "No such entity",
  "Connection refused",
  "Protocol error",
  "Timeout",
  "No authentication key",
  "Internal error",
  "Connection terminated",
  "Entity killed",
  "Invalid server",
  "Module initialization failed",
  "Bad state",
  "No data",
  "Incompatible protocol version",
  "Too large",
  "Not supported",
  "Unknown error code",
  "No such extension",
  "Obsolete functionality",
  "Missing implementation",
  "Client forked",
  "Input/Output error",
  "Device or resource busy",
};
}

namespace ext {
inline constexpr std::string_view flac = ".flac";
inline constexpr std::string_view wav  = ".wav";
inline constexpr std::string_view mp3  = ".mp3";
inline constexpr std::string_view m4a  = ".m4a";
inline constexpr std::string_view aif  = ".aif";
inline constexpr std::string_view aiff = ".aiff";
inline constexpr std::string_view ogg  = ".ogg";
}

namespace bit_depth {  // clang-format off
template <typename T>
consteval std::string_view raw_of();
template <> consteval std::string_view raw_of<int8_t>()  { return "s8";    }
template <> consteval std::string_view raw_of<uint8_t>() { return "u8";    }
template <> consteval std::string_view raw_of<int16_t>() { return "s16le"; }
template <> consteval std::string_view raw_of<int32_t>() { return "s32le"; }
template <> consteval std::string_view raw_of<float>()   { return "f32le"; }
template <> consteval std::string_view raw_of<double>()  { return "f64le"; }
}  // clang-format on

namespace pcm { using shifted = int32_t; }

struct ProcessArg {
  const char*           bin_var;
  vec<std::string_view> opt;

  vec<std::string> words(std::initializer_list<std::string_view> tail) const {
    vec<std::string> word{require(bin_var)};
    for (std::string_view each : opt) word.emplace_back(each);
    for (std::string_view each : tail) word.emplace_back(each);
    return word;
  }
};

namespace ffmpeg {
template <typename T>
vec<std::string> words(const ProcessArg& profile, std::string_view file) {
  return profile.words({file, force_fmt, bit_depth::raw_of<T>(), pipe_end});
}
}

inline const ProcessArg probe_stream{
  .bin_var = var::ffprobe,
  .opt     = {ffmpeg::log_level, ffmpeg::error, ffmpeg::select_streams, ffmpeg::first_audio,
              ffmpeg::output_fmt, ffmpeg::flat}
};

inline constexpr std::array<std::string_view, 8> stream_entry
  = {ffmpeg::rate, ffmpeg::channels, ffmpeg::codec_name, ffmpeg::sample_fmt,
     ffmpeg::bps,  ffmpeg::bprs,     ffmpeg::bit_rate,   ffmpeg::ch_layout};
inline constexpr std::array<std::string_view, 4> fmt_entry
  = {ffmpeg::fmt_name, ffmpeg::duration, ffmpeg::size, ffmpeg::bit_rate};
inline const ProcessArg transcode_raw{
  .bin_var = var::ffmpeg,
  .opt     = {ffmpeg::hide_banner, ffmpeg::log_level, ffmpeg::error, ffmpeg::input}
};
inline constexpr std::array<std::string_view, 7> audioext_passthrough
  = {ext::wav, ext::flac, ext::mp3, ext::m4a, ext::aif, ext::aiff, ext::ogg};
}

using pcmvec  = vec<env::pcm::shifted>;
using pcmspan = std::span<const env::pcm::shifted>;

namespace io {
struct Original {
  std::string                container;
  std::string                codec;
  std::string                sample_fmt;
  std::optional<int>         bit_depth;
  std::optional<int64_t>     bit_rate;
  std::optional<std::string> ch_layout;
  double                     length;
  int64_t                    size;
};

struct Probe {
  double   hz;
  int      ch;
  Original org;
};

struct SinkSpec {
  double       hz;
  size_t       ch;
  int          bit_depth;
  vec<uint8_t> pos;
};

namespace linux {
const std::error_category&               pulse_category();
std::expected<int, std::error_code>      pulse_connect();
std::expected<SinkSpec, std::error_code> pipewire_pulse();

std::expected<uint32_t, std::error_code>
pulse_create_playback(int fd, const SinkSpec& spec, size_t& credit);
void pulse_write(int fd, uint32_t ch, std::span<const std::byte> byte, size_t& credit);
std::expected<void, std::error_code> pulse_cork(int fd, uint32_t ch, bool cork, size_t& credit);
std::expected<void, std::error_code> pulse_flush(int fd, uint32_t ch, size_t& credit);
std::expected<double, std::error_code>
pulse_output_delay(int fd, uint32_t ch, const SinkSpec& spec, size_t& credit);
std::expected<void, std::error_code> pulse_delete(int fd, uint32_t ch, size_t& credit);
}

inline thread_local std::FILE* output = stdout;

vec<char*> argv(vec<std::string>& word);
pid_t      spawn(vec<std::string>& word, int child_end, int child_fd, int parent_end);
std::expected<vec<std::byte>, int> capture(vec<std::string>& word);

std::expected<Probe, int> probe(const std::filesystem::path& file);
std::expected<Pcm, int>   transcode(const std::filesystem::path& file, const Probe& probed);
bool                      audio(const std::filesystem::path& file);

int              listen_engine(std::string_view name);
vec<std::string> receive_words(int fd);
size_t           available_memory();

inline pid_t studio(std::string_view engine, int lifeline_read, int lifeline_write) {
  vec<std::string> word{env::require(env::var::python), std::string(env::module),
                        env::require(env::var::studio), std::string(engine)};
  return spawn(word, lifeline_read, STDIN_FILENO, lifeline_write);
}

inline std::string path(int64_t id, std::string_view ext) {
  return env::require(env::var::cache_dir) + "/" + std::to_string(id) + std::string(ext);
}
}

}
