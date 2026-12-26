#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <system_error>

#include "algorithm/axis_quantizer.h"
#include "algorithm/axis_signal.h"
#include "algorithm/dsp_transform.h"
#include "synth/midi_control.h"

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
template <> consteval std::string_view raw_of<std::int8_t>()   { return "s8";    }
template <> consteval std::string_view raw_of<std::uint8_t>()  { return "u8";    }
template <> consteval std::string_view raw_of<std::int16_t>()  { return "s16le"; }
template <> consteval std::string_view raw_of<std::int32_t>()  { return "s32le"; }
template <> consteval std::string_view raw_of<float>()         { return "f32le"; }
template <> consteval std::string_view raw_of<double>()        { return "f64le"; }
}  // clang-format on

namespace pcm { using shifted = std::int32_t; }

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

template <typename T, typename Code = std::error_code>
using exp = std::expected<T, Code>;

namespace io {
struct Original {
  std::string       container;
  std::string       codec;
  std::string       sample_fmt;
  opt<int>          bit_depth;
  opt<std::int64_t> bit_rate;
  opt<std::string>  ch_layout;
  double            length;
  std::int64_t      size;
};

struct Probe {
  std::int64_t     id;
  std::string      domain;
  std::string      origin;
  opt<std::string> uploader;
  opt<std::string> title;
  std::string      url;
  double           hz;
  int              channels;
  Original         original;
};

ms                   monotonic();
void                 set_env(std::string_view key, std::string_view value);
bool                 stdin_ready(int timeout);
std::string          stdin_line();
std::size_t          page_size();
std::uint64_t        thread_id();
std::uint64_t        process_id();
std::span<std::byte> map_private(const std::filesystem::path& file);
void                 unmap_private(std::span<std::byte> mapped);

struct File {
 private:
  struct Impl;
  std::unique_ptr<Impl> impl;

 public:
  File();
  ~File();

  File(const File&)            = delete;
  File& operator=(const File&) = delete;
  File(File&&) noexcept;
  File& operator=(File&&) noexcept;

  exp<void> create(const std::filesystem::path& path);
  void      close();
  bool      in_use() const noexcept { return impl != nullptr; }
  exp<void> write(std::span<const std::byte> bytes, opt<std::size_t> offset = std::nullopt) const;
};

namespace engine {
struct Client {
 private:
  struct Impl;
  std::unique_ptr<Impl> impl;

  friend struct Server;

 public:
  Client();
  ~Client();

  Client(const Client&)            = delete;
  Client& operator=(const Client&) = delete;
  Client(Client&&) noexcept;
  Client& operator=(Client&&) noexcept;

  bool             in_use() const noexcept { return impl != nullptr; }
  vec<std::string> receive_words() const;
  void             write_text(std::string_view text) const;
  std::FILE*       release_stream();
  void             close();
};

struct Server {
 private:
  struct Impl;
  std::unique_ptr<Impl> impl;

 public:
  Server();
  ~Server();

  Server(const Server&)            = delete;
  Server& operator=(const Server&) = delete;
  Server(Server&&) noexcept;
  Server& operator=(Server&&) noexcept;

  exp<void>   start(std::string_view name);
  opt<Client> accept();
  void        close();
  bool        in_use() const noexcept { return impl != nullptr; }
};
}

namespace midi {
struct Endpoint {
  std::string id;
  std::string name;
  bool        ump = false;
};

vec<Endpoint> available_endpoint();

struct Port {
 private:
  struct Impl;
  std::unique_ptr<Impl> impl;

 public:
  Port();
  ~Port();

  Port(const Port&)            = delete;
  Port& operator=(const Port&) = delete;
  Port(Port&&) noexcept;
  Port& operator=(Port&&) noexcept;

  exp<void>     open(std::string_view id);
  void          close();
  bool          in_use() const noexcept { return impl != nullptr; }
  opt<Endpoint> endpoint() const;
  std::size_t   poll(std::span<synth::midi::Event> dst);
};

template <typename S>
concept EventSource = requires(S& s, std::span<synth::midi::Event> dst) {
  { s.poll(dst) } -> std::same_as<std::size_t>;
};

static_assert(EventSource<Port>);
}

inline thread_local std::FILE* output = stdout;
vec<char*>                     argv(vec<std::string>& word);
exp<vec<std::byte>, int>       capture(vec<std::string>& word);
exp<Probe, int>                probe(const std::filesystem::path& file);
exp<Pcm, int> transcode(const std::filesystem::path& file, const Probe& probed, int bit_depth);
bool          audio(const std::filesystem::path& file);
std::size_t   available_memory();

void write_spectrum(const algorithm::TimeFrequency& tf);
void write_waveform(const vec<Level>& level, double x0, double x1, std::size_t col);
void write_atom_list(const Qtz& qx, double floor, int bits, std::size_t col,
                     std::span<const std::array<double, 4>> key, const vvec<>& activation);

inline std::string path(std::int64_t id, std::string_view ext) {
  return env::require(env::var::cache_dir) + "/" + std::to_string(id) + std::string(ext);
}
}

}
