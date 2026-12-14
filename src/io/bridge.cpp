#include "io/bridge.h"

#include <algorithm>
#include <bit>
#include <cctype>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace qstorm::env {
std::string require(const char* key) {
  const char* value = std::getenv(key);
  return value ? std::string(value) : throw std::runtime_error(std::string("missing: ") + key);
}

static std::filesystem::path resolve(const std::filesystem::path& dotenv) {
  if (dotenv.is_absolute()) return dotenv;
  for (std::filesystem::path dir = std::filesystem::current_path();; dir = dir.parent_path()) {
    if (std::filesystem::exists(dir / dotenv)) return dir / dotenv;
    if (dir == dir.parent_path()) return dotenv;
  }
}

void load(const std::filesystem::path& dotenv) {
  std::ifstream file(resolve(dotenv));
  std::string   line;
  while (std::getline(file, line)) {
    if (line.empty() || line[0] == '#') continue;
    const std::size_t equal = line.find('=');
    if (equal == std::string::npos) continue;
    io::set_env(std::string_view(line).substr(0, equal), std::string_view(line).substr(equal + 1));
  }
}
}

namespace qstorm::io {
vec<char*> argv(vec<std::string>& word) {
  vec<char*> pointer;
  for (std::string& each : word) pointer.push_back(each.data());
  pointer.push_back(nullptr);
  return pointer;
}

std::map<std::string, std::string> probe_field(std::string_view text) {
  std::map<std::string, std::string> field;
  std::size_t                        i0 = 0;
  while (i0 < text.size()) {
    const std::size_t      newline = text.find('\n', i0);
    const std::size_t      i1      = newline == std::string_view::npos ? text.size() : newline;
    const std::string_view line    = text.substr(i0, i1 - i0);
    const std::size_t      equal   = line.find('=');
    std::string_view       value   = line.substr(equal + 1);
    if (value.starts_with('"')) value = value.substr(1, value.size() - 2);
    field.emplace(std::string(line.substr(0, equal)), std::string(value));
    i0 = i1 + 1;
  }
  return field;
}

template <typename T>
std::optional<T>
probe_num(const std::map<std::string, std::string>& field, const std::string& key) {
  const std::string&           text = field.at(key);
  T                            value{};
  const std::from_chars_result read
    = std::from_chars(text.data(), text.data() + text.size(), value);
  std::optional<T> parsed;
  if (read.ec == std::errc{} && value != T{}) parsed = value;
  return parsed;
}

std::string joined_entries(std::span<const std::string_view> entry) {
  std::string joined(entry.front());
  for (std::string_view each : entry.subspan(1)) {
    joined += env::ffmpeg::entry_sep;
    joined += each;
  }
  return joined;
}

exp<Probe, int> probe(const std::filesystem::path& file) {
  using namespace env::ffmpeg;
  const std::string stream_list = joined_entries(env::stream_entry);
  const std::string fmt_list    = joined_entries(env::fmt_entry);
  const std::string entry
    = std::string(stream_section) + stream_list + std::string(fmt_section) + fmt_list;
  vec<std::string> word = env::probe_stream.words({show_entries, entry, file.string()});
  const exp<vec<std::byte>, int> raw = capture(word);
  if (!raw) return std::unexpected(raw.error());
  const std::string_view text(reinterpret_cast<const char*>(raw->data()), raw->size());
  const std::map<std::string, std::string> field = probe_field(text);
  const std::string                        stream(stream_prefix);
  const std::string                        format(fmt_prefix);

  const opt<int>          raw_depth    = probe_num<int>(field, stream + std::string(bprs));
  const opt<int>          sample_depth = probe_num<int>(field, stream + std::string(bps));
  const opt<std::int64_t> stream_rate
    = probe_num<std::int64_t>(field, stream + std::string(bit_rate));
  const opt<std::int64_t> fmt_rate = probe_num<std::int64_t>(field, format + std::string(bit_rate));
  const std::string&      layout   = field.at(stream + std::string(ch_layout));
  const double            sec      = *probe_num<double>(field, format + std::string(duration));

  const Original original{
    .container  = field.at(format + std::string(fmt_name)),
    .codec      = field.at(stream + std::string(codec_name)),
    .sample_fmt = field.at(stream + std::string(sample_fmt)),
    .bit_depth  = raw_depth ? raw_depth : sample_depth,
    .bit_rate   = stream_rate ? stream_rate : fmt_rate,
    .ch_layout  = layout == absent ? std::nullopt : std::optional{layout},
    .length     = sec * 1000.0,
    .size       = *probe_num<std::int64_t>(field, format + std::string(size)),
  };

  const int hz = *probe_num<int>(field, stream + std::string(rate));
  const int c  = *probe_num<int>(field, stream + std::string(channels));
  return Probe{hz / 1000.0, c, original};
}

exp<Pcm, int> transcode(const std::filesystem::path& file, const Probe& probed, int bit_depth) {
  vec<std::string> word = env::ffmpeg::words<env::pcm::shifted>(env::transcode_raw, file.string());
  const exp<vec<std::byte>, int> raw = capture(word);
  if (!raw) return std::unexpected(raw.error());
  const std::size_t              nc     = probed.ch;
  const std::size_t              nx     = raw->size() / sizeof(env::pcm::shifted) / nc;
  const env::pcm::shifted* const sample = reinterpret_cast<const env::pcm::shifted*>(raw->data());
  vvec<std::int64_t>             full(nc, vec<std::int64_t>(nx));
  for (std::size_t i = 0; i < nx; ++i)
    for (std::size_t c = 0; c < nc; ++c) full[c][i] = sample[i * nc + c];

  const Qtz                  x{nx, probed.hz, 0.0};
  const Signal<std::int64_t> wide{full, x, 32, db::wave};
  return wide.as<std::int32_t>(db::wave, bit_depth);
}

bool audio(const std::filesystem::path& file) {
  std::string extension = file.extension().string();
  for (char& letter : extension) letter = std::tolower(std::bit_cast<unsigned char>(letter));
  return std::ranges::contains(env::audioext_passthrough, extension);
}
}
