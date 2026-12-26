#include "io/bridge.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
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

#include "algorithm/axis_spectrum.h"
#include "algorithm/math_scalar.h"
#include "io/plot_waveform.h"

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

  const std::filesystem::path folder = file.parent_path();
  const std::string           domain = folder.filename().string();
  const std::string           origin = folder.parent_path().filename().string();
  const std::string           stem   = file.stem().string();
  const std::size_t           i0     = stem.find(env::described);
  const std::int64_t          id     = std::stoll(stem.substr(0, i0));
  const std::size_t           i1     = i0 == std::string::npos
                                       ? std::string::npos
                                       : stem.find(env::described, i0 + env::described.size());
  opt<std::string>            uploader;
  opt<std::string>            title;
  if (i1 != std::string::npos) {
    uploader = stem.substr(i0 + env::described.size(), i1 - i0 - env::described.size());
    title    = stem.substr(i1 + env::described.size());
  }
  const std::string url = std::string(env::freesound) + std::to_string(id) + "/";

  const int hz = *probe_num<int>(field, stream + std::string(rate));
  const int c  = *probe_num<int>(field, stream + std::string(channels));
  return Probe{id, domain, origin, uploader, title, url, hz / 1000.0, c, original};
}

exp<Pcm, int> transcode(const std::filesystem::path& file, const Probe& probed, int bit_depth) {
  vec<std::string> word = env::ffmpeg::words<env::pcm::shifted>(env::transcode_raw, file.string());
  const exp<vec<std::byte>, int> raw = capture(word);
  if (!raw) return std::unexpected(raw.error());
  const std::size_t              nc     = probed.channels;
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

static void write_axis(const Qtz& axis) {
  std::fwrite(&axis.n, sizeof axis.n, 1, output);
  std::fwrite(&axis.rho, sizeof axis.rho, 1, output);
  std::fwrite(&axis.pos, sizeof axis.pos, 1, output);
}

static void write_spectrum_header(const Qtz& qx, std::uint64_t n_band, std::uint8_t log_freq) {
  write_axis(qx);
  std::fwrite(&n_band, sizeof n_band, 1, output);
  std::fwrite(&log_freq, sizeof log_freq, 1, output);
}

static float floor_db_f(double p, double y0_db) {
  return p > 0.0 ? std::max(db{p, db::pow}[db::log], y0_db) : y0_db;
}

void write_spectrum(const algorithm::TimeFrequency& tf) {
  if (const algorithm::Stft* s = std::get_if<algorithm::Stft>(&tf)) {
    const double y0_db = db{s->y0, db::pow}[db::log];
    write_spectrum_header(s->common.front().qx, s->common.size(), 0);
    for (const algorithm::Stft::Band& each : s->common) write_axis(each.qz);
    for (const algorithm::Stft::Band& each : s->common) {
      vec<float> level;
      level.reserve(each.pow.size());
      for (double p : each.pow) level.push_back(floor_db_f(p, y0_db));
      std::fwrite(level.data(), sizeof(float), level.size(), output);
    }

    return;
  }

  const algorithm::Meyer&  m = std::get<algorithm::Meyer>(tf);
  const algorithm::Shape3D sp{m.audible()};
  write_spectrum_header(sp.x_axis(), 1, 1);
  write_axis(m.head.qz);

  const std::size_t nx    = sp.nx();
  const std::size_t nz    = sp.nz();
  const double      y0_db = sp.y0();
  vec<float>        level;
  level.reserve(nx * nz);
  for (std::size_t t = 0; t < nx; ++t) {
    const algorithm::SpectralShape frame = sp.xz0(t);
    for (std::size_t f = 0; f < nz; ++f) level.push_back(floor_db_f(frame.bin_power(f), y0_db));
  }

  std::fwrite(level.data(), sizeof(float), level.size(), output);
}

void write_waveform(const vec<Level>& level, double x0, double x1, std::size_t col) {
  const Level&      sample  = level.front();
  const double      src_x0  = sample.x0();
  const double      src_x1  = sample.x1();
  const double      view_x0 = std::max(x0, src_x0);
  const double      view_x1 = std::min(x1, src_x1);
  const Level       view    = view_wave(level, view_x0, view_x1, col, 2);
  const double      dx      = sample.x_axis().step();
  const std::size_t nx      = sample[ms{view_x0}, ms{view_x1}].size();
  const double      f_p_col = algorithm::ratio<double>(nx, col);

  const std::array<double, 5> header{src_x0, src_x1, dx, sample.y0(), f_p_col};
  vec                         lane_x;
  for (double x : view.x_axis()) lane_x.push_back(x);

  const std::array<std::uint64_t, 2> shape{view.n_ch() / 2, lane_x.size()};
  std::fwrite(header.data(), sizeof(double), header.size(), output);
  std::fwrite(shape.data(), sizeof(std::uint64_t), shape.size(), output);
  std::fwrite(lane_x.data(), sizeof(double), lane_x.size(), output);

  for (std::size_t c = 0; c < view.n_ch(); ++c) {
    const std::span<const float> row = view.span(c);
    std::fwrite(row.data(), sizeof(float), row.size(), output);
  }
}

void write_atom_list(const Qtz& qx, double floor, int bits, std::size_t col,
                     std::span<const std::array<double, 4>> key, const vvec<>& activation) {
  const std::uint64_t         col_u = col;
  const double                n     = key.size();
  const std::array<double, 4> header{qx.lo(), qx.hi(), floor, n};

  std::fwrite(header.data(), sizeof(double), header.size(), output);
  std::fwrite(&col_u, sizeof(std::uint64_t), 1, output);
  for (const std::array<double, 4>& each : key)
    std::fwrite(each.data(), sizeof(double), each.size(), output);

  const double band_x0 = qx.lo();
  const double band_x1 = qx.hi();
  for (const vec<>& each : activation) {
    const Signal                  act{each, qx, bits, db::pow};
    const Signal                  lane    = sample_peak(act, 2);
    const Signal                  reduced = column_peak(lane, band_x0, band_x1, col, 2);
    const std::span<const double> top     = reduced.span(1);
    const vec<float>              peak(top.begin(), top.end());
    std::fwrite(peak.data(), sizeof(float), col, output);
  }
}
}
