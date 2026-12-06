#include "io/bridge.h"

#include <fcntl.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

extern char** environ;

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
    const size_t equal = line.find('=');
    if (equal == std::string::npos) continue;
    ::setenv(line.substr(0, equal).c_str(), line.substr(equal + 1).c_str(), 0);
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

pid_t spawn(vec<std::string>& word, int child_end, int child_fd, int parent_end) {
  posix_spawn_file_actions_t action;
  posix_spawn_file_actions_init(&action);
  posix_spawn_file_actions_adddup2(&action, STDERR_FILENO, STDOUT_FILENO);
  posix_spawn_file_actions_adddup2(&action, child_end, child_fd);
  posix_spawn_file_actions_addclose(&action, parent_end);
  vec<char*> args = argv(word);
  pid_t      pid;
  posix_spawnp(&pid, args.front(), &action, nullptr, args.data(), environ);
  posix_spawn_file_actions_destroy(&action);
  ::close(child_end);
  return pid;
}

std::expected<vec<std::byte>, int> capture(vec<std::string>& word) {
  int pipe_fd[2];
  ::pipe2(pipe_fd, O_CLOEXEC);
  const pid_t                    pid = spawn(word, pipe_fd[1], STDOUT_FILENO, pipe_fd[0]);
  vec<std::byte>                 output;
  std::array<std::byte, 1 << 16> chunk;
  for (ssize_t got = ::read(pipe_fd[0], chunk.data(), chunk.size()); got > 0;
       got         = ::read(pipe_fd[0], chunk.data(), chunk.size()))
    output.insert(output.end(), chunk.begin(), chunk.begin() + got);
  ::close(pipe_fd[0]);
  int status;
  waitpid(pid, &status, 0);
  const int code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
  if (code != 0) return std::unexpected(code);
  return output;
}

std::map<std::string, std::string> probe_field(std::string_view text) {
  std::map<std::string, std::string> field;
  size_t                             i0 = 0;
  while (i0 < text.size()) {
    const size_t           newline = text.find('\n', i0);
    const size_t           i1      = newline == std::string_view::npos ? text.size() : newline;
    const std::string_view line    = text.substr(i0, i1 - i0);
    const size_t           equal   = line.find('=');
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
  std::optional<T> found;
  if (read.ec == std::errc{} && value != T{}) found = value;
  return found;
}

std::string joined_entries(std::span<const std::string_view> entry) {
  std::string joined(entry.front());
  for (std::string_view each : entry.subspan(1)) {
    joined += env::ffmpeg::entry_sep;
    joined += each;
  }
  return joined;
}

std::expected<Probe, int> probe(const std::filesystem::path& file) {
  using namespace env::ffmpeg;
  const std::string stream_list = joined_entries(env::stream_entry);
  const std::string fmt_list    = joined_entries(env::fmt_entry);
  const std::string entry
    = std::string(stream_section) + stream_list + std::string(fmt_section) + fmt_list;
  vec<std::string> word = env::probe_stream.words({show_entries, entry, file.string()});
  const std::expected<vec<std::byte>, int> output = capture(word);
  if (!output) return std::unexpected(output.error());
  const std::string_view text(reinterpret_cast<const char*>(output->data()), output->size());
  const std::map<std::string, std::string> field = probe_field(text);
  const std::string                        stream(stream_prefix);
  const std::string                        format(fmt_prefix);

  const std::optional<int>     raw_depth    = probe_num<int>(field, stream + std::string(bprs));
  const std::optional<int>     sample_depth = probe_num<int>(field, stream + std::string(bps));
  const std::optional<int64_t> stream_rate
    = probe_num<int64_t>(field, stream + std::string(bit_rate));
  const std::optional<int64_t> fmt_rate = probe_num<int64_t>(field, format + std::string(bit_rate));
  const std::string&           layout   = field.at(stream + std::string(ch_layout));
  const double                 sec      = *probe_num<double>(field, format + std::string(duration));

  const Original original{
    .container  = field.at(format + std::string(fmt_name)),
    .codec      = field.at(stream + std::string(codec_name)),
    .sample_fmt = field.at(stream + std::string(sample_fmt)),
    .bit_depth  = raw_depth ? raw_depth : sample_depth,
    .bit_rate   = stream_rate ? stream_rate : fmt_rate,
    .ch_layout  = layout == absent ? std::nullopt : std::optional{layout},
    .length     = sec * 1000.0,
    .size       = *probe_num<int64_t>(field, format + std::string(size)),
  };

  const int hz = *probe_num<int>(field, stream + std::string(rate));
  const int c  = *probe_num<int>(field, stream + std::string(channels));
  return Probe{hz / 1000.0, c, original};
}

std::expected<Pcm, int> transcode(const std::filesystem::path& file, const Probe& probed) {
  vec<std::string> word = env::ffmpeg::words<env::pcm::shifted>(env::transcode_raw, file.string());
  const std::expected<vec<std::byte>, int> output = capture(word);
  if (!output) return std::unexpected(output.error());
  const size_t                   nc = static_cast<size_t>(probed.ch);
  const size_t                   nx = output->size() / sizeof(env::pcm::shifted) / nc;
  const env::pcm::shifted* const sample
    = reinterpret_cast<const env::pcm::shifted*>(output->data());
  vvec<int64_t> full(nc, vec<int64_t>(nx));
  for (size_t i = 0; i < nx; ++i)
    for (size_t c = 0; c < nc; ++c) full[c][i] = sample[i * nc + c];

  const Qtz               x{nx, probed.hz, 0.0};
  const Qtz               nyquist = Qtz::nyquist(probed.hz);
  const Spectrum<int64_t> wide{full, x, 32, db::wave, nyquist};
  return wide.as<int32_t>(db::wave, env::ingest_bit);
}

bool audio(const std::filesystem::path& file) {
  std::string extension = file.extension().string();
  for (char& letter : extension)
    letter = static_cast<char>(std::tolower(static_cast<unsigned char>(letter)));
  return std::ranges::contains(env::audioext_passthrough, extension);
}

int listen_engine(std::string_view name) {
  const int listener = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (listener < 0) throw std::system_error(errno, std::system_category(), "listen_engine");
  sockaddr_un address{};
  address.sun_family = AF_UNIX;
  std::ranges::copy(name, address.sun_path + 1);
  const socklen_t size = offsetof(sockaddr_un, sun_path) + 1 + name.size();
  if (::bind(listener, reinterpret_cast<const sockaddr*>(&address), size) != 0
      || ::listen(listener, SOMAXCONN) != 0) {
    const int error = errno;
    ::close(listener);
    throw std::system_error(error, std::system_category(), "listen_engine");
  }
  return listener;
}

vec<std::string> receive_words(int fd) {
  std::string               text;
  std::array<char, 1 << 16> chunk;
  for (ssize_t got = ::read(fd, chunk.data(), chunk.size()); got > 0;
       got         = ::read(fd, chunk.data(), chunk.size()))
    text.append(chunk.data(), got);
  vec<std::string> word;
  size_t           i0 = 0;
  for (size_t i1 = text.find('\0'); i1 != std::string::npos; i1 = text.find('\0', i0)) {
    word.push_back(text.substr(i0, i1 - i0));
    i0 = i1 + 1;
  }
  word.push_back(text.substr(i0));
  return word;
}

static size_t machine_available_memory() {
  std::ifstream meminfo("/proc/meminfo");
  std::string   key;
  size_t        kb;
  while (meminfo >> key >> kb) {
    if (key == "MemAvailable:") return kb * 1024;
    meminfo.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
  }
  std::unreachable();
}

size_t available_memory() {
  size_t        available = machine_available_memory();
  std::ifstream membership("/proc/self/cgroup");
  std::string   line;
  std::getline(membership, line);
  const std::filesystem::path root  = "/sys/fs/cgroup";
  std::filesystem::path       group = root / line.substr(line.find("::/") + 3);
  for (; group != root; group = group.parent_path()) {
    std::ifstream limit_file(group / "memory.max");
    std::ifstream usage_file(group / "memory.current");
    std::string   limit;
    size_t        usage;
    limit_file >> limit;
    usage_file >> usage;
    if (limit == "max") continue;
    const size_t cap = std::stoull(limit);
    available        = std::min(available, cap - std::min(cap, usage));
  }
  return available;
}
}

namespace qstorm::io::linux {
struct PulseCategory : std::error_category {
  const char* name() const noexcept override { return "pulse"; }
  std::string message(int code) const override { return std::string(env::pulse::error_text[code]); }
};

const std::error_category& pulse_category() {
  static const PulseCategory category;
  return category;
}

static void put_raw(std::string& packet, uint32_t value) {
  for (int shift = 24; shift >= 0; shift -= 8) packet += static_cast<char>(value >> shift);
}

static void put_u32(std::string& packet, uint32_t value) {
  packet += 'L';
  put_raw(packet, value);
}

static void put_text(std::string& packet, std::string_view value) {
  packet += 't';
  packet += value;
  packet += '\0';
}

static void put_bytes(std::string& packet, std::string_view value) {
  packet += 'x';
  put_raw(packet, value.size());
  packet += value;
}

static uint32_t read_raw(const std::string& packet, size_t at) {
  uint32_t value = 0;
  for (size_t i = 0; i < 4; ++i) value = value << 8 | static_cast<uint8_t>(packet[at + i]);
  return value;
}

static uint64_t read_wide(const std::string& packet, size_t at) {
  const uint64_t high = read_raw(packet, at);
  const uint64_t low  = read_raw(packet, at + 4);
  return high << 32 | low;
}

static void put_u8(std::string& packet, uint8_t value) {
  packet += 'B';
  packet += static_cast<char>(value);
}

static void put_bool(std::string& packet, bool value) { packet += value ? '1' : '0'; }

static void put_sample_spec(std::string& packet, uint8_t format, uint8_t channel, uint32_t rate) {
  packet += 'a';
  packet += static_cast<char>(format);
  packet += static_cast<char>(channel);
  put_raw(packet, rate);
}

static void put_channel_map(std::string& packet, const vec<uint8_t>& position) {
  packet += 'm';
  packet += static_cast<char>(position.size());
  for (uint8_t each : position) packet += static_cast<char>(each);
}

static void put_cvolume(std::string& packet, size_t channel, uint32_t volume) {
  packet += 'v';
  packet += static_cast<char>(channel);
  for (size_t c = 0; c < channel; ++c) put_raw(packet, volume);
}

static void put_proplist(std::string& packet, std::string_view key, std::string_view value) {
  const std::string text = std::string(value) + '\0';
  packet += 'P';
  put_text(packet, key);
  put_u32(packet, text.size());
  put_bytes(packet, text);
  packet += 'N';
}

static void pulse_send(int fd, uint32_t channel, std::string_view payload) {
  std::string frame;
  put_raw(frame, payload.size());
  put_raw(frame, channel);
  put_raw(frame, 0);
  put_raw(frame, 0);
  put_raw(frame, 0);
  frame += payload;
  for (size_t sent = 0; sent < frame.size();) {
    const ssize_t written = ::write(fd, frame.data() + sent, frame.size() - sent);
    sent += static_cast<size_t>(written);
  }
}

static std::expected<std::string, std::error_code> pulse_packet(int fd) {
  std::string header(env::pulse::header, '\0');
  std::string packet;
  uint32_t    channel = 0;
  while (channel != env::pulse::control) {
    const ssize_t received = ::recv(fd, header.data(), header.size(), MSG_WAITALL);
    if (received != static_cast<ssize_t>(header.size()))
      return std::unexpected(std::make_error_code(std::errc::connection_reset));
    packet.assign(read_raw(header, 0), '\0');
    ::recv(fd, packet.data(), packet.size(), MSG_WAITALL);
    channel = read_raw(header, env::pulse::channel_field);
  }
  return packet;
}

static std::expected<std::string, std::error_code> pulse_reply(int fd, size_t& credit) {
  while (true) {
    const std::expected<std::string, std::error_code> packet = pulse_packet(fd);
    if (!packet) return std::unexpected(packet.error());
    const uint32_t command = read_raw(*packet, 1);
    if (command == env::pulse::request) credit += read_raw(*packet, env::pulse::request_at);
    if (command == env::pulse::reply) return *packet;
    if (command == env::pulse::error) {
      const int code = read_raw(*packet, env::pulse::error_at);
      return std::unexpected(std::error_code(code, pulse_category()));
    }
  }
}

static std::expected<std::string, std::error_code>
pulse_request(int fd, const std::string& payload, size_t& credit) {
  pulse_send(fd, env::pulse::control, payload);
  return pulse_reply(fd, credit);
}

static void pulse_await_request(int fd, size_t& credit) {
  const size_t before = credit;
  while (credit == before) {
    const std::string packet  = pulse_packet(fd).value();
    const uint32_t    command = read_raw(packet, 1);
    if (command == env::pulse::request) credit += read_raw(packet, env::pulse::request_at);
  }
}

std::expected<int, std::error_code> pulse_connect() {
  const std::string path = env::require(env::var::runtime) + std::string(env::pulse::socket);
  sockaddr_un       address{};
  address.sun_family = AF_UNIX;
  std::ranges::copy(path, address.sun_path);
  const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (::connect(fd, reinterpret_cast<const sockaddr*>(&address), sizeof address) != 0) {
    const std::error_code error(errno, std::system_category());
    ::close(fd);
    return std::unexpected(error);
  }
  size_t credit = 0;

  std::string auth;
  put_u32(auth, env::pulse::auth);
  put_u32(auth, 0);
  put_u32(auth, env::pulse::version);
  put_bytes(auth, std::string(env::pulse::cookie, '\0'));
  const std::expected<std::string, std::error_code> authed = pulse_request(fd, auth, credit);
  if (!authed) {
    ::close(fd);
    return std::unexpected(authed.error());
  }

  std::string client;
  put_u32(client, env::pulse::set_client_name);
  put_u32(client, 1);
  put_proplist(client, env::pulse::client_key, env::pulse::client_name);
  const std::expected<std::string, std::error_code> named = pulse_request(fd, client, credit);
  if (!named) {
    ::close(fd);
    return std::unexpected(named.error());
  }
  return fd;
}

std::expected<SinkSpec, std::error_code> pipewire_pulse() {
  const std::expected<int, std::error_code> fd = pulse_connect();
  if (!fd) return std::unexpected(fd.error());
  size_t credit = 0;

  std::string sink;
  put_u32(sink, env::pulse::get_sink_info);
  put_u32(sink, 2);
  put_u32(sink, env::pulse::control);
  put_text(sink, env::pulse::default_sink);
  const std::expected<std::string, std::error_code> reply = pulse_request(*fd, sink, credit);
  ::close(*fd);
  if (!reply) return std::unexpected(reply.error());

  const size_t   description_at = reply->find('\0', env::pulse::name_at) + 1;
  const size_t   spec_at        = reply->find('\0', description_at) + 1;
  const uint8_t  format         = (*reply)[spec_at + 1];
  const uint8_t  channels       = (*reply)[spec_at + 2];
  const uint32_t rate           = read_raw(*reply, spec_at + 3);
  const size_t   map_at         = spec_at + 7;
  const uint8_t  mapped         = (*reply)[map_at + 1];
  vec<uint8_t>   position;
  for (size_t c = 0; c < mapped; ++c) position.push_back((*reply)[map_at + 2 + c]);
  return SinkSpec{rate / 1000.0, channels, env::pulse::format_bits[format], position};
}

std::expected<uint32_t, std::error_code>
pulse_create_playback(int fd, const SinkSpec& spec, size_t& credit) {
  const size_t   frame    = spec.ch * sizeof(env::pcm::shifted);
  const size_t   frames   = std::lround(env::play_block * spec.hz);
  const uint32_t block    = frames * frame;
  const uint32_t tlength  = 2 * block;
  const uint32_t rate     = std::lround(spec.hz * 1000.0);
  const uint8_t  channels = spec.ch;

  std::string stream;
  put_u32(stream, env::pulse::create_playback_stream);
  put_u32(stream, 3);
  put_sample_spec(stream, env::pulse::pcm_format, channels, rate);
  put_channel_map(stream, spec.pos);
  put_u32(stream, env::pulse::control);
  put_text(stream, env::pulse::default_sink);
  put_u32(stream, tlength);
  put_bool(stream, false);
  put_u32(stream, tlength);
  put_u32(stream, block);
  put_u32(stream, block);
  put_u32(stream, 0);
  put_cvolume(stream, spec.ch, env::pulse::volume_norm);
  put_bool(stream, false);
  put_bool(stream, false);
  put_bool(stream, false);
  put_bool(stream, false);
  put_bool(stream, false);
  put_bool(stream, false);
  put_bool(stream, false);
  put_bool(stream, false);
  put_bool(stream, false);
  put_proplist(stream, env::pulse::media_key, env::pulse::client_name);
  put_bool(stream, false);
  put_bool(stream, false);
  put_bool(stream, false);
  put_bool(stream, false);
  put_bool(stream, false);
  put_bool(stream, false);
  put_bool(stream, false);
  put_u8(stream, 0);

  const std::expected<std::string, std::error_code> reply = pulse_request(fd, stream, credit);
  if (!reply) return std::unexpected(reply.error());
  credit += read_raw(*reply, env::pulse::missing_at);
  return read_raw(*reply, env::pulse::channel_at);
}

void pulse_write(int fd, uint32_t channel, std::span<const std::byte> byte, size_t& credit) {
  for (size_t sent = 0; sent < byte.size();) {
    while (credit == 0) pulse_await_request(fd, credit);
    const size_t           n = std::min(credit, byte.size() - sent);
    const std::string_view chunk(reinterpret_cast<const char*>(byte.data() + sent), n);
    pulse_send(fd, channel, chunk);
    credit -= n;
    sent += n;
  }
}

static std::expected<void, std::error_code>
pulse_stream_command(int fd, uint32_t command, uint32_t channel, size_t& credit) {
  std::string payload;
  put_u32(payload, command);
  put_u32(payload, 4);
  put_u32(payload, channel);
  const std::expected<std::string, std::error_code> reply = pulse_request(fd, payload, credit);
  if (!reply) return std::unexpected(reply.error());
  return {};
}

std::expected<void, std::error_code>
pulse_cork(int fd, uint32_t channel, bool cork, size_t& credit) {
  std::string payload;
  put_u32(payload, env::pulse::cork_playback_stream);
  put_u32(payload, 4);
  put_u32(payload, channel);
  put_bool(payload, cork);
  const std::expected<std::string, std::error_code> reply = pulse_request(fd, payload, credit);
  if (!reply) return std::unexpected(reply.error());
  return {};
}

std::expected<void, std::error_code> pulse_flush(int fd, uint32_t channel, size_t& credit) {
  return pulse_stream_command(fd, env::pulse::flush_playback_stream, channel, credit);
}

std::expected<double, std::error_code>
pulse_output_delay(int fd, uint32_t channel, const SinkSpec& spec, size_t& credit) {
  std::string payload;
  put_u32(payload, env::pulse::get_playback_latency);
  put_u32(payload, 5);
  put_u32(payload, channel);
  payload += 'T';
  put_raw(payload, 0);
  put_raw(payload, 0);
  const std::expected<std::string, std::error_code> reply = pulse_request(fd, payload, credit);
  if (!reply) return std::unexpected(reply.error());

  const double  sink_ms  = read_wide(*reply, env::pulse::sink_usec_at) / 1000.0;
  const int64_t written  = read_wide(*reply, env::pulse::write_index_at);
  const int64_t read     = read_wide(*reply, env::pulse::read_index_at);
  const double  frame    = spec.ch * sizeof(env::pcm::shifted);
  const double  buffered = (written - read) / frame / spec.hz;
  return sink_ms + buffered;
}

std::expected<void, std::error_code> pulse_delete(int fd, uint32_t channel, size_t& credit) {
  return pulse_stream_command(fd, env::pulse::delete_playback_stream, channel, credit);
}
}
