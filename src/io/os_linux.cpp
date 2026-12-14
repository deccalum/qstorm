#include <fcntl.h>
#include <poll.h>
#include <sound/asound.h>
#include <spawn.h>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <set>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>

#include "io/audio_device.h"
#include "io/bridge.h"

extern char** environ;

// ********************************************************
// *** [OS PRIMITIVES] ************************************
// ********************************************************

namespace qstorm::io {
ms monotonic() {
  timespec ts{};
  ::clock_gettime(CLOCK_MONOTONIC, &ts);
  return ms{ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6};
}

void set_env(std::string_view key, std::string_view value) {
  const std::string k(key);
  const std::string v(value);
  ::setenv(k.c_str(), v.c_str(), 0);
}

bool stdin_ready(int timeout) {
  pollfd watch{STDIN_FILENO, POLLIN, 0};
  return ::poll(&watch, 1, timeout) > 0;
}

std::string stdin_line() {
  std::string text;
  char        each = 0;
  while (::read(STDIN_FILENO, &each, 1) == 1 && each != '\n') text += each;
  return text;
}

std::size_t page_size() { return ::sysconf(_SC_PAGESIZE); }

std::uint64_t thread_id() { return ::gettid(); }

std::uint64_t process_id() { return ::getpid(); }

std::span<std::byte> map_private(const std::filesystem::path& file) {
  const std::size_t size  = std::filesystem::file_size(file);
  const int         fd    = ::open(file.c_str(), O_RDONLY | O_CLOEXEC);
  void* const       start = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
  ::close(fd);
  return {reinterpret_cast<std::byte*>(start), size};
}

void unmap_private(std::span<std::byte> mapped) { ::munmap(mapped.data(), mapped.size()); }

struct File::Impl {
  int fd = -1;

  ~Impl() {
    if (fd >= 0) ::close(fd);
  }
};

File::File()                           = default;
File::~File()                          = default;
File::File(File&&) noexcept            = default;
File& File::operator=(File&&) noexcept = default;

exp<void> File::create(const std::filesystem::path& path) {
  if (impl) return std::unexpected(std::make_error_code(std::errc::device_or_resource_busy));
  const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  if (fd < 0) return std::unexpected(std::error_code(errno, std::system_category()));
  impl     = std::make_unique<Impl>();
  impl->fd = fd;
  return {};
}

void File::close() { impl.reset(); }

exp<void> File::write(std::span<const std::byte> bytes, opt<std::size_t> offset) const {
  if (!impl) return std::unexpected(std::make_error_code(std::errc::bad_file_descriptor));
  const std::byte* src = bytes.data();
  std::size_t      pos = offset.value_or(0);
  std::size_t      rem = bytes.size();
  while (rem > 0) {
    const ssize_t n = offset ? ::pwrite(impl->fd, src, rem, pos) : ::write(impl->fd, src, rem);
    if (n <= 0) return std::unexpected(std::error_code(errno, std::system_category()));
    src += n;
    pos += std::size_t(n);
    rem -= std::size_t(n);
  }
  return {};
}

namespace {
pid_t spawn_child(vec<std::string>& word, int child_end, int child_fd, int parent_end) {
  posix_spawn_file_actions_t action;
  posix_spawn_file_actions_init(&action);
  posix_spawn_file_actions_adddup2(&action, STDERR_FILENO, STDOUT_FILENO);
  posix_spawn_file_actions_adddup2(&action, child_end, child_fd);
  posix_spawn_file_actions_addclose(&action, parent_end);
  vec<char*> args = argv(word);
  pid_t      pid  = 0;
  posix_spawnp(&pid, args.front(), &action, nullptr, args.data(), environ);
  posix_spawn_file_actions_destroy(&action);
  ::close(child_end);
  return pid;
}
}

exp<vec<std::byte>, int> capture(vec<std::string>& word) {
  int pipe_fd[2];
  ::pipe2(pipe_fd, O_CLOEXEC);
  const pid_t                    pid = spawn_child(word, pipe_fd[1], STDOUT_FILENO, pipe_fd[0]);
  vec<std::byte>                 captured;
  std::array<std::byte, 1 << 16> chunk;
  for (ssize_t got = ::read(pipe_fd[0], chunk.data(), chunk.size()); got > 0;
       got         = ::read(pipe_fd[0], chunk.data(), chunk.size()))
    captured.insert(captured.end(), chunk.begin(), chunk.begin() + got);
  ::close(pipe_fd[0]);
  int status = 0;
  ::waitpid(pid, &status, 0);
  const int code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
  if (code != 0) return std::unexpected(code);
  return captured;
}

namespace engine {
struct Client::Impl {
  int fd = -1;

  ~Impl() {
    if (fd >= 0) ::close(fd);
  }
};

Client::Client()                             = default;
Client::~Client()                            = default;
Client::Client(Client&&) noexcept            = default;
Client& Client::operator=(Client&&) noexcept = default;

vec<std::string> Client::receive_words() const {
  if (!impl || impl->fd < 0) return {};
  std::string               text;
  std::array<char, 1 << 16> chunk;
  for (ssize_t got = ::read(impl->fd, chunk.data(), chunk.size()); got > 0;
       got         = ::read(impl->fd, chunk.data(), chunk.size()))
    text.append(chunk.data(), got);
  vec<std::string> word;
  std::size_t      i0 = 0;
  for (std::size_t i1 = text.find('\0'); i1 != std::string::npos; i1 = text.find('\0', i0)) {
    word.push_back(text.substr(i0, i1 - i0));
    i0 = i1 + 1;
  }
  word.push_back(text.substr(i0));
  return word;
}

void Client::write_text(std::string_view text) const {
  if (!impl || impl->fd < 0) return;
  for (std::size_t sent = 0; sent < text.size();) {
    const ssize_t n = ::write(impl->fd, text.data() + sent, text.size() - sent);
    if (n <= 0) break;
    sent += n;
  }
}

std::FILE* Client::release_stream() {
  if (!impl || impl->fd < 0) return nullptr;
  const int fd = impl->fd;
  impl->fd     = -1;
  impl.reset();
  return ::fdopen(fd, "w");
}

void Client::close() { impl.reset(); }

struct Server::Impl {
  int   listener   = -1;
  int   lifeline   = -1;
  pid_t studio_pid = -1;

  ~Impl() {
    if (lifeline >= 0) ::close(lifeline);
    if (listener >= 0) ::close(listener);
    if (studio_pid > 0) ::waitpid(studio_pid, nullptr, 0);
  }
};

Server::Server()                             = default;
Server::~Server()                            = default;
Server::Server(Server&&) noexcept            = default;
Server& Server::operator=(Server&&) noexcept = default;

exp<void> Server::start(std::string_view name) {
  if (impl) return std::unexpected(std::make_error_code(std::errc::device_or_resource_busy));
  const int listener = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (listener < 0) return std::unexpected(std::error_code(errno, std::system_category()));
  sockaddr_un address{};
  address.sun_family = AF_UNIX;
  std::ranges::copy(name, address.sun_path + 1);
  const socklen_t size = offsetof(sockaddr_un, sun_path) + 1 + name.size();

  if (::bind(listener, reinterpret_cast<const sockaddr*>(&address), size) != 0
      || ::listen(listener, SOMAXCONN) != 0) {
    const std::error_code err(errno, std::system_category());
    ::close(listener);
    return std::unexpected(err);
  }

  int lifeline[2]{-1, -1};
  if (::pipe2(lifeline, O_CLOEXEC) != 0) {
    const std::error_code err(errno, std::system_category());
    ::close(listener);
    return std::unexpected(err);
  }

  vec<std::string> word{
    env::require(env::var::python),
    std::string(env::module),
    env::require(env::var::studio),
    std::string(name),
  };

  const pid_t studio_pid = spawn_child(word, lifeline[0], STDIN_FILENO, lifeline[1]);

  impl             = std::make_unique<Impl>();
  impl->listener   = listener;
  impl->lifeline   = lifeline[1];
  impl->studio_pid = studio_pid;
  return {};
}

opt<Client> Server::accept() {
  if (!impl || impl->listener < 0) return std::nullopt;

  pollfd watch[2]{
    {impl->listener, POLLIN, 0},
    {impl->lifeline,      0, 0},
  };

  while (true) {
    const int ready = ::poll(watch, 2, -1);
    if (ready < 0) {
      if (errno == EINTR) continue;
      return std::nullopt;
    }

    if (watch[1].revents != 0) return std::nullopt;
    const int fd = ::accept4(impl->listener, nullptr, nullptr, SOCK_CLOEXEC);
    if (fd < 0) {
      if (errno == EINTR) continue;
      return std::nullopt;
    }

    Client client;
    client.impl     = std::make_unique<Client::Impl>();
    client.impl->fd = fd;
    return client;
  }
}

void Server::close() { impl.reset(); }
}

static std::size_t machine_available_memory() {
  std::ifstream meminfo("/proc/meminfo");
  std::string   key;
  std::size_t   kb = 0;

  while (meminfo >> key >> kb) {
    if (key == "MemAvailable:") return kb * 1024;
    meminfo.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
  }

  std::unreachable();
}

std::size_t available_memory() {
  std::size_t   available = machine_available_memory();
  std::ifstream membership("/proc/self/cgroup");
  std::string   line;
  std::getline(membership, line);
  const std::filesystem::path root  = "/sys/fs/cgroup";
  std::filesystem::path       group = root / line.substr(line.find("::/") + 3);

  for (; group != root; group = group.parent_path()) {
    std::ifstream limit_file(group / "memory.max");
    std::ifstream usage_file(group / "memory.current");
    std::string   limit;
    std::size_t   usage = 0;
    limit_file >> limit;
    usage_file >> usage;
    if (limit == "max") continue;
    const std::size_t cap = std::stoull(limit);
    available             = std::min(available, cap - std::min(cap, usage));
  }

  return available;
}

// ********************************************************
// *** [AUDIO SINK]: PULSEAUDIO / PIPEWIRE ****************
// ********************************************************

namespace {
namespace pulse {
inline constexpr std::string_view    socket                 = "/pulse/native";
inline constexpr std::string_view    default_sink           = "@DEFAULT_SINK@";
inline constexpr std::string_view    client_key             = "application.name";
inline constexpr std::string_view    client_name            = "qstorm";
inline constexpr std::string_view    media_key              = "media.name";
inline constexpr std::uint32_t       error                  = 0;
inline constexpr std::uint32_t       reply                  = 2;
inline constexpr std::uint32_t       create_playback_stream = 3;
inline constexpr std::uint32_t       delete_playback_stream = 4;
inline constexpr std::uint32_t       auth                   = 8;
inline constexpr std::uint32_t       set_client_name        = 9;
inline constexpr std::uint32_t       get_sink_info          = 21;
inline constexpr std::uint32_t       get_playback_latency   = 14;
inline constexpr std::uint32_t       cork_playback_stream   = 41;
inline constexpr std::uint32_t       flush_playback_stream  = 42;
inline constexpr std::uint32_t       request                = 61;
inline constexpr std::uint32_t       version                = 32;
inline constexpr std::uint32_t       volume_norm            = 0x10000;
inline constexpr std::uint8_t        pcm_format             = 7;
inline constexpr std::uint32_t       control                = 0xFFFFFFFF;
inline constexpr std::size_t         cookie                 = 256;
inline constexpr std::size_t         header                 = 20;
inline constexpr std::size_t         channel_field          = 4;
inline constexpr std::size_t         error_at               = 11;
inline constexpr std::size_t         channel_at             = 11;
inline constexpr std::size_t         request_at             = 16;
inline constexpr std::size_t         missing_at             = 21;
inline constexpr std::size_t         sink_usec_at           = 11;
inline constexpr std::size_t         write_index_at         = 48;
inline constexpr std::size_t         read_index_at          = 57;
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

struct PulseCategory : std::error_category {
  const char* name() const noexcept override { return "pulse"; }
  std::string message(int code) const override {
    if (code >= 0 && std::size_t(code) < error_text.size()) return std::string(error_text[code]);
    return "Unknown pulse error";
  }
};

const std::error_category& category() {
  static const PulseCategory cat;
  return cat;
}

void put_raw(std::string& packet, std::uint32_t value) {
  for (std::uint8_t byte : synth::midi::u32_bytes_be(value)) packet += std::bit_cast<char>(byte);
}

void put_u32(std::string& packet, std::uint32_t value) {
  packet += 'L';
  put_raw(packet, value);
}

void put_text(std::string& packet, std::string_view value) {
  packet += 't';
  packet += value;
  packet += '\0';
}

void put_bytes(std::string& packet, std::string_view value) {
  packet += 'x';
  put_raw(packet, value.size());
  packet += value;
}

std::uint32_t read_raw(const std::string& packet, std::size_t pos) {
  std::uint32_t value = 0;
  for (std::size_t i = 0; i < 4; ++i)
    value = (value << 8) | std::bit_cast<std::uint8_t>(packet[pos + i]);
  return value;
}

std::uint64_t read_wide(const std::string& packet, std::size_t pos) {
  const std::uint64_t high = read_raw(packet, pos);
  const std::uint64_t low  = read_raw(packet, pos + 4);
  return (high << 32) | low;
}

void put_u8(std::string& packet, std::uint8_t value) {
  packet += 'B';
  packet += std::bit_cast<char>(value);
}

void put_bool(std::string& packet, bool value) { packet += value ? '1' : '0'; }

void put_sample_spec(std::string& packet, std::uint8_t format, std::uint8_t ch,
                     std::uint32_t rate) {
  packet += 'a';
  packet += std::bit_cast<char>(format);
  packet += std::bit_cast<char>(ch);
  put_raw(packet, rate);
}

void put_channel_map(std::string& packet, const vec<std::uint8_t>& pos) {
  packet += 'm';
  const std::uint8_t n = pos.size() & 0xFFu;
  packet += std::bit_cast<char>(n);
  for (std::uint8_t each : pos) packet += std::bit_cast<char>(each);
}

void put_cvolume(std::string& packet, std::size_t ch, std::uint32_t volume) {
  packet += 'v';
  const std::uint8_t n = ch & 0xFFu;
  packet += std::bit_cast<char>(n);
  for (std::size_t c = 0; c < ch; ++c) put_raw(packet, volume);
}

void put_proplist(std::string& packet, std::string_view key, std::string_view value) {
  const std::string text = std::string(value) + '\0';
  packet += 'P';
  put_text(packet, key);
  put_u32(packet, text.size());
  put_bytes(packet, text);
  packet += 'N';
}

void send_frame(int fd, std::uint32_t ch, std::string_view payload) {
  std::string frame;
  put_raw(frame, payload.size());
  put_raw(frame, ch);
  put_raw(frame, 0);
  put_raw(frame, 0);
  put_raw(frame, 0);
  frame += payload;
  for (std::size_t sent = 0; sent < frame.size();) {
    const ssize_t written = ::write(fd, frame.data() + sent, frame.size() - sent);
    if (written <= 0) break;
    sent += written;
  }
}

exp<std::string> recv_packet(int fd) {
  std::string   header_buf(header, '\0');
  std::string   packet;
  std::uint32_t channel = 0;
  while (channel != control) {
    const ssize_t received = ::recv(fd, header_buf.data(), header_buf.size(), MSG_WAITALL);
    if (received < 0 || std::size_t(received) != header_buf.size())
      return std::unexpected(std::make_error_code(std::errc::connection_reset));
    packet.assign(read_raw(header_buf, 0), '\0');
    ::recv(fd, packet.data(), packet.size(), MSG_WAITALL);
    channel = read_raw(header_buf, channel_field);
  }
  return packet;
}

exp<std::string> recv_reply(int fd, std::size_t& credit) {
  while (true) {
    const exp<std::string> packet = recv_packet(fd);
    if (!packet) return std::unexpected(packet.error());
    const std::uint32_t command = read_raw(*packet, 1);
    if (command == request) credit += read_raw(*packet, request_at);
    if (command == reply) return *packet;
    if (command == error) {
      const int code = read_raw(*packet, error_at);
      return std::unexpected(std::error_code(code, category()));
    }
  }
}

exp<std::string> request_reply(int fd, const std::string& payload, std::size_t& credit) {
  send_frame(fd, control, payload);
  return recv_reply(fd, credit);
}

void await_credit(int fd, std::size_t& credit) {
  const std::size_t before = credit;
  while (credit == before) {
    const std::string   packet  = recv_packet(fd).value();
    const std::uint32_t command = read_raw(packet, 1);
    if (command == request) credit += read_raw(packet, request_at);
  }
}

exp<int> connect() {
  const char* runtime_dir = std::getenv(env::var::runtime);
  if (!runtime_dir || runtime_dir[0] == '\0')
    return std::unexpected(std::make_error_code(std::errc::no_such_file_or_directory));

  const std::string path = std::string(runtime_dir) + std::string(socket);
  sockaddr_un       address{};
  address.sun_family = AF_UNIX;
  std::ranges::copy(path, address.sun_path);
  const int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (fd < 0) return std::unexpected(std::error_code(errno, std::system_category()));

  if (::connect(fd, reinterpret_cast<const sockaddr*>(&address), sizeof address) != 0) {
    const std::error_code err(errno, std::system_category());
    ::close(fd);
    return std::unexpected(err);
  }
  std::size_t credit = 0;

  std::string auth_req;
  put_u32(auth_req, auth);
  put_u32(auth_req, 0);
  put_u32(auth_req, version);
  put_bytes(auth_req, std::string(cookie, '\0'));
  const exp<std::string> authed = request_reply(fd, auth_req, credit);
  if (!authed) {
    ::close(fd);
    return std::unexpected(authed.error());
  }

  std::string client_req;
  put_u32(client_req, set_client_name);
  put_u32(client_req, 1);
  put_proplist(client_req, client_key, client_name);
  const exp<std::string> named = request_reply(fd, client_req, credit);

  if (!named) {
    ::close(fd);
    return std::unexpected(named.error());
  }

  return fd;
}

struct TagReader {
  const std::string& packet;
  std::size_t        pos = 0;
  bool               has(std::size_t n) const { return pos + n <= packet.size(); }

  opt<std::uint8_t> tag() {
    if (!has(1)) return std::nullopt;
    return std::bit_cast<std::uint8_t>(packet[pos++]);
  }

  opt<std::uint32_t> get_u32() {
    if (!has(5) || packet[pos] != 'L') return std::nullopt;
    const std::uint32_t v = read_raw(packet, pos + 1);
    pos += 5;
    return v;
  }

  opt<std::uint32_t> get_volume() {
    if (!has(5) || packet[pos] != 'V') return std::nullopt;
    const std::uint32_t v = read_raw(packet, pos + 1);
    pos += 5;
    return v;
  }

  opt<std::uint64_t> get_usec() {
    if (!has(9) || packet[pos] != 'U') return std::nullopt;
    const std::uint64_t v = read_wide(packet, pos + 1);
    pos += 9;
    return v;
  }

  opt<bool> get_bool() {
    if (!has(1)) return std::nullopt;
    const char c = packet[pos++];
    if (c == '1') return true;
    if (c == '0') return false;
    return std::nullopt;
  }

  opt<std::string> get_string() {
    if (!has(1)) return std::nullopt;
    if (packet[pos] == 'N') {
      ++pos;
      return std::string{};
    }

    if (packet[pos] != 't') return std::nullopt;
    ++pos;
    const std::size_t nul = packet.find('\0', pos);
    if (nul == std::string::npos) return std::nullopt;
    std::string s = packet.substr(pos, nul - pos);
    pos           = nul + 1;
    return s;
  }

  bool skip_cvolume() {
    if (!has(2) || packet[pos] != 'v') return false;
    const std::size_t n = std::bit_cast<std::uint8_t>(packet[pos + 1]);
    if (!has(2 + 4 * n)) return false;
    pos += 2 + 4 * n;
    return true;
  }

  opt<std::string> read_proplist_value(std::string_view wanted_key) {
    if (!has(1) || packet[pos] != 'P') return std::nullopt;
    ++pos;
    opt<std::string> matched;
    while (has(1)) {
      if (packet[pos] == 'N') {
        ++pos;
        return matched;
      }

      const opt<std::string> key = get_string();
      if (!key) return std::nullopt;
      const opt<std::uint32_t> n = get_u32();
      if (!n || !has(5) || packet[pos] != 'x') return std::nullopt;
      const std::uint32_t raw_n = read_raw(packet, pos + 1);
      pos += 5;
      if (!has(raw_n)) return std::nullopt;

      if (*key == wanted_key && raw_n > 0) {
        std::size_t text_n = raw_n;
        if (packet[pos + text_n - 1] == '\0') --text_n;
        matched = packet.substr(pos, text_n);
      }

      pos += raw_n;
    }

    return matched;
  }
};

opt<double> parse_ratio_span(std::string_view text) {
  const std::size_t slash = text.find('/');
  if (slash == std::string_view::npos) return std::nullopt;
  double     num = 0.0;
  double     den = 0.0;
  const auto r0  = std::from_chars(text.data(), text.data() + slash, num);
  const auto r1  = std::from_chars(text.data() + slash + 1, text.data() + text.size(), den);
  if (r0.ec != std::errc{} || r1.ec != std::errc{} || !(num > 0.0) || !(den > 0.0))
    return std::nullopt;
  return (num / den) * 1000.0;
}

exp<std::uint32_t> create_playback(int fd, Sink& sink, std::size_t& credit) {
  const std::size_t   frame = sink.nc * sizeof(env::pcm::shifted);
  const std::size_t   n = std::size_t(std::lround(std::max(0.0, double(sink.buffer)) * sink.rho));
  const std::uint32_t buf_byte  = n * frame;
  const std::uint32_t tlength   = buf_byte > 0 ? (2 * buf_byte) : control;
  const std::uint32_t prebuf    = buf_byte > 0 ? buf_byte : control;
  const std::uint32_t minreq    = buf_byte > 0 ? buf_byte : control;
  const std::uint32_t rate      = std::lround(sink.rho * 1000.0);
  const std::uint8_t  nc        = sink.nc & 0xFFu;
  const std::string_view target = sink.name.empty() ? default_sink : std::string_view(sink.name);

  std::string stream;
  put_u32(stream, create_playback_stream);
  put_u32(stream, 3);
  put_sample_spec(stream, pcm_format, nc, rate);
  put_channel_map(stream, sink.pos);
  put_u32(stream, control);
  put_text(stream, target);
  put_u32(stream, tlength);
  put_bool(stream, false);
  put_u32(stream, tlength);
  put_u32(stream, prebuf);
  put_u32(stream, minreq);
  put_u32(stream, 0);
  put_cvolume(stream, sink.nc, volume_norm);
  for (int i = 0; i < 9; ++i) put_bool(stream, false);
  put_proplist(stream, media_key, client_name);
  for (int i = 0; i < 7; ++i) put_bool(stream, false);
  put_u8(stream, 0);

  const exp<std::string> rep = request_reply(fd, stream, credit);
  if (!rep) return std::unexpected(rep.error());
  const std::size_t missing = read_raw(*rep, missing_at);
  credit += missing;
  if (!(double(sink.buffer) > 0.0) && missing > 0 && frame > 0 && sink.rho > 0.0)
    sink.buffer = ms{double(missing) / (2.0 * double(frame) * sink.rho)};
  return read_raw(*rep, channel_at);
}

exp<void> stream_command(int fd, std::uint32_t command, std::uint32_t ch, std::size_t& credit) {
  std::string payload;
  put_u32(payload, command);
  put_u32(payload, 4);
  put_u32(payload, ch);
  const exp<std::string> rep = request_reply(fd, payload, credit);
  if (!rep) return std::unexpected(rep.error());
  return {};
}
}
}

exp<Sink> default_sink() {
  const exp<int> fd = pulse::connect();
  if (!fd) return std::unexpected(fd.error());
  std::size_t credit = 0;
  std::string sink_req;
  pulse::put_u32(sink_req, pulse::get_sink_info);
  pulse::put_u32(sink_req, 2);
  pulse::put_u32(sink_req, pulse::control);
  pulse::put_text(sink_req, pulse::default_sink);
  const exp<std::string> rep = pulse::request_reply(*fd, sink_req, credit);
  ::close(*fd);
  if (!rep) return std::unexpected(rep.error());

  pulse::TagReader         r{*rep, 10};
  const opt<std::uint32_t> index = r.get_u32();
  const opt<std::string>   name  = r.get_string();
  const opt<std::string>   desc  = r.get_string();
  if (!index || !name || !desc || !r.has(7) || (*rep)[r.pos] != 'a')
    return std::unexpected(std::make_error_code(std::errc::protocol_error));

  const std::uint8_t  format = std::bit_cast<std::uint8_t>((*rep)[r.pos + 1]);
  const std::uint8_t  nc     = std::bit_cast<std::uint8_t>((*rep)[r.pos + 2]);
  const std::uint32_t rate   = pulse::read_raw(*rep, r.pos + 3);
  r.pos += 7;

  if (!r.has(2) || (*rep)[r.pos] != 'm')
    return std::unexpected(std::make_error_code(std::errc::protocol_error));
  const std::uint8_t mapped = std::bit_cast<std::uint8_t>((*rep)[r.pos + 1]);
  r.pos += 2;
  if (!r.has(mapped)) return std::unexpected(std::make_error_code(std::errc::protocol_error));
  vec<std::uint8_t> position;
  position.reserve(mapped);
  for (std::size_t c = 0; c < mapped; ++c)
    position.push_back(std::bit_cast<std::uint8_t>((*rep)[r.pos++]));

  Sink sink{};
  sink.name        = *name;
  sink.description = *desc;
  sink.rho         = rate / 1000.0;
  sink.nc          = nc;
  sink.bit_depth   = format < pulse::format_bits.size() ? pulse::format_bits[format] : 32;
  sink.pos         = std::move(position);

  const bool header_ok
    = r.get_u32() && r.skip_cvolume() && r.get_bool() && r.get_u32() && r.get_string();
  if (header_ok) {
    const opt<std::uint64_t> lat_us = r.get_usec();
    if (lat_us) sink.latency = ms{*lat_us / 1000.0};
    if (r.get_string() && r.get_u32()) {
      const opt<std::string>   node_lat = r.read_proplist_value("node.latency");
      const opt<std::uint64_t> conf_us  = r.get_usec();

      if (r.get_volume() && r.get_u32()) {
        if (const opt<std::uint32_t> vol_steps = r.get_u32(); vol_steps && *vol_steps > 0)
          sink.volume_step = *vol_steps;
      }

      if (conf_us && *conf_us > 0)
        sink.buffer = ms{*conf_us / 1000.0};
      else if (node_lat) {
        if (const opt<double> parsed = pulse::parse_ratio_span(*node_lat))
          sink.buffer = ms{*parsed};
      }

      else if (lat_us && *lat_us > 0) { sink.buffer = ms{*lat_us / 1000.0}; }
    }
  }

  return sink;
}

struct Sink::Impl {
  int           fd     = -1;
  std::uint32_t ch     = pulse::control;
  std::size_t   credit = 0;

  ~Impl() {
    if (fd >= 0) {
      if (const exp<void> deleted
          = pulse::stream_command(fd, pulse::delete_playback_stream, ch, credit);
          !deleted) {
        std::fprintf(stderr, "pulse delete stream failed: %s\n", deleted.error().message().c_str());
      }
      ::close(fd);
    }
  }
};

Sink::Sink()                           = default;
Sink::~Sink()                          = default;
Sink::Sink(Sink&&) noexcept            = default;
Sink& Sink::operator=(Sink&&) noexcept = default;

exp<void> Sink::open() {
  if (impl) return std::unexpected(std::make_error_code(std::errc::device_or_resource_busy));
  const exp<int> fd = pulse::connect();
  if (!fd) return std::unexpected(fd.error());
  std::size_t              credit = 0;
  const exp<std::uint32_t> stream = pulse::create_playback(*fd, *this, credit);

  if (!stream) {
    ::close(*fd);
    return std::unexpected(stream.error());
  }

  impl         = std::make_unique<Impl>();
  impl->fd     = *fd;
  impl->ch     = *stream;
  impl->credit = credit;
  return {};
}

void Sink::close() { impl.reset(); }

void Sink::write(pcmspan buffer) const {
  if (!impl) return;
  const std::span<const std::byte> byte = std::as_bytes(buffer);
  for (std::size_t sent = 0; sent < byte.size();) {
    while (impl->credit == 0) pulse::await_credit(impl->fd, impl->credit);
    const std::size_t      n = std::min(impl->credit, byte.size() - sent);
    const std::string_view chunk(reinterpret_cast<const char*>(byte.data() + sent), n);
    pulse::send_frame(impl->fd, impl->ch, chunk);
    impl->credit -= n;
    sent += n;
  }
}

exp<void> Sink::pause() const {
  if (!impl) return std::unexpected(std::make_error_code(std::errc::not_connected));
  std::string payload;
  pulse::put_u32(payload, pulse::cork_playback_stream);
  pulse::put_u32(payload, 4);
  pulse::put_u32(payload, impl->ch);
  pulse::put_bool(payload, true);
  const exp<std::string> rep = pulse::request_reply(impl->fd, payload, impl->credit);
  if (!rep) return std::unexpected(rep.error());
  return {};
}

exp<void> Sink::resume() const {
  if (!impl) return std::unexpected(std::make_error_code(std::errc::not_connected));
  std::string payload;
  pulse::put_u32(payload, pulse::cork_playback_stream);
  pulse::put_u32(payload, 4);
  pulse::put_u32(payload, impl->ch);
  pulse::put_bool(payload, false);
  const exp<std::string> rep = pulse::request_reply(impl->fd, payload, impl->credit);
  if (!rep) return std::unexpected(rep.error());
  return {};
}

exp<void> Sink::flush() const {
  if (!impl) return std::unexpected(std::make_error_code(std::errc::not_connected));
  return pulse::stream_command(impl->fd, pulse::flush_playback_stream, impl->ch, impl->credit);
}

exp<double> Sink::delay() const {
  if (!impl) return std::unexpected(std::make_error_code(std::errc::not_connected));
  std::string payload;
  pulse::put_u32(payload, pulse::get_playback_latency);
  pulse::put_u32(payload, 5);
  pulse::put_u32(payload, impl->ch);
  payload += 'T';
  pulse::put_raw(payload, 0);
  pulse::put_raw(payload, 0);
  const exp<std::string> rep = pulse::request_reply(impl->fd, payload, impl->credit);
  if (!rep) return std::unexpected(rep.error());

  const double        sink     = pulse::read_wide(*rep, pulse::sink_usec_at) / 1000.0;
  const std::uint64_t write_i  = pulse::read_wide(*rep, pulse::write_index_at);
  const std::uint64_t read_i   = pulse::read_wide(*rep, pulse::read_index_at);
  const std::int64_t  written  = std::bit_cast<std::int64_t>(write_i);
  const std::int64_t  read     = std::bit_cast<std::int64_t>(read_i);
  const double        frame    = nc * sizeof(env::pcm::shifted);
  const double        buffered = (written - read) / frame / rho;
  return sink + buffered;
}

// ********************************************************
// *** [MIDI PORT]: ALSA RAWMIDI + UMP (MIDI 1.0 & 2.0) ***
// ********************************************************

namespace midi {
namespace {
std::string cstr_name(const unsigned char* raw, std::size_t cap, std::string_view fallback) {
  std::size_t n = 0;
  while (n < cap && raw[n] != 0) ++n;
  if (n == 0) return std::string(fallback);
  return std::string(reinterpret_cast<const char*>(raw), n);
}

bool lower_endpoint(const Endpoint& a, const Endpoint& b) { return a.id < b.id; }

struct EventRing {
  static constexpr std::size_t cap  = 1024;
  static constexpr std::size_t mask = cap - 1;

  std::array<synth::midi::Event, cap> slot{};
  std::atomic<std::size_t>            head{0};
  std::atomic<std::size_t>            tail{0};

  bool push(const synth::midi::Event& ev) {
    const std::size_t h    = head.load(std::memory_order_relaxed);
    const std::size_t next = (h + 1) & mask;
    if (next == tail.load(std::memory_order_acquire)) return false;
    slot[h] = ev;
    head.store(next, std::memory_order_release);
    return true;
  }

  std::size_t drain(std::span<synth::midi::Event> dst) {
    std::size_t       t = tail.load(std::memory_order_relaxed);
    const std::size_t h = head.load(std::memory_order_acquire);
    std::size_t       n = 0;
    while (t != h && n < dst.size()) {
      dst[n++] = slot[t];
      t        = (t + 1) & mask;
    }
    tail.store(t, std::memory_order_release);
    return n;
  }
};
}

vec<Endpoint> available_endpoint() {
  vec<Endpoint>                 endpoint;
  std::set<std::pair<int, int>> tied_legacy;
  const std::filesystem::path   snd_dir("/dev/snd");
  std::error_code               code;
  if (!std::filesystem::exists(snd_dir, code)) return endpoint;

  using dir_entry = std::filesystem::directory_entry;
  using dir_iter  = std::filesystem::directory_iterator;
  vec<std::filesystem::path> ump_path;
  vec<std::filesystem::path> midi_path;
  for (const dir_entry& d : dir_iter(snd_dir, code)) {
    const std::string name = d.path().filename().string();
    if (name.starts_with("umpC"))
      ump_path.push_back(d.path());
    else if (name.starts_with("midiC"))
      midi_path.push_back(d.path());
  }

#ifdef SNDRV_UMP_IOCTL_ENDPOINT_INFO
  for (const std::filesystem::path& p : ump_path) {
    const std::string id   = p.string();
    std::string       name = p.filename().string();
    const int         fd   = ::open(id.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);

    if (fd >= 0) {
      snd_ump_endpoint_info ep{};
      if (::ioctl(fd, SNDRV_UMP_IOCTL_ENDPOINT_INFO, &ep) == 0)
        name = cstr_name(ep.name, sizeof ep.name, name);
      snd_rawmidi_info raw_info{};
      raw_info.stream = SNDRV_RAWMIDI_STREAM_INPUT;
      if (::ioctl(fd, SNDRV_RAWMIDI_IOCTL_INFO, &raw_info) == 0 && raw_info.tied_device > 0)
        tied_legacy.emplace(raw_info.card, raw_info.tied_device - 1);
      ::close(fd);
    }

    endpoint.push_back(Endpoint{id, std::move(name), true});
  }
#endif

  for (const std::filesystem::path& p : midi_path) {
    const std::string id   = p.string();
    std::string       name = p.filename().string();
    bool              keep = true;
    const int         fd   = ::open(id.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);

    if (fd >= 0) {
      snd_rawmidi_info raw_info{};
      raw_info.stream = SNDRV_RAWMIDI_STREAM_INPUT;
      if (::ioctl(fd, SNDRV_RAWMIDI_IOCTL_INFO, &raw_info) == 0) {
        if ((raw_info.flags & SNDRV_RAWMIDI_INFO_INPUT) == 0) keep = false;

#ifdef SNDRV_RAWMIDI_INFO_UMP
        if ((raw_info.flags & SNDRV_RAWMIDI_INFO_UMP) != 0) keep = false;
#endif

        if (tied_legacy.contains({raw_info.card, int(raw_info.device)})) keep = false;
        name = cstr_name(raw_info.name, sizeof raw_info.name, name);
      }
      ::close(fd);
    }
    if (keep) endpoint.push_back(Endpoint{id, std::move(name), false});
  }

  std::ranges::sort(endpoint, lower_endpoint);
  return endpoint;
}

struct Port::Impl {
  int                         fd      = -1;
  int                         wake_fd = -1;
  bool                        framed  = false;
  Endpoint                    ep{};
  EventRing                   ring{};
  synth::midi::v1::ByteParser byte_parser{};
  synth::midi::v2::UmpParser  ump_parser{};
  std::array<std::uint8_t, 4> ump_word_buf{};
  std::size_t                 ump_word_pos = 0;
  std::jthread                reader;

  ~Impl() {
    if (reader.joinable()) {
      reader.request_stop();
      if (wake_fd >= 0) {
        const std::uint64_t one = 1;
        if (::write(wake_fd, &one, sizeof one) < 0 && errno != EAGAIN)
          std::fprintf(stderr, "midi wake_fd write failed: %d\n", errno);
      }

      reader.join();
    }

    if (wake_fd >= 0) ::close(wake_fd);
    if (fd >= 0) ::close(fd);
  }

  void feed_ump_bytes(std::span<const std::uint8_t> bytes, ms x) {
    for (std::uint8_t b : bytes) {
      ump_word_buf[ump_word_pos++] = b;
      if (ump_word_pos < 4) continue;
      ump_word_pos          = 0;
      const std::uint32_t w = std::bit_cast<std::uint32_t>(ump_word_buf);
      if (const opt<synth::midi::v2::Msg> msg = ump_parser.feed(w)) ring.push({x, *msg});
    }
  }

  void feed_midi1_bytes(std::span<const std::uint8_t> bytes, ms x) {
    for (std::uint8_t b : bytes)
      if (const opt<synth::midi::v1::Msg> msg = byte_parser.feed(b)) ring.push({x, *msg});
  }

  void drain_fd() {
#ifdef SNDRV_RAWMIDI_MODE_FRAMING_TSTAMP
    if (framed) {
      std::array<snd_rawmidi_framing_tstamp, 32> frame{};

      while (true) {
        const ssize_t got = ::read(fd, frame.data(), sizeof frame);
        if (got <= 0) break;
        const std::size_t n = std::size_t(got) / sizeof(snd_rawmidi_framing_tstamp);

        for (std::size_t i = 0; i < n; ++i) {
          if (frame[i].frame_type != 0 || frame[i].length == 0) continue;
          const std::size_t n
            = std::min<std::size_t>(frame[i].length, SNDRV_RAWMIDI_FRAMING_DATA_LENGTH);
          const ms                            x{frame[i].tv_sec * 1000.0 + frame[i].tv_nsec * 1e-6};
          const std::span<const std::uint8_t> chunk(frame[i].data, n);
          if (ep.ump)
            feed_ump_bytes(chunk, x);
          else
            feed_midi1_bytes(chunk, x);
        }
      }

      return;
    }
#endif

    std::array<std::uint8_t, 256> raw{};
    while (true) {
      const ssize_t got = ::read(fd, raw.data(), raw.size());
      if (got <= 0) break;
      const ms x = monotonic();

      const std::span<const std::uint8_t> chunk(raw.data(), std::size_t(got));
      if (ep.ump)
        feed_ump_bytes(chunk, x);
      else
        feed_midi1_bytes(chunk, x);
    }
  }

  void run(std::stop_token stop) {
    pollfd watch[2]{
      {     fd, POLLIN, 0},
      {wake_fd, POLLIN, 0},
    };

    while (!stop.stop_requested()) {
      const int ready = ::poll(watch, 2, -1);
      if (ready < 0) {
        if (errno == EINTR) continue;
        break;
      }

      if (watch[1].revents != 0) break;
      if ((watch[0].revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) break;
      if ((watch[0].revents & POLLIN) != 0) drain_fd();
    }
  }

  static void run_loop(std::stop_token stop, Impl* self) { self->run(stop); }
};

Port::Port()                           = default;
Port::~Port()                          = default;
Port::Port(Port&&) noexcept            = default;
Port& Port::operator=(Port&&) noexcept = default;

exp<void> Port::open(std::string_view id) {
  if (impl) return std::unexpected(std::make_error_code(std::errc::device_or_resource_busy));
  const std::string path(id);
  const int         fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
  if (fd < 0) return std::unexpected(std::error_code(errno, std::system_category()));

  const int wake_fd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
  if (wake_fd < 0) {
    const std::error_code err(errno, std::system_category());
    ::close(fd);
    return std::unexpected(err);
  }

  bool        is_ump = std::filesystem::path(path).filename().string().starts_with("umpC");
  std::string name   = std::filesystem::path(path).filename().string();

  snd_rawmidi_info raw_info{};
  raw_info.stream = SNDRV_RAWMIDI_STREAM_INPUT;
  if (::ioctl(fd, SNDRV_RAWMIDI_IOCTL_INFO, &raw_info) == 0) {
#ifdef SNDRV_RAWMIDI_INFO_UMP
    if ((raw_info.flags & SNDRV_RAWMIDI_INFO_UMP) != 0) is_ump = true;
#endif

    name = cstr_name(raw_info.name, sizeof raw_info.name, name);
  }

#ifdef SNDRV_UMP_IOCTL_ENDPOINT_INFO
  if (is_ump) {
    snd_ump_endpoint_info ep_info{};
    if (::ioctl(fd, SNDRV_UMP_IOCTL_ENDPOINT_INFO, &ep_info) == 0)
      name = cstr_name(ep_info.name, sizeof ep_info.name, name);
  }
#endif

  bool framed = false;

#ifdef SNDRV_RAWMIDI_MODE_FRAMING_TSTAMP
  int proto = SNDRV_RAWMIDI_VERSION;
  if (::ioctl(fd, SNDRV_RAWMIDI_IOCTL_USER_PVERSION, &proto) == 0) {
    snd_rawmidi_params params{};
    params.stream      = SNDRV_RAWMIDI_STREAM_INPUT;
    params.buffer_size = 4096;
    params.avail_min   = sizeof(snd_rawmidi_framing_tstamp);
    params.mode        = SNDRV_RAWMIDI_MODE_FRAMING_TSTAMP | SNDRV_RAWMIDI_MODE_CLOCK_MONOTONIC;
    if (::ioctl(fd, SNDRV_RAWMIDI_IOCTL_PARAMS, &params) == 0) framed = true;
  }
#endif

  auto state     = std::make_unique<Impl>();
  state->fd      = fd;
  state->wake_fd = wake_fd;
  state->framed  = framed;
  state->ep      = Endpoint{path, std::move(name), is_ump};
  Impl* raw_ptr  = state.get();
  state->reader  = std::jthread(&Impl::run_loop, raw_ptr);
  impl           = std::move(state);
  return {};
}

void Port::close() { impl.reset(); }

opt<Endpoint> Port::endpoint() const {
  if (!impl) return std::nullopt;
  return impl->ep;
}

std::size_t Port::poll(std::span<synth::midi::Event> dst) {
  if (!impl) return 0;
  return impl->ring.drain(dst);
}
}

}
