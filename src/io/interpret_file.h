#pragma once

#include <FLAC/stream_decoder.h>
#include <fcntl.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <generator>
#include <ranges>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "algorithm/axis_quantizer.h"

namespace qstorm::io {
struct FlacStream {
  std::span<const std::byte> byte;
  size_t                     pos;
  size_t                     frame;
  size_t                     block;
  double                     hz;
  int                        bit_depth;
  vvec<int32_t>              pending;
  FLAC__StreamDecoder*       decoder;

  explicit FlacStream(std::span<const std::byte> source);
  ~FlacStream();

  vvec<int32_t> read(size_t n);
};

Pcm flac_decode(std::span<const std::byte> bytes, double x0, const Qtz& qz);

template <typename Y>
std::expected<vec<std::byte>, std::string> flac_encode(const Spectrum<Y>& spc, int bit_depth = 0);

template <typename Y>
std::expected<void, std::string>
flac_write(const std::filesystem::path& path, const Spectrum<Y>& spc, int bit_depth = 0);

vec<std::byte> span_flac(const Pcm& pcm, double x0, double x1, int bit_depth = 0);

std::generator<Spectrum<>> sample_chunk(std::span<const std::byte> audio, int bits, double z1);
std::generator<Spectrum<>> log_mono_chunk(std::span<const std::byte> audio, int bits, double z1);
std::generator<Spectrum<>> lin_mono_chunk(std::span<const std::byte> audio, int bits, double z1);
std::generator<vec<Level>> level_chunk(std::span<const std::byte> audio, int bits);

template <typename T>
void append_value(vec<std::byte>& bytes, const T& value) {
  const std::byte* first = reinterpret_cast<const std::byte*>(&value);
  bytes.insert(bytes.end(), first, first + sizeof value);
}

inline void append_axis(vec<std::byte>& bytes, const Qtz& axis) {
  append_value(bytes, axis.n);
  append_value(bytes, axis.rho);
  append_value(bytes, axis.pos);
}

inline void read_axis(const std::byte*& at, Qtz& axis) {
  std::memcpy(&axis.n, at, sizeof axis.n);
  at += sizeof axis.n;
  std::memcpy(&axis.rho, at, sizeof axis.rho);
  at += sizeof axis.rho;
  std::memcpy(&axis.pos, at, sizeof axis.pos);
  at += sizeof axis.pos;
}

template <typename Y>
size_t write_spectrum_header(int fd, size_t at, const Spectrum<Y>& spc) {
  const vec<std::byte> header = spc.header_bytes();
  ::pwrite(fd, header.data(), header.size(), static_cast<off_t>(at));
  return header.size();
}

struct PageWriter {
  int            fd;
  size_t         at;
  vec<std::byte> pend;

  void append(std::span<const std::byte> bytes) {
    pend.insert(pend.end(), bytes.begin(), bytes.end());
    const size_t page  = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    const size_t whole = (at + pend.size()) / page * page;
    if (whole <= at) return;
    const size_t n = whole - at;
    ::pwrite(fd, pend.data(), n, static_cast<off_t>(at));
    pend.erase(pend.begin(), pend.begin() + static_cast<std::ptrdiff_t>(n));
    at = whole;
  }

  void flush() { ::pwrite(fd, pend.data(), pend.size(), static_cast<off_t>(at)); }
};

template <typename Y>
vec<PageWriter> spectrum_row_writers(int fd, size_t at, size_t n, size_t rows) {
  vec<PageWriter> writers;
  for (size_t c = 0; c < rows; ++c) writers.push_back({fd, at + c * n * sizeof(Y), {}});
  return writers;
}

template <typename Y>
void append_spectrum_frames(std::span<PageWriter> writers, const Spectrum<Y>& chunk) {
  for (size_t c = 0; c < chunk.n_ch(); ++c) writers[c].append(std::as_bytes(chunk.span(c)));
}

template <typename Out, typename In>
void write_cache(const std::string& file, In&& chunk) {
  constexpr bool pyramid = requires { typename Out::value_type; };
  using Spc              = typename std::conditional_t<pyramid, Out, vec<Out>>::value_type;
  using Y = std::remove_const_t<typename decltype(std::declval<const Spc&>().span())::element_type>;
  const std::string part = std::format("{}.{}", file, ::gettid());
  const int         fd   = ::open(part.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);

  std::ranges::iterator_t<In> each = std::ranges::begin(chunk);
  vec<Spc>                    shape;
  if constexpr (pyramid)
    shape = *each;
  else
    shape = {*each};

  vec<vec<PageWriter>> writer;
  size_t               at = 0;
  for (const Spc& level : shape) {
    const size_t cell   = level.size() * level.n_bin();
    const size_t header = write_spectrum_header(fd, at, level);
    writer.push_back(spectrum_row_writers<Y>(fd, at + header, cell, level.n_ch()));
    at += header + level.n_ch() * cell * sizeof(Y);
  }

  for (++each; each != std::ranges::end(chunk); ++each) {
    vec<Spc> level;
    if constexpr (pyramid)
      level = *each;
    else
      level = {*each};
    for (size_t l = 0; l < level.size(); ++l) append_spectrum_frames(writer[l], level[l]);
  }

  for (vec<PageWriter>& level_writer : writer)
    for (PageWriter& row : level_writer) row.flush();
  ::close(fd);
  std::filesystem::rename(part, file);
}

template <typename T>
vec<std::byte> to_bytes(const T& value) {
  vec<std::byte> bytes;
  if constexpr (requires { value.band; }) {
    append_axis(bytes, value.sample);
    for (const auto& each : value.band) each.append_bytes(bytes);
  }
  else if constexpr (requires { typename T::value_type; }) {
    for (const auto& each : value) each.append_bytes(bytes);
  }
  else { value.append_bytes(bytes); }
  return bytes;
}

template <typename T>
T from_bytes(std::span<const std::byte> bytes) {
  const std::byte* at  = bytes.data();
  const std::byte* end = at + bytes.size();
  if constexpr (requires(T value) { value.band; }) {
    T stft;
    read_axis(at, stft.sample);
    while (at < end) stft.band.push_back(decltype(T::band)::value_type::from_mapped(at));
    return stft;
  }
  else if constexpr (requires { typename T::value_type; }) {
    T level;
    while (at < end) level.push_back(T::value_type::from_mapped(at));
    return level;
  }
  else { return T::from_mapped(at); }
}
}
