#pragma once

#include <FLAC/stream_decoder.h>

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
#include "algorithm/axis_signal.h"
#include "io/bridge.h"

namespace qstorm::io {
struct FlacStream {
  std::span<const std::byte> byte;
  std::size_t                pos;
  std::size_t                frame;
  std::size_t                block;
  double                     hz;
  int                        bit_depth;
  vvec<std::int32_t>         pending;
  FLAC__StreamDecoder*       decoder;

  explicit FlacStream(std::span<const std::byte> source);
  ~FlacStream();

  vvec<std::int32_t> read(std::size_t n);
};

Pcm flac_decode(std::span<const std::byte> bytes, double x0);

template <typename Y>
std::expected<vec<std::byte>, std::string> flac_encode(const Signal<Y>& spc, int bit_depth = 0);

template <typename Y>
vec<vec<std::byte>> flac_encode(std::span<const Signal<Y>> list, int bit_depth = 0) {
  vec<vec<std::byte>> out;
  out.reserve(list.size());
  for (const Signal<Y>& spc : list) out.push_back(flac_encode(spc, bit_depth).value());
  return out;
}

template <typename Y>
vec<vec<std::byte>> flac_encode(const vec<Signal<Y>>& list, int bit_depth = 0) {
  return flac_encode(std::span<const Signal<Y>>(list), bit_depth);
}

template <typename Y>
std::expected<void, std::string>
flac_write(const std::filesystem::path& path, const Signal<Y>& spc, int bit_depth = 0);

vec<std::byte> span_flac(const Pcm& pcm, double x0, double x1, int bit_depth = 0);

std::generator<Signal<>>   sample_chunk(std::span<const std::byte> audio, int bits);
std::generator<Signal<>>   log_mono_chunk(std::span<const std::byte> audio, int bits);
std::generator<Signal<>>   lin_mono_chunk(std::span<const std::byte> audio, int bits);
std::generator<vec<Level>> level_chunk(std::span<const std::byte> audio, int bits);

template <typename T>
void append_value(vec<std::byte>& bytes, const T& value) {
  const std::span<const std::byte> raw = std::as_bytes(std::span{&value, 1});
  bytes.insert(bytes.end(), raw.begin(), raw.end());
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
std::size_t write_signal_header(const File& file, std::size_t pos, const Signal<Y>& spc) {
  const vec<std::byte> header = spc.header_bytes();
  file.write(header, pos).value();
  return header.size();
}

struct PageWriter {
  const File*    file = nullptr;
  std::size_t    pos  = 0;
  vec<std::byte> pend;

  void append(std::span<const std::byte> bytes) {
    pend.insert(pend.end(), bytes.begin(), bytes.end());
    const std::size_t page  = page_size();
    const std::size_t whole = (pos + pend.size()) / page * page;
    if (whole <= pos) return;
    const std::size_t n = whole - pos;
    file->write(std::span<const std::byte>(pend.data(), n), pos).value();
    const std::ptrdiff_t dn = n;
    pend.erase(pend.begin(), pend.begin() + dn);
    pos = whole;
  }

  void flush() { file->write(pend, pos).value(); }
};

template <typename Y>
vec<PageWriter>
signal_row_writers(const File& file, std::size_t at, std::size_t n, std::size_t rows) {
  vec<PageWriter> writers;
  for (std::size_t c = 0; c < rows; ++c) writers.push_back({&file, at + c * n * sizeof(Y), {}});
  return writers;
}

template <typename Y>
void append_signal_frames(std::span<PageWriter> writers, const Signal<Y>& chunk) {
  for (std::size_t c = 0; c < chunk.n_ch(); ++c) writers[c].append(std::as_bytes(chunk.span(c)));
}

template <typename Out, typename In>
void write_cache(const std::string& file, In&& chunk) {
  constexpr bool pyramid = requires { typename Out::value_type; };
  using Sig              = typename std::conditional_t<pyramid, Out, vec<Out>>::value_type;
  using Y = std::remove_const_t<typename decltype(std::declval<const Sig&>().span())::element_type>;
  const std::string part = std::format("{}.{}", file, thread_id());
  File              cache_file;
  cache_file.create(part).value();

  std::ranges::iterator_t<In> each = std::ranges::begin(chunk);
  vec<Sig>                    shape;
  if constexpr (pyramid)
    shape = *each;
  else
    shape = {*each};

  vec<vec<PageWriter>> writer;
  std::size_t          at = 0;
  for (const Sig& level : shape) {
    const std::size_t cell   = level.size();
    const std::size_t header = write_signal_header(cache_file, at, level);
    writer.push_back(signal_row_writers<Y>(cache_file, at + header, cell, level.n_ch()));
    at += header + level.n_ch() * cell * sizeof(Y);
  }

  for (++each; each != std::ranges::end(chunk); ++each) {
    vec<Sig> level;
    if constexpr (pyramid)
      level = *each;
    else
      level = {*each};
    for (std::size_t l = 0; l < level.size(); ++l) append_signal_frames(writer[l], level[l]);
  }

  for (vec<PageWriter>& level_writer : writer)
    for (PageWriter& row : level_writer) row.flush();
  cache_file.close();
  std::filesystem::rename(part, file);
}

template <typename T>
vec<std::byte> to_bytes(const T& value) {
  vec<std::byte> bytes;
  if constexpr (requires { typename T::value_type; })
    for (const auto& each : value) each.append_bytes(bytes);
  else
    value.append_bytes(bytes);
  return bytes;
}

template <typename T>
T from_bytes(std::span<std::byte> bytes) {
  std::byte*       at  = bytes.data();
  const std::byte* end = at + bytes.size();
  if constexpr (requires { typename T::value_type; }) {
    T level;
    while (at < end) level.push_back(T::value_type::from_mapped(at));
    return level;
  }
  else { return T::from_mapped(at); }
}
}
