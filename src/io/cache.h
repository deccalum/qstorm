#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <string>
#include <system_error>
#include <type_traits>
#include <utility>

#include "algorithm/axis_quantizer.h"
#include "algorithm/axis_signal.h"
#include "algorithm/dsp_transform.h"
#include "io/bridge.h"
#include "io/interpret_file.h"

namespace qstorm::io {

std::span<std::byte> map_file(const std::string& file);
void                 unmap_file(std::span<std::byte> mapped);

template <typename T>
T decode_mapped(std::span<std::byte> bytes) {
  if constexpr (std::is_same_v<T, std::span<const std::byte>>) {
    return std::span<const std::byte>(bytes);
  }
  else if constexpr (std::is_same_v<T, algorithm::TimeFrequency>) {
    std::byte* at = bytes.data();
    return algorithm::from_mapped_tf(at);
  }
  else { return from_bytes<T>(bytes); }
}

template <typename T>
struct mapped {
  std::span<std::byte> bytes;
  T                    value;

  explicit mapped(std::span<std::byte> region) : bytes(region), value(decode_mapped<T>(region)) {}

  ~mapped() { unmap_file(bytes); }
};

template <typename Y>
bool valid_signal_cache(const std::string& path) {
  std::error_code      ec;
  const std::uintmax_t size = std::filesystem::file_size(path, ec);
  if (ec || size == 0) return false;
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;

  using Header      = typename Signal<Y>::Header;
  std::uintmax_t at = 0;
  while (at < size) {
    if (size - at < sizeof(Header)) return false;
    Header                           head{};
    std::array<char, sizeof(Header)> raw{};
    in.seekg(at);
    in.read(raw.data(), sizeof(Header));
    if (!in) return false;
    std::memcpy(&head, raw.data(), sizeof(Header));
    if (head.pad != 0 || head.nc == 0) return false;
    const std::uintmax_t body     = size - at - sizeof(Header);
    const std::uintmax_t max_cell = body / sizeof(Y);
    if (head.qx.n > max_cell / head.nc) return false;
    at += sizeof(Header) + head.qx.n * head.nc * sizeof(Y);
  }
  return at == size;
}

template <typename T>
struct cache {
  std::string file;

  mutable std::shared_ptr<const mapped<T>> loaded;

  std::string full_path() const { return env::require(env::var::cache_dir) + "/" + file; }

  bool valid() const {
    if constexpr (std::is_same_v<T, vec<Level>>)
      return valid_signal_cache<float>(full_path());
    else
      return valid_signal_cache<double>(full_path());
  }

  void remove() const {
    loaded.reset();
    std::filesystem::remove(full_path());
  }

  const T& operator*() const {
    if (!loaded) loaded = std::make_shared<const mapped<T>>(map_file(full_path()));
    return loaded->value;
  }

  const T* operator->() const { return &**this; }
};

template <typename T>
std::string to_column(const cache<T>& column) {
  return column.file;
}

template <typename T>
cache<T> from_column(std::string file, std::type_identity<cache<T>>) {
  return {std::move(file), {}};
}

template <typename Y = double>
struct signal {
  Qtz              qx;
  int              bits;
  std::int64_t     count;
  cache<Signal<Y>> data;

  bool             ok() const { return data.valid(); }
  void             remove() const { data.remove(); }
  const Signal<Y>& operator*() const { return *data; }
  const Signal<Y>* operator->() const { return data.operator->(); }
};

template <typename Y = double>
signal<Y> filesignal(const std::string& file) {
  const std::span<std::byte>       region = map_file(file);
  const std::byte*                 at     = region.data();
  const typename Signal<Y>::Header hdr    = Signal<Y>::read_header(at);
  unmap_file(region);
  const std::int64_t     count = hdr.nc;
  const cache<Signal<Y>> data{std::filesystem::path(file).filename().string(), {}};
  return {hdr.qx, hdr.bits, count, data};
}

}
