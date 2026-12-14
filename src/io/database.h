#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <utility>

#if (defined(__GNUC__) && !defined(__clang__)) || defined(QSTORM_DATABASE_IMPL)
#  include <algorithm>
#  include <meta>
#  include <qr/compiled_query.hpp>
#  include <qr/predicate.hpp>
#  include <qr/row.hpp>
#  include <qr/schema.hpp>
#  include <qr/qr.hpp>
#else
#  include <chrono>
namespace qr { enum class oid : std::int64_t {}; }
#  define QR_KEY
#  define QR_SERIAL
#  define QR_TIME ::std::chrono::system_clock::time_point
#  define QR_REFERENCES(Table)
#  define QR_CASCADE
#endif

#if defined(__GNUC__) && !defined(__clang__)
#  define QR_FMT(...) [[= __VA_ARGS__]]
#else
#  define QR_FMT(...)
#endif

#include "algorithm/axis_quantizer.h"
#include "algorithm/axis_signal.h"
#include "algorithm/dsp_transform.h"
#include "algorithm/sim_matrix.h"
#include "atom/atom_extractor.h"
#include "io/bridge.h"
#include "io/interpret_file.h"

namespace qstorm::setting {
struct Format {
  std::uint8_t code  = 1;
  char         token = 0;
};

inline constexpr Format hide{0};
inline constexpr Format plain{1};
inline constexpr Format detail{2};
inline constexpr Format offset{0, 'o'};
inline constexpr Format offset_plain{1, 'o'};
inline constexpr Format offset_detail{2, 'o'};
inline constexpr Format timed{2, 't'};
}

namespace qstorm::table {
#if (defined(__GNUC__) && !defined(__clang__)) || defined(QSTORM_DATABASE_IMPL)
inline thread_local std::optional<qr::Connection> db;
#endif

std::span<std::byte> map_file(const std::string& file);
std::span<std::byte> map_blob(qr::oid id);
void                 unmap_file(std::span<std::byte> mapped);

template <typename T>
struct mapped {
  std::span<std::byte> bytes;

  T value;

  explicit mapped(std::span<std::byte> region)
    : bytes(region), value([&] {
      if constexpr (std::is_same_v<T, std::span<const std::byte>>)
        return std::span<const std::byte>(bytes);
      else if constexpr (std::is_same_v<T, algorithm::TimeFrequency>) {
        std::byte* at = bytes.data();
        return algorithm::from_mapped_tf(at);
      }
      else
        return io::from_bytes<T>(bytes);
    }()) {}

  ~mapped() { unmap_file(bytes); }
};

template <typename T>
struct blob {
  qr::oid id;

  mutable std::shared_ptr<const mapped<T>> loaded;

  const T& operator*() const {
    if (!loaded) loaded = std::make_shared<const mapped<T>>(map_blob(id));
    return loaded->value;
  }
  const T* operator->() const { return &**this; }
};

template <typename T>
struct cache {
  std::string file;

  mutable std::shared_ptr<const mapped<T>> loaded;

  const T& operator*() const {
    if (!loaded)
      loaded = std::make_shared<const mapped<T>>(
        map_file(env::require(env::var::cache_dir) + "/" + file));
    return loaded->value;
  }
  const T* operator->() const { return &**this; }
};

template <typename T>
qr::oid to_column(const blob<T>& column) {
  return column.id;
}

template <typename T>
blob<T> from_column(qr::oid id, std::type_identity<blob<T>>) {
  return {id, {}};
}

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

  const Signal<Y>& operator*() const { return *data; }
  const Signal<Y>* operator->() const { return data.operator->(); }
};

struct source {
  QR_KEY std::int64_t                              id;
  QR_FMT(setting::detail) opt<std::string>         domain;
  QR_FMT(setting::detail) std::string              origin;
  QR_FMT(setting::detail) double                   hz;
  QR_FMT(setting::detail) opt<double>              z1;
  QR_FMT(setting::detail) int                      channels;
  QR_FMT(setting::detail) int                      bit_depth;
  QR_FMT(setting::detail) blob<std::span<const std::byte>> audio;
  QR_FMT(setting::detail) opt<std::string>         title;
  QR_FMT(setting::detail) opt<std::string>         uploader;
  QR_FMT(setting::detail) opt<std::string>         url;
  QR_FMT(setting::detail) opt<io::Original>        original;
};

struct decoded {
  QR_KEY QR_REFERENCES(table::source) std::int64_t source_id;
  signal<double>                                   sample;
  signal<double>                                   log_mono;
  signal<double>                                   linear_mono;
  cache<vec<Level>>                                waveform;
};

struct dna {
  QR_FMT(setting::hide) QR_KEY QR_SERIAL std::int64_t id;
  QR_FMT(setting::hide) opt<std::string>              name;
  atom::Factor                                        factor;
};

struct ard {
  QR_KEY QR_SERIAL std::int64_t id;
  std::optional<std::string>    name;
  matrix::Ard                   factor;
};

struct extraction {
  QR_KEY QR_SERIAL std::int64_t                         id;
  QR_REFERENCES(table::decoded) QR_CASCADE std::int64_t source_id;
  QR_TIME                                               time_pt;
  atom::Factor                                          factor;
  ms                                                    x0;
  ms                                                    x1;
};

struct window {
  QR_FMT(setting::detail) QR_KEY QR_REFERENCES(table::extraction) QR_CASCADE std::int64_t extraction;
  QR_FMT(setting::detail) QR_KEY std::int64_t                                             index;
  QR_FMT(setting::detail) QR_KEY std::int64_t                                             revision;
  atom::Domain                                                                            domain;
  ms                                                                                      offset;
  atom::ADSR::Bound                                                                       adsr;
  QR_FMT(setting::detail) blob<std::span<const std::byte>>                                audio;
  QR_FMT(setting::hide) bool                                                              rejected;
};

struct transform {
  QR_KEY QR_REFERENCES(table::extraction) QR_CASCADE std::int64_t extraction;
  QR_KEY std::int64_t                                             index;
  QR_KEY std::int64_t                                             revision;
  blob<algorithm::TimeFrequency>                                  data;
};

struct atomization {
  QR_KEY QR_SERIAL std::int64_t                            id;
  QR_REFERENCES(table::extraction) QR_CASCADE std::int64_t extraction;
  std::int64_t                                             index;
  std::int64_t                                             revision;
  QR_TIME                                                  time_pt;
  int                                                      channel;
  matrix::Ard                                              factor;
  double                                                   floor;
  double                                                   divergence;
  int                                                      iteration;
  vec<>                                                    trace;
  vec<>                                                    residual;
};

struct atom {
  QR_KEY QR_REFERENCES(table::atomization) QR_CASCADE std::int64_t atomization;
  QR_KEY std::int64_t                                              index;
  double                                                           lambda;
  double                                                           divergence;
  bool                                                             relevant;
  std::optional<qstorm::atom::Spectral>                            spectral;
  std::optional<ms>                                                offset;
  std::optional<qstorm::atom::ADSR::Bound>                         adsr;
  vec<>                                                            spectrum;
  vec<>                                                            activation;
  Qtz                                                              octave;
  vec<>                                                            density;
  blob<std::span<const std::byte>>                                 audio;
};

struct residual {
  QR_KEY QR_REFERENCES(table::atomization) QR_CASCADE std::int64_t atomization;
  blob<algorithm::TimeFrequency>                                   layer;
};

struct grouping {
  QR_KEY QR_SERIAL std::int64_t                             id;
  QR_REFERENCES(table::atomization) QR_CASCADE std::int64_t atomization;
  QR_TIME                                                   time_pt;
};

struct atom_pair {
  QR_KEY QR_REFERENCES(table::grouping) QR_CASCADE std::int64_t grouping;
  QR_KEY std::int64_t                                           atom;
  QR_KEY std::int64_t                                           other;
  double                                                        cosine;
  double                                                        correlation;
  bool                                                          related;
};

struct atom_group {
  QR_KEY QR_REFERENCES(table::grouping) QR_CASCADE std::int64_t grouping;
  QR_KEY std::int64_t                                           atom;
  std::int64_t                                                  spectrum;
  std::int64_t                                                  event;
};

struct atom_adsr {
  QR_KEY QR_SERIAL std::int64_t                             id;
  QR_REFERENCES(table::atomization) QR_CASCADE std::int64_t atomization;
  std::int64_t                                              atom;
  QR_TIME                                                   time_pt;
  double                                                    variance;
  ms                                                        offset;
  std::optional<std::int64_t>                               band_index;
  std::optional<qstorm::atom::Spectral::Band>               band;
  qstorm::atom::ADSR::Bound                                 bound;
  double                                                    drift_tau;
  double                                                    drift_sigma;
};

struct adsr_stage {
  QR_KEY QR_REFERENCES(table::atom_adsr) QR_CASCADE std::int64_t adsr;
  QR_KEY std::int64_t                                            index;
  qstorm::atom::ADSR::Stage                                      stage;
};

struct atom_band {
  QR_KEY QR_SERIAL std::int64_t                             id;
  QR_REFERENCES(table::atomization) QR_CASCADE std::int64_t atomization;
  std::int64_t                                              atom;
  std::int64_t                                              band_index;
  QR_TIME                                                   time_pt;
  matrix::Ard                                               factor;
  qstorm::atom::Spectral::Band                              band;
  Qtz                                                       sample;
  Qtz                                                       qz;
  vec<>                                                     spectrum;
  Qtz                                                       qx;
  vec<>                                                     activation;
  double                                                    energy;
};

struct atom_filter {
  QR_KEY QR_SERIAL std::int64_t                             id;
  QR_REFERENCES(table::atomization) QR_CASCADE std::int64_t atomization;
  std::int64_t                                              atom;
  opt<std::int64_t>                                         band_index;
  QR_TIME                                                   time_pt;
  opt<qstorm::atom::Spectral::Band>                         band;
  std::string                                               stage_family;
  std::string                                               stage_pass;
  vec<std::int64_t>                                         stage_parallel;
  vec<>                                                     stage_fc;
  vec<>                                                     stage_q;
  vec<>                                                     stage_gain;
};

struct link {
  QR_KEY QR_SERIAL std::int64_t id;
  QR_TIME                       time_pt;
  std::string                   domain;
  vec<std::int64_t>             source;
  vec<std::int64_t>             atomization;
};

struct atom_link {
  QR_KEY QR_REFERENCES(table::link) QR_CASCADE std::int64_t        link;
  QR_KEY QR_REFERENCES(table::atomization) QR_CASCADE std::int64_t atomization;
  QR_KEY std::int64_t                                              atom;
  std::int64_t                                                     set_atomization;
  std::int64_t                                                     set_atom;
};

struct col_set {
  QR_KEY std::string table;
  QR_KEY std::string column;
  vec<>              code;
  std::string        token;
};

void connect();
void create();

template <typename T>
vec<T> select();
template <typename T, typename Parent>
vec<T> select(const Parent& parent);
template <typename T, typename... Key>
T find(Key... key);
template <typename T, typename... Key>
T latest(Key... key);
template <typename Target, typename T>
Target follow(const T& row);
source audio_source(qr::oid audio);
Pcm    decode_audio_blob(qr::oid audio, double offset);
void   remove_unreferenced_blob();
template <typename T, typename Parent>
void remove(const Parent& parent);
void read(const char* table, const char* parent);
void clear_cache(const char* table, const char* parent);

#if (defined(__GNUC__) && !defined(__clang__)) || defined(QSTORM_DATABASE_IMPL)
template <typename T>
void write(const T& row) {
  db->upsert(row);
}
#else
template <typename T>
void write(const T& row);
#endif

template <typename T, typename... From>
T row_from(const From&... from);

#if defined(__GNUC__) && !defined(__clang__)

enum class Supply { none, type, reference, name, named };

template <typename From>
struct named_value : std::false_type {};

template <std::meta::info Name, typename V>
struct named_value<qr::named<Name, V>> : std::true_type {
  static constexpr std::meta::info name = Name;
  using type                            = V;
};

consteval std::meta::info plain_type(std::meta::info member) {
  return std::meta::dealias(std::meta::remove_cvref(std::meta::type_of(member)));
}

consteval bool assignable(std::meta::info field, std::meta::info value) {
  const std::meta::info target = std::meta::add_lvalue_reference(plain_type(field));
  const std::meta::info held   = std::meta::add_lvalue_reference(std::meta::add_const(value));
  return std::meta::is_assignable_type(target, held);
}

template <typename From>
consteval std::meta::info same_name_member(std::meta::info field) {
  for (std::meta::info member : qr::detail::nonstatic_members_of<From>())
    if (std::meta::identifier_of(member) == std::meta::identifier_of(field)
        && assignable(field, plain_type(member)))
      return member;
  return std::meta::info{};
}

template <typename T, typename From>
consteval bool parent_argument() {
  for (std::meta::info field : qr::detail::nonstatic_members_of<T>())
    if (qr::detail::referenced(field) == std::meta::dealias(^^From)) return true;
  return false;
}

template <typename From>
consteval std::meta::info key_member() {
  for (std::meta::info member : qr::detail::nonstatic_members_of<From>())
    if (qr::detail::annotated(member)) return member;
  return std::meta::info{};
}

template <typename T, typename From>
consteval Supply supply_of(std::meta::info field) {
  if constexpr (named_value<From>::value) {
    const bool same_name
      = std::meta::identifier_of(named_value<From>::name) == std::meta::identifier_of(field);
    return same_name && assignable(field, ^^typename named_value<From>::type) ? Supply::named
                                                                              : Supply::none;
  }
  if (parent_argument<T, From>())
    return qr::detail::referenced(field) == std::meta::dealias(^^From) ? Supply::reference
                                                                       : Supply::none;
  if (std::meta::is_class_type(plain_type(field))
      && plain_type(field) == std::meta::dealias(^^From))
    return Supply::type;
  if (same_name_member<From>(field) != std::meta::info{}) return Supply::name;
  return Supply::none;
}

template <typename T, typename... From>
consteval std::size_t named_count(std::meta::info field) {
  const Supply each[]{supply_of<T, From>(field)...};
  std::size_t  count = 0;
  for (Supply kind : each) count += kind == Supply::named;
  return count;
}

template <typename T, typename... From>
consteval std::size_t member_count(std::meta::info field) {
  const Supply each[]{supply_of<T, From>(field)...};
  std::size_t  count = 0;
  for (Supply kind : each) count += kind != Supply::none && kind != Supply::named;
  return count;
}

template <typename T, typename... From>
T row_from(const From&... from) {
  const std::tuple<const From&...> source{from...};
  T                                row{};
  template for (constexpr std::meta::info field : qr::detail::nonstatic_members_of<T>()) {
    if constexpr (!qr::detail::annotated<qr::serial_t>(field)
                  && !qr::detail::annotated<qr::stamp_t>(field)) {
      constexpr std::size_t named = named_count<T, From...>(field);
      constexpr std::size_t count = named == 0 ? member_count<T, From...>(field) : named;
      static_assert(count != 0, "no argument supplies this field");
      static_assert(count < 2, "several arguments supply this field");
      template for (constexpr std::size_t i : std::views::iota(0uz, sizeof...(From))) {
        using Each            = std::tuple_element_t<i, std::tuple<From...>>;
        constexpr Supply kind = supply_of<T, Each>(field);
        if constexpr (count == 1 && kind == Supply::named)
          row.[:field:] = std::get<i>(source).value;
        else if constexpr (count == 1 && named == 0 && kind == Supply::type)
          row.[:field:] = std::get<i>(source);
        else if constexpr (count == 1 && named == 0 && kind == Supply::reference)
          row.[:field:] = std::get<i>(source).[:key_member<Each>():];
        else if constexpr (count == 1 && named == 0 && kind == Supply::name)
          row.[:field:] = std::get<i>(source).[:same_name_member<Each>(field):];
      }
    }
  }
  return row;
}

#endif

#if (defined(__GNUC__) && !defined(__clang__)) || defined(QSTORM_DATABASE_IMPL)
template <typename T>
blob<T> write_blob(const T& value) {
  if constexpr (std::is_same_v<T, std::span<const std::byte>>) {
    const qr::oid id = db->write_blob(value);
    return {id, {}};
  }
  else if constexpr (std::is_same_v<T, algorithm::TimeFrequency>) {
    vec<std::byte> bytes;
    algorithm::append_bytes(value, bytes);
    const qr::oid id = db->write_blob(bytes);
    return {id, {}};
  }
  else {
    const vec<std::byte> bytes = io::to_bytes(value);
    const qr::oid        id    = db->write_blob(bytes);
    return {id, {}};
  }
}
#else
template <typename T>
blob<T> write_blob(const T& value);
#endif

template <typename Y = double>
signal<Y> signal_from_file(const std::string& file) {
  const std::span<std::byte>       region = map_file(file);
  const std::byte*                 at     = region.data();
  const typename Signal<Y>::Header hdr    = Signal<Y>::read_header(at);
  unmap_file(region);
  const std::int64_t     count = hdr.nc;
  const cache<Signal<Y>> data{std::filesystem::path(file).filename().string(), {}};
  return {hdr.qx, hdr.bits, count, data};
}
// clang-format off
void write_audio(std::int64_t id, const std::string& domain, const std::string& origin, const io::Probe& probed, int bit_depth, const std::string& stem, std::span<const std::byte> audio);
void write_decoded(std::int64_t source_id, const std::string& sample_file, const std::string& log_mono_file, const std::string& linear_mono_file, const std::string& waveform_file);
void write_window_extraction(const decoded& source, const dna& factor, const Signal<>& win_spc, const qstorm::atom::WindowBatch& batch);
void write_window_audio(window& row, std::span<const std::byte> flac, const algorithm::TimeFrequency& tf);
void write_atomization(const window& row, const ard& factor, int channel, const matrix::Relevance& relevance, const vec<>& residual, std::span<const qstorm::atom::Atom> atoms);
void write_residual(const atomization& source, const algorithm::TimeFrequency& layer);
void write_group(const atomization& source, const vec<atom>& live, const vvec<>& pair_cosine, const vvec<>& pair_correlation, const vvec<bool>& pair_related, const vec<std::size_t>& spectrum_set, const vec<std::size_t>& event_set);
void write_adsr(const atomization& source, std::span<const std::int64_t> atom_index, std::span<const opt<std::int64_t>> band_index, std::span<const opt<qstorm::atom::Spectral::Band>> band, double variance, std::span<const qstorm::atom::ADSR> contour, std::span<const k::pt<>> drift_ou);
void write_band(const atomization& source, const vec<atom>& live, const ard& factor,std::span<const Qtz> sample_axis,std::span<const vec<qstorm::atom::BandAtom>> extracted);
void write_filter(const atomization& source, std::span<const std::int64_t> atom_index,std::span<const opt<std::int64_t>> band_index,std::span<const opt<qstorm::atom::Spectral::Band>> band,std::span<const vec<qstorm::atom::Filter>> filter_chain);
vec<atom_adsr>            select_atom_adsr(std::int64_t atom_id);
qstorm::atom::ADSR        adsr_from_row(const atom_adsr& row);
vec<atom_band>            select_atom_band(std::int64_t atom_id);
vec<atom_filter>          select_atom_filter(std::int64_t atom_id);
vec<qstorm::atom::Filter> filter_from_row(const atom_filter& row);
vec<atom>                 select_live_atom(std::int64_t atom_id);
std::pair<vvec<>, vvec<>> split_spectrum_activation(const vec<atom>& part);
window                    edit_window(std::int64_t id, std::int64_t index, const char* column, double value);
void                      restore_window(std::int64_t id, std::int64_t index);
void                      edit_dna(std::int64_t id, const char* column, const char* value);
std::int64_t              copy_dna(std::int64_t id);
std::size_t               clear_window_extraction();
vec<std::int64_t>         comma_number(const char* text);
link                      link_scope(const char* domain, const char* source_list, const char* atomization_list);
vec<atomization>          select_link_window(const link& scope);
void                      write_link(const link& scope, const vec<std::pair<std::int64_t, std::int64_t>>& member, const vec<std::size_t>& set);
}
