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
#  include <meta>
#  include <qr/qr.hpp>
#else
#  include <chrono>
namespace qr { enum class oid : int64_t {}; }
#  define QR_KEY
#  define QR_SERIAL
#  define QR_TIME ::std::chrono::system_clock::time_point
#  define QR_REFERENCES(Table)
#  define QR_CASCADE
#endif

#include "algorithm/axis_quantizer.h"
#include "algorithm/dsp_stft.h"
#include "algorithm/sim_matrix.h"
#include "atom/atom_extractor.h"
#include "io/bridge.h"
#include "io/interpret_file.h"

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
      else
        return io::from_bytes<T>(std::span<const std::byte>(bytes));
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
struct spectrum {
  Qtz                qx;
  int                bits;
  Qtz                qz;
  int64_t            count;
  cache<Spectrum<Y>> data;

  const Spectrum<Y>& operator*() const { return *data; }
  const Spectrum<Y>* operator->() const { return data.operator->(); }
};

struct source {
  QR_KEY int64_t                   id;
  std::optional<std::string>       domain;
  std::string                      origin;
  double                           hz;
  std::optional<double>            z1;
  int                              channels;
  int                              bit_depth;
  blob<std::span<const std::byte>> audio;
  std::optional<std::string>       title;
  std::optional<std::string>       uploader;
  std::optional<std::string>       url;
  std::optional<io::Original>      original;
};

struct decoded {
  QR_KEY            QR_REFERENCES(table::source) int64_t source_id;
  spectrum<double>  sample;
  spectrum<double>  log_mono;
  spectrum<double>  linear_mono;
  cache<vec<Level>> waveform;
};

struct dna {
  QR_KEY QR_SERIAL int64_t   id;
  std::optional<std::string> name;
  atom::Factor               factor;
};

struct ard {
  QR_KEY QR_SERIAL int64_t   id;
  std::optional<std::string> name;
  matrix::Ard                factor;
};

struct extraction {
  QR_KEY QR_SERIAL int64_t id;
  QR_REFERENCES(table::decoded) QR_CASCADE int64_t source_id;
  QR_TIME      time_pt;
  atom::Factor factor;
  ms           x0;
  ms           x1;
};

struct root {
  QR_KEY                           QR_REFERENCES(table::extraction) QR_CASCADE int64_t extraction;
  QR_KEY int64_t                   index;
  QR_KEY int64_t                   revision;
  atom::Domain                     domain;
  ms                               offset;
  atom::ADSR                       adsr;
  blob<std::span<const std::byte>> audio;
  bool                             rejected;
};

struct stft {
  QR_KEY                      QR_REFERENCES(table::extraction) QR_CASCADE int64_t extraction;
  QR_KEY int64_t              index;
  QR_KEY int64_t              revision;
  blob<algorithm::stft::Stft> stft;
  blob<algorithm::stft::Stft> common;
};

struct atomization {
  QR_KEY QR_SERIAL int64_t id;
  QR_REFERENCES(table::extraction) QR_CASCADE int64_t extraction;
  int64_t     index;
  int64_t     revision;
  QR_TIME     time_pt;
  int         channel;
  matrix::Ard factor;
  double      floor;
  double      divergence;
  int         iteration;
  vec<>       trace;
  vec<>       residual;
};

struct component {
  QR_KEY                           QR_REFERENCES(table::atomization) QR_CASCADE int64_t atomization;
  QR_KEY int64_t                   index;
  double                           lambda;
  double                           divergence;
  bool                             relevant;
  std::optional<atom::Spectral>    spectral;
  std::optional<ms>                offset;
  std::optional<atom::ADSR>        adsr;
  vec<>                            spectrum;
  vec<>                            activation;
  Qtz                              octave;
  vec<>                            density;
  blob<std::span<const std::byte>> audio;
};

struct residual {
  QR_KEY                      QR_REFERENCES(table::atomization) QR_CASCADE int64_t atomization;
  blob<algorithm::stft::Stft> layer;
};

struct grouping {
  QR_KEY QR_SERIAL int64_t id;
  QR_REFERENCES(table::atomization) QR_CASCADE int64_t atomization;
  QR_TIME time_pt;
};

struct component_pair {
  QR_KEY         QR_REFERENCES(table::grouping) QR_CASCADE int64_t grouping;
  QR_KEY int64_t component;
  QR_KEY int64_t other;
  double         cosine;
  double         correlation;
  bool           related;
};

struct component_group {
  QR_KEY         QR_REFERENCES(table::grouping) QR_CASCADE int64_t grouping;
  QR_KEY int64_t component;
  int64_t        spectrum;
  int64_t        event;
};

struct component_adsr {
  QR_KEY QR_SERIAL int64_t id;
  QR_REFERENCES(table::atomization) QR_CASCADE int64_t atomization;
  int64_t                             component;
  QR_TIME                             time_pt;
  double                              variance;
  ms                                  offset;
  std::optional<int64_t>              band_index;
  std::optional<atom::Spectral::Band> band;
  atom::ADSR::Bound                   bound;
};

struct adsr_stage {
  QR_KEY            QR_REFERENCES(table::component_adsr) QR_CASCADE int64_t adsr;
  QR_KEY int64_t    index;
  atom::ADSR::Stage stage;
};

struct component_band {
  QR_KEY QR_SERIAL int64_t id;
  QR_REFERENCES(table::atomization) QR_CASCADE int64_t atomization;
  int64_t              component;
  int64_t              band_index;
  QR_TIME              time_pt;
  matrix::Ard          factor;
  atom::Spectral::Band band;
  Qtz                  sample;
  Qtz                  qz;
  vec<>                spectrum;
  Qtz                  qx;
  vec<>                activation;
  double               energy;
};

struct component_filter {
  QR_KEY QR_SERIAL int64_t id;
  QR_REFERENCES(table::atomization) QR_CASCADE int64_t atomization;
  int64_t                   component;
  opt<int64_t>              band_index;
  QR_TIME                   time_pt;
  opt<atom::Spectral::Band> band;
  vec<>                     pole_z;
  vec<>                     pole_bw;
  vec<>                     zero_z;
  vec<>                     zero_bw;
};

struct linking {
  QR_KEY QR_SERIAL int64_t id;
  QR_TIME                  time_pt;
  std::string              domain;
  vec<int64_t>             source;
  vec<int64_t>             atomization;
};

struct component_link {
  QR_KEY         QR_REFERENCES(table::linking) QR_CASCADE int64_t linking;
  QR_KEY         QR_REFERENCES(table::atomization) QR_CASCADE int64_t atomization;
  QR_KEY int64_t component;
  int64_t        set_atomization;
  int64_t        set_component;
};

struct column_setting {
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
consteval size_t named_count(std::meta::info field) {
  const Supply each[]{supply_of<T, From>(field)...};
  size_t       count = 0;
  for (Supply kind : each) count += kind == Supply::named;
  return count;
}

template <typename T, typename... From>
consteval size_t member_count(std::meta::info field) {
  const Supply each[]{supply_of<T, From>(field)...};
  size_t       count = 0;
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
      constexpr size_t named = named_count<T, From...>(field);
      constexpr size_t count = named == 0 ? member_count<T, From...>(field) : named;
      static_assert(count != 0, "no argument supplies this field");
      static_assert(count < 2, "several arguments supply this field");
      template for (constexpr size_t i : std::views::iota(0uz, sizeof...(From))) {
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
spectrum<Y> spectrum_from_file(const std::string& file) {
  const std::span<std::byte>         region = map_file(file);
  const std::byte*                   at     = region.data();
  const typename Spectrum<Y>::Header hdr    = Spectrum<Y>::read_header(at);
  unmap_file(region);
  const int64_t            count = static_cast<int64_t>(hdr.nc);
  const cache<Spectrum<Y>> data{std::filesystem::path(file).filename().string(), {}};
  return {hdr.qx, hdr.bits, hdr.qz, count, data};
}

void write_audio(int64_t id, const std::string& domain, const std::string& origin,
                 const io::Probe& probed, int bit_depth, double z1, const std::string& stem,
                 std::span<const std::byte> audio);
void write_decoded(int64_t source_id, const std::string& sample_file,
                   const std::string& log_mono_file, const std::string& linear_mono_file,
                   const std::string& waveform_file);
void write_root_extraction(const decoded& source, const dna& factor, const Spectrum<>& window,
                           std::span<const atom::Atom> found, std::span<const vec<std::byte>> audio,
                           std::span<const algorithm::stft::Stft> root_stft,
                           std::span<const algorithm::stft::Stft> root_common);
void write_atomization(const root& row, const ard& factor, int channel,
                       const matrix::Relevance& relevance, const vec<>& residual,
                       const atom::Atom& atom);
void write_stft(const root& row, const algorithm::stft::Stft& native,
                const algorithm::stft::Stft& common_frame);
void write_residual(const atomization& source, const algorithm::stft::Stft& layer);
void write_group(const atomization& source, const vec<component>& live, const vvec<>& pair_cosine,
                 const vvec<>& pair_correlation, const vvec<bool>& pair_related,
                 const vec<size_t>& spectrum_set, const vec<size_t>& event_set);
void write_adsr(const atomization& source, std::span<const int64_t> comp_index,
                std::span<const opt<int64_t>> band_index, double variance,
                std::span<const atom::ADSR::Contour> contour);
void write_band(const atomization& source, const vec<component>& live, const ard& factor,
                std::span<const Qtz> sample_axis, std::span<const atom::Atom> extracted);
void write_filter(const atomization& source, std::span<const int64_t> comp_index,
                  std::span<const opt<int64_t>>                band_index,
                  std::span<const opt<atom::Spectral::Band>>   band,
                  std::span<const algorithm::filter::PoleZero> filter);
vec<component_adsr>         select_component_adsr(int64_t atom_id);
atom::ADSR::Contour         adsr_from_row(const component_adsr& row);
vec<component_band>         select_component_band(int64_t atom_id);
vec<component_filter>       select_component_filter(int64_t atom_id);
algorithm::filter::PoleZero filter_from_row(const component_filter& row);
vec<component>              select_live_component(int64_t atom_id);
std::pair<vvec<>, vvec<>>   split_spectrum_activation(const vec<component>& part);
root                        edit_root(int64_t id, int64_t index, const char* column, double value);
void                        restore_root(int64_t id, int64_t index);
void                        edit_dna(int64_t id, const char* column, const char* value);
int64_t                     copy_dna(int64_t id);
size_t                      clear_root_extraction();
vec<int64_t>                comma_number(const char* text);
linking link_scope(const char* domain, const char* source_list, const char* atomization_list);
vec<atomization> select_link_window(const linking& scope);
void             write_link(const linking& scope, const vec<std::pair<int64_t, int64_t>>& member,
                            const vec<size_t>& set);
}

namespace qstorm::setting {
struct part {};
inline constexpr char   token[6]{0, 'd', 'm', 'H', 't', 'o'};
inline constexpr size_t D = 5;
inline constexpr size_t M = 9;
inline constexpr size_t O = 20;
inline constexpr size_t H[16]{12, 13, 14, 15, 0, 0, 0, 0, 0, 0, 0, 0, 12, 13, 14, 15};

using source = part[1][2][2][2][2][2][2][2][2][2][2][2][2][2][2][2][2][2][2];
using root = part[2][2][2][2][2][1][0][0][2][2][2][2][0][0][2][2][1][O][O][O][O + 1][0][0][0][0][0]
                 [0][0][0][0][0][2][O + 2][2][0];
using component  = part[1][1][1][1][1][1][1][1][1][1][1][1][1][1][1][1][O + 1][O + 1][O + 1][O + 1]
                       [1][1][1][1][1][1][1][1][1][1][1][O + 1][1][1][1][1][1][1][1];
using Factor     = part[0][0][2][2][2][2][2][2][2][0][2][2][2][2];
using dna        = part[0][0][0][0][1][1][1][1][1][1][1][0][1][1][1][1];
using time_point = part[D][D][M][M][2 [H][H]];
}
