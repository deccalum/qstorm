#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <qr/table.hpp>
#if defined(__GNUC__) && !defined(__clang__)
#  include <qr/row.hpp>
#endif
#include <span>
#include <string>
#include <type_traits>

#include "algorithm/axis_quantizer.h"
#include "algorithm/axis_signal.h"
#include "algorithm/dsp_transform.h"
#include "algorithm/sim_matrix.h"
#include "atom/atom_extractor.h"
#include "io/bridge.h"
#include "io/cache.h"
#include "synth/dsp_filter.h"
#include "synth/gen_noise.h"

namespace qstorm::table {

using io::cache;
using io::filesignal;
using io::mapped;
using io::signal;

std::span<std::byte> map_blob(qr::oid id);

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
qr::oid to_column(const blob<T>& column) {
  return column.id;
}

template <typename T>
blob<T> from_column(qr::oid id, std::type_identity<blob<T>>) {
  return {id, {}};
}

template <typename T>
blob<T> write_blob(const T& value);

inline blob<std::span<const std::byte>>
to_field(const vec<std::byte>& bytes, std::type_identity<blob<std::span<const std::byte>>>) {
  return write_blob(std::span<const std::byte>(bytes));
}

inline blob<std::span<const std::byte>>
to_field(std::span<const std::byte> bytes, std::type_identity<blob<std::span<const std::byte>>>) {
  return write_blob(bytes);
}

inline blob<algorithm::TimeFrequency>
to_field(const algorithm::TimeFrequency& tf, std::type_identity<blob<algorithm::TimeFrequency>>) {
  return write_blob(tf);
}

struct source {
  std::int64_t                     id;
  opt<std::string>                 domain;
  std::string                      origin;
  double                           hz;
  opt<double>                      z1;
  int                              channels;
  int                              bit_depth;
  blob<std::span<const std::byte>> audio;
  opt<std::string>                 title;
  opt<std::string>                 uploader;
  opt<std::string>                 url;
  opt<io::Original>                original;

  static consteval auto schema() { return qr::describe<source>().key<&source::id>(); }
};

struct decoded {
  std::int64_t      source_id;
  signal<double>    sample;
  signal<double>    log_mono;
  signal<double>    lin_mono;
  cache<vec<Level>> waveform;

  static consteval auto schema() {
    return qr::describe<decoded>().key<&decoded::source_id>().ref<&decoded::source_id, source>();
  }
};

struct dna {
  std::int64_t     id = 0;
  opt<std::string> name;
  atom::Factor     factor;

  static consteval auto schema() { return qr::describe<dna>().serial_key<&dna::id>(); }
};

struct ard {
  std::int64_t     id = 0;
  opt<std::string> name;
  matrix::Ard      factor;

  static consteval auto schema() { return qr::describe<ard>().serial_key<&ard::id>(); }
};

struct extraction {
  std::int64_t  id = 0;
  std::int64_t  source_id;
  qr::TimePoint time_pt = {};
  atom::Factor  factor;
  ms            x0;
  ms            x1;

  static consteval auto schema() {
    return qr::describe<extraction>()
      .serial_key<&extraction::id>()
      .cascade_ref<&extraction::source_id, decoded>()
      .stamp<&extraction::time_pt>();
  }
};

struct window {
  std::int64_t                     extraction;
  std::int64_t                     index;
  std::int64_t                     revision = 0;
  db                               floor;
  pt<ms, db>                       peak;
  atom::Root                       root;
  ms                               offset;
  atom::ADSR::Bound                adsr;
  blob<std::span<const std::byte>> audio;
  bool                             rejected = false;

  static consteval auto schema() {
    return qr::describe<window>()
      .key<&window::extraction, &window::index, &window::revision>()
      .cascade_ref<&window::extraction, table::extraction>()
      .revision<&window::revision>()
      .seq<&window::index>()
      .from<&window::offset, &atom::ADSR::x0>()
      .from<&window::adsr, &atom::ADSR::relative_bound>();
  }
};

struct transform {
  std::int64_t                   extraction;
  std::int64_t                   index;
  std::int64_t                   revision = 0;
  blob<algorithm::TimeFrequency> data;

  static consteval auto schema() {
    return qr::describe<transform>()
      .key<&transform::extraction, &transform::index, &transform::revision>()
      .cascade_ref<&transform::extraction, table::extraction>()
      .seq<&transform::index>()
      .from<&transform::data, &atom::Window::tf>();
  }
};

struct atomization {
  std::int64_t  id = 0;
  std::int64_t  extraction;
  std::int64_t  index;
  std::int64_t  revision;
  qr::TimePoint time_pt = {};
  int           channel;
  matrix::Ard   factor;
  double        floor;
  double        divergence;
  int           iteration;
  vec<>         trace;
  vec<>         residual;

  static consteval auto schema() {
    return qr::describe<atomization>()
      .serial_key<&atomization::id>()
      .cascade_ref<&atomization::extraction, table::extraction>()
      .stamp<&atomization::time_pt>()
      .from<&atomization::floor, &matrix::Relevance::floor>()
      .from<&atomization::residual, &qstorm::atom::matrix::Factorization::residual>();
  }
};

struct atom {
  std::int64_t                     atomization;
  std::int64_t                     index;
  double                           lambda;
  double                           divergence;
  bool                             relevant;
  opt<qstorm::atom::Spectral>      spectral;
  opt<ms>                          offset;
  opt<qstorm::atom::ADSR::Bound>   adsr;
  vec<>                            spectrum;
  vec<>                            activation;
  Qtz                              octave;
  vec<>                            density;
  blob<std::span<const std::byte>> audio;

  static consteval auto schema() {
    return qr::describe<atom>()
      .key<&atom::atomization, &atom::index>()
      .cascade_ref<&atom::atomization, table::atomization>()
      .seq<&atom::index>()
      .from<&atom::divergence, &matrix::Relevance::removed>();
  }
};

struct residual {
  std::int64_t                   atomization;
  blob<algorithm::TimeFrequency> layer;

  static consteval auto schema() {
    return qr::describe<residual>()
      .key<&residual::atomization>()
      .cascade_ref<&residual::atomization, table::atomization>();
  }
};

struct grouping {
  std::int64_t  id = 0;
  std::int64_t  atomization;
  qr::TimePoint time_pt = {};

  static consteval auto schema() {
    return qr::describe<grouping>()
      .serial_key<&grouping::id>()
      .cascade_ref<&grouping::atomization, table::atomization>()
      .stamp<&grouping::time_pt>();
  }
};

struct atom_pair {
  std::int64_t grouping;
  std::int64_t atom;
  std::int64_t other;
  double       cosine;
  double       correlation;
  bool         related;

  static consteval auto schema() {
    return qr::describe<atom_pair>()
      .key<&atom_pair::grouping, &atom_pair::atom, &atom_pair::other>()
      .cascade_ref<&atom_pair::grouping, table::grouping>();
  }
};

struct atom_group {
  std::int64_t grouping;
  std::int64_t atom;
  std::int64_t spectrum;
  std::int64_t event;

  static consteval auto schema() {
    return qr::describe<atom_group>()
      .key<&atom_group::grouping, &atom_group::atom>()
      .cascade_ref<&atom_group::grouping, table::grouping>();
  }
};

struct atom_adsr {
  std::int64_t                             id = 0;
  std::int64_t                             atomization;
  std::int64_t                             atom;
  qr::TimePoint                            time_pt = {};
  double                                   variance;
  ms                                       offset;
  opt<std::int64_t>                        band_index;
  opt<qstorm::atom::movement::BandSummary> band;
  qstorm::atom::ADSR::Bound                bound;
  double                                   drift_tau;
  double                                   drift_sigma;

  static consteval auto schema() {
    return qr::describe<atom_adsr>()
      .serial_key<&atom_adsr::id>()
      .cascade_ref<&atom_adsr::atomization, table::atomization>()
      .stamp<&atom_adsr::time_pt>()
      .order<&atom_adsr::atom, &atom_adsr::band_index>()
      .from<&atom_adsr::offset, &qstorm::atom::ADSR::x0>()
      .from<&atom_adsr::bound, &qstorm::atom::ADSR::relative_bound>()
      .from<&atom_adsr::drift_tau, &pt<>::x>()
      .from<&atom_adsr::drift_sigma, &pt<>::y>();
  }
};

struct adsr_stage {
  std::int64_t              adsr;
  std::int64_t              index;
  qstorm::atom::ADSR::Stage stage;

  static consteval auto schema() {
    return qr::describe<adsr_stage>()
      .key<&adsr_stage::adsr, &adsr_stage::index>()
      .cascade_ref<&adsr_stage::adsr, atom_adsr>()
      .seq<&adsr_stage::index>();
  }
};

struct atom_center {
  std::int64_t                   adsr;
  ms                             offset;
  algorithm::ADSR<ms, hz>::Bound bound;

  static consteval auto schema() {
    return qr::describe<atom_center>()
      .key<&atom_center::adsr>()
      .cascade_ref<&atom_center::adsr, atom_adsr>()
      .from<&atom_center::offset, &algorithm::ADSR<ms, hz>::x0>()
      .from<&atom_center::bound, &algorithm::ADSR<ms, hz>::relative_bound>();
  }
};

struct center_stage {
  std::int64_t                   adsr;
  std::int64_t                   index;
  algorithm::ADSR<ms, hz>::Stage stage;

  static consteval auto schema() {
    return qr::describe<center_stage>()
      .key<&center_stage::adsr, &center_stage::index>()
      .cascade_ref<&center_stage::adsr, atom_center>()
      .seq<&center_stage::index>();
  }
};

struct atom_spread {
  std::int64_t                   adsr;
  ms                             offset;
  algorithm::ADSR<ms, hz>::Bound bound;

  static consteval auto schema() {
    return qr::describe<atom_spread>()
      .key<&atom_spread::adsr>()
      .cascade_ref<&atom_spread::adsr, atom_adsr>()
      .from<&atom_spread::offset, &algorithm::ADSR<ms, hz>::x0>()
      .from<&atom_spread::bound, &algorithm::ADSR<ms, hz>::relative_bound>();
  }
};

struct spread_stage {
  std::int64_t                   adsr;
  std::int64_t                   index;
  algorithm::ADSR<ms, hz>::Stage stage;

  static consteval auto schema() {
    return qr::describe<spread_stage>()
      .key<&spread_stage::adsr, &spread_stage::index>()
      .cascade_ref<&spread_stage::adsr, atom_spread>()
      .seq<&spread_stage::index>();
  }
};

struct atom_band {
  std::int64_t                  id = 0;
  std::int64_t                  atomization;
  std::int64_t                  atom;
  std::int64_t                  band_index;
  qr::TimePoint                 time_pt = {};
  matrix::Ard                   factor;
  opt<std::int64_t>             k0;
  opt<std::int64_t>             k1;
  qstorm::atom::field::Centroid centroid;
  qstorm::atom::field::Spread   spread;
  qstorm::atom::field::Power    power;
  Qtz                           sample;
  Qtz                           qz;
  vec<>                         spectrum;
  Qtz                           qx;
  vec<>                         activation;
  double                        energy;

  static consteval auto schema() {
    return qr::describe<atom_band>()
      .serial_key<&atom_band::id>()
      .cascade_ref<&atom_band::atomization, table::atomization>()
      .stamp<&atom_band::time_pt>()
      .order<&atom_band::atom, &atom_band::band_index>()
      .seq<&atom_band::band_index>()
      .from<&atom_band::factor, &table::ard::factor>()
      .from<&atom_band::qx, &Signal<>::x_axis>()
      .from<&atom_band::activation, &Signal<>::value>();
  }
};

struct atom_filter {
  std::int64_t                             id = 0;
  std::int64_t                             atomization;
  std::int64_t                             atom;
  opt<std::int64_t>                        band_index;
  qr::TimePoint                            time_pt = {};
  opt<qstorm::atom::movement::BandSummary> band;
  opt<synth::noise::Config<double>>        noise;

  static consteval auto schema() {
    return qr::describe<atom_filter>()
      .serial_key<&atom_filter::id>()
      .cascade_ref<&atom_filter::atomization, table::atomization>()
      .stamp<&atom_filter::time_pt>()
      .order<&atom_filter::atom, &atom_filter::band_index>();
  }
};

struct filter_stage {
  std::int64_t                       filter;
  std::int64_t                       index;
  bool                               parallel;
  synth::filter::SpecVariant<double> spec;

  static consteval auto schema() {
    return qr::describe<filter_stage>()
      .key<&filter_stage::filter, &filter_stage::index>()
      .cascade_ref<&filter_stage::filter, atom_filter>()
      .seq<&filter_stage::index>();
  }
};

struct link {
  std::int64_t      id      = 0;
  qr::TimePoint     time_pt = {};
  vec<std::string>  domain;
  vec<std::int64_t> source;
  vec<std::int64_t> atomization;

  static consteval auto schema() {
    return qr::describe<link>().serial_key<&link::id>().stamp<&link::time_pt>();
  }
};

struct atom_link {
  std::int64_t link;
  std::int64_t atomization;
  std::int64_t atom;
  std::int64_t set_atomization;
  std::int64_t set_atom;

  static consteval auto schema() {
    return qr::describe<atom_link>()
      .key<&atom_link::link, &atom_link::atomization, &atom_link::atom>()
      .cascade_ref<&atom_link::link, table::link>()
      .cascade_ref<&atom_link::atomization, table::atomization>();
  }
};

struct Transaction {
  bool active = true;

  Transaction();
  ~Transaction();

  Transaction(const Transaction&)            = delete;
  Transaction& operator=(const Transaction&) = delete;

  void commit();
};

void connect();
void create();
void prune_blobs();
void read(const char* table, const char* parent);
void clear_cache(const char* table, const char* parent);

template <typename T>
vec<T> select();
template <typename T, typename Parent>
vec<T> select(const Parent& parent);
template <typename T, auto Member, typename Parent, typename Value>
vec<T> select_where(const Parent& parent, const Value& value);
template <typename T, auto Member, typename Values>
vec<T> select_in(const Values& values);
template <typename T, auto Member, typename Parent, typename Values>
vec<T> select_in(const Parent& parent, const Values& values);
template <typename T, typename... Key>
T find(Key... key);
template <typename T, typename... Key>
T latest(Key... key);
template <typename Target, typename T>
Target follow(const T& row);
template <typename T>
void insert(const T& row);
template <typename T>
void insert(const vec<T>& rows);
template <typename T>
T insert_returning(const T& row);
template <typename T>
void upsert(const T& row);
template <typename T>
void upsert(const vec<T>& rows);
template <typename T>
std::size_t remove();
template <typename T, typename Parent>
std::size_t remove(const Parent& parent);
template <typename T, auto NullableMember, typename Parent>
std::size_t remove_scoped(const Parent& parent, bool include_null, bool include_non_null);
template <typename ParentT, typename ChildT, auto ChildMember>
std::size_t remove_unreferenced();
template <typename T, typename V, typename... Key>
T edit_field(const char* column, const V& value, Key... key);
template <typename T, typename... Key>
void edit_text(const char* column, const char* value, Key... key);
template <typename T, typename... Key>
T clone(Key... key);

template <typename T, typename... Args>
T insert_from(const Args&... args) {
  const T row = qr::pack<T>(args...);
  if constexpr (qr::has_serial_v<T>)
    return insert_returning(row);
  else {
    insert(row);
    return row;
  }
}

template <typename T, typename... Args>
void insert_batch(const Args&... args) {
  insert(qr::pack_batch<T>(args...));
}

template <typename T, auto MemberA, auto MemberB, typename... Args>
void insert_upper_triangle(const vec<std::int64_t>& ids, const Args&... args) {
  insert(qr::pack_upper_triangle<T, MemberA, MemberB>(ids, args...));
}

template <typename T, typename... Args>
void upsert_from(const Args&... args) {
  upsert(qr::pack<T>(args...));
}

}
