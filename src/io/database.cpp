#define QSTORM_DATABASE_IMPL
#include "io/database.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <map>
#include <meta>
#include <mutex>
#include <qr/qr.hpp>
#include <span>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "io/bridge.h"

namespace qstorm::table {
template <typename T>
consteval std::span<const std::meta::info> keys_of() {
  vec<std::meta::info> found;
  for (std::meta::info member : qr::detail::nonstatic_members_of<T>())
    if (qr::detail::annotated(member)) found.push_back(member);
  return std::define_static_array(found);
}

template <typename T>
consteval std::meta::info parent_of() {
  for (std::meta::info member : qr::detail::nonstatic_members_of<T>())
    if (qr::detail::referenced(member) != std::meta::info{}) return member;
  return std::meta::info{};
}

consteval bool reaches(auto from, auto target) {
  constexpr std::meta::access_context context = std::meta::access_context::unchecked();
  for (std::meta::info member : std::meta::nonstatic_data_members_of(from, context)) {
    const std::meta::info next = qr::detail::referenced(member);
    if (next == target) return true;
    if (next != std::meta::info{} && reaches(next, target)) return true;
  }
  return false;
}

template <typename T, size_t... i, typename... Key>
qr::Predicate keyed(std::index_sequence<i...>, const Key&... key) {
  constexpr std::span<const std::meta::info> key_member = keys_of<T>();
  return (... && (qr::column<T, &[:key_member[i]:]> == key));
}

template <typename T>
bool same_entry(const T& a, const T& b) {
  bool same = true;
  template for (constexpr std::meta::info member : qr::detail::nonstatic_members_of<T>()) {
    if constexpr (qr::detail::annotated(member) && std::meta::identifier_of(member) != "revision")
      same = same && a.[:member:] == b.[:member:];
  }
  return same;
}

template <typename T>
vec<T> current(const vec<T>& rows) {
  vec<T> found;
  for (const T& each : rows)
    if (!found.empty() && same_entry(found.back(), each))
      found.back() = each;
    else
      found.push_back(each);
  return found;
}

template <typename T>
vec<T> select() {
  const vec<T> found = db->select<T>();
  return current(found);
}

template <typename T, typename Parent>
vec<T> select(const Parent& parent) {
  constexpr std::meta::info member = parent_of<T>();
  const vec<T>              found  = db->select<T>(qr::column<T, &[:member:]> == parent);
  return current(found);
}

template <typename T, typename... Key>
T find(Key... key) {
  const vec<T> found = db->select<T>(keyed<T>(std::index_sequence_for<Key...>{}, key...));
  return found.front();
}

template <typename T, typename... Key>
T latest(Key... key) {
  const vec<T> found = db->select<T>(keyed<T>(std::index_sequence_for<Key...>{}, key...));
  return found.back();
}

template <typename Target, typename T>
Target follow(const T& row) {
  Target found;
  template for (constexpr std::meta::info member : qr::detail::nonstatic_members_of<T>()) {
    constexpr std::meta::info next = qr::detail::referenced(member);
    if constexpr (next == ^^Target)
      found = find<Target>(row.[:member:]);
    else if constexpr (next != std::meta::info{} && reaches(next, ^^Target))
      found = follow<Target>(find<typename[:next:]>(row.[:member:]));
  }
  return found;
}

template <typename T>
consteval std::meta::info audio_member() {
  for (std::meta::info member : qr::detail::nonstatic_members_of<T>())
    if (std::meta::type_of(member) == ^^blob<std::span<const std::byte>>) return member;
  return std::meta::info{};
}

source audio_source(qr::oid audio) {
  const blob<std::span<const std::byte>> held{audio, {}};
  source                                 found;
  template for (constexpr std::meta::info type : qr::detail::members_of<^^qstorm::table>()) {
    if constexpr (std::meta::is_type(type) && !std::meta::is_type_alias(type)
                  && std::meta::is_class_type(type)) {
      if constexpr (audio_member<typename[:type:]>() != std::meta::info{}) {
        constexpr std::meta::info   member = audio_member<typename[:type:]>();
        const vec<typename[:type:]> row
          = db->select<typename[:type:]>(qr::column<typename[:type:], &[:member:]> == held);
        for (const typename[:type:]& each : row)
          if constexpr (type == ^^source)
            found = each;
          else
            found = follow<source>(each);
      }
    }
  }
  return found;
}

template <typename T>
auto parse_parent_key(const char* text) {
  constexpr std::meta::info member = parent_of<T>();
  if constexpr (std::meta::type_of(member) == ^^std::optional<std::string>)
    return std::string(text);
  else
    return std::strtoll(text, nullptr, 10);
}

template <typename T, typename Parent>
void remove(const Parent& parent) {
  constexpr std::meta::info member = parent_of<T>();
  db->transaction([&] {
    db->remove(qr::delete_from<T>().where(qr::column<T, &[:member:]> == parent));
    remove_unreferenced_blob();
  });
}

template <typename T>
void read_rows(const char* parent) {
  if constexpr (parent_of<T>() == std::meta::info{}) {
    const vec<T> rows = select<T>();
    qr::write_rows(rows, io::output);
  }
  else {
    const vec<T> rows = parent ? select<T>(parse_parent_key<T>(parent)) : select<T>();
    qr::write_rows(rows, io::output);
  }
}

void read(const char* table, const char* parent) {
  template for (constexpr std::meta::info type : qr::detail::members_of<^^qstorm::table>()) {
    if constexpr (std::meta::is_type(type) && !std::meta::is_type_alias(type)
                  && std::meta::is_class_type(type))
      if (std::meta::identifier_of(type) == table) read_rows<typename[:type:]>(parent);
  }
}

void remove_unreferenced_blob() {
  vec<qr::ColumnRef> referencing;
  template for (constexpr std::meta::info type : qr::detail::members_of<^^qstorm::table>()) {
    if constexpr (std::meta::is_type(type) && !std::meta::is_type_alias(type)
                  && std::meta::is_class_type(type)) {
      for (const qr::ColumnSpec& column : qr::columns_of<typename[:type:]>()) {
        if (column.type != qr::sql_type<qr::oid>()) continue;
        referencing.push_back(qr::ColumnRef{qr::table_name_of<typename[:type:]>(), column.name});
      }
    }
  }
  const pqxx::result unlinked = db->run(qr::compile_unlink_unreferenced_blobs(referencing));
  for (const pqxx::row_ref each : unlinked)
    std::filesystem::remove(io::path(each[0].as<int64_t>(), ".blob"));
}

static std::mutex              admission_lock;
static std::condition_variable admission_ready;
static size_t                  admitted_bytes = 0;
static thread_local size_t     admitted_here  = 0;

static void admit_file(size_t size) {
  std::unique_lock hold(admission_lock);
  while (admitted_here == 0 && admitted_bytes > 0 && admitted_bytes + size > io::available_memory())
    admission_ready.wait(hold);
  admitted_bytes += size;
  admitted_here += size;
}

std::span<std::byte> map_file(const std::string& file) {
  const size_t size = std::filesystem::file_size(file);
  admit_file(size);
  const int   fd    = ::open(file.c_str(), O_RDONLY | O_CLOEXEC);
  void* const start = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
  ::close(fd);
  return {static_cast<std::byte*>(start), size};
}

std::span<std::byte> map_blob(qr::oid id) {
  const std::string file = io::path(static_cast<int64_t>(id), ".blob");
  if (!std::filesystem::exists(file)) {
    const std::string part = std::format("{}.{}", file, ::gettid());
    db->export_blob(id, part);
    std::filesystem::rename(part, file);
  }
  return map_file(file);
}

void unmap_file(std::span<std::byte> mapped) {
  ::munmap(mapped.data(), mapped.size());
  {
    const std::scoped_lock hold(admission_lock);
    admitted_bytes -= mapped.size();
    admitted_here -= mapped.size();
  }
  admission_ready.notify_all();
}

void clear_cache(const char* table, const char* parent) {
  template for (constexpr std::meta::info type : qr::detail::members_of<^^qstorm::table>()) {
    if constexpr (std::meta::is_type(type) && !std::meta::is_type_alias(type)
                  && std::meta::is_class_type(type))
      if constexpr (parent_of<typename[:type:]>() != std::meta::info{})
        if (std::meta::identifier_of(type) == table)
          remove<typename[:type:]>(parse_parent_key<typename[:type:]>(parent));
  }
}

consteval std::meta::info lookup(std::meta::info type) {
  const std::meta::info plain = std::meta::dealias(type);
  const std::meta::info named
    = std::meta::has_template_arguments(plain) ? std::meta::template_of(plain) : plain;
  if (!std::meta::has_identifier(named)) return std::meta::info{};
  for (std::meta::info each : qr::detail::members_of<^^setting>())
    if (std::meta::is_type_alias(each)
        && std::meta::identifier_of(each) == std::meta::identifier_of(named))
      return each;
  return std::meta::info{};
}

template <typename Shape>
void extents(vec<size_t>& bounds) {
  if constexpr (std::rank_v<Shape> > 0) {
    bounds.push_back(std::extent_v<Shape>);
    extents<std::remove_extent_t<Shape>>(bounds);
  }
}

template <typename Shape>
void split(vvec<size_t>& columns) {
  vec<size_t> whole;
  extents<Shape>(whole);
  for (size_t bound : whole) columns.push_back({bound});
}

template <typename M, std::meta::info found, size_t K = 0>
void collect_member(vvec<size_t>& columns) {
  const vec<size_t> plain{1};
  if constexpr (qr::is_column_value<M>()) {
    if constexpr (found == std::meta::info{})
      columns.push_back(plain);
    else {
      vec<size_t> bounds;
      extents<typename[:found:]>(bounds);
      columns.push_back(bounds);
    }
  }
  else if constexpr (qr::IsVariantType<M>::value) {
    using Alternative = std::variant_alternative_t<K, M>;
    collect_member<Alternative, lookup(^^Alternative)>(columns);
    if constexpr (K + 1 < std::variant_size_v<M>) collect_member<M, found, K + 1>(columns);
  }
  else if constexpr (found == std::meta::info{}) {
    columns.insert(columns.end(), qr::detail::member_leaf_count<M>(), plain);
  }
  else {
    static_assert(std::rank_v<typename[:found:]> == qr::detail::leaf_count<M>());
    split<typename[:found:]>(columns);
  }
}

template <typename T>
void collect(vvec<size_t>& columns) {
  template for (constexpr std::meta::info base : qr::detail::bases_of<T>()) {
    collect<typename[:std::meta::type_of(base):]>(columns);
  }
  template for (constexpr std::meta::info member : qr::detail::nonstatic_members_of<T>()) {
    collect_member<typename[:std::meta::type_of(member):], lookup(std::meta::type_of(member))>(
      columns);
  }
}

template <typename T>
vvec<size_t> bounds_of() {
  vvec<size_t>              columns;
  constexpr std::meta::info whole = lookup(^^T);
  if constexpr (whole == std::meta::info{}) { collect<T>(columns); }
  else {
    static_assert(std::rank_v<typename[:whole:]> == qr::detail::leaf_count<T>());
    split<typename[:whole:]>(columns);
  }
  return columns;
}

template <typename T>
vec<column_setting> settings_of() {
  const vec<qr::ColumnSpec>& columns = qr::columns_of<T>();
  const vvec<size_t>         bounds  = bounds_of<T>();
  vec<column_setting>        rows;
  for (size_t i = 0; i < columns.size(); ++i) {
    column_setting row{std::string(qr::table_name_of<T>()), columns[i].name, {}, {}};
    for (size_t bound : bounds[i]) {
      const char each = setting::token[bound / 4];
      row.code.push_back(static_cast<double>(bound % 4));
      if (each) row.token += each;
    }
    rows.push_back(row);
  }
  return rows;
}

template <typename T>
void migrate_table(const vec<std::string>& claimed) {
  const std::string          table(qr::table_name_of<T>());
  const vec<qr::ColumnSpec>& columns = qr::columns_of<T>();
  const vec<std::string> existing = db->run_rows<std::string>(qr::compile_select_stored_tables());
  if (std::ranges::contains(existing, table)) return;
  std::string best;
  size_t      best_shared = 0;
  size_t      best_count  = 0;
  for (const std::string& name : existing) {
    if (std::ranges::contains(claimed, name)) continue;
    const vec<qr::StoredColumn> stored
      = db->run_rows<qr::StoredColumn>(qr::compile_select_stored_columns(name));
    size_t shared = 0;
    for (const qr::StoredColumn& column : stored)
      shared += std::ranges::contains(columns, column.name, &qr::ColumnSpec::name);
    if (shared > best_shared) {
      best        = name;
      best_shared = shared;
      best_count  = 1;
    }
    else if (shared == best_shared)
      ++best_count;
  }
  if (best_shared == 0 || best_count != 1) return;
  db->run(qr::compile_rename_table<T>(best));
  db->update(qr::update<column_setting>()
               .set(qr::column<column_setting, &column_setting::table>, table)
               .where(qr::column<column_setting, &column_setting::table> == best));
}

template <typename T>
void migrate_columns() {
  const std::string          table(qr::table_name_of<T>());
  const vec<qr::ColumnSpec>& columns = qr::columns_of<T>();
  const vec<int64_t> wanted_type = db->run_rows<int64_t>(qr::compile_select_column_type_oids<T>());
  const vec<qr::StoredColumn> stored
    = db->run_rows<qr::StoredColumn>(qr::compile_select_stored_columns(table));
  vec<qr::StoredColumn> dropped;
  for (const qr::StoredColumn& column : stored)
    if (!std::ranges::contains(columns, column.name, &qr::ColumnSpec::name))
      dropped.push_back(column);
  vec<int64_t> added_type;
  for (size_t i = 0; i < columns.size(); ++i)
    if (!std::ranges::contains(stored, columns[i].name, &qr::StoredColumn::name))
      added_type.push_back(wanted_type[i]);
  for (size_t i = 0; i < columns.size(); ++i) {
    const qr::ColumnSpec& column  = columns[i];
    const int64_t         type    = wanted_type[i];
    const auto            kept    = std::ranges::find(stored, column.name, &qr::StoredColumn::name);
    const auto            renamed = std::ranges::find(dropped, type, &qr::StoredColumn::type);
    const bool       unique_type  = std::ranges::count(dropped, type, &qr::StoredColumn::type) == 1
                                 && std::ranges::count(added_type, type) == 1;
    qr::StoredColumn now{column.name, type, false};
    if (kept != stored.end()) { now = *kept; }
    else if (unique_type) {
      db->run(qr::compile_rename_column<T>(renamed->name, column.name));
      db->update(qr::update<column_setting>()
                   .set(qr::column<column_setting, &column_setting::column>, column.name)
                   .where(qr::column<column_setting, &column_setting::table> == table
                          && qr::column<column_setting, &column_setting::column> == renamed->name));
      now.not_null = renamed->not_null;
      dropped.erase(renamed);
    }
    else { db->run(qr::compile_add_column<T>(column)); }
    if (now.type != type) db->run(qr::compile_retype_column<T>(column));
    if (column.stamp) db->run(qr::compile_set_default_now<T>(column.name));
    if (now.not_null && column.nullable) db->run(qr::compile_drop_not_null<T>(column.name));
    if (!now.not_null && !column.nullable) {
      db->run(qr::compile_delete_null_rows<T>(column.name));
      db->run(qr::compile_set_not_null<T>(column.name));
    }
  }
  for (const qr::StoredColumn& column : dropped) {
    db->run(qr::compile_drop_column<T>(column.name));
    db->remove(qr::delete_from<column_setting>().where(
      qr::column<column_setting, &column_setting::table> == table
      && qr::column<column_setting, &column_setting::column> == column.name));
  }
  const vec<qr::StoredPrimaryKey> key
    = db->run_rows<qr::StoredPrimaryKey>(qr::compile_select_stored_primary_key(table));
  vec<std::string> stored_key;
  for (const qr::StoredPrimaryKey& each : key) stored_key.push_back(each.column);
  vec<std::string> wanted_key;
  for (const qr::ColumnSpec& column : columns)
    if (column.key) wanted_key.push_back(column.name);
  std::ranges::sort(stored_key);
  std::ranges::sort(wanted_key);
  if (stored_key == wanted_key) return;
  if (!key.empty()) db->run(qr::compile_drop_constraint<T>(key.front().constraint));
  db->run(qr::compile_add_primary_key<T>());
}

bool same_foreign_key(const qr::ColumnSpec& column, const qr::StoredForeignKey& key) {
  return column.name == key.column && column.references == key.references
      && column.cascade == key.cascade;
}

template <typename T>
void migrate_references() {
  const std::string               table(qr::table_name_of<T>());
  const vec<qr::ColumnSpec>&      columns = qr::columns_of<T>();
  const vec<qr::StoredForeignKey> stored
    = db->run_rows<qr::StoredForeignKey>(qr::compile_select_stored_foreign_keys(table));
  for (const qr::StoredForeignKey& key : stored) {
    bool kept = false;
    for (const qr::ColumnSpec& column : columns) kept = kept || same_foreign_key(column, key);
    if (!kept) db->run(qr::compile_drop_constraint<T>(key.constraint));
  }
  for (const qr::ColumnSpec& column : columns) {
    if (column.references.empty()) continue;
    bool present = false;
    for (const qr::StoredForeignKey& key : stored)
      present = present || same_foreign_key(column, key);
    if (!present) db->run(qr::compile_add_foreign_key<T>(column));
  }
}

template <typename... T>
void migrate() {
  const vec<std::string> claimed{std::string(qr::table_name_of<T>())...};
  (migrate_table<T>(claimed), ...);
  (db->create<T>(), ...);
  (migrate_columns<T>(), ...);
  (migrate_references<T>(), ...);
  vec<column_setting> setting;
  (setting.append_range(settings_of<T>()), ...);
  db->upsert(setting);
}

void remove_stft_misaligned_with_root() {
  const vec<root>                                         roots = db->select<root>();
  std::map<std::tuple<int64_t, int64_t, int64_t>, double> x0;
  for (const root& each : roots)
    x0.insert_or_assign(std::tuple{each.extraction, each.index, each.revision}, each.offset);
  const vec<stft> written = db->select<stft>();
  for (const stft& each : written) {
    const std::tuple<int64_t, int64_t, int64_t> window{each.extraction, each.index, each.revision};
    if (!x0.contains(window)) continue;
    const size_t         pos_at = sizeof(size_t) + sizeof(double);
    const vec<std::byte> head   = db->read_blob_head(each.stft.id, pos_at + sizeof(double));
    double               pos;
    std::memcpy(&pos, head.data() + pos_at, sizeof pos);
    if (pos == x0.at(window)) continue;
    db->remove(qr::delete_from<stft>().where(
      keyed<stft>(std::index_sequence_for<int64_t, int64_t, int64_t>{}, each.extraction, each.index,
                  each.revision)));
    db->remove(qr::delete_from<atomization>().where(
      qr::column<atomization, &atomization::extraction> == each.extraction
      && qr::column<atomization, &atomization::index> == each.index
      && qr::column<atomization, &atomization::revision> == each.revision));
  }
}

void connect() { db.emplace(env::require(env::var::db_url)); }

void create() {
  connect();
  db->transaction([] {
    migrate<source, decoded, dna, ard, extraction, root, stft, atomization, component, residual,
            grouping, component_pair, component_group, component_adsr, adsr_stage, component_band,
            component_filter, linking, component_link, column_setting>();
    remove_stft_misaligned_with_root();
    remove_unreferenced_blob();
    if (db->select<ard>().empty()) {
      const std::string name = "default";
      const matrix::Ard factor{};
      db->insert(row_from<ard>(QR_NAMED(name, factor)));
    }
  });
}

void write_audio(int64_t id, const std::string& domain, const std::string& origin,
                 const io::Probe& probed, int bit_depth, double z1, const std::string& stem,
                 std::span<const std::byte> audio) {
  const size_t               i0        = stem.find(env::described);
  const size_t               i1        = stem.find(env::described, i0 + env::described.size());
  const bool                 described = i1 != std::string::npos;
  std::optional<std::string> uploader;
  std::optional<std::string> title;
  if (described) {
    uploader = stem.substr(i0 + env::described.size(), i1 - i0 - env::described.size());
    title    = stem.substr(i1 + env::described.size());
  }
  const std::string  url      = std::string(env::freesound) + std::to_string(id) + "/";
  const int          channels = probed.ch;
  const io::Original original = probed.org;
  db->begin();
  const blob<std::span<const std::byte>> stored = write_blob(audio);
  db->upsert(row_from<source>(
    probed, stored,
    QR_NAMED(id, domain, origin, z1, channels, bit_depth, title, uploader, url, original)));
  remove_unreferenced_blob();
  db->commit();
}

void write_decoded(int64_t source_id, const std::string& sample_file,
                   const std::string& log_mono_file, const std::string& lin_mono_file,
                   const std::string& waveform_file) {
  db->begin();
  const spectrum<double>  sample      = spectrum_from_file<double>(sample_file);
  const spectrum<double>  log_mono    = spectrum_from_file<double>(log_mono_file);
  const spectrum<double>  linear_mono = spectrum_from_file<double>(lin_mono_file);
  const cache<vec<Level>> waveform{std::filesystem::path(waveform_file).filename().string(), {}};
  db->upsert(row_from<decoded>(QR_NAMED(source_id, sample, log_mono, linear_mono, waveform)));
  remove_unreferenced_blob();
  db->commit();
}

static atom::ADSR adsr_rebased(const atom::ADSR& adsr, double from, double to) {
  const double shift   = from - to;
  atom::ADSR   rebased = adsr;
  rebased.peak         = adsr.peak + shift;
  rebased.sustain      = adsr.sustain + shift;
  rebased.x1           = adsr.x1 + shift;
  rebased.center       = adsr.center + shift;
  return rebased;
}

static atom::ADSR adsr_relative_to_x0(const atom::ADSR& adsr) {
  atom::ADSR relative = adsr_rebased(adsr, 0.0, adsr.x0);
  relative.x0         = 0.0;
  return relative;
}

static atom::ADSR::Bound bound_shifted(const atom::ADSR::Bound& bound, double shift) {
  atom::ADSR::Bound rebased = bound;
  rebased.x0                = ms{bound.x0 + shift};
  rebased.peak              = ms{bound.peak + shift};
  rebased.sustain           = ms{bound.sustain + shift};
  rebased.x1                = ms{bound.x1 + shift};
  rebased.center            = ms{bound.center + shift};
  return rebased;
}

static atom::ADSR::Bound bound_relative_to_x0(const atom::ADSR::Bound& bound) {
  atom::ADSR::Bound relative = bound_shifted(bound, -bound.x0);
  relative.x0                = ms{0.0};
  return relative;
}

static atom::ADSR::Stage stage_shifted(const atom::ADSR::Stage& stage, double shift) {
  atom::ADSR::Stage rebased = stage;
  rebased.level.c0.x        = ms{stage.level.c0.x + shift};
  rebased.level.c.x         = ms{stage.level.c.x + shift};
  rebased.level.c1.x        = ms{stage.level.c1.x + shift};
  if (rebased.pitch) {
    rebased.pitch->c0.x = ms{stage.pitch->c0.x + shift};
    rebased.pitch->c.x  = ms{stage.pitch->c.x + shift};
    rebased.pitch->c1.x = ms{stage.pitch->c1.x + shift};
  }
  return rebased;
}

static atom::ADSR::Stage stage_relative_to_x0(const atom::ADSR::Stage& stage, double x0) {
  return stage_shifted(stage, -x0);
}

void write_root_extraction(const decoded& source, const dna& factor, const Spectrum<>& window,
                           std::span<const atom::Atom> found, std::span<const vec<std::byte>> audio,
                           std::span<const algorithm::stft::Stft> root_stft,
                           std::span<const algorithm::stft::Stft> root_common) {
  const ms      x0       = window.x0();
  const ms      x1       = window.x1();
  const int64_t revision = 0;
  const bool    rejected = false;
  db->begin();
  const int64_t extraction
    = db->insert_returning(row_from<table::extraction>(source, factor.factor, QR_NAMED(x0, x1)));
  vec<root>        rows;
  vec<table::stft> stft_rows;
  for (int64_t index = 0; index < std::ssize(found); ++index) {
    const blob<std::span<const std::byte>> stored
      = write_blob(std::span<const std::byte>(audio[index]));
    const atom::ADSR& found_adsr = std::get<atom::ADSR>(found[index].component.front());
    const ms          offset     = found_adsr.x0;
    const atom::ADSR  adsr       = adsr_relative_to_x0(found_adsr);
    const root row = row_from<root>(*found[index].domain, stored,
                                    QR_NAMED(extraction, index, revision, offset, adsr, rejected));
    const blob<algorithm::stft::Stft> stft   = write_blob(root_stft[index]);
    const blob<algorithm::stft::Stft> common = write_blob(root_common[index]);
    rows.push_back(row);
    stft_rows.push_back(row_from<table::stft>(row, QR_NAMED(stft, common)));
  }
  db->insert(rows);
  db->insert(stft_rows);
  db->commit();
}

void write_atomization(const root& row, const ard& factor, int ch,
                       const matrix::Relevance& relevance, const vec<>& residual,
                       const atom::Atom& atom) {
  const stft                   root_stft  = find<stft>(row.extraction, row.index, row.revision);
  const decoded                dcode      = follow<decoded>(row);
  const source                 source_row = follow<source>(row);
  const algorithm::stft::Stft& common     = *root_stft.common;
  const Spectrum<> signal = io::flac_decode(*row.audio, row.offset, dcode.sample.qz).as<double>();
  vvec<>           component_spectrum;
  vvec<>           component_activation;
  vvec<size_t>     member;
  for (size_t k = 0; k < atom.atom.size(); ++k) {
    component_spectrum.push_back(std::get<atom::Raw>(atom.atom[k].component[0]).val);
    component_activation.push_back(std::get<atom::Raw>(atom.atom[k].component[1]).val);
    member.push_back({k});
  }
  const vec<Spectrum<>> audio = matrix::component_audio(
    signal, *root_stft.stft, common.band.front().x_axis(), component_spectrum, component_activation,
    matrix::power_matrix(common.band), member);

  const int channel = ch;
  db->begin();
  const int64_t atomization = db->insert_returning(
    row_from<table::atomization>(row, factor, relevance, QR_NAMED(channel, residual)));
  vec<component> rows;
  for (int64_t index = 0; index < std::ssize(atom.atom); ++index) {
    const vec<atom::Component>&   part       = atom.atom[index].component;
    const double                  lambda     = relevance.lambda[index];
    const double                  divergence = relevance.removed[index];
    const bool                    relevant   = relevance.relevant[index];
    const vec<>                   spectrum   = std::get<atom::Raw>(part[0]).val;
    const vec<>                   activation = std::get<atom::Raw>(part[1]).val;
    const Qtz                     octave     = std::get<atom::Raw>(part[2]).axis;
    const vec<>                   density    = std::get<atom::Raw>(part[2]).val;
    std::optional<atom::Spectral> spectral;
    std::optional<ms>             offset;
    std::optional<atom::ADSR>     adsr;
    const Spectrum<>&             comp_audio = audio[index];
    offset                                   = ms{comp_audio.x0()};
    for (const atom::Component& each : part) {
      if (const atom::Spectral* found = std::get_if<atom::Spectral>(&each)) spectral = *found;
      if (const atom::ADSR* found = std::get_if<atom::ADSR>(&each))
        adsr = adsr_rebased(*found, 0.0, comp_audio.x0());
    }
    const vec<std::byte> flac = io::flac_encode(comp_audio, source_row.bit_depth).value();
    const blob<std::span<const std::byte>> stored = write_blob(std::span<const std::byte>(flac));
    rows.push_back(row_from<component>(
      stored, QR_NAMED(atomization, index, lambda, divergence, relevant, spectral, offset, adsr,
                       spectrum, activation, octave, density)));
  }
  db->insert(rows);
  db->commit();
}

void write_group(const atomization& source, const vec<component>& live, const vvec<>& pair_cosine,
                 const vvec<>& pair_correlation, const vvec<bool>& pair_related,
                 const vec<size_t>& spectrum_set, const vec<size_t>& event_set) {
  db->begin();
  const int64_t        grouping = db->insert_returning(row_from<table::grouping>(source));
  vec<component_pair>  pair;
  vec<component_group> member;
  for (size_t i = 0; i < live.size(); ++i) {
    const int64_t component = live[i].index;
    for (size_t j = i + 1; j < live.size(); ++j) {
      const int64_t other       = live[j].index;
      const double  cosine      = pair_cosine[i][j];
      const double  correlation = pair_correlation[i][j];
      const bool    related     = pair_related[i][j];
      pair.push_back(row_from<component_pair>(
        QR_NAMED(grouping, component, other, cosine, correlation, related)));
    }
    const int64_t spectrum = live[spectrum_set[i]].index;
    const int64_t event    = live[event_set[i]].index;
    member.push_back(row_from<component_group>(QR_NAMED(grouping, component, spectrum, event)));
  }
  db->insert(pair);
  db->insert(member);
  db->commit();
}

static bool lower_component_band(const component_band& a, const component_band& b) {
  return std::tie(a.component, a.band_index) < std::tie(b.component, b.band_index);
}

static bool lower_component_adsr(const component_adsr& a, const component_adsr& b) {
  return std::tie(a.component, a.band_index) < std::tie(b.component, b.band_index);
}

static bool lower_component_filter(const component_filter& a, const component_filter& b) {
  return std::tie(a.component, a.band_index) < std::tie(b.component, b.band_index);
}

void write_adsr(const atomization& source, std::span<const int64_t> comp_index,
                std::span<const opt<int64_t>> band_idx_list, double variance,
                std::span<const atom::ADSR::Contour> contour) {
  db->begin();
  vec<adsr_stage> stage_row;
  for (size_t i = 0; i < contour.size(); ++i) {
    if (contour[i].stage.empty()) continue;
    const int64_t                   component  = comp_index[i];
    const opt<int64_t>              band_index = band_idx_list[i];
    const ms                        offset     = contour[i].bound.x0;
    const opt<atom::Spectral::Band> band       = contour[i].band;
    const atom::ADSR::Bound         bound      = bound_relative_to_x0(contour[i].bound);
    const int64_t                   adsr       = db->insert_returning(row_from<component_adsr>(
      source, QR_NAMED(component, variance, offset, band_index, band, bound)));
    for (int64_t index = 0; index < std::ssize(contour[i].stage); ++index) {
      const atom::ADSR::Stage stage = stage_relative_to_x0(contour[i].stage[index], offset);
      stage_row.push_back(row_from<adsr_stage>(QR_NAMED(adsr, index, stage)));
    }
  }
  if (!stage_row.empty()) db->insert(stage_row);
  db->commit();
}

void write_band(const atomization& source, const vec<component>& live, const ard& factor,
                std::span<const Qtz> sample_axis, std::span<const atom::Atom> extracted) {
  db->begin();
  vec<component_band> row;
  for (size_t i = 0; i < live.size(); ++i) {
    const int64_t component   = live[i].index;
    const Qtz     sample      = sample_axis[i];
    double        total_power = 0.0;
    for (const atom::Atom& child : extracted[i].atom)
      total_power += std::get<atom::Spectral::Band>(child.component[0]).power[db::pow];
    for (int64_t band_index = 0; band_index < std::ssize(extracted[i].atom); ++band_index) {
      const atom::Atom&          child      = extracted[i].atom[band_index];
      const atom::Spectral::Band band       = std::get<atom::Spectral::Band>(child.component[0]);
      const atom::Raw&           raw_spec   = std::get<atom::Raw>(child.component[1]);
      const atom::Raw&           raw_act    = std::get<atom::Raw>(child.component[2]);
      const Qtz                  qz         = raw_spec.axis;
      const vec<>                spectrum   = raw_spec.val;
      const Qtz                  qx         = raw_act.axis;
      const vec<>                activation = raw_act.val;
      const double energy = total_power > 0.0 ? band.power[db::pow] / total_power : 0.0;
      row.push_back(row_from<component_band>(
        source, factor.factor,
        QR_NAMED(component, band_index, band, sample, qz, spectrum, qx, activation, energy)));
    }
  }
  if (!row.empty()) db->insert(row);
  db->commit();
}

void write_filter(const atomization& source, std::span<const int64_t> comp_index,
                  std::span<const opt<int64_t>>                band_idx_list,
                  std::span<const opt<atom::Spectral::Band>>   band_list,
                  std::span<const algorithm::filter::PoleZero> filter) {
  db->begin();
  vec<component_filter> row;
  for (size_t i = 0; i < filter.size(); ++i) {
    const int64_t                   component  = comp_index[i];
    const opt<int64_t>              band_index = band_idx_list[i];
    const opt<atom::Spectral::Band> band       = band_list[i];
    vec<>                           pole_z;
    vec<>                           pole_bw;
    vec<>                           zero_z;
    vec<>                           zero_bw;
    for (const k::pt<>& each : filter[i].pole) {
      pole_z.push_back(each.x);
      pole_bw.push_back(each.y);
    }
    for (const k::pt<>& each : filter[i].zero) {
      zero_z.push_back(each.x);
      zero_bw.push_back(each.y);
    }
    row.push_back(row_from<component_filter>(
      source, QR_NAMED(component, band_index, band, pole_z, pole_bw, zero_z, zero_bw)));
  }
  if (!row.empty()) db->insert(row);
  db->commit();
}

vec<component_adsr> select_component_adsr(int64_t atom_id) {
  const vec<component_adsr>                                every = select<component_adsr>(atom_id);
  std::map<int64_t, std::chrono::system_clock::time_point> newest;
  for (const component_adsr& each : every)
    newest.insert_or_assign(each.component, std::max(newest[each.component], each.time_pt));

  vec<component_adsr> latest_adsr;
  for (const component_adsr& each : every)
    if (each.time_pt == newest.at(each.component)) latest_adsr.push_back(each);
  std::ranges::sort(latest_adsr, lower_component_adsr);
  return latest_adsr;
}

atom::ADSR::Contour adsr_from_row(const component_adsr& row) {
  vec<adsr_stage> stage_row = select<adsr_stage>(row.id);
  std::ranges::sort(stage_row, {}, &adsr_stage::index);

  vec<atom::ADSR::Stage> stage;
  stage.reserve(stage_row.size());
  for (const adsr_stage& each : stage_row) stage.push_back(stage_shifted(each.stage, row.offset));
  return atom::ADSR::Contour{bound_shifted(row.bound, row.offset), row.band, std::move(stage)};
}

vec<component_band> select_component_band(int64_t atom_id) {
  const vec<component_band>                                every = select<component_band>(atom_id);
  std::map<int64_t, std::chrono::system_clock::time_point> newest;
  for (const component_band& each : every)
    newest.insert_or_assign(each.component, std::max(newest[each.component], each.time_pt));

  vec<component_band> latest_band;
  for (const component_band& each : every)
    if (each.time_pt == newest.at(each.component)) latest_band.push_back(each);
  std::ranges::sort(latest_band, lower_component_band);
  return latest_band;
}

vec<component_filter> select_component_filter(int64_t atom_id) {
  const vec<component_filter> every = select<component_filter>(atom_id);
  std::map<int64_t, std::chrono::system_clock::time_point> newest;
  for (const component_filter& each : every)
    newest.insert_or_assign(each.component, std::max(newest[each.component], each.time_pt));

  vec<component_filter> latest_filter;
  for (const component_filter& each : every)
    if (each.time_pt == newest.at(each.component)) latest_filter.push_back(each);
  std::ranges::sort(latest_filter, lower_component_filter);
  return latest_filter;
}

algorithm::filter::PoleZero filter_from_row(const component_filter& row) {
  algorithm::filter::PoleZero shape;
  for (size_t i = 0; i < row.pole_z.size(); ++i)
    shape.pole.push_back({row.pole_z[i], row.pole_bw[i]});
  for (size_t i = 0; i < row.zero_z.size(); ++i)
    shape.zero.push_back({row.zero_z[i], row.zero_bw[i]});
  return shape;
}

void write_stft(const root& row, const algorithm::stft::Stft& native,
                const algorithm::stft::Stft& common_frame) {
  db->transaction([&] {
    const blob<algorithm::stft::Stft> stft   = write_blob(native);
    const blob<algorithm::stft::Stft> common = write_blob(common_frame);
    db->upsert(row_from<table::stft>(row, QR_NAMED(stft, common)));
    remove_unreferenced_blob();
  });
}

void write_residual(const atomization& source, const algorithm::stft::Stft& layer) {
  db->transaction([&] {
    const blob<algorithm::stft::Stft> layer_row = write_blob(layer);
    db->upsert(row_from<table::residual>(source, layer_row));
    remove_unreferenced_blob();
  });
}

vec<component> select_live_component(int64_t atom_id) {
  const vec<component> part = select<component>(atom_id);
  vec<component>       live;
  for (const component& each : part)
    if (each.relevant) live.push_back(each);
  return live;
}

std::pair<vvec<>, vvec<>> split_spectrum_activation(const vec<component>& part) {
  vvec spectrum;
  vvec activation;
  for (const component& each : part) {
    spectrum.push_back(each.spectrum);
    activation.push_back(each.activation);
  }
  return {spectrum, activation};
}

template <typename T>
struct column_editor {
  const vec<qr::ColumnSpec>& columns;
  const char*                column;
  T                          value;
  size_t                     i = 0;

  template <typename V>
  void cell(V& cell) {
    if constexpr (std::is_assignable_v<V&, T>)
      if (columns[i].name == column) cell = value;
    ++i;
  }

  template <size_t K = 0, typename... S>
  void group(std::variant<S...>& target) {
    using Alternative = std::variant_alternative_t<K, std::variant<S...>>;
    if (target.index() == K)
      if constexpr (qr::is_column_value<Alternative>())
        cell(std::get<K>(target));
      else
        qr::each_value(std::get<K>(target), *this);
    else
      i += qr::detail::leaf_count<Alternative>();
    if constexpr (K + 1 < sizeof...(S)) group<K + 1>(target);
  }
};

root edit_root(int64_t id, int64_t index, const char* column, double value) {
  const root                 r0      = latest<root>(id, index);
  root                       r1      = r0;
  const vec<qr::ColumnSpec>& columns = qr::columns_of<root>();
  column_editor              visit{columns, column, value};
  qr::each_value(r1, visit);
  r1.adsr     = adsr_rebased(r1.adsr, r0.offset, r1.offset);
  r1.revision = r0.revision + 1;
  return r1;
}

void restore_root(int64_t id, int64_t index) {
  const root original      = find<root>(id, index, int64_t{0});
  const stft original_stft = find<stft>(id, index, int64_t{0});
  const root r0            = latest<root>(id, index);
  root       r1            = r0;
  r1.domain                = original.domain;
  r1.offset                = original.offset;
  r1.adsr                  = original.adsr;
  r1.audio                 = original.audio;
  r1.revision              = r0.revision + 1;
  stft restored_stft       = original_stft;
  restored_stft.revision   = r1.revision;
  db->insert(r1);
  db->insert(restored_stft);
}

void edit_dna(int64_t id, const char* column, const char* value) {
  dna                        after   = find<dna>(id);
  const vec<qr::ColumnSpec>& columns = qr::columns_of<dna>();
  double                     number{};
  std::from_chars(value, value + std::strlen(value), number);
  const std::optional<std::string> text
    = std::string_view(value) == env::null ? std::nullopt : std::optional<std::string>(value);
  column_editor number_editor{columns, column, number};
  column_editor text_editor{columns, column, text};
  qr::each_value(after, number_editor);
  qr::each_value(after, text_editor);
  db->upsert(after);
}

int64_t copy_dna(int64_t id) {
  dna copy  = find<dna>(id);
  copy.id   = 0;
  copy.name = std::nullopt;
  return db->insert_returning(copy);
}

size_t clear_root_extraction() {
  const size_t              extracts = db->remove(qr::delete_from<extraction>());
  const vec<component_link> linked   = db->select<component_link>();
  vec<int64_t>              kept;
  for (const component_link& each : linked) kept.push_back(each.linking);
  const vec<linking> scopes = db->select<linking>();
  for (const linking& each : scopes)
    if (!std::ranges::contains(kept, each.id))
      db->remove(qr::delete_from<linking>().where(qr::column<linking, &linking::id> == each.id));
  remove_unreferenced_blob();
  return extracts;
}

vec<std::string> comma_list(const char* text) {
  const std::string_view all(text);
  vec<std::string>       item;
  size_t                 i0 = 0;
  while (all != "all" && i0 <= all.size()) {
    const size_t comma = all.find(',', i0);
    const size_t i1    = comma == std::string_view::npos ? all.size() : comma;
    item.emplace_back(all.substr(i0, i1 - i0));
    i0 = i1 + 1;
  }
  return item;
}

vec<int64_t> comma_number(const char* text) {
  vec<int64_t> number;
  for (const std::string& each : comma_list(text)) number.push_back(std::stoll(each));
  return number;
}

linking link_scope(const char* domain, const char* source_list, const char* atomization_list) {
  const vec<int64_t> source      = comma_number(source_list);
  const vec<int64_t> atomization = comma_number(atomization_list);
  return row_from<linking>(QR_NAMED(domain, source, atomization));
}

vec<atomization> select_link_window(const linking& scope) {
  const vec<table::source>      every_source     = select<table::source>();
  const vec<extraction>         every_extraction = select<extraction>();
  const vec<table::atomization> every_window     = select<table::atomization>();
  std::map<int64_t, int64_t>    newest_extraction;
  for (const extraction& each : every_extraction)
    newest_extraction.insert_or_assign(each.source_id,
                                       std::max(newest_extraction[each.source_id], each.id));
  std::map<std::pair<int64_t, int64_t>, table::atomization> newest_window;
  for (const table::atomization& each : every_window)
    newest_window.insert_or_assign(std::pair{each.extraction, each.index}, each);
  const vec<std::string>  domain = comma_list(scope.domain.c_str());
  vec<table::atomization> taken;
  for (const table::atomization& each : every_window) {
    const extraction& run = *std::ranges::find(every_extraction, each.extraction, &extraction::id);
    const table::source& src = *std::ranges::find(every_source, run.source_id, &table::source::id);
    const bool           domain_taken
      = domain.empty() || (src.domain && std::ranges::contains(domain, *src.domain));
    const bool source_taken = scope.source.empty() || std::ranges::contains(scope.source, src.id);
    const bool window_taken
      = scope.atomization.empty()
        ? run.id == newest_extraction[src.id]
            && newest_window[std::pair{each.extraction, each.index}].id == each.id
        : std::ranges::contains(scope.atomization, each.id);
    if (domain_taken && source_taken && window_taken) taken.push_back(each);
  }
  return taken;
}

void write_link(const linking& scope, const vec<std::pair<int64_t, int64_t>>& member,
                const vec<size_t>& set) {
  db->begin();
  const int64_t       linking = db->insert_returning(scope);
  vec<component_link> rows;
  for (size_t i = 0; i < member.size(); ++i) {
    const int64_t atomization     = member[i].first;
    const int64_t component       = member[i].second;
    const int64_t set_atomization = member[set[i]].first;
    const int64_t set_component   = member[set[i]].second;
    rows.push_back(row_from<component_link>(
      QR_NAMED(linking, atomization, component, set_atomization, set_component)));
  }
  db->insert(rows);
  db->commit();
}

template vec<component>        select<component, int64_t>(const int64_t&);
template vec<component_adsr>   select<component_adsr, int64_t>(const int64_t&);
template vec<adsr_stage>       select<adsr_stage, int64_t>(const int64_t&);
template vec<component_band>   select<component_band, int64_t>(const int64_t&);
template vec<component_filter> select<component_filter, int64_t>(const int64_t&);
template source                find<source, int64_t>(int64_t);
template decoded               find<decoded, int64_t>(int64_t);
template dna                   find<dna, int64_t>(int64_t);
template ard                   find<ard, int64_t>(int64_t);
template atomization           find<atomization, int64_t>(int64_t);
template root                  find<root, int64_t, int64_t, int64_t>(int64_t, int64_t, int64_t);
template residual              find<residual, int64_t>(int64_t);
template stft                  find<stft, int64_t, int64_t, int64_t>(int64_t, int64_t, int64_t);
template component             find<component, int64_t, int64_t>(int64_t, int64_t);
template root                  latest<root, int64_t, int64_t>(int64_t, int64_t);
template source                follow<source, root>(const root&);
template decoded               follow<decoded, root>(const root&);
}
