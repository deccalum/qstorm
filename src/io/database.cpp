#define QSTORM_DATABASE_IMPL
#include "io/database.h"

#include <algorithm>
#include <array>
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
#include <fstream>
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

template <typename T, std::size_t... i, typename... Key>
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
  source found;
  template for (constexpr std::meta::info type : qr::detail::members_of<^^qstorm::table>()) {
    if constexpr (std::meta::is_type(type) && !std::meta::is_type_alias(type)
                  && std::meta::is_class_type(type)) {
      if constexpr (audio_member<typename[:type:]>() != std::meta::info{}) {
        constexpr std::meta::info member = audio_member<typename[:type:]>();
        const typename[:std::meta::type_of(member):] held{audio, {}};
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

Pcm decode_audio_blob(qr::oid audio, double offset) {
  const blob<std::span<const std::byte>> flac{audio, {}};
  return io::flac_decode(*flac, offset);
}

template <typename T>
auto parse_parent_key(const char* text) {
  constexpr std::meta::info member = parent_of<T>();
  if constexpr (std::meta::type_of(member) == ^^opt<std::string>)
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
    std::filesystem::remove(io::path(each[0].as<std::int64_t>(), ".blob"));
}

static std::mutex               admission_lock;
static std::condition_variable  admission_ready;
static std::size_t              admitted_bytes = 0;
static thread_local std::size_t admitted_here  = 0;

static void admit_file(std::size_t size) {
  std::unique_lock hold(admission_lock);
  while (admitted_here == 0 && admitted_bytes > 0 && admitted_bytes + size > io::available_memory())
    admission_ready.wait(hold);
  admitted_bytes += size;
  admitted_here += size;
}

std::span<std::byte> map_file(const std::string& file) {
  const std::size_t size = std::filesystem::file_size(file);
  admit_file(size);
  return io::map_private(file);
}

std::span<std::byte> map_blob(qr::oid id) {
  const std::string file = io::path(std::int64_t(id), ".blob");
  if (!std::filesystem::exists(file)) {
    const std::string part = std::format("{}.{}", file, io::thread_id());
    db->export_blob(id, part);
    std::filesystem::rename(part, file);
  }
  return map_file(file);
}

void unmap_file(std::span<std::byte> mapped) {
  io::unmap_private(mapped);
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

struct ColumnFormat {
  vec<double> code;
  std::string token;
};

struct NamedFormat {
  std::string_view table;
  std::string_view column;
  setting::Format  format;
};

inline constexpr std::array named_format{
  NamedFormat{       "dna",        "factor_thunder_decline",          setting::hide},
  NamedFormat{       "dna",      "factor_thunder_tolerance",          setting::hide},
  NamedFormat{       "dna",            "factor_thunder_cap",          setting::hide},
  NamedFormat{"extraction",        "factor_thunder_decline",          setting::hide},
  NamedFormat{"extraction",      "factor_thunder_tolerance",          setting::hide},
  NamedFormat{"extraction",          "factor_thunder_split",        setting::detail},
  NamedFormat{"extraction",          "factor_thunder_scale",        setting::detail},
  NamedFormat{"extraction",          "factor_thunder_decay",        setting::detail},
  NamedFormat{"extraction",       "factor_thunder_exponent",        setting::detail},
  NamedFormat{"extraction",          "factor_thunder_range",        setting::detail},
  NamedFormat{"extraction",       "factor_thunder_patience",        setting::detail},
  NamedFormat{"extraction",        "factor_thunder_release",        setting::detail},
  NamedFormat{"extraction",            "factor_thunder_cap",          setting::hide},
  NamedFormat{"extraction",            "factor_thunder_end",        setting::detail},
  NamedFormat{"extraction",           "factor_thunder_fall",        setting::detail},
  NamedFormat{"extraction",        "factor_thunder_silence",        setting::detail},
  NamedFormat{"extraction",         "factor_thunder_settle",        setting::detail},
  NamedFormat{    "window",                  "domain_floor",        setting::detail},
  NamedFormat{    "window",                 "domain_peak_x",        setting::detail},
  NamedFormat{    "window",                 "domain_peak_y",         setting::plain},
  NamedFormat{    "window",      "domain_root_thunder_walk",          setting::hide},
  NamedFormat{    "window",     "domain_root_thunder_floor",          setting::hide},
  NamedFormat{    "window",   "domain_root_thunder_cross_x",        setting::detail},
  NamedFormat{    "window",   "domain_root_thunder_cross_y",        setting::detail},
  NamedFormat{    "window",   "domain_root_thunder_onset_x",        setting::detail},
  NamedFormat{    "window",   "domain_root_thunder_onset_y",        setting::detail},
  NamedFormat{    "window",    "domain_root_thunder_peak_x",          setting::hide},
  NamedFormat{    "window",    "domain_root_thunder_peak_y",          setting::hide},
  NamedFormat{    "window", "domain_root_thunder_sustain_x",        setting::detail},
  NamedFormat{    "window", "domain_root_thunder_sustain_y",        setting::detail},
  NamedFormat{    "window",                       "adsr_x0",        setting::offset},
  NamedFormat{    "window",                     "adsr_peak",        setting::offset},
  NamedFormat{    "window",                  "adsr_sustain",        setting::offset},
  NamedFormat{    "window",                       "adsr_x1",  setting::offset_plain},
  NamedFormat{    "window",                       "adsr_y1",          setting::hide},
  NamedFormat{    "window",                   "adsr_energy",        setting::detail},
  NamedFormat{    "window",                   "adsr_center", setting::offset_detail},
  NamedFormat{      "atom",                       "adsr_x0",  setting::offset_plain},
  NamedFormat{      "atom",                     "adsr_peak",  setting::offset_plain},
  NamedFormat{      "atom",                  "adsr_sustain",  setting::offset_plain},
  NamedFormat{      "atom",                       "adsr_x1",  setting::offset_plain},
  NamedFormat{      "atom",                   "adsr_center",  setting::offset_plain},
};

consteval opt<setting::Format> member_format(std::meta::info member) {
  for (std::meta::info note : std::meta::annotations_of(member))
    if (std::meta::remove_const(std::meta::type_of(note)) == ^^setting::Format)
      return std::meta::extract<setting::Format>(note);
  return std::nullopt;
}

ColumnFormat format_from_spec(setting::Format fmt) {
  ColumnFormat cf{{static_cast<double>(fmt.code)}, {}};
  if (fmt.token) cf.token += fmt.token;
  return cf;
}

template <typename M>
void collect_member_format(vec<ColumnFormat>& column_format, opt<setting::Format> inherited) {
  using U = qr::unwrap_optional_t<M>;
  if constexpr (std::same_as<U, std::chrono::system_clock::time_point>) {
    column_format.push_back({
      {1.0, 1.0, 1.0, 1.0, 2.0},
      "ddmmH"
    });
  }
  else if constexpr (qr::is_column_value<M>()) {
    column_format.push_back(format_from_spec(inherited.value_or(setting::plain)));
  }
  else {
    const std::size_t  leaves = qr::detail::member_leaf_count<M>();
    const ColumnFormat cf     = format_from_spec(inherited.value_or(setting::plain));
    for (std::size_t k = 0; k < leaves; ++k) column_format.push_back(cf);
  }
}

template <typename T>
vec<ColumnFormat> formats_of() {
  vec<ColumnFormat> column_format;
  template for (constexpr std::meta::info base : qr::detail::bases_of<T>()) {
    const vec<ColumnFormat> sub = formats_of<typename[:std::meta::type_of(base):]>();
    column_format.append_range(sub);
  }
  template for (constexpr std::meta::info member : qr::detail::nonstatic_members_of<T>()) {
    constexpr opt<setting::Format> fmt = member_format(member);
    collect_member_format<typename[:std::meta::type_of(member):]>(column_format, fmt);
  }
  return column_format;
}

template <typename T>
vec<col_set> settings_of() {
  const std::string_view     table_name = qr::table_name_of<T>();
  const vec<qr::ColumnSpec>& columns    = qr::columns_of<T>();
  vec<ColumnFormat>          formats    = formats_of<T>();
  vec<col_set>               rows;
  rows.reserve(columns.size());
  for (std::size_t i = 0; i < columns.size(); ++i) {
    ColumnFormat cf = formats[i];
    for (const NamedFormat& rule : named_format) {
      if (rule.table == table_name && rule.column == columns[i].name) {
        cf = format_from_spec(rule.format);
        break;
      }
    }
    rows.push_back(
      col_set{std::string(table_name), columns[i].name, std::move(cf.code), std::move(cf.token)});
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
  std::size_t best_shared = 0;
  std::size_t best_count  = 0;
  for (const std::string& name : existing) {
    if (std::ranges::contains(claimed, name)) continue;
    const vec<qr::StoredColumn> stored
      = db->run_rows<qr::StoredColumn>(qr::compile_select_stored_columns(name));
    std::size_t shared = 0;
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
  if (best_shared < 2 || best_count != 1) return;
  db->run(qr::compile_rename_table<T>(best));
  db->update(qr::update<col_set>()
               .set(qr::column<col_set, &col_set::table>, table)
               .where(qr::column<col_set, &col_set::table> == best));
}

static bool matches_variant_rename(std::string_view old_name, std::string_view new_name) {
  const std::string_view& shorter = old_name.size() < new_name.size() ? old_name : new_name;
  const std::string_view& longer  = old_name.size() < new_name.size() ? new_name : old_name;
  if (shorter.size() == longer.size()) return false;
  for (std::size_t sep = shorter.find('_'); sep != std::string_view::npos;
       sep             = shorter.find('_', sep + 1)) {
    const std::string_view head = shorter.substr(0, sep + 1);
    const std::string_view tail = shorter.substr(sep);
    if (longer.starts_with(head) && longer.ends_with(tail)) return true;
  }
  return false;
}

template <typename T>
void migrate_columns() {
  const std::string          table(qr::table_name_of<T>());
  const vec<qr::ColumnSpec>& columns = qr::columns_of<T>();
  const vec<std::int64_t>    wanted_type
    = db->run_rows<std::int64_t>(qr::compile_select_column_type_oids<T>());
  const vec<qr::StoredColumn> stored
    = db->run_rows<qr::StoredColumn>(qr::compile_select_stored_columns(table));
  vec<qr::StoredColumn> dropped;
  for (const qr::StoredColumn& column : stored)
    if (!std::ranges::contains(columns, column.name, &qr::ColumnSpec::name))
      dropped.push_back(column);
  vec<std::int64_t> added_type;
  for (std::size_t i = 0; i < columns.size(); ++i)
    if (!std::ranges::contains(stored, columns[i].name, &qr::StoredColumn::name))
      added_type.push_back(wanted_type[i]);
  for (std::size_t i = 0; i < columns.size(); ++i) {
    const qr::ColumnSpec& column  = columns[i];
    const std::int64_t    type    = wanted_type[i];
    const auto            kept    = std::ranges::find(stored, column.name, &qr::StoredColumn::name);
    auto                  renamed = dropped.end();
    const bool unique_type        = std::ranges::count(dropped, type, &qr::StoredColumn::type) == 1
                                 && std::ranges::count(added_type, type) == 1;
    if (unique_type) { renamed = std::ranges::find(dropped, type, &qr::StoredColumn::type); }
    else {
      std::size_t hits = 0;
      for (auto it = dropped.begin(); it != dropped.end(); ++it) {
        if (it->type == type && matches_variant_rename(it->name, column.name)) {
          renamed = it;
          ++hits;
        }
      }
      if (hits != 1) renamed = dropped.end();
    }
    qr::StoredColumn now{column.name, type, false};
    if (kept != stored.end()) { now = *kept; }
    else if (renamed != dropped.end()) {
      db->run(qr::compile_rename_column<T>(renamed->name, column.name));
      db->update(qr::update<col_set>()
                   .set(qr::column<col_set, &col_set::column>, column.name)
                   .where(qr::column<col_set, &col_set::table> == table
                          && qr::column<col_set, &col_set::column> == renamed->name));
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
    db->remove(
      qr::delete_from<col_set>().where(qr::column<col_set, &col_set::table> == table
                                       && qr::column<col_set, &col_set::column> == column.name));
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
void drop_stale_references(const vec<std::string>& existing) {
  const std::string table(qr::table_name_of<T>());
  if (!std::ranges::contains(existing, table)) return;
  const vec<qr::ColumnSpec>&      columns = qr::columns_of<T>();
  const vec<qr::StoredForeignKey> stored
    = db->run_rows<qr::StoredForeignKey>(qr::compile_select_stored_foreign_keys(table));
  for (const qr::StoredForeignKey& key : stored) {
    bool kept = false;
    for (const qr::ColumnSpec& column : columns) kept = kept || same_foreign_key(column, key);
    if (!kept) db->run(qr::compile_drop_constraint<T>(key.constraint));
  }
}

template <typename T>
void add_missing_references() {
  const std::string               table(qr::table_name_of<T>());
  const vec<qr::ColumnSpec>&      columns = qr::columns_of<T>();
  const vec<qr::StoredForeignKey> stored
    = db->run_rows<qr::StoredForeignKey>(qr::compile_select_stored_foreign_keys(table));
  for (const qr::ColumnSpec& column : columns) {
    if (column.references.empty()) continue;
    bool present = false;
    for (const qr::StoredForeignKey& key : stored)
      present = present || same_foreign_key(column, key);
    if (!present) db->run(qr::compile_add_foreign_key<T>(column));
  }
}

template <typename T>
void migrate_schema() {
  db->create<T>();
  migrate_columns<T>();
}

template <typename... T>
void migrate() {
  const vec<std::string> claimed{std::string(qr::table_name_of<T>())...};
  migrate_table<col_set>(claimed);
  db->create<col_set>();
  (migrate_table<T>(claimed), ...);
  const vec<std::string> stored = db->run_rows<std::string>(qr::compile_select_stored_tables());
  for (const std::string& name : stored) {
    if (std::ranges::contains(claimed, name)) continue;
    db->run(qr::compile_drop_table(name));
    db->remove(qr::delete_from<col_set>().where(qr::column<col_set, &col_set::table> == name));
  }

  const vec<std::string> kept = db->run_rows<std::string>(qr::compile_select_stored_tables());
  (drop_stale_references<T>(kept), ...);
  (migrate_schema<T>(), ...);
  (add_missing_references<T>(), ...);
  vec<col_set> setting;
  (setting.append_range(settings_of<T>()), ...);
  db->upsert(setting);
}

void connect() { db.emplace(env::require(env::var::db_url)); }

template <typename Y>
bool valid_signal_cache(const std::string& path) {
  std::error_code ec;
  const std::uintmax_t size = std::filesystem::file_size(path, ec);
  if (ec || size == 0) return false;
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;

  using Header = typename Signal<Y>::Header;
  std::uintmax_t at = 0;
  while (at < size) {
    if (size - at < sizeof(Header)) return false;
    Header                              hdr{};
    std::array<char, sizeof(Header)>    raw{};
    in.seekg(at);
    in.read(raw.data(), sizeof(Header));
    if (!in) return false;
    std::memcpy(&hdr, raw.data(), sizeof(Header));
    if (hdr.pad != 0 || hdr.nc == 0) return false;
    const std::uintmax_t body = size - at - sizeof(Header);
    const std::uintmax_t max_cell = body / sizeof(Y);
    if (hdr.qx.n > max_cell / hdr.nc) return false;
    at += sizeof(Header) + hdr.qx.n * hdr.nc * sizeof(Y);
  }
  return at == size;
}

void refresh_stale_decoded() {
  const std::string cache_dir = env::require(env::var::cache_dir);
  for (const decoded& row : db->select<decoded>()) {
    const std::string sample_path   = cache_dir + "/" + row.sample.data.file;
    const std::string log_path      = cache_dir + "/" + row.log_mono.data.file;
    const std::string lin_path      = cache_dir + "/" + row.linear_mono.data.file;
    const std::string waveform_path = cache_dir + "/" + row.waveform.file;

    const bool bad_sample   = !valid_signal_cache<double>(sample_path);
    const bool bad_log      = !valid_signal_cache<double>(log_path);
    const bool bad_lin      = !valid_signal_cache<double>(lin_path);
    const bool bad_waveform = !valid_signal_cache<float>(waveform_path);
    if (!bad_sample && !bad_log && !bad_lin && !bad_waveform) continue;

    const source src = find<source>(row.source_id);
    if (bad_sample) {
      std::generator<Signal<>> chunk = io::sample_chunk(*src.audio, src.bit_depth);
      io::write_cache<Signal<>>(sample_path, chunk);
    }
    if (bad_log) {
      std::generator<Signal<>> chunk = io::log_mono_chunk(*src.audio, src.bit_depth);
      io::write_cache<Signal<>>(log_path, chunk);
    }
    if (bad_lin) {
      std::generator<Signal<>> chunk = io::lin_mono_chunk(*src.audio, src.bit_depth);
      io::write_cache<Signal<>>(lin_path, chunk);
    }
    if (bad_waveform) {
      std::generator<vec<Level>> chunk = io::level_chunk(*src.audio, src.bit_depth);
      io::write_cache<vec<Level>>(waveform_path, chunk);
    }
  }
}

void create() {
  connect();
  db->transaction([] {
    migrate<source, decoded, dna, ard, extraction, window, transform, atomization, atom, residual,
            grouping, atom_pair, atom_group, atom_adsr, adsr_stage, atom_band, atom_filter, link,
            atom_link, col_set>();
    remove_unreferenced_blob();
    refresh_stale_decoded();
    if (db->select<dna>().empty()) db->insert(dna{0, "default", qstorm::atom::thunder::Factor{}});
    if (db->select<ard>().empty()) {
      const std::string name = "default";
      const matrix::Ard factor{};
      db->insert(row_from<ard>(QR_NAMED(name, factor)));
    }
  });
}

void write_audio(std::int64_t id, const std::string& domain, const std::string& origin,
                 const io::Probe& probed, int bit_depth, const std::string& stem,
                 std::span<const std::byte> audio) {
  const std::size_t i0        = stem.find(env::described);
  const std::size_t i1        = stem.find(env::described, i0 + env::described.size());
  const bool        described = i1 != std::string::npos;
  opt<std::string>  uploader;
  opt<std::string>  title;
  if (described) {
    uploader = stem.substr(i0 + env::described.size(), i1 - i0 - env::described.size());
    title    = stem.substr(i1 + env::described.size());
  }
  const std::string  url      = std::string(env::freesound) + std::to_string(id) + "/";
  const int          channels = probed.ch;
  const io::Original original = probed.org;
  const opt<double>  z1{};
  db->begin();
  const blob<std::span<const std::byte>> stored = write_blob(audio);
  db->upsert(row_from<source>(
    probed, stored,
    QR_NAMED(id, domain, origin, z1, channels, bit_depth, title, uploader, url, original)));
  remove_unreferenced_blob();
  db->commit();
}

void write_decoded(std::int64_t source_id, const std::string& sample_file,
                   const std::string& log_mono_file, const std::string& linear_mono_file,
                   const std::string& waveform_file) {
  db->begin();
  const signal<double>    sample      = signal_from_file<double>(sample_file);
  const signal<double>    log_mono    = signal_from_file<double>(log_mono_file);
  const signal<double>    linear_mono = signal_from_file<double>(linear_mono_file);
  const cache<vec<Level>> waveform{std::filesystem::path(waveform_file).filename().string(), {}};
  db->upsert(row_from<decoded>(QR_NAMED(source_id, sample, log_mono, linear_mono, waveform)));
  remove_unreferenced_blob();
  db->commit();
}

static qstorm::atom::ADSR::Bound
bound_shifted(const qstorm::atom::ADSR::Bound& bound, double shift) {
  qstorm::atom::ADSR::Bound rebased = bound;
  rebased.x0                        = ms{bound.x0 + shift};
  rebased.peak                      = ms{bound.peak + shift};
  rebased.sustain                   = ms{bound.sustain + shift};
  rebased.x1                        = ms{bound.x1 + shift};
  rebased.center                    = ms{bound.center + shift};
  return rebased;
}

static qstorm::atom::ADSR::Bound bound_relative_to_x0(const qstorm::atom::ADSR::Bound& bound) {
  qstorm::atom::ADSR::Bound relative = bound_shifted(bound, -bound.x0);
  relative.x0                        = ms{0.0};
  return relative;
}

static qstorm::atom::ADSR::Stage
stage_shifted(const qstorm::atom::ADSR::Stage& stage, double shift) {
  qstorm::atom::ADSR::Stage rebased = stage;
  rebased.level.c0.x                = ms{stage.level.c0.x + shift};
  rebased.level.c.x                 = ms{stage.level.c.x + shift};
  rebased.level.c1.x                = ms{stage.level.c1.x + shift};
  if (rebased.pitch) {
    rebased.pitch->c0.x = ms{stage.pitch->c0.x + shift};
    rebased.pitch->c.x  = ms{stage.pitch->c.x + shift};
    rebased.pitch->c1.x = ms{stage.pitch->c1.x + shift};
  }
  return rebased;
}

static qstorm::atom::ADSR::Stage
stage_relative_to_x0(const qstorm::atom::ADSR::Stage& stage, double x0) {
  return stage_shifted(stage, -x0);
}

void write_window_extraction(const decoded& src, const dna& factor, const Signal<>& win_spc,
                             const qstorm::atom::WindowBatch& batch) {
  const ms           x0       = win_spc.x0();
  const ms           x1       = win_spc.x1();
  const std::int64_t revision = 0;
  const bool         rejected = false;
  const source       src_row  = find<source>(src.source_id);
  db->begin();
  if (batch.z1) {
    source row = src_row;
    row.z1     = row.z1 ? std::max(*row.z1, *batch.z1) : *batch.z1;
    db->upsert(row);
  }
  const std::int64_t extraction
    = db->insert_returning(row_from<table::extraction>(src, factor.factor, QR_NAMED(x0, x1)));
  vec<window>    rows;
  vec<transform> tf_rows;
  rows.reserve(batch.window.size());
  tf_rows.reserve(batch.window.size());
  for (std::int64_t index = 0; index < std::ssize(batch.window); ++index) {
    const vec<std::byte> flac = io::flac_encode(batch.pcm[index], src_row.bit_depth).value();
    const blob<std::span<const std::byte>> stored = write_blob(std::span<const std::byte>(flac));
    const blob<algorithm::TimeFrequency>   data   = write_blob(batch.tf[index]);
    const ms                               offset = batch.window[index].adsr.bound.x0;
    const qstorm::atom::ADSR::Bound adsr = bound_relative_to_x0(batch.window[index].adsr.bound);
    rows.push_back(row_from<window>(batch.window[index].domain, stored,
                                    QR_NAMED(extraction, index, revision, offset, adsr, rejected)));
    tf_rows.push_back(row_from<transform>(QR_NAMED(extraction, index, revision, data)));
  }
  db->insert(rows);
  db->insert(tf_rows);
  db->commit();
}

void write_window_audio(window& row, std::span<const std::byte> flac,
                        const algorithm::TimeFrequency& tf) {
  db->begin();
  row.audio                                       = write_blob(flac);
  const blob<algorithm::TimeFrequency> data       = write_blob(tf);
  const std::int64_t                   extraction = row.extraction;
  const std::int64_t                   index      = row.index;
  const std::int64_t                   revision   = row.revision;
  db->upsert(row);
  db->upsert(row_from<transform>(QR_NAMED(extraction, index, revision, data)));
  remove_unreferenced_blob();
  db->commit();
}

void write_atomization(const window& row, const ard& factor, int ch,
                       const matrix::Relevance& relevance, const vec<>& residual,
                       std::span<const qstorm::atom::Atom> atoms) {
  const source                    src_row = follow<source>(row);
  const transform                 tf_row = find<transform>(row.extraction, row.index, row.revision);
  const algorithm::TimeFrequency& tf     = *tf_row.data;
  const Signal<>                  pcm    = io::flac_decode(*row.audio, row.offset).as<double>();
  vvec<>                          atom_spectrum;
  vvec<>                          atom_activation;
  atom_spectrum.reserve(atoms.size());
  atom_activation.reserve(atoms.size());
  for (std::size_t k = 0; k < atoms.size(); ++k) {
    atom_spectrum.push_back(atoms[k].spectrum.val);
    atom_activation.push_back(atoms[k].activation.val);
  }
  const matrix::Matrix V        = matrix::power_matrix(tf);
  const vvec<>         restruct = matrix::reconstruct_power(atom_spectrum, atom_activation);
  vec<vvec<>>          masks;
  masks.reserve(atoms.size());
  for (std::size_t k = 0; k < atoms.size(); ++k)
    masks.push_back(matrix::component_mask(atom_spectrum, atom_activation, restruct, V, {k}));

  const vec<Signal<>> audio = algorithm::mask_signal(pcm, tf, masks, false);
  const double        x0    = algorithm::sample_axis(tf).pos;

  const int channel = ch;
  db->begin();
  const std::int64_t atomization = db->insert_returning(
    row_from<table::atomization>(row, factor, relevance, QR_NAMED(channel, residual)));
  vec<atom> rows;
  rows.reserve(atoms.size());
  for (std::int64_t index = 0; index < std::ssize(atoms); ++index) {
    const double                      lambda     = relevance.lambda[index];
    const double                      divergence = relevance.removed[index];
    const bool                        relevant   = relevance.relevant[index];
    const vec<>                       spectrum   = atoms[index].spectrum.val;
    const vec<>                       activation = atoms[index].activation.val;
    const Qtz                         octave     = atoms[index].density.axis;
    const vec<>                       density    = atoms[index].density.val;
    const opt<qstorm::atom::Spectral> spectral   = atoms[index].spectral;
    const opt<ms>                     offset     = ms{x0};
    opt<qstorm::atom::ADSR::Bound>    adsr;
    if (atoms[index].adsr) adsr = bound_shifted(atoms[index].adsr->bound, -x0);
    const vec<std::byte> flac = io::flac_encode(audio[index], src_row.bit_depth).value();
    const blob<std::span<const std::byte>> stored = write_blob(std::span<const std::byte>(flac));
    rows.push_back(
      row_from<atom>(stored, QR_NAMED(atomization, index, lambda, divergence, relevant, spectral,
                                      offset, adsr, spectrum, activation, octave, density)));
  }
  db->insert(rows);
  db->commit();
}

void write_group(const atomization& source, const vec<atom>& live, const vvec<>& pair_cosine,
                 const vvec<>& pair_correlation, const vvec<bool>& pair_related,
                 const vec<std::size_t>& spectrum_set, const vec<std::size_t>& event_set) {
  db->begin();
  const std::int64_t grouping = db->insert_returning(row_from<table::grouping>(source));
  vec<atom_pair>     pair;
  vec<atom_group>    member;
  for (std::size_t i = 0; i < live.size(); ++i) {
    const std::int64_t atom = live[i].index;
    for (std::size_t j = i + 1; j < live.size(); ++j) {
      const std::int64_t other       = live[j].index;
      const double       cosine      = pair_cosine[i][j];
      const double       correlation = pair_correlation[i][j];
      const bool         related     = pair_related[i][j];
      pair.push_back(
        row_from<atom_pair>(QR_NAMED(grouping, atom, other, cosine, correlation, related)));
    }
    const std::int64_t spectrum = live[spectrum_set[i]].index;
    const std::int64_t event    = live[event_set[i]].index;
    member.push_back(row_from<atom_group>(QR_NAMED(grouping, atom, spectrum, event)));
  }
  db->insert(pair);
  db->insert(member);
  db->commit();
}

static bool lower_atom_band(const atom_band& a, const atom_band& b) {
  return std::tie(a.atom, a.band_index) < std::tie(b.atom, b.band_index);
}

static bool lower_atom_adsr(const atom_adsr& a, const atom_adsr& b) {
  return std::tie(a.atom, a.band_index) < std::tie(b.atom, b.band_index);
}

static bool lower_atom_filter(const atom_filter& a, const atom_filter& b) {
  return std::tie(a.atom, a.band_index) < std::tie(b.atom, b.band_index);
}

void write_adsr(const atomization& source, std::span<const std::int64_t> atom_index,
                std::span<const opt<std::int64_t>>                 band_idx_list,
                std::span<const opt<qstorm::atom::Spectral::Band>> band_list, double variance,
                std::span<const qstorm::atom::ADSR> contour, std::span<const k::pt<>> drift_ou) {
  db->begin();
  vec<adsr_stage> stage_row;
  for (std::size_t i = 0; i < contour.size(); ++i) {
    if (contour[i].stage.empty()) continue;
    const std::int64_t                      atom        = atom_index[i];
    const opt<std::int64_t>                 band_index  = band_idx_list[i];
    const ms                                offset      = contour[i].bound.x0;
    const opt<qstorm::atom::Spectral::Band> band        = band_list[i];
    const qstorm::atom::ADSR::Bound         bound       = bound_relative_to_x0(contour[i].bound);
    const double                            drift_tau   = i < drift_ou.size() ? drift_ou[i].x : 0.0;
    const double                            drift_sigma = i < drift_ou.size() ? drift_ou[i].y : 0.0;
    const std::int64_t                      adsr        = db->insert_returning(row_from<atom_adsr>(
      source, QR_NAMED(atom, variance, offset, band_index, band, bound, drift_tau, drift_sigma)));
    for (std::int64_t index = 0; index < std::ssize(contour[i].stage); ++index) {
      const qstorm::atom::ADSR::Stage stage = stage_relative_to_x0(contour[i].stage[index], offset);
      stage_row.push_back(row_from<adsr_stage>(QR_NAMED(adsr, index, stage)));
    }
  }
  if (!stage_row.empty()) db->insert(stage_row);
  db->commit();
}

void write_band(const atomization& source, const vec<atom>& live, const ard& factor,
                std::span<const Qtz>                         sample_axis,
                std::span<const vec<qstorm::atom::BandAtom>> extracted) {
  db->begin();
  vec<atom_band> row;
  for (std::size_t i = 0; i < live.size(); ++i) {
    const std::int64_t atom        = live[i].index;
    const Qtz          sample      = sample_axis[i];
    double             total_power = 0.0;
    for (const qstorm::atom::BandAtom& child : extracted[i])
      total_power += child.band.power[db::pow];
    for (std::int64_t band_index = 0; band_index < std::ssize(extracted[i]); ++band_index) {
      const qstorm::atom::BandAtom&      child      = extracted[i][band_index];
      const qstorm::atom::Spectral::Band band       = child.band;
      const Qtz                          qz         = child.spectrum.axis;
      const vec<>                        spectrum   = child.spectrum.val;
      const Qtz                          qx         = child.activation.axis;
      const vec<>                        activation = child.activation.val;
      const double energy = total_power > 0.0 ? band.power[db::pow] / total_power : 0.0;
      row.push_back(row_from<atom_band>(
        source, factor.factor,
        QR_NAMED(atom, band_index, band, sample, qz, spectrum, qx, activation, energy)));
    }
  }
  if (!row.empty()) db->insert(row);
  db->commit();
}

namespace {
template <std::size_t N>
bool match_pass_scale(const synth::filter::Pass<N, double>& p,
                      const synth::filter::Pass<N, double>& ref, double& gain) {
  double g   = 0.0;
  bool   set = false;
  for (std::size_t i = 0; i < N; ++i) {
    if (std::abs(ref[i]) > k::eps) {
      const double ratio = p[i] / ref[i];
      if (!set) {
        g   = ratio;
        set = true;
      }
      else if (std::abs(p[i] - g * ref[i]) > 1e-6 * std::max(1.0, std::abs(g)))
        return false;
    }
    else if (std::abs(p[i]) > 1e-6)
      return false;
  }
  gain = set ? g : 1.0;
  return set;
}

template <std::size_t N, std::size_t M>
std::pair<std::string, double>
encode_pass(const synth::filter::Pass<N, double>&                                        p,
            const std::array<std::pair<const char*, synth::filter::Pass<N, double>>, M>& table) {
  for (const auto& [name, ref] : table) {
    double gain = 1.0;
    if (match_pass_scale(p, ref, gain)) return {name, gain};
  }
  return {"lp", 1.0};
}

template <std::size_t N, std::size_t M>
synth::filter::Pass<N, double>
decode_pass(std::string_view name, double gain,
            const std::array<std::pair<const char*, synth::filter::Pass<N, double>>, M>& table,
            const synth::filter::Pass<N, double>&                                        fallback) {
  for (const auto& [label, ref] : table)
    if (name == label) return synth::filter::scale(ref, gain);
  return synth::filter::scale(fallback, gain);
}

inline constexpr std::array<std::pair<const char*, synth::filter::Pass<2, double>>, 4>
  pole_pass_map{
    {
     {"lp", synth::filter::pole::lp},
     {"hp", synth::filter::pole::hp},
     {"all", synth::filter::pole::all},
     {"bypass", synth::filter::pole::bypass},
     }
};

inline constexpr std::array<std::pair<const char*, synth::filter::Pass<3, double>>, 6> svf_pass_map{
  {
   {"lp", synth::filter::svf::lp},
   {"band", synth::filter::svf::band},
   {"hp", synth::filter::svf::hp},
   {"notch", synth::filter::svf::notch},
   {"all", synth::filter::svf::all},
   {"bypass", synth::filter::svf::bypass},
   }
};

inline constexpr std::array<std::pair<const char*, synth::filter::Pass<5, double>>, 13>
  ladder_pass_map{
    {
     {"lp6", synth::filter::ladder::lp6},
     {"lp12", synth::filter::ladder::lp12},
     {"lp18", synth::filter::ladder::lp18},
     {"lp24", synth::filter::ladder::lp24},
     {"hp6", synth::filter::ladder::hp6},
     {"hp12", synth::filter::ladder::hp12},
     {"hp18", synth::filter::ladder::hp18},
     {"hp24", synth::filter::ladder::hp24},
     {"bp6", synth::filter::ladder::bp6},
     {"bp12", synth::filter::ladder::bp12},
     {"notch", synth::filter::ladder::notch},
     {"all2", synth::filter::ladder::all2},
     {"bypass", synth::filter::ladder::bypass},
     }
};

inline constexpr std::array<std::pair<const char*, synth::filter::Pass<3, double>>, 6>
     biquad_pass_map{
       {
        {"lp", synth::filter::biquad::lp},
        {"band", synth::filter::biquad::band},
        {"hp", synth::filter::biquad::hp},
        {"notch", synth::filter::biquad::notch},
        {"all", synth::filter::biquad::all},
        {"bypass", synth::filter::biquad::bypass},
        }
};
void append_token(std::string& csv, std::string_view token) {
  if (!csv.empty()) csv.push_back(',');
  csv.append(token);
}

vec<std::string_view> split_tokens(std::string_view csv) {
  vec<std::string_view> token;
  if (csv.empty()) return token;
  std::size_t i0 = 0;
  while (i0 <= csv.size()) {
    const std::size_t sep = csv.find(',', i0);
    const std::size_t i1  = sep == std::string_view::npos ? csv.size() : sep;
    token.push_back(csv.substr(i0, i1 - i0));
    if (sep == std::string_view::npos) break;
    i0 = sep + 1;
  }
  return token;
}
}

void write_filter(const atomization& source, std::span<const std::int64_t> atom_index,
                  std::span<const opt<std::int64_t>>                 band_idx_list,
                  std::span<const opt<qstorm::atom::Spectral::Band>> band_list,
                  std::span<const vec<qstorm::atom::Filter>>         filter_chain) {
  db->begin();
  vec<atom_filter> row;
  for (std::size_t i = 0; i < filter_chain.size(); ++i) {
    if (filter_chain[i].empty()) continue;
    const std::int64_t                      atom       = atom_index[i];
    const opt<std::int64_t>                 band_index = band_idx_list[i];
    const opt<qstorm::atom::Spectral::Band> band       = band_list[i];
    std::string                             stage_family;
    std::string                             stage_pass;
    vec<std::int64_t>                       stage_parallel;
    vec<>                                   stage_fc;
    vec<>                                   stage_q;
    vec<>                                   stage_gain;

    using namespace synth::filter;
    for (const qstorm::atom::Filter& flt : filter_chain[i]) {
      const std::int64_t par = flt.parallel ? 1 : 0;
      if (const auto* p
          = std::get_if<synth::Filter<vec<pole::Spec<double>>, double>>(&flt.variant)) {
        for (const pole::Spec<double>& sp : p->spec) {
          const auto [pname, g] = encode_pass(sp.pass, pole_pass_map);
          append_token(stage_family, "pole");
          append_token(stage_pass, pname);
          stage_parallel.push_back(par);
          stage_fc.push_back(sp.fc);
          stage_q.push_back(0.0);
          stage_gain.push_back(g);
        }
      }
      else if (const auto* s
               = std::get_if<synth::Filter<vec<svf::Spec<double>>, double>>(&flt.variant)) {
        for (const svf::Spec<double>& sp : s->spec) {
          const auto [pname, g] = encode_pass(sp.pass, svf_pass_map);
          append_token(stage_family, "svf");
          append_token(stage_pass, pname);
          stage_parallel.push_back(par);
          stage_fc.push_back(sp.fc);
          stage_q.push_back(sp.q);
          stage_gain.push_back(g);
        }
      }
      else if (const auto* l
               = std::get_if<synth::Filter<vec<ladder::Spec<4, double>>, double>>(&flt.variant)) {
        for (const ladder::Spec<4, double>& sp : l->spec) {
          const auto [pname, g] = encode_pass(sp.pass, ladder_pass_map);
          append_token(stage_family, "ladder");
          append_token(stage_pass, pname);
          stage_parallel.push_back(par);
          stage_fc.push_back(sp.fc);
          stage_q.push_back(sp.res);
          stage_gain.push_back(g);
        }
      }
      else if (const auto* b
               = std::get_if<synth::Filter<vec<biquad::Spec<double>>, double>>(&flt.variant)) {
        for (const biquad::Spec<double>& sp : b->spec) {
          const auto [pname, g] = encode_pass(sp.pass, biquad_pass_map);
          append_token(stage_family, "biquad");
          append_token(stage_pass, pname);
          stage_parallel.push_back(par);
          stage_fc.push_back(sp.fc);
          stage_q.push_back(sp.q);
          stage_gain.push_back(g);
        }
      }
    }

    if (stage_family.empty()) continue;
    row.push_back(
      row_from<atom_filter>(source, QR_NAMED(atom, band_index, band, stage_family, stage_pass,
                                             stage_parallel, stage_fc, stage_q, stage_gain)));
  }
  if (!row.empty()) db->insert(row);
  db->commit();
}

vec<atom_adsr> select_atom_adsr(std::int64_t atom_id) {
  const vec<atom_adsr>                                          every = select<atom_adsr>(atom_id);
  std::map<std::int64_t, std::chrono::system_clock::time_point> newest;
  for (const atom_adsr& each : every)
    newest.insert_or_assign(each.atom, std::max(newest[each.atom], each.time_pt));

  vec<atom_adsr> latest_adsr;
  for (const atom_adsr& each : every)
    if (each.time_pt == newest.at(each.atom)) latest_adsr.push_back(each);
  std::ranges::sort(latest_adsr, lower_atom_adsr);
  return latest_adsr;
}

qstorm::atom::ADSR adsr_from_row(const atom_adsr& row) {
  vec<adsr_stage> stage_row = select<adsr_stage>(row.id);
  std::ranges::sort(stage_row, {}, &adsr_stage::index);

  vec<qstorm::atom::ADSR::Stage> stage;
  stage.reserve(stage_row.size());
  for (const adsr_stage& each : stage_row) stage.push_back(stage_shifted(each.stage, row.offset));
  return qstorm::atom::ADSR{bound_shifted(row.bound, row.offset), std::move(stage)};
}

vec<atom_band> select_atom_band(std::int64_t atom_id) {
  const vec<atom_band>                                          every = select<atom_band>(atom_id);
  std::map<std::int64_t, std::chrono::system_clock::time_point> newest;
  for (const atom_band& each : every)
    newest.insert_or_assign(each.atom, std::max(newest[each.atom], each.time_pt));

  vec<atom_band> latest_band;
  for (const atom_band& each : every)
    if (each.time_pt == newest.at(each.atom)) latest_band.push_back(each);
  std::ranges::sort(latest_band, lower_atom_band);
  return latest_band;
}

vec<atom_filter> select_atom_filter(std::int64_t atom_id) {
  const vec<atom_filter> every = select<atom_filter>(atom_id);
  std::map<std::int64_t, std::chrono::system_clock::time_point> newest;
  for (const atom_filter& each : every)
    newest.insert_or_assign(each.atom, std::max(newest[each.atom], each.time_pt));

  vec<atom_filter> latest_filter;
  for (const atom_filter& each : every)
    if (each.time_pt == newest.at(each.atom)) latest_filter.push_back(each);
  std::ranges::sort(latest_filter, lower_atom_filter);
  return latest_filter;
}

vec<qstorm::atom::Filter> filter_from_row(const atom_filter& row) {
  vec<qstorm::atom::Filter>   chain;
  const vec<std::string_view> families = split_tokens(row.stage_family);
  const vec<std::string_view> passes   = split_tokens(row.stage_pass);
  const std::size_t           n = std::min({families.size(), passes.size(), row.stage_fc.size(),
                                            row.stage_q.size(), row.stage_gain.size()});
  using namespace synth::filter;
  for (std::size_t i = 0; i < n; ++i) {
    const std::string_view fam = families[i];
    const std::string_view p   = passes[i];
    const double           fc  = row.stage_fc[i];
    const double           q   = row.stage_q[i];
    const double           g   = row.stage_gain[i];
    const bool             par = i < row.stage_parallel.size() && row.stage_parallel[i] != 0;
    if (fam == "pole") {
      chain.emplace_back(
        synth::Filter<vec<pole::Spec<double>>, double>{
          {{fc, decode_pass(p, g, pole_pass_map, pole::lp)}},
        },
        par);
    }
    else if (fam == "svf") {
      chain.emplace_back(
        synth::Filter<vec<svf::Spec<double>>, double>{
          {{fc, q, decode_pass(p, g, svf_pass_map, svf::lp)}},
        },
        par);
    }
    else if (fam == "ladder") {
      chain.emplace_back(
        synth::Filter<vec<ladder::Spec<4, double>>, double>{
          {{fc, q, decode_pass(p, g, ladder_pass_map, ladder::lp24), 0.0}}
        },
        par);
    }
    else if (fam == "biquad") {
      chain.emplace_back(
        synth::Filter<vec<biquad::Spec<double>>, double>{
          {{fc, q, decode_pass(p, g, biquad_pass_map, biquad::lp)}}
        },
        par);
    }
  }
  return chain;
}

void write_residual(const atomization& source, const algorithm::TimeFrequency& layer) {
  db->transaction([&] {
    const blob<algorithm::TimeFrequency> layer_row = write_blob(layer);
    db->upsert(row_from<table::residual>(source, layer_row));
    remove_unreferenced_blob();
  });
}

vec<atom> select_live_atom(std::int64_t atom_id) {
  const vec<atom> part = select<atom>(atom_id);
  vec<atom>       live;
  for (const atom& each : part)
    if (each.relevant) live.push_back(each);
  return live;
}

std::pair<vvec<>, vvec<>> split_spectrum_activation(const vec<atom>& part) {
  vvec<> spectrum;
  vvec<> activation;
  for (const atom& each : part) {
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
  std::size_t                i = 0;

  template <typename V>
  void cell(V& cell) {
    if constexpr (std::is_assignable_v<V&, T>)
      if (columns[i].name == column) cell = value;
    ++i;
  }

  template <std::size_t K = 0, typename... S>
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

window edit_window(std::int64_t id, std::int64_t index, const char* column, double value) {
  const window               w0      = latest<window>(id, index);
  window                     w1      = w0;
  const vec<qr::ColumnSpec>& columns = qr::columns_of<window>();
  column_editor              visit{columns, column, value};
  qr::each_value(w1, visit);
  const double shift = w0.offset - w1.offset;
  w1.adsr            = bound_shifted(w1.adsr, shift);
  w1.adsr.x0         = w0.adsr.x0;
  w1.revision        = w0.revision + 1;
  return w1;
}

void restore_window(std::int64_t id, std::int64_t index) {
  const window    original    = find<window>(id, index, std::int64_t{0});
  const transform original_tf = find<transform>(id, index, std::int64_t{0});
  const window    w0          = latest<window>(id, index);
  window          w1          = w0;
  w1.domain                   = original.domain;
  w1.offset                   = original.offset;
  w1.adsr                     = original.adsr;
  w1.audio                    = original.audio;
  w1.revision                 = w0.revision + 1;
  transform tf1               = original_tf;
  tf1.revision                = w1.revision;
  db->begin();
  db->insert(w1);
  db->insert(tf1);
  db->commit();
}

void edit_dna(std::int64_t id, const char* column, const char* value) {
  dna                        after   = find<dna>(id);
  const vec<qr::ColumnSpec>& columns = qr::columns_of<dna>();
  const bool                 is_null = std::string_view(value) == env::null;
  if (is_null) {
    const opt<double>      no_num{};
    const opt<std::string> no_text{};
    column_editor          opt_num_editor{columns, column, no_num};
    column_editor          text_editor{columns, column, no_text};
    qr::each_value(after, opt_num_editor);
    qr::each_value(after, text_editor);
  }
  else {
    double number{};
    std::from_chars(value, value + std::strlen(value), number);
    const opt<std::string> text{value};
    column_editor          number_editor{columns, column, number};
    column_editor          text_editor{columns, column, text};
    qr::each_value(after, number_editor);
    qr::each_value(after, text_editor);
  }
  db->upsert(after);
}

std::int64_t copy_dna(std::int64_t id) {
  dna copy  = find<dna>(id);
  copy.id   = 0;
  copy.name = std::nullopt;
  return db->insert_returning(copy);
}

std::size_t clear_window_extraction() {
  const std::size_t    extracts = db->remove(qr::delete_from<extraction>());
  const vec<atom_link> linked   = db->select<atom_link>();
  vec<std::int64_t>    kept;
  for (const atom_link& each : linked) kept.push_back(each.link);
  const vec<link> scopes = db->select<link>();
  for (const link& each : scopes)
    if (!std::ranges::contains(kept, each.id))
      db->remove(qr::delete_from<link>().where(qr::column<link, &link::id> == each.id));
  remove_unreferenced_blob();
  return extracts;
}

vec<std::string> comma_list(const char* text) {
  const std::string_view all(text);
  vec<std::string>       item;
  std::size_t            i0 = 0;
  while (all != "all" && i0 <= all.size()) {
    const std::size_t comma = all.find(',', i0);
    const std::size_t i1    = comma == std::string_view::npos ? all.size() : comma;
    item.emplace_back(all.substr(i0, i1 - i0));
    i0 = i1 + 1;
  }
  return item;
}

vec<std::int64_t> comma_number(const char* text) {
  vec<std::int64_t> number;
  for (const std::string& each : comma_list(text)) number.push_back(std::stoll(each));
  return number;
}

link link_scope(const char* domain, const char* source_list, const char* atomization_list) {
  const vec<std::int64_t> source      = comma_number(source_list);
  const vec<std::int64_t> atomization = comma_number(atomization_list);
  return row_from<link>(QR_NAMED(domain, source, atomization));
}

vec<atomization> select_link_window(const link& scope) {
  const vec<table::source>             every_source     = select<table::source>();
  const vec<extraction>                every_extraction = select<extraction>();
  const vec<table::atomization>        every_window     = select<table::atomization>();
  std::map<std::int64_t, std::int64_t> newest_extraction;
  for (const extraction& each : every_extraction)
    newest_extraction.insert_or_assign(each.source_id,
                                       std::max(newest_extraction[each.source_id], each.id));
  std::map<std::pair<std::int64_t, std::int64_t>, table::atomization> newest_window;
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

void write_link(const link& scope, const vec<std::pair<std::int64_t, std::int64_t>>& member,
                const vec<std::size_t>& set) {
  db->begin();
  const std::int64_t link = db->insert_returning(scope);
  vec<atom_link>     rows;
  for (std::size_t i = 0; i < member.size(); ++i) {
    const std::int64_t atomization     = member[i].first;
    const std::int64_t atom            = member[i].second;
    const std::int64_t set_atomization = member[set[i]].first;
    const std::int64_t set_atom        = member[set[i]].second;
    rows.push_back(
      row_from<atom_link>(QR_NAMED(link, atomization, atom, set_atomization, set_atom)));
  }
  db->insert(rows);
  db->commit();
}

// clang-format off
template vec<atom>          select<atom, std::int64_t>(const std::int64_t&);
template vec<atom_adsr>     select<atom_adsr, std::int64_t>(const std::int64_t&);
template vec<adsr_stage>    select<adsr_stage, std::int64_t>(const std::int64_t&);
template vec<atom_band>     select<atom_band, std::int64_t>(const std::int64_t&);
template vec<atom_filter>   select<atom_filter, std::int64_t>(const std::int64_t&);
template source             find<source, std::int64_t>(std::int64_t);
template decoded            find<decoded, std::int64_t>(std::int64_t);
template dna                find<dna, std::int64_t>(std::int64_t);
template ard                find<ard, std::int64_t>(std::int64_t);
template atomization        find<atomization, std::int64_t>(std::int64_t);
template window             find<window, std::int64_t, std::int64_t, std::int64_t>(std::int64_t, std::int64_t, std::int64_t);
template transform          find<transform, std::int64_t, std::int64_t, std::int64_t>(std::int64_t, std::int64_t, std::int64_t);
template residual           find<residual, std::int64_t>(std::int64_t);
template atom               find<atom, std::int64_t, std::int64_t>(std::int64_t, std::int64_t);
template window             latest<window, std::int64_t, std::int64_t>(std::int64_t, std::int64_t);
template source             follow<source, window>(const window&);
template decoded            follow<decoded, window>(const window&);
}
