#include "io/database.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <qr/qr.hpp>
#include <span>
#include <type_traits>

#include "io/bridge.h"

namespace qstorm::table {

namespace {
using AllTables = qr::Schema<source, decoded, dna, ard, extraction, window, transform, atomization,
                             atom, residual, grouping, atom_pair, atom_group, atom_adsr, adsr_stage,
                             atom_center, center_stage, atom_spread, spread_stage, atom_band,
                             atom_filter, filter_stage, link, atom_link>;

thread_local std::optional<qr::Connection> db;
}

Transaction::Transaction() { db->begin(); }

Transaction::~Transaction() {
  if (active) db->rollback();
}

void Transaction::commit() {
  db->commit();
  active = false;
}

void connect() { db.emplace(env::require(env::var::db_url)); }

void create() {
  connect();
  Transaction tx;
  AllTables::migrate(*db);
  AllTables::prune_blobs(*db, env::require(env::var::cache_dir));
  db->table<dna>().seed_default(dna{.name = "default", .factor = qstorm::atom::thunder::Factor{}});
  db->table<ard>().seed_default(ard{.name = "default", .factor = matrix::Ard{}});
  tx.commit();
}

void prune_blobs() { AllTables::prune_blobs(*db, env::require(env::var::cache_dir)); }

std::span<std::byte> map_blob(qr::oid id) {
  return io::map_file(db->ensure_blob_file(id, env::require(env::var::cache_dir)).string());
}

void read(const char* table, const char* parent) {
  AllTables::stream_table(*db, table, parent, io::output);
}

void clear_cache(const char* table, const char* parent) {
  AllTables::remove_by_parent(*db, table, parent, env::require(env::var::cache_dir));
}

template <typename T>
vec<T> select() {
  return db->table<T>().all();
}

template <typename T, typename Parent>
vec<T> select(const Parent& parent) {
  return db->table<T>().by_parent(parent);
}

template <typename T, auto Member, typename Parent, typename Value>
vec<T> select_where(const Parent& parent, const Value& value) {
  return db->table<T>().template by_parent_where<Member>(parent, value);
}

template <typename T, auto Member, typename Values>
vec<T> select_in(const Values& values) {
  return db->table<T>().template by_in<Member>(values);
}

template <typename T, auto Member, typename Parent, typename Values>
vec<T> select_in(const Parent& parent, const Values& values) {
  return db->table<T>().template by_parent_in<Member>(parent, values);
}

template <typename T, typename... Key>
T find(Key... key) {
  return db->table<T>().find(key...);
}

template <typename T, typename... Key>
T latest(Key... key) {
  return db->table<T>().latest(key...);
}

template <typename Target, typename T>
Target follow(const T& row) {
  return db->table<T>().template follow<Target>(row);
}

template <typename T>
void insert(const T& row) {
  db->table<T>().insert(row);
}

template <typename T>
void insert(const vec<T>& rows) {
  db->table<T>().insert(rows);
}

template <typename T>
T insert_returning(const T& row) {
  return db->table<T>().insert_returning(row);
}

template <typename T>
void upsert(const T& row) {
  db->table<T>().upsert(row);
}

template <typename T>
void upsert(const vec<T>& rows) {
  db->table<T>().upsert(rows);
}

template <typename T>
std::size_t remove() {
  return db->table<T>().remove();
}

template <typename T, typename Parent>
std::size_t remove(const Parent& parent) {
  return db->table<T>().remove_by_parent(parent);
}

template <typename T, auto NullableMember, typename Parent>
std::size_t remove_scoped(const Parent& parent, bool include_null, bool include_non_null) {
  return db->table<T>().template remove_by_parent_scoped<NullableMember>(parent, include_null,
                                                                         include_non_null);
}

template <typename ParentT, typename ChildT, auto ChildMember>
std::size_t remove_unreferenced() {
  return db->table<ParentT>().template remove_unreferenced<ChildT, ChildMember>();
}

template <typename T, typename V, typename... Key>
T edit_field(const char* column, const V& value, Key... key) {
  return db->table<T>().edit_field(column, value, key...);
}

template <typename T, typename... Key>
void edit_text(const char* column, const char* value, Key... key) {
  db->table<T>().edit_text(column, value, env::null, key...);
}

template <typename T, typename... Key>
T clone(Key... key) {
  return db->table<T>().clone(key...);
}

template <typename T>
blob<T> write_blob(const T& value) {
  if constexpr (std::is_same_v<T, std::span<const std::byte>>) {
    return {db->write_blob(value), {}};
  }
  else if constexpr (std::is_same_v<T, algorithm::TimeFrequency>) {
    vec<std::byte> bytes;
    algorithm::append_bytes(value, bytes);
    return {db->write_blob(bytes), {}};
  }
  else {
    const vec<std::byte> bytes = io::to_bytes(value);
    return {db->write_blob(bytes), {}};
  }
}

// clang-format off
template vec<source>       select<source>();
template vec<decoded>      select<decoded>();
template vec<extraction>   select<extraction, std::int64_t>(const std::int64_t&);
template vec<atomization>  select<atomization, std::int64_t>(const std::int64_t&);
template vec<atom>         select<atom, std::int64_t>(const std::int64_t&);
template vec<atom_adsr>    select<atom_adsr, std::int64_t>(const std::int64_t&);
template vec<adsr_stage>   select<adsr_stage, std::int64_t>(const std::int64_t&);
template vec<atom_center>  select<atom_center, std::int64_t>(const std::int64_t&);
template vec<center_stage> select<center_stage, std::int64_t>(const std::int64_t&);
template vec<atom_band>    select<atom_band, std::int64_t>(const std::int64_t&);
template vec<atom_filter>  select<atom_filter, std::int64_t>(const std::int64_t&);
template vec<filter_stage> select<filter_stage, std::int64_t>(const std::int64_t&);
template vec<atom>         select_where<atom, &atom::relevant, std::int64_t, bool>(const std::int64_t&, const bool&);
template vec<atomization>  select_in<atomization, &atomization::id, vec<std::int64_t>>(const vec<std::int64_t>&);
template vec<atom>         select_in<atom, &atom::index, std::int64_t, vec<std::int64_t>>(const std::int64_t&, const vec<std::int64_t>&);
template source            find<source, std::int64_t>(std::int64_t);
template decoded           find<decoded, std::int64_t>(std::int64_t);
template dna               find<dna, std::int64_t>(std::int64_t);
template ard               find<ard, std::int64_t>(std::int64_t);
template atomization       find<atomization, std::int64_t>(std::int64_t);
template window            find<window, std::int64_t, std::int64_t, std::int64_t>(std::int64_t, std::int64_t, std::int64_t);
template transform         find<transform, std::int64_t, std::int64_t, std::int64_t>(std::int64_t, std::int64_t, std::int64_t);
template residual          find<residual, std::int64_t>(std::int64_t);
template window            latest<window, std::int64_t, std::int64_t>(std::int64_t, std::int64_t);
template source            follow<source, window>(const window&);
template source            follow<source, atomization>(const atomization&);
template void              insert<window>(const window&);
template void              insert<transform>(const transform&);
template void              insert<atom_center>(const atom_center&);
template void              insert<atom_spread>(const atom_spread&);
template void              insert<window>(const vec<window>&);
template void              insert<transform>(const vec<transform>&);
template void              insert<atom>(const vec<atom>&);
template void              insert<atom_pair>(const vec<atom_pair>&);
template void              insert<atom_group>(const vec<atom_group>&);
template void              insert<atom_band>(const vec<atom_band>&);
template void              insert<adsr_stage>(const vec<adsr_stage>&);
template void              insert<center_stage>(const vec<center_stage>&);
template void              insert<spread_stage>(const vec<spread_stage>&);
template void              insert<filter_stage>(const vec<filter_stage>&);
template void              insert<atom_link>(const vec<atom_link>&);
template dna               insert_returning<dna>(const dna&);
template extraction        insert_returning<extraction>(const extraction&);
template atomization       insert_returning<atomization>(const atomization&);
template grouping          insert_returning<grouping>(const grouping&);
template atom_adsr         insert_returning<atom_adsr>(const atom_adsr&);
template atom_filter       insert_returning<atom_filter>(const atom_filter&);
template link              insert_returning<link>(const link&);
template void              upsert<source>(const source&);
template void              upsert<decoded>(const decoded&);
template void              upsert<window>(const window&);
template void              upsert<transform>(const transform&);
template void              upsert<residual>(const residual&);
template std::size_t       remove<extraction>();
template std::size_t       remove<atom_band, std::int64_t>(const std::int64_t&);
template std::size_t       remove_scoped<atom_adsr, &atom_adsr::band_index, std::int64_t>(const std::int64_t&, bool, bool);
template std::size_t       remove_scoped<atom_filter, &atom_filter::band_index, std::int64_t>(const std::int64_t&, bool, bool);
template std::size_t       remove_unreferenced<link, atom_link, &atom_link::link>();
template window            edit_field<window, double, std::int64_t, std::int64_t>(const char*, const double&, std::int64_t, std::int64_t);
template void              edit_text<dna, std::int64_t>(const char*, const char*, std::int64_t);
template dna               clone<dna, std::int64_t>(std::int64_t);
template blob<std::span<const std::byte>> write_blob<std::span<const std::byte>>(const std::span<const std::byte>&);
template blob<algorithm::TimeFrequency>   write_blob<algorithm::TimeFrequency>(const algorithm::TimeFrequency&);
// clang-format on
}
