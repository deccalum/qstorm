#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <deque>
#include <format>
#include <mutex>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>

#include "cli/commands.h"
#include "io/bridge.h"
#include "io/database.h"
#include "io/native_session.h"

namespace qstorm {
template <typename T>
struct ListElement {
  using type = void;
};

template <typename U>
struct ListElement<vec<U>> {
  using type = U;
};

template <typename T>
T argument(const char* text) {
  using Plain = std::remove_cvref_t<T>;
  if constexpr (std::is_same_v<Plain, const char*>) { return text; }
  else if constexpr (std::is_same_v<Plain, std::string>) { return std::string(text); }
  else if constexpr (!std::is_void_v<typename ListElement<Plain>::type>) {
    using Element = typename ListElement<Plain>::type;
    const std::string_view all(text);
    Plain                  item;
    std::size_t            i0 = 0;
    while (all != "all" && !all.empty() && i0 <= all.size()) {
      const std::size_t comma = all.find(',', i0);
      const std::size_t i1    = comma == std::string_view::npos ? all.size() : comma;
      const std::string part(all.substr(i0, i1 - i0));
      item.push_back(argument<Element>(part.c_str()));
      i0 = i1 + 1;
    }
    return item;
  }
  else {
    Plain value{};
    std::from_chars(text, text + std::strlen(text), value);
    return value;
  }
}

template <typename... P>
consteval std::size_t parameter_count(void (*)(P...)) {
  return sizeof...(P);
}

template <typename... P, std::size_t... i>
void call_with_argv(void (*command)(P...), char** argv, std::index_sequence<i...>) {
  command(argument<std::remove_cvref_t<P>>(argv[2 + i])...);
}

template <auto command>
void run_command(char** argv) {
  call_with_argv(command, argv, std::make_index_sequence<parameter_count(command)>{});
}

struct Command {
  std::string_view name;
  void (*run)(char**);
};

inline constexpr std::array command{
  Command{              "ingest_source",               run_command<&cli::library::ingest_source>},
  Command{              "decode_source",               run_command<&cli::library::decode_source>},
  Command{               "cache_health",                run_command<&cli::library::cache_health>},
  Command{             "extract_window",              run_command<&cli::extract::extract_window>},
  Command{                    "atomize",                     run_command<&cli::extract::atomize>},
  Command{                 "group_atom",                  run_command<&cli::extract::group_atom>},
  Command{          "link_atom_density",           run_command<&cli::extract::link_atom_density>},
  Command{    "subtract_reconstruction",     run_command<&cli::extract::subtract_reconstruction>},
  Command{               "extract_band",                run_command<&cli::extract::extract_band>},
  Command{        "extract_band_octave",         run_command<&cli::extract::extract_band_octave>},
  Command{       "extract_moving_bands",        run_command<&cli::extract::extract_moving_bands>},
  Command{"extract_moving_bands_octave", run_command<&cli::extract::extract_moving_bands_octave>},
  Command{               "extract_adsr",                run_command<&cli::extract::extract_adsr>},
  Command{             "extract_filter",              run_command<&cli::extract::extract_filter>},
  Command{        "extract_atom_filter",         run_command<&cli::extract::extract_atom_filter>},
  Command{                "reconstruct",                 run_command<&cli::extract::reconstruct>},
  Command{         "reconstruct_octave",          run_command<&cli::extract::reconstruct_octave>},
  Command{                 "play_audio",                     run_command<&cli::play::play_audio>},
  Command{              "play_atom_set",                  run_command<&cli::play::play_atom_set>},
  Command{              "play_residual",                  run_command<&cli::play::play_residual>},
  Command{           "render_atom_list",             run_command<&cli::render::render_atom_list>},
  Command{            "render_waveform",              run_command<&cli::render::render_waveform>},
  Command{              "render_window",                run_command<&cli::render::render_window>},
  Command{            "render_residual",              run_command<&cli::render::render_residual>},
  Command{            "render_atom_set",              run_command<&cli::render::render_atom_set>},
  Command{                "synth_batch",             run_command<&cli::synthesizer::synth_batch>},
  Command{                 "read_table",                    run_command<&cli::query::read_table>},
  Command{                "edit_window",                   run_command<&cli::query::edit_window>},
  Command{             "restore_window",                run_command<&cli::query::restore_window>},
  Command{                   "edit_dna",                      run_command<&cli::query::edit_dna>},
  Command{                   "copy_dna",                      run_command<&cli::query::copy_dna>},
  Command{                "clear_cache",                   run_command<&cli::query::clear_cache>},
  Command{    "clear_window_extraction",       run_command<&cli::query::clear_window_extraction>},
};

inline std::mutex                                                  job_lock;
inline std::condition_variable_any                                 job_ready;
inline std::deque<std::pair<io::engine::Client, vec<std::string>>> job_pending;
bool job_waiting() { return !job_pending.empty(); }

void dispatch(char** argv) {
  const Command* requested = std::ranges::find(command, std::string_view(argv[1]), &Command::name);
  if (requested == command.end()) return;
  requested->run(argv);
}

void run_words(vec<std::string>& word) {
  vec<char*> arg = io::argv(word);
  dispatch(arg.data());
}

void serve_job(std::stop_token stop) {
  table::connect();
  while (true) {
    std::unique_lock hold(job_lock);
    if (!job_ready.wait(hold, stop, job_waiting)) return;
    std::pair<io::engine::Client, vec<std::string>> job = std::move(job_pending.front());
    job_pending.pop_front();
    hold.unlock();
    io::output = job.first.release_stream();
    run_words(job.second);
    std::fclose(io::output);
  }
}

vec<std::string> split_space(std::string_view line) {
  vec<std::string> word;
  std::size_t      i0 = 0;
  while (i0 < line.size()) {
    const std::size_t sp = line.find(' ', i0);
    const std::size_t i1 = sp == std::string_view::npos ? line.size() : sp;
    if (i1 > i0) word.emplace_back(line.substr(i0, i1 - i0));
    if (sp == std::string_view::npos) break;
    i0 = i1 + 1;
  }
  return word;
}

bool apply_session_order(const vec<std::string>& word) {
  if (word.empty()) return false;
  io::native::Session&   daw  = io::native::session();
  const std::string_view verb = word.front();

  if (verb == env::control::stop) {
    daw.stop();
    return true;
  }

  if (verb == env::control::pause) {
    daw.toggle();
    return true;
  }

  if (verb == env::control::master && word.size() >= 2) {
    daw.set_master_gain(argument<double>(word[1].c_str()));
    return true;
  }

  if (verb == env::control::volume && word.size() >= 3) {
    daw.set_channel_gain(argument<std::size_t>(word[1].c_str()), argument<double>(word[2].c_str()));
    return true;
  }

  if (verb == env::control::mono && word.size() >= 2) {
    daw.set_master_mono(word[1] == env::control::on);
    return true;
  }

  return false;
}

std::string format_level(const io::native::Session& daw) {
  const io::native::Meter snap = daw.meter();
  if (!snap.play || snap.peak.empty()) return {};
  const std::uint8_t depth = std::uint8_t(std::clamp(daw.sink().bit_depth, 8, 32));
  std::string        line  = std::format("{} {:.3f}", env::control::level, snap.x);
  for (float p : snap.peak) {
    const db level{double(p), db::lin, depth};
    line += std::format(" {:.1f}", double(level));
  }
  return line;
}

void answer_request(io::engine::Client client, vec<std::string> word, char* program) {
  if (word.empty()) return;
  if (word.front() == env::control::level) {
    client.write_text(format_level(io::native::session()));
    return;
  }
  if (apply_session_order(word)) return;

  word.insert(word.begin(), program);
  {
    const std::scoped_lock hold(job_lock);
    job_pending.emplace_back(std::move(client), std::move(word));
  }
  job_ready.notify_one();
}

void forward_cli_orders() {
  io::native::Session& daw     = io::native::session();
  const int            timeout = int(std::ceil(double(daw.sink().buffer)));
  while (daw.active()) {
    if (io::stdin_ready(timeout)) {
      const vec<std::string> word = split_space(io::stdin_line());
      apply_session_order(word);
    }
  }
  daw.drain();
}

void serve_engine(char* program) {
  const std::string  name = std::format("qstorm-{}", io::process_id());
  io::engine::Server server;
  server.start(name).value();
  vec<std::jthread> worker;
  for (std::size_t i = 0; i < std::thread::hardware_concurrency(); ++i)
    worker.emplace_back(serve_job);

  while (opt<io::engine::Client> client = server.accept()) {
    vec<std::string> word = client->receive_words();
    answer_request(std::move(*client), std::move(word), program);
  }
}
}

int main(int argc, char** argv) {
  using namespace qstorm;
  env::load();
  table::create();
  io::native::session().open().value();

  if (argc == 1)
    serve_engine(argv[0]);
  else {
    dispatch(argv);
    forward_cli_orders();
  }

  io::native::session().close();
}
