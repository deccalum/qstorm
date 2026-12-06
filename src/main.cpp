#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <deque>
#include <format>
#include <mutex>
#include <ranges>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>

#include "cli/commands.h"
#include "io/bridge.h"
#include "io/database.h"
#include "io/player.h"

namespace qstorm {
template <typename T>
T argument(const char* text) {
  if constexpr (std::is_same_v<T, const char*>) { return text; }
  else {
    T value{};
    std::from_chars(text, text + std::strlen(text), value);
    return value;
  }
}

template <typename... P>
consteval size_t parameter_count(void (*)(P...)) {
  return sizeof...(P);
}

template <typename... P, size_t... i>
void call_with_argv(void (*command)(P...), char** argv, std::index_sequence<i...>) {
  command(argument<P>(argv[2 + i])...);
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
  Command{          "ingest_source",           run_command<&cli::library::ingest_source>},
  Command{          "decode_source",           run_command<&cli::library::decode_source>},
  Command{              "root_atom",               run_command<&cli::extract::root_atom>},
  Command{                "atomize",                 run_command<&cli::extract::atomize>},
  Command{        "group_component",         run_command<&cli::extract::group_component>},
  Command{ "link_component_density",  run_command<&cli::extract::link_component_density>},
  Command{"subtract_reconstruction", run_command<&cli::extract::subtract_reconstruction>},
  Command{           "extract_band",            run_command<&cli::extract::extract_band>},
  Command{         "extract_filter",          run_command<&cli::extract::extract_filter>},
  Command{           "extract_adsr",            run_command<&cli::extract::extract_adsr>},
  Command{            "reconstruct",             run_command<&cli::extract::reconstruct>},
  Command{             "play_audio",                 run_command<&cli::play::play_audio>},
  Command{     "play_component_set",         run_command<&cli::play::play_component_set>},
  Command{          "play_residual",              run_command<&cli::play::play_residual>},
  Command{             "play_batch",                 run_command<&cli::play::play_batch>},
  Command{         "play_batch_pos",             run_command<&cli::play::play_batch_pos>},
  Command{  "render_component_list",         run_command<&cli::render::render_comp_list>},
  Command{ "render_component_batch",   run_command<&cli::render::render_component_batch>},
  Command{        "render_waveform",          run_command<&cli::render::render_waveform>},
  Command{            "render_stft",              run_command<&cli::render::render_stft>},
  Command{        "render_residual",          run_command<&cli::render::render_residual>},
  Command{   "render_component_set",     run_command<&cli::render::render_component_set>},
  Command{    "voice_component_set", run_command<&cli::synthesizer::voice_component_set>},
  Command{             "read_table",                run_command<&cli::query::read_table>},
  Command{              "edit_root",                 run_command<&cli::query::edit_root>},
  Command{           "restore_root",              run_command<&cli::query::restore_root>},
  Command{               "edit_dna",                  run_command<&cli::query::edit_dna>},
  Command{               "copy_dna",                  run_command<&cli::query::copy_dna>},
  Command{            "clear_cache",               run_command<&cli::query::clear_cache>},
  Command{  "clear_root_extraction",     run_command<&cli::query::clear_root_extraction>},
};

inline std::mutex                                   job_lock;
inline std::condition_variable_any                  job_ready;
inline std::deque<std::pair<int, vec<std::string>>> job_pending;
bool                                                job_waiting() { return !job_pending.empty(); }

void run_words(vec<std::string>& word) {
  vec<char*>     arg       = io::argv(word);
  const Command* requested = std::ranges::find(command, std::string_view(arg[1]), &Command::name);
  requested->run(arg.data());
}

void serve_job(std::stop_token stop) {
  table::connect();
  while (true) {
    std::unique_lock hold(job_lock);
    if (!job_ready.wait(hold, stop, job_waiting)) return;
    std::pair<int, vec<std::string>> job = std::move(job_pending.front());
    job_pending.pop_front();
    hold.unlock();
    io::output = ::fdopen(job.first, "w");
    run_words(job.second);
    std::fclose(io::output);
  }
}

bool player_order(std::string_view verb) {
  return verb == env::control::pause || verb == env::control::master || verb == env::control::volume
      || verb == env::control::mono;
}

void answer_request(int client, vec<std::string> word, char* program) {
  if (word.front() == env::control::level) {
    const std::string text = io::player::current_level();
    ::write(client, text.data(), text.size());
    ::close(client);
    return;
  }
  if (word.front() == env::control::stop) {
    io::player::stop_playback();
    ::close(client);
    return;
  }
  if (player_order(word.front())) {
    io::player::send_order(std::ranges::to<std::string>(std::views::join_with(word, ' ')));
    ::close(client);
    return;
  }
  word.insert(word.begin(), program);
  {
    const std::scoped_lock hold(job_lock);
    job_pending.emplace_back(client, std::move(word));
  }
  job_ready.notify_one();
}

void serve_engine(char* program) {
  const std::string name     = std::format("qstorm-{}", ::getpid());
  const int         listener = io::listen_engine(name);
  int               lifeline[2];
  ::pipe2(lifeline, O_CLOEXEC);
  const pid_t       studio = io::studio(name, lifeline[0], lifeline[1]);
  vec<std::jthread> worker;
  for (size_t i = 0; i < std::thread::hardware_concurrency(); ++i) worker.emplace_back(serve_job);

  pollfd watch[2]{
    {   listener, POLLIN, 0},
    {lifeline[1],      0, 0}
  };

  while (::poll(watch, 2, -1) > 0 && watch[1].revents == 0) {
    const int client = ::accept4(listener, nullptr, nullptr, SOCK_CLOEXEC);
    answer_request(client, io::receive_words(client), program);
  }

  ::waitpid(studio, nullptr, 0);
}
}

int main(int argc, char** argv) {
  using namespace qstorm;
  env::load();
  table::create();
  io::player::create_sink();

  if (argc == 1)
    serve_engine(argv[0]);
  else {
    const Command* requested
      = std::ranges::find(command, std::string_view(argv[1]), &Command::name);
    requested->run(argv);
    io::player::forward_stdin_orders();
  }

  io::player::stop_playback();
  io::player::sink->close();
}
