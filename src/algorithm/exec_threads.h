#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <functional>
#include <mutex>
#include <optional>
#include <semaphore>
#include <thread>
#include <tuple>
#include <type_traits>

#include "algorithm/math_constant.h"

namespace qstorm::algorithm {
inline constexpr std::size_t thread_work  = std::size_t{1} << 15;
inline constexpr std::size_t thread_piece = 8;
inline thread_local bool     in_worker    = false;

struct Workers {
  Workers() {
    const std::size_t helper = std::max<std::size_t>(1, std::thread::hardware_concurrency()) - 1;
    for (std::size_t t = 0; t < helper; ++t) thread.emplace_back(&Workers::serve, this);
  }

  ~Workers() {
    stopping = true;
    ready.release(thread.size());
  }

  std::size_t size() const { return thread.size() + 1; }

  void run(std::size_t nt, std::size_t npiece, std::function_ref<void(std::size_t) const> fn) {
    if (in_worker || nt <= 1) {
      for (std::size_t t = 0; t < npiece; ++t) fn(t);
      return;
    }

    const std::scoped_lock hold(run_lock);
    job       = fn;
    piece     = npiece;
    next      = 0;
    remaining = nt - 1;
    ready.release(nt - 1);
    in_worker = true;
    take();
    in_worker = false;
    for (std::size_t left = remaining.load(); left != 0; left = remaining.load())
      remaining.wait(left);
  }

 private:
  void serve() {
    in_worker = true;
    while (true) {
      ready.acquire();
      if (stopping) return;
      take();
      if (remaining.fetch_sub(1) == 1) remaining.notify_one();
    }
  }

  void take() {
    for (std::size_t t = next.fetch_add(1); t < piece; t = next.fetch_add(1)) (*job)(t);
  }

  std::mutex                run_lock;
  std::counting_semaphore<> ready{0};
  std::atomic<std::size_t>  next{0};
  std::atomic<std::size_t>  remaining{0};
  std::atomic<bool>         stopping{false};
  std::size_t               piece = 0;

  std::optional<std::function_ref<void(std::size_t) const>> job;

  vec<std::jthread> thread;
};

inline Workers workers;

template <typename... Arg>
struct PieceCall {
  void (*range)(std::size_t, std::size_t, Arg...);
  std::size_t        n;
  std::size_t        piece;
  std::tuple<Arg...> arg;

  void operator()(std::size_t t) const {
    const std::size_t                          i0 = t * n / piece;
    const std::size_t                          i1 = (t + 1) * n / piece;
    const std::tuple<std::size_t, std::size_t> bound{i0, i1};
    std::apply(range, std::tuple_cat(bound, arg));
  }
};

template <typename... Arg>
void in_parallel(std::size_t n, std::size_t work, void (*range)(std::size_t, std::size_t, Arg...),
                 std::type_identity_t<Arg>... arg) {
  const std::size_t       needed = std::max<std::size_t>(1, work / thread_work);
  const std::size_t       nt     = std::min({workers.size(), needed, n});
  const std::size_t       piece  = std::min(n, nt * thread_piece);
  const PieceCall<Arg...> call{range, n, piece, {arg...}};
  workers.run(nt, piece, call);
}
}
