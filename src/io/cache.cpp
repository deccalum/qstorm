#include "io/cache.h"

#include <condition_variable>
#include <cstddef>
#include <filesystem>
#include <mutex>
#include <span>
#include <string>

#include "io/bridge.h"

namespace qstorm::io {
namespace {
std::mutex               admission_lock;
std::condition_variable  admission_ready;
std::size_t              admitted_bytes = 0;
thread_local std::size_t admitted_here  = 0;

void admit_file(std::size_t size) {
  std::unique_lock hold(admission_lock);
  while (admitted_here == 0 && admitted_bytes > 0 && admitted_bytes + size > available_memory())
    admission_ready.wait(hold);
  admitted_bytes += size;
  admitted_here += size;
}
}

std::span<std::byte> map_file(const std::string& file) {
  const std::size_t size = std::filesystem::file_size(file);
  admit_file(size);
  return map_private(file);
}

void unmap_file(std::span<std::byte> mapped) {
  unmap_private(mapped);
  {
    const std::scoped_lock hold(admission_lock);
    admitted_bytes -= mapped.size();
    admitted_here -= mapped.size();
  }
  admission_ready.notify_all();
}
}
