#pragma once

#include <concepts>
#include <cstddef>
#include <span>

#include "algorithm/axis_quantizer.h"

namespace qstorm::synth {
template <typename S>
concept Source = requires(S& s, ms x, double rho, std::span<double> dst) {
  { s.nc } -> std::convertible_to<size_t>;
  { s.x0() } -> std::convertible_to<double>;
  { s.done(x) } -> std::same_as<bool>;
  s.prepare(rho);
  s.amplitude_pos(x, dst);
};
}
