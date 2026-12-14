#pragma once

#include "algorithm/axis_quantizer.h"
#include "algorithm/axis_signal.h"
#include "atom/atom_constant.h"

namespace qstorm::atom::thunder {
struct Factor {
  double decline;
  double tolerance;
  double split;
  double scale;
  double decay;
  double exponent;
  double range;
  double patience;
  double release;
  double cap;
  double end;
  double fall;
  opt<>  silence;
  opt<>  settle;
};

struct Root {
  ms            walk    { 0                     };
  db            floor   { 0, db::log            };
  k::pt<ms, db> cross   { ms{0}, db{0, db::log} };
  k::pt<ms, db> onset   { ms{0}, db{0, db::log} };
  k::pt<ms, db> peak    { ms{0}, db{0, db::log} };
  k::pt<ms, db> sustain { ms{0}, db{0, db::log} };
};

vec<Root> root(const Signal<>& spc, const Factor& factor, vec<ADSR>& adsr);
}
