#include "atom/atom_ocean.h"

namespace qstorm::atom::ocean {
vec<Root> root(const Signal<>& spc, const Factor& factor, vec<ADSR>& adsr) {
  (void)spc;
  (void)factor;
  (void)adsr;
  return {};
}
}
