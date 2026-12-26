#pragma once

#include "algorithm/axis_quantizer.h"
#include "algorithm/axis_signal.h"
#include "atom/atom_constant.h"

namespace qstorm::atom {
namespace domain_factor {
struct ocean {
  double swell;
  double floor;
};
}

namespace domain_root {
struct ocean {
  ms         walk{0};
  db         floor{0, db::log};
  pt<ms, db> peak{
    ms{0},
    db{0, db::log}
  };
};
}

namespace ocean {
using Factor = domain_factor::ocean;
using Root   = domain_root::ocean;

vec<Root> root(const Signal<>& spc, const Factor& factor, vec<ADSR>& adsr);
}
}
