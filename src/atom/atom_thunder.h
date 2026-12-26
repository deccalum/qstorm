#pragma once

#include "algorithm/axis_quantizer.h"
#include "algorithm/axis_signal.h"
#include "atom/atom_constant.h"

namespace qstorm::atom {
namespace domain_factor {

// TODO: bit depth invariant factors - same result for any bit depth.
struct thunder {
  double split    = 1.13;
  double scale    = 0.06;
  double decay    = 10.0;
  double exponent = 1.0;
  double range    = 0.3;
  double patience = 0.3;
  double release  = 0.5;
  double end      = 2.0;
  double fall     = 8.0;
  double silence  = 0.8;
  double settle   = 1.05;
};
}

namespace domain_root {
struct thunder {
  ms         walk{0};
  db         floor{0, db::log};
  pt<ms, db> cross{
    ms{0},
    db{0, db::log}
  };
  pt<ms, db> onset{
    ms{0},
    db{0, db::log}
  };
  pt<ms, db> peak{
    ms{0},
    db{0, db::log}
  };
  pt<ms, db> sustain{
    ms{0},
    db{0, db::log}
  };
};
}

namespace thunder {
using Factor = domain_factor::thunder;
using Root   = domain_root::thunder;

vec<Root> root(const Signal<>& spc, const Factor& factor, vec<ADSR>& adsr);
}
}
