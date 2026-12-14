#include "atom/atom_thunder.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "algorithm/dsp_envelope.h"
#include "algorithm/math_scalar.h"

namespace qstorm::atom::thunder {
namespace {
struct MeanRun {
  double      tot = 0.0;
  std::size_t n   = 0;
  ms          x{0};

  void   add(double v) { tot += v; ++n; }
  double mean() const { return tot / n; }
  void   reset(ms at) { tot = 0.0; n = 0; x = at; }
};
db silence(const Signal<>& window, db floor, db y_noise, double factor) {
  const double axis  = window.y0();
  const double depth = y_noise - axis;
  const double bound = axis + factor * depth;
  return db{std::max<double>(floor, bound), db::log};
}

double hold(double span_x, db peak, db floor, double scale, double decay) {
  const double y_rise   = peak - floor;
  const double rise_scl = y_rise * y_rise * scale;
  return rise_scl * (1.0 + decay / std::log(span_x + 1.0));
}

double reach(const Signal<>& window, double climb_x, db peak, db floor, double exponent) {
  const double axis   = window.y0();
  const double height = peak - axis;
  const double depth  = floor - axis;
  return height == 0.0 ? climb_x : climb_x * std::pow(height / depth, -exponent);
}

bool rising(const Signal<>& window, db level, db floor, double split) {
  const double axis   = window.y0();
  const double height = level - axis;
  const double depth  = floor - axis;
  return height / depth >= split;
}

bool settled_below(const Signal<>& window, db level, db floor, const Factor& factor) {
  return factor.settle ? !rising(window, level, floor, *factor.settle) : level <= floor;
}

bool noise(const Signal<>& window, ms from, ms to, const Factor& factor, const Root& r) {
  const double      stretch    = to - from;
  double            before_tot = 0;
  std::size_t       before_n   = 0;
  const std::size_t idx0       = window.x_axis().clamp_index(from);
  for (std::size_t idx = idx0; idx-- > 0;) {
    const std::ptrdiff_t  d           = idx;
    const auto [i, level]             = window.begin()[d];
    if (from - i > stretch) break;
    before_tot += level;
    ++before_n;
  }
  if (before_n == 0) return false;

  const double before    = before_tot / before_n;
  const double range     = r.cross.y - r.floor;
  const double tolerance = factor.range * range;
  return std::abs(r.cross.y - before) <= tolerance;
}

void fractional_ascent(const Signal<>& window, const Factor& factor, db y_noise, Root& r,
                       k::pt<vec<ms>, vec<db>>& rise_run) {
  double      tot      = 0;
  std::size_t n        = 0;
  double      rise_tot = 0;
  rise_run.x.clear();
  rise_run.y.clear();

  std::size_t i0 = window.x_axis().clamp_index(r.walk);
  if (i0 < window.size() && window.x_axis()[i0] < r.walk) ++i0;
  const std::ptrdiff_t d0 = i0;
  for (auto it = window.begin() + d0; it < window.end(); ++it) {
    const auto [i, level] = *it;
    tot += level;
    ++n;
    r.floor = tot / n;
    if (factor.silence) r.floor = silence(window, r.floor, y_noise, *factor.silence);
    r.floor = std::min<double>(r.floor, y_noise);

    rise_run.x.push_back(i);
    rise_run.y.push_back(level);
    rise_tot += level;
    r.cross.y = rise_tot / rise_run.y.size();

    const double elapsed = i - r.walk;
    const double held    = i - rise_run.x.front();
    const double frac    = hold(elapsed, r.cross.y, r.floor, factor.scale, factor.decay);
    if (held < frac) continue;

    if (rising(window, r.cross.y, r.floor, factor.split)
        && !noise(window, rise_run.x.front(), i, factor, r)) {
      r.cross.x = rise_run.x.front();
      return;
    }
    rise_run.x.clear();
    rise_run.y.clear();
    rise_tot = 0;
  }

  r.cross.x = ms{window.x1()};
}

void fractional_threshold(const Signal<>& window, const Factor& factor, double stretch,
                          double patience, Root& r) {
  MeanRun blk{0.0, 0, r.peak.x};
  MeanRun run{0.0, 0, r.peak.x};
  bool    above = false;
  bool    below = false;

  const std::ptrdiff_t d0 = window.x_axis().clamp_index(r.peak.x);
  for (auto it = window.begin() + d0; it < window.end(); ++it) {
    const auto [i, sample_y] = *it;
    blk.add(sample_y);
    if (i - blk.x < stretch) continue;

    const double mean    = blk.mean();
    const double y_range = r.peak.y - r.floor;
    if (!above && !below) {
      const double y_decline = r.peak.y - mean;
      const double x_decline = i - r.peak.x;
      above                  = mean >= r.peak.y;
      below                  = !above && y_decline / y_range > patience / x_decline;
      run.reset(blk.x);
    }
    if (above || below) {
      run.add(mean);
      const db     level{run.mean(), db::log};
      const double length
        = hold(i - r.walk, above ? level : r.peak.y, r.floor, factor.scale, factor.decay);
      if (i - run.x >= length) {
        if (above && level >= r.peak.y) {
          r.peak.y = level;
          r.peak.x = run.x;
        }
        if (below) {
          const double y_decline = r.peak.y - level;
          const double x_decline = i - r.peak.x;
          const double decline   = y_decline / (r.peak.y - r.floor);
          const double tolerance = patience / x_decline;
          if (decline > tolerance) return;
        }
        above = false;
        below = false;
      }
    }
    blk.reset(i);
  }
}

// Rewind to find the physical start of the transient below the floor, bounded by
// `hold` so onset cannot drift back further than the attack's own climb warrants.
void absolute_attack(const Signal<>& window, const Factor& factor, double stretch, Root& r) {
  const double climb = r.peak.x - r.cross.x;
  const double cap   = reach(window, climb, r.peak.y, r.floor, factor.exponent);

  ms limit = window.x0();
  if (r.cross.x - cap > limit) limit = ms{r.cross.x - cap};
  MeanRun blk{0.0, 0, r.cross.x};
  MeanRun run{0.0, 0, r.cross.x};
  bool    quiet = false;
  bool    held  = false;
  double  mean  = r.cross.y;

  const std::size_t idx0 = window.x_axis().clamp_index(r.cross.x);
  for (std::size_t idx = idx0 + 1; idx-- > 0;) {
    const std::ptrdiff_t  d           = idx;
    const auto [i, level]             = window.begin()[d];
    if (i <= limit) break;
    blk.add(level);
    if (blk.x - i >= stretch) {
      mean = blk.mean();
      if (!quiet && mean <= r.floor) {
        quiet = true;
        run.reset(blk.x);
      }
      if (quiet) {
        run.add(mean);
        const double length = hold(r.cross.x - i, r.peak.y, r.floor, factor.scale, factor.decay);
        if (run.x - i >= length) {
          held = run.mean() <= r.floor;
          if (held) break;
          quiet = false;
        }
      }
      blk.reset(i);
    }
  }
  r.onset.x = held ? run.x : blk.x;
  r.onset.y = held ? run.mean() : mean;
}

void ascent(const Signal<>& window, const Factor& factor, double stretch, Root& r) {
  r.peak = r.cross;

  const double patience_cross = (r.cross.x - r.walk) * factor.patience;
  fractional_threshold(window, factor, stretch, patience_cross, r);
  absolute_attack(window, factor, stretch, r);

  const double patience_onset = (r.peak.x - r.onset.x) * factor.patience;
  fractional_threshold(window, factor, stretch, patience_onset, r);
}

bool descent(const Signal<>& window, const Factor& factor, double stretch, Root& r, ms& x_end) {
  const double length
    = hold((r.peak.x - r.onset.x) + stretch, r.peak.y, r.floor, factor.fall, factor.decay);
  const double window_end = r.peak.x + length;
  while (true) {
    const double held
      = std::max(stretch, hold(r.peak.x - r.walk, r.peak.y, r.floor, factor.scale, factor.decay));
    vec     xs;
    vec     ys;
    MeanRun blk{0.0, 0, r.peak.x};
    MeanRun run{0.0, 0, r.peak.x};
    double  y1  = r.peak.y;
    ms      arg = r.peak.x;

    const std::ptrdiff_t d0 = window.x_axis().clamp_index(r.peak.x);
    for (auto it = window.begin() + d0; it < window.end(); ++it) {
      const auto [i, level] = *it;
      if (i > window_end) break;
      blk.add(level);
      if (i - blk.x < stretch) continue;

      const double mean = blk.mean();
      xs.push_back((blk.x + i) / 2);
      ys.push_back(mean);
      run.add(mean);
      if (i - run.x >= held) {
        const double run_mean = run.mean();
        if (run_mean > y1) {
          y1  = run_mean;
          arg = run.x;
        }
        run.reset(i);
      }
      blk.reset(i);
    }
    if (xs.size() < 2) return false;

    const double n     = xs.size();
    const double xbar  = algorithm::average(xs);
    const double ybar  = algorithm::average(ys);
    const double slope = algorithm::slope(xs, ys);

    if (slope >= 0) {
      if (y1 <= r.peak.y) return false;
      r.peak.y = y1;
      r.peak.x = arg;
      continue;
    }

    double residual = 0;
    for (std::size_t i = 0; i < xs.size(); ++i) {
      const double yhat = ybar + slope * (xs[i] - xbar);
      residual += (ys[i] - yhat) * (ys[i] - yhat);
    }
    residual = std::sqrt(residual / n);

    const double yhat_drop = -slope * (xs.back() - xs.front());
    const double peak_hat  = ybar + slope * (r.peak.x - xbar);
    const double to_floor  = peak_hat - r.floor;
    if (yhat_drop <= residual || to_floor <= 0) return false;

    x_end = ms{r.peak.x + to_floor / -slope};
    return true;
  }
}

void sustain(const Signal<>& window, const Factor& factor, double stretch, Root& r, ms x_end) {
  const double width = factor.release * (x_end - r.peak.x);
  const double limit = x_end + width;
  MeanRun      blk{0.0, 0, r.peak.x};
  MeanRun      run{0.0, 0, r.peak.x};
  bool         quiet = false;

  const std::ptrdiff_t d0 = window.x_axis().clamp_index(r.peak.x);
  for (auto it = window.begin() + d0; it < window.end(); ++it) {
    const auto [i, level] = *it;
    if (i >= limit) {
      r.sustain.x = ms{x_end - width};
      return;
    }
    blk.add(level);
    if (i - blk.x < stretch) continue;

    const db mean = db{blk.mean(), db::log};
    if (!quiet && settled_below(window, mean, r.floor, factor)) {
      quiet = true;
      run.reset(blk.x);
    }
    if (quiet) {
      run.add(mean);
      const double length = hold(i - r.onset.x, r.peak.y, r.floor, factor.scale, factor.decay);
      if (i - run.x >= length) {
        r.sustain.y = run.mean();
        if (settled_below(window, r.sustain.y, r.floor, factor)) {
          r.sustain.x = run.x;
          return;
        }
        quiet = false;
      }
    }
    blk.reset(i);
  }
  r.sustain.x = ms{window.x1()};
}
}

vec<Root> root(const Signal<>& spc, const Factor& factor, vec<ADSR>& adsr) {
  const double                     extent = spc.x1();
  const k::pt<std::size_t, double> crest  = algorithm::envelope_peak(spc);
  double                           tot    = 0;
  double                           pwr    = 0;
  std::size_t                      n      = 0;
  for (auto [x, level] : spc) {
    (void)x;
    tot += level;
    pwr += level[db::pow];
    ++n;
  }
  const double plain = tot / n - crest.y;
  const db     y_noise{crest.y + algorithm::noise_floor(spc, plain), db::log};

  Root r{};
  r.walk = spc.x0();
  k::pt<vec<ms>, vec<db>> rise_run;
  vec<Root>               extracted;
  while (r.walk < extent) {
    fractional_ascent(spc, factor, y_noise, r, rise_run);
    if (r.cross.x >= extent) break;

    const double stretch = rise_run.x.back() - rise_run.x.front();
    ascent(spc, factor, stretch, r);
    ms   x_end{0};
    bool keep = descent(spc, factor, stretch, r, x_end);
    if (keep) {
      absolute_attack(spc, factor, stretch, r);
      sustain(spc, factor, stretch, r, x_end);
      const double width = factor.release * (x_end - r.peak.x);
      keep               = r.sustain.x >= x_end - width && r.sustain.x <= x_end + width;
      x_end              = r.sustain.x;
    }
    if (keep) {
      const double least = hold(x_end - r.onset.x, r.peak.y, r.floor, factor.end, factor.decay);
      if (x_end - r.peak.x < least) x_end = ms{r.peak.x + least};
      if (x_end > extent) x_end = ms{extent};
      const Signal<> span = spc[r.onset.x, x_end];
      double           nrg  = 0;
      for (auto [x, level] : span) {
        (void)x;
        nrg += level[db::pow];
      }
      const double center = algorithm::temporal_centroid(span);

      const ADSR::Bound bound{
        .x0      = r.onset.x,
        .peak    = r.peak.x,
        .sustain = r.sustain.x,
        .x1      = x_end,
        .y1      = r.floor,
        .energy  = nrg / pwr,
        .center  = ms{center},
      };
      extracted.push_back(r);
      adsr.push_back(ADSR{bound, {}});
    }

    const ms next = keep ? x_end : rise_run.x.back();
    if (next > r.walk)
      r.walk = next;
    else
      r.walk = ms{r.walk + spc.x_axis().step()};
  }
  return extracted;
}
}
