from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import js  # pyright: ignore[reportMissingImports]
import numpy as np
from pyodide.ffi import to_js  # pyright: ignore[reportMissingImports]

from component import Component, Record, hz, ms, record, section, signif, spectrum_shape
from library import Table, Value, real, reals
from plot import FLOOR_DB, Ink, Mark, bars, decibel, fit, marks, octaves, peaks, spark
from relay import read
from view import text_span
from waveform import Atomization, Stft, hz_text, hz_ticks

FILTER_COLUMNS = 128
ADSR_COLUMNS = 160
CURVE_POINTS = 400
STAGE_CURVE_POINTS = 120
SPARK_COLUMNS = 48
MAX_POLE_MARKS = 5
MAX_KNOT_DOTS = 80
DB_GRID_STEPS = (0.0, -20.0, -40.0, -60.0)
SIXTH_OCTAVE = 2.0 ** (1.0 / 6.0)


@dataclass
class Reconstruct:
    atom_id: int
    band: dict[int, list[Record]]
    flt: dict[tuple[int, int | None], Record]
    adsr: dict[tuple[int, int | None], Record]
    stage: dict[int, list[Record]] = field(default_factory=dict)

    @property
    def ready(self) -> bool:
        return bool(self.band or self.flt or self.adsr)

    def band_count(self) -> int:
        return sum(len(each) for each in self.band.values())


def opt_int(value: Value) -> int | None:
    if value is None:
        return None
    return int(real(value))


def latest_by_component(table: Table) -> list[Record]:
    newest: dict[int, Any] = {}
    parsed: list[Record] = []
    for row in table.row:
        each = record(table, row)
        parsed.append(each)
        k = int(real(each["component"]))
        stamp = each["time_pt"]
        held = newest.get(k)
        if held is None or (stamp is not None and stamp > held):
            newest[k] = stamp
    return [each for each in parsed if each["time_pt"] == newest[int(real(each["component"]))]]


async def fetch(atom_id: int) -> Reconstruct:
    band_rows = latest_by_component(await read("component_band", atom_id))
    flt_rows = latest_by_component(await read("component_filter", atom_id))
    adsr_rows = latest_by_component(await read("component_adsr", atom_id))

    band: dict[int, list[Record]] = {}
    for each in band_rows:
        k = int(real(each["component"]))
        band.setdefault(k, []).append(each)
    for items in band.values():
        items.sort(key=lambda r: real(r["band_center"]))

    flt: dict[tuple[int, int | None], Record] = {}
    for each in flt_rows:
        key = (int(real(each["component"])), opt_int(each["band_index"]))
        flt[key] = each

    adsr: dict[tuple[int, int | None], Record] = {}
    for each in adsr_rows:
        key = (int(real(each["component"])), opt_int(each["band_index"]))
        adsr[key] = each

    return Reconstruct(atom_id, band, flt, adsr)


async def fetch_stages(recon: Reconstruct, adsr_id: int) -> list[Record]:
    cached = recon.stage.get(adsr_id)
    if cached is not None:
        return cached
    table = await read("adsr_stage", adsr_id)
    rows = [record(table, row) for row in table.row]
    rows.sort(key=lambda r: int(real(r["index"])))
    recon.stage[adsr_id] = rows
    return rows


def bit_floor(n: int) -> int:
    return 1 << (n.bit_length() - 1) if n > 0 else 0


def octave_bin_hz(sample_n: int, sample_rho: float) -> tuple[np.ndarray, np.ndarray]:
    nmax = bit_floor(sample_n)
    if nmax < 4 or sample_rho <= 0.0:
        return np.empty(0), np.empty(0)
    nz = nmax // 2 + 1
    zmin = sample_rho / nmax
    zmax = nz * sample_rho / nmax
    dx = sample_n / sample_rho
    dz = zmax - zmin
    if dx <= 0.0 or dz <= 0.0:
        return np.empty(0), np.empty(0)
    nx = int(math.sqrt(dx / dz) * sample_rho)
    nmin = max(bit_floor(nx), 1)
    tiers: list[tuple[int, float, float]] = []
    z1 = zmax
    n = nmin
    while z1 > zmin:
        z0 = zmin if n == nmax else max(zmin, z1 / 2.0)
        w = bit_floor(int(sample_rho * math.sqrt(dx / (z1 - z0))))
        if w < 1:
            break
        k0 = math.ceil(z0 * w / sample_rho)
        k1 = math.ceil(z1 * w / sample_rho)
        rho = w / sample_rho
        pos = k0 / rho
        tiers.append((k1 - k0, rho, pos))
        z1 = z0
        n = min(2 * n, nmax)
    tiers.reverse()
    if not tiers:
        return np.empty(0), np.empty(0)
    freq = np.concatenate([pos + np.arange(count) / rho for count, rho, pos in tiers])
    width = np.concatenate([np.full(count, 1.0 / rho) for count, rho, _ in tiers])
    return freq, width


def root_factor(z: float, bw: float, sample_rho: float) -> tuple[float, float]:
    radius = math.exp(-math.pi * bw / sample_rho)
    if z == 0.0:
        return -radius, 0.0
    if math.isinf(z):
        return radius, 0.0
    angle = 2.0 * math.pi * z / sample_rho
    return -2.0 * radius * math.cos(angle), radius * radius


def root_order(z_list: list[float]) -> int:
    return sum(1 if z == 0.0 or math.isinf(z) else 2 for z in z_list)


def pole_zero_db(pole_z: list[float], pole_bw: list[float], zero_z: list[float],
                 zero_bw: list[float], freq_hz: np.ndarray, sample_rho: float) -> np.ndarray:
    delay = np.exp(-1j * 2.0 * math.pi * freq_hz / sample_rho)
    delay2 = delay * delay
    level = np.zeros_like(freq_hz, dtype=float)
    for z, bw in zip(zero_z, zero_bw):
        if math.isinf(bw):
            continue
        f0, f1 = root_factor(z, bw, sample_rho)
        mag2 = np.abs(1.0 + f0 * delay + f1 * delay2) ** 2
        level += 10.0 * np.log10(np.maximum(mag2, 1e-300))
    for z, bw in zip(pole_z, pole_bw):
        if math.isinf(bw):
            continue
        f0, f1 = root_factor(z, bw, sample_rho)
        mag2 = np.abs(1.0 + f0 * delay + f1 * delay2) ** 2
        level -= 10.0 * np.log10(np.maximum(mag2, 1e-300))
    return level


def cross_quad_curve(stages: list[Record], offset: float, x: np.ndarray) -> np.ndarray:
    if not stages:
        return np.full_like(x, np.nan, dtype=float)
    c0_x = np.array([real(s["stage_level_c0_x"]) + offset for s in stages], dtype=float)
    c_x = np.array([real(s["stage_level_c_x"]) + offset for s in stages], dtype=float)
    c1_x = np.array([real(s["stage_level_c1_x"]) + offset for s in stages], dtype=float)
    a0 = np.array([real(s["stage_level_qc0_a"]) for s in stages], dtype=float)
    b0 = np.array([real(s["stage_level_qc0_b"]) for s in stages], dtype=float)
    k0 = np.array([real(s["stage_level_qc0_c"]) for s in stages], dtype=float)
    a1 = np.array([real(s["stage_level_qc1_a"]) for s in stages], dtype=float)
    b1 = np.array([real(s["stage_level_qc1_b"]) for s in stages], dtype=float)
    k1 = np.array([real(s["stage_level_qc1_c"]) for s in stages], dtype=float)

    y = np.full_like(x, np.nan, dtype=float)
    inside = (x >= c0_x[0]) & (x <= c1_x[-1])
    if not np.any(inside):
        return y
    xi = x[inside]
    idx = np.clip(np.searchsorted(c1_x, xi, side="right"), 0, len(stages) - 1)
    left = xi <= c_x[idx]
    u0 = xi - c0_x[idx]
    u1 = xi - c_x[idx]
    yi = np.where(left, a0[idx] * u0 * u0 + b0[idx] * u0 + k0[idx],
                  a1[idx] * u1 * u1 + b1[idx] * u1 + k1[idx])
    y[inside] = yi
    return y


def eval_stage_halves(stage: Record, offset: float,
                      points: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    c0_x = real(stage["stage_level_c0_x"]) + offset
    c_x = real(stage["stage_level_c_x"]) + offset
    c1_x = real(stage["stage_level_c1_x"]) + offset
    a0, b0, k0 = (real(stage["stage_level_qc0_a"]), real(stage["stage_level_qc0_b"]),
                  real(stage["stage_level_qc0_c"]))
    a1, b1, k1 = (real(stage["stage_level_qc1_a"]), real(stage["stage_level_qc1_b"]),
                  real(stage["stage_level_qc1_c"]))
    x_left = np.linspace(c0_x, c_x, max(points // 2, 2))
    u0 = x_left - c0_x
    y_left = a0 * u0 * u0 + b0 * u0 + k0
    x_right = np.linspace(c_x, c1_x, max(points // 2, 2))
    u1 = x_right - c_x
    y_right = a1 * u1 * u1 + b1 * u1 + k1
    return x_left, y_left, x_right, y_right


def band_spectrum_shape(band_row: Record, z0: float, z1: float, count: int) -> np.ndarray:
    spec = np.asarray(reals(band_row["spectrum"]), dtype=float)
    if len(spec) == 0 or float(spec.max()) <= 0.0:
        return np.zeros(count)
    freq, width = octave_bin_hz(int(real(band_row["sample_n"])), real(band_row["sample_rho"]))
    n = min(len(spec), len(freq))
    if n == 0:
        return np.zeros(count)
    freq = freq[:n]
    width = width[:n]
    spec = spec[:n]
    octave = np.log2((freq + width / 2.0) / np.maximum(freq - width / 2.0, 1e-9))
    density = spec / np.maximum(octave, 1e-9)
    return decibel(octaves(freq, density, z0, z1, count), FLOOR_DB)


def activation_spark(values: list[float], count: int) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return np.zeros(count)
    binned = peaks(arr, min(count, len(arr)))
    top = float(binned.max())
    return np.clip((binned - (top + FLOOR_DB)) / -FLOOR_DB, 0.0, 1.0)


def log_fraction(value: float, z0: float, z1: float) -> float:
    return (math.log(max(value, z0)) - math.log(z0)) / (math.log(z1) - math.log(z0))


def freq_at_fraction(fraction: float, z0: float, z1: float) -> float:
    clamped = min(max(fraction, 0.0), 1.0)
    return math.exp(math.log(z0) + clamped * (math.log(z1) - math.log(z0)))


def stroke_curve(context: Any, px: np.ndarray, py: np.ndarray, color: str, width: float) -> None:
    parts: list[str] = []
    pen_down = False
    for x, y in zip(px, py):
        if math.isnan(float(y)):
            pen_down = False
            continue
        parts.append(f"{'L' if pen_down else 'M'}{x:.2f} {y:.2f}")
        pen_down = True
    if not parts:
        return
    context.strokeStyle = color
    context.lineWidth = width
    context.stroke(js.Path2D.new("".join(parts)))


def draw_db_grid(context: Any, top_db: float, floor_db: float, box: tuple[float, float, float, float],
                 palette: Ink, ratio: float) -> None:
    left, top, width, tall = box
    context.font = f"{9 * ratio}px {palette.font}"
    context.textBaseline = "bottom"
    for step in DB_GRID_STEPS:
        if step < floor_db:
            continue
        frac = 1.0 - (step / floor_db)
        y = top + (1.0 - frac) * tall
        context.fillStyle = palette.mark
        context.fillRect(left, round(y), width, ratio)
        context.fillStyle = palette.dim
        label = f"{top_db + step:+.0f} dB" if top_db != 0.0 else f"{step:.0f} dB"
        context.fillText(label, left + 4 * ratio, y - 2 * ratio)


def find_band_row(recon: Reconstruct, k: int, band_index: int | None) -> Record | None:
    if band_index is None:
        return None
    for each in recon.band.get(k, []):
        if int(real(each["band_index"])) == band_index:
            return each
    return None


def raw_activation_series(band_row: Record | None, report: Component, k: int,
                          atomization: Atomization, anchor_db: float) -> tuple[np.ndarray, np.ndarray]:
    if band_row is not None:
        act = np.asarray(reals(band_row["activation"]), dtype=float)
        if len(act) == 0:
            return np.empty(0), np.empty(0)
        qx_rho = real(band_row["qx_rho"])
        qx_pos = real(band_row["qx_pos"])
        return qx_pos + np.arange(len(act)) / qx_rho, act
    act = np.asarray(reals(report.part[k]["activation"]), dtype=float)
    if len(act) == 0:
        return np.empty(0), np.empty(0)
    raw_x = np.linspace(atomization.x0, atomization.x1, len(act))
    peak_h = max(float(act.max()), 1e-300)
    with np.errstate(divide="ignore"):
        rel_db = 10.0 * np.log10(np.maximum(act / peak_h, 1e-30))
    return raw_x, rel_db + anchor_db


def band_at_x(canvas: Any, recon: Reconstruct, k: int, stft: Stft, client_x: float) -> int | None:
    items = recon.band.get(k, [])
    if not items:
        return None
    box = canvas.getBoundingClientRect()
    if box.width <= 0:
        return None
    frac = (client_x - box.left) / box.width
    freq = freq_at_fraction(frac, stft.z0, stft.z1)
    best_idx: int | None = None
    best_dist = math.inf
    for each in items:
        center = real(each["band_center"])
        lo = center / SIXTH_OCTAVE
        hi = center * SIXTH_OCTAVE
        if lo <= freq <= hi:
            return int(real(each["band_index"]))
        dist = abs(math.log2(max(freq, 1e-9) / max(center, 1e-9)))
        if dist < best_dist:
            best_dist = dist
            best_idx = int(real(each["band_index"]))
    return best_idx if best_dist <= 0.35 else None


def stage_at_x(canvas: Any, stages: list[Record], offset: float, atomization: Atomization,
               client_x: float) -> int | None:
    if not stages:
        return None
    box = canvas.getBoundingClientRect()
    if box.width <= 0:
        return None
    frac = min(max((client_x - box.left) / box.width, 0.0), 1.0)
    x_ms = atomization.x0 + frac * (atomization.x1 - atomization.x0)
    best_i = 0
    best_dist = math.inf
    for i, each in enumerate(stages):
        x0 = real(each["stage_level_c0_x"]) + offset
        x1 = real(each["stage_level_c1_x"]) + offset
        if x0 <= x_ms <= x1:
            return i
        mid = 0.5 * (x0 + x1)
        dist = abs(x_ms - mid)
        if dist < best_dist:
            best_dist = dist
            best_i = i
    return best_i


def draw_band_map(canvas: Any, recon: Reconstruct, k: int, chosen_band: int | None,
                  report: Component, stft: Stft, palette: Ink) -> str:
    context, ratio = fit(canvas)
    pad_top = 18 * ratio
    pad_bottom = 16 * ratio
    box = (2 * ratio, pad_top, canvas.width - 4 * ratio, canvas.height - pad_top - pad_bottom)
    left, top, width, tall = box
    z0, z1 = stft.z0, stft.z1

    # Log-frequency grid & Hz ticks
    context.font = f"{9 * ratio}px {palette.font}"
    context.textBaseline = "bottom"
    for tick in hz_ticks(z0, z1):
        x = left + log_fraction(tick, z0, z1) * width
        context.fillStyle = palette.mark
        context.fillRect(round(x), top, ratio, tall)
        context.fillStyle = palette.dim
        context.fillText(hz_text(tick), x + 3 * ratio, canvas.height - 2 * ratio)

    items = recon.band.get(k, [])
    if not items:
        return f"{hz(z0)} – {hz(z1)} · 0 bands"

    powers = [real(each["band_power"]) for each in items]
    top_db = max(powers)
    draw_db_grid(context, top_db, FLOOR_DB, box, palette, ratio)

    # Subtle broadband W spectrum silhouette behind bands
    broad_shape = spectrum_shape(stft, reals(report.part[k]["spectrum"]), FILTER_COLUMNS)
    bx = left + (np.arange(FILTER_COLUMNS) + 0.5) / FILTER_COLUMNS * width
    by = top + (1.0 - broad_shape) * tall
    context.globalAlpha = 0.35
    stroke_curve(context, bx, by, palette.light, 1.0 * ratio)
    context.globalAlpha = 1.0

    gap = 1.5 * ratio
    context.font = f"{9 * ratio}px {palette.font}"
    for each in items:
        b_idx = int(real(each["band_index"]))
        center = real(each["band_center"])
        pwr = real(each["band_power"])
        share = real(each["energy"])
        selected = chosen_band == b_idx

        lo = max(z0, center / SIXTH_OCTAVE)
        hi = min(z1, center * SIXTH_OCTAVE)
        x0 = left + log_fraction(lo, z0, z1) * width
        x1 = left + log_fraction(hi, z0, z1) * width
        bw = max(2.0 * ratio, x1 - x0 - gap)
        x_bar = x0 + gap / 2.0

        frac = min(max((pwr - (top_db + FLOOR_DB)) / -FLOOR_DB, 0.02), 1.0)
        bar_h = frac * tall
        y_bar = top + tall - bar_h

        if selected:
            context.fillStyle = palette.amber
            context.globalAlpha = 0.12
            context.fillRect(x0, top, max(ratio, x1 - x0), tall)
            context.globalAlpha = 1.0

        context.fillStyle = (palette.amber if selected
                             else palette.soft if share >= 0.05
                             else palette.bar)
        context.fillRect(x_bar, y_bar, bw, bar_h)

        if selected:
            context.fillStyle = palette.bright
            context.fillRect(x_bar, y_bar, bw, 2.0 * ratio)
            context.fillStyle = palette.amber
            context.textBaseline = "top"
            label = f"b{b_idx} · {hz(center)} · {pwr:.1f} dB ({share * 100.0:.1f}%)"
            label_w = context.measureText(label).width
            lx = min(max(x_bar, left + 4 * ratio), left + width - label_w - 4 * ratio)
            context.fillText(label, lx, 3 * ratio)
        elif bw >= 26 * ratio and share >= 0.03:
            context.fillStyle = palette.dim
            context.textBaseline = "bottom"
            tag = hz_text(center)
            tag_w = context.measureText(tag).width
            if tag_w <= bw:
                context.fillText(tag, x_bar + (bw - tag_w) / 2.0, max(y_bar - 2 * ratio, top + 10 * ratio))

    lo_c = real(items[0]["band_center"])
    hi_c = real(items[-1]["band_center"])
    return f"{len(items)} bands · {hz(lo_c)} – {hz(hi_c)} · peak {top_db:.1f} dB"


def draw_filter(canvas: Any, recon: Reconstruct, k: int, band_index: int | None, report: Component,
                stft: Stft, sample_rho: float, palette: Ink) -> str:
    context, ratio = fit(canvas)
    pad_top = 16 * ratio
    pad_bottom = 14 * ratio
    box = (2 * ratio, pad_top, canvas.width - 4 * ratio, canvas.height - pad_top - pad_bottom)
    left, top, width, tall = box
    z0, z1 = stft.z0, stft.z1

    context.font = f"{9 * ratio}px {palette.font}"
    context.textBaseline = "bottom"
    for tick in hz_ticks(z0, z1):
        x = left + log_fraction(tick, z0, z1) * width
        context.fillStyle = palette.mark
        context.fillRect(round(x), top, ratio, tall)
        context.fillStyle = palette.dim
        context.fillText(hz_text(tick), x + 3 * ratio, canvas.height - 2 * ratio)

    band_row = find_band_row(recon, k, band_index)
    if band_row is not None:
        center = real(band_row["band_center"])
        edge_lo = max(z0, center / SIXTH_OCTAVE)
        edge_hi = min(z1, center * SIXTH_OCTAVE)
        x_lo = left + log_fraction(edge_lo, z0, z1) * width
        x_hi = left + log_fraction(edge_hi, z0, z1) * width
        context.fillStyle = palette.amber
        context.globalAlpha = 0.09
        context.fillRect(x_lo, top, max(ratio, x_hi - x_lo), tall)
        context.globalAlpha = 1.0

    draw_db_grid(context, 0.0, FLOOR_DB, box, palette, ratio)

    if band_row is not None:
        ref = band_spectrum_shape(band_row, z0, z1, FILTER_COLUMNS)
        rho = real(band_row["sample_rho"])
    else:
        ref = spectrum_shape(stft, reals(report.part[k]["spectrum"]), FILTER_COLUMNS)
        rho = sample_rho
    bars(context, ref, palette.bar, box, ratio)

    flt_row = recon.flt.get((k, band_index))
    if flt_row is None:
        return f"{hz(z0)} – {hz(z1)} · no filter"

    pole_z = reals(flt_row["pole_z"])
    pole_bw = reals(flt_row["pole_bw"])
    zero_z = reals(flt_row["zero_z"])
    zero_bw = reals(flt_row["zero_bw"])

    freq_grid = np.geomspace(z0, z1, CURVE_POINTS)
    resp_db = pole_zero_db(pole_z, pole_bw, zero_z, zero_bw, freq_grid, rho)
    top_db = float(np.nanmax(resp_db)) if len(resp_db) else 0.0
    rel = np.clip((resp_db - top_db - FLOOR_DB) / -FLOOR_DB, 0.0, 1.0)
    px = left + np.linspace(0.0, 1.0, CURVE_POINTS) * width
    py = top + (1.0 - rel) * tall
    stroke_curve(context, px, py, palette.amber, 1.75 * ratio)

    pole_pairs = [(z, bw) for z, bw in zip(pole_z, pole_bw) if z0 <= z <= z1 and not math.isinf(z)]
    pole_pairs.sort(key=lambda item: item[1])
    found_marks: list[Mark] = []
    if band_row is not None:
        center = real(band_row["band_center"])
        found_marks.append(Mark(log_fraction(center, z0, z1), hz(center), True))
    for z, _ in pole_pairs[:MAX_POLE_MARKS]:
        found_marks.append(Mark(log_fraction(z, z0, z1), hz(z), False))
    marks(context, found_marks, (left, 0.0, width, top + tall), palette, ratio)

    p_ord = root_order(pole_z)
    z_ord = root_order([z for z, bw in zip(zero_z, zero_bw) if not math.isinf(bw)])
    return f"p{p_ord} / z{z_ord} · {hz(z0)} – {hz(z1)}"


def draw_adsr(canvas: Any, recon: Reconstruct, k: int, band_index: int | None,
              stages: list[Record], stage_index: int | None, report: Component,
              atomization: Atomization, palette: Ink) -> str:
    context, ratio = fit(canvas)
    pad_top = 16 * ratio
    pad_bottom = 6 * ratio
    box = (2 * ratio, pad_top, canvas.width - 4 * ratio, canvas.height - pad_top - pad_bottom)
    left, top, width, tall = box
    t0, t1 = atomization.x0, atomization.x1
    span = max(t1 - t0, 1e-6)

    adsr_row = recon.adsr.get((k, band_index))
    band_row = find_band_row(recon, k, band_index)
    offset = real(adsr_row["offset"]) if adsr_row is not None else t0

    x_grid = np.linspace(t0, t1, CURVE_POINTS)
    curve_db = cross_quad_curve(stages, offset, x_grid) if stages else np.full(CURVE_POINTS, np.nan)
    curve_valid = curve_db[~np.isnan(curve_db)]
    anchor = float(curve_valid.max()) if len(curve_valid) else 0.0

    raw_x, raw_db = raw_activation_series(band_row, report, k, atomization, anchor)

    top_candidates: list[float] = []
    if len(curve_valid):
        top_candidates.append(float(curve_valid.max()))
    if len(raw_db):
        top_candidates.append(float(raw_db.max()))
    top_db = max(top_candidates, default=0.0)
    floor_db = FLOOR_DB

    draw_db_grid(context, top_db, floor_db, box, palette, ratio)

    if len(raw_db):
        col_idx = np.floor((raw_x - t0) / span * ADSR_COLUMNS).astype(int)
        in_range = (col_idx >= 0) & (col_idx < ADSR_COLUMNS)
        binned = np.full(ADSR_COLUMNS, top_db + floor_db, dtype=float)
        if np.any(in_range):
            np.maximum.at(binned, col_idx[in_range], raw_db[in_range])
        bar_h = np.clip((binned - (top_db + floor_db)) / -floor_db, 0.0, 1.0)
        bars(context, bar_h, palette.bar, box, ratio)

    # Highlight selected stage span on the main ADSR contour
    if stage_index is not None and 0 <= stage_index < len(stages):
        sel = stages[stage_index]
        sx0 = real(sel["stage_level_c0_x"]) + offset
        sx1 = real(sel["stage_level_c1_x"]) + offset
        px0 = left + (sx0 - t0) / span * width
        px1 = left + (sx1 - t0) / span * width
        context.fillStyle = palette.amber
        context.globalAlpha = 0.16
        context.fillRect(px0, top, max(2.0 * ratio, px1 - px0), tall)
        context.globalAlpha = 1.0
        context.fillStyle = palette.amber
        context.fillRect(round(px0), top, ratio, tall)
        context.fillRect(round(px1), top, ratio, tall)

    if len(curve_valid):
        rel = np.clip((curve_db - (top_db + floor_db)) / -floor_db, 0.0, 1.0)
        px = left + (x_grid - t0) / span * width
        py = top + (1.0 - rel) * tall
        py = np.where(np.isnan(curve_db), np.nan, py)
        stroke_curve(context, px, py, palette.amber, 1.75 * ratio)

        if len(stages) <= MAX_KNOT_DOTS:
            dot = 2.5 * ratio
            context.fillStyle = palette.bright
            knots = [(real(s["stage_level_c0_x"]) + offset, real(s["stage_level_c0_y"]))
                     for s in stages]
            knots.append((real(stages[-1]["stage_level_c1_x"]) + offset,
                          real(stages[-1]["stage_level_c1_y"])))
            for kx, ky in knots:
                if not (t0 <= kx <= t1):
                    continue
                k_rel = min(max((ky - (top_db + floor_db)) / -floor_db, 0.0), 1.0)
                dx = left + (kx - t0) / span * width
                dy = top + (1.0 - k_rel) * tall
                context.fillRect(dx - dot / 2.0, dy - dot / 2.0, dot, dot)

    # Re-stroke selected stage in bright ink for crisp visibility
    if stage_index is not None and 0 <= stage_index < len(stages):
        sel = stages[stage_index]
        xl, yl, xr, yr = eval_stage_halves(sel, offset, 48)
        sx = np.concatenate([xl, xr])
        sy = np.concatenate([yl, yr])
        s_rel = np.clip((sy - (top_db + floor_db)) / -floor_db, 0.0, 1.0)
        stroke_curve(context, left + (sx - t0) / span * width, top + (1.0 - s_rel) * tall,
                     palette.bright, 2.5 * ratio)

    if adsr_row is not None:
        bound_marks = [
            ("on", real(adsr_row["bound_x0"]) + offset, False),
            ("pk", real(adsr_row["bound_peak"]) + offset, True),
            ("st", real(adsr_row["bound_sustain"]) + offset, False),
            ("end", real(adsr_row["bound_x1"]) + offset, False),
        ]
        found = [Mark((t - t0) / span, label, strong) for label, t, strong in bound_marks]
        marks(context, found, (left, 0.0, width, top + tall), palette, ratio)
        return f"{len(stages)} stages · {t0:.0f} – {t1:.0f} ms"
    return f"{t0:.0f} – {t1:.0f} ms · no adsr"


def draw_stage_plot(canvas: Any, recon: Reconstruct, k: int, band_index: int | None,
                    stages: list[Record], stage_index: int | None, offset: float,
                    report: Component, atomization: Atomization, palette: Ink) -> str:
    context, ratio = fit(canvas)
    if not stages or stage_index is None or not (0 <= stage_index < len(stages)):
        return "no stage selected"

    sel = stages[stage_index]
    c0_x = real(sel["stage_level_c0_x"]) + offset
    c_x = real(sel["stage_level_c_x"]) + offset
    c1_x = real(sel["stage_level_c1_x"]) + offset
    c0_y = real(sel["stage_level_c0_y"])
    c_y = real(sel["stage_level_c_y"])
    c1_y = real(sel["stage_level_c1_y"])
    c0_s = real(sel["stage_level_c0_slope"])
    c_s = real(sel["stage_level_c_slope"])
    c1_s = real(sel["stage_level_c1_slope"])

    dur = max(c1_x - c0_x, 0.1)
    pad = max(0.18 * dur, 1.0)
    vx0 = c0_x - pad
    vx1 = c1_x + pad
    vspan = max(vx1 - vx0, 1e-6)

    xl, yl, xr, yr = eval_stage_halves(sel, offset, STAGE_CURVE_POINTS)
    ctx_x = np.linspace(vx0, vx1, STAGE_CURVE_POINTS)
    ctx_y = cross_quad_curve(stages, offset, ctx_x)

    band_row = find_band_row(recon, k, band_index)
    anchor = max(c0_y, c_y, c1_y)
    raw_x, raw_db = raw_activation_series(band_row, report, k, atomization, anchor)
    raw_mask = (raw_x >= vx0) & (raw_x <= vx1) if len(raw_x) else np.zeros(0, dtype=bool)

    y_vals = [c0_y, c_y, c1_y, float(yl.min()), float(yl.max()), float(yr.min()), float(yr.max())]
    if len(raw_db) and np.any(raw_mask):
        y_vals += [float(raw_db[raw_mask].min()), float(raw_db[raw_mask].max())]
    y_hi = max(y_vals) + 2.5
    y_lo = min(y_vals) - 3.5
    if y_hi - y_lo < 6.0:
        mid = 0.5 * (y_hi + y_lo)
        y_hi = mid + 3.0
        y_lo = mid - 3.0
    y_span = y_hi - y_lo

    pad_top = 18 * ratio
    pad_bottom = 14 * ratio
    left = 2 * ratio
    top = pad_top
    width = canvas.width - 4 * ratio
    tall = canvas.height - pad_top - pad_bottom

    def to_px(x_val: float | np.ndarray) -> Any:
        return left + (x_val - vx0) / vspan * width

    def to_py(y_val: float | np.ndarray) -> Any:
        return top + (1.0 - (y_val - y_lo) / y_span) * tall

    # Shaded stage region [c0_x, c1_x]
    context.fillStyle = palette.amber
    context.globalAlpha = 0.06
    context.fillRect(to_px(c0_x), top, max(ratio, to_px(c1_x) - to_px(c0_x)), tall)
    context.globalAlpha = 1.0

    # Horizontal dB guide lines
    context.font = f"{9 * ratio}px {palette.font}"
    context.textBaseline = "bottom"
    for frac in (0.25, 0.5, 0.75):
        gy = y_lo + frac * y_span
        py = to_py(gy)
        context.fillStyle = palette.mark
        context.fillRect(left, round(py), width, ratio)
        context.fillStyle = palette.dim
        context.fillText(f"{gy:.1f} dB", left + 4 * ratio, py - 2 * ratio)

    # Raw activation points/bars inside window
    if len(raw_db) and np.any(raw_mask):
        rx = raw_x[raw_mask]
        ry = raw_db[raw_mask]
        bar_w = max(2.0 * ratio, min(8.0 * ratio, width / max(len(rx), 1) * 0.65))
        context.fillStyle = palette.bar
        for x_pt, y_pt in zip(rx, ry):
            px_pt = to_px(float(x_pt))
            py_pt = to_py(float(y_pt))
            context.fillRect(px_pt - bar_w / 2.0, py_pt, bar_w, max(ratio, top + tall - py_pt))

    # Adjacent context curve
    stroke_curve(context, to_px(ctx_x), to_py(ctx_y), palette.dim, 1.25 * ratio)

    # Tangent lines at c0, c, c1
    context.setLineDash(js.Array.new(3 * ratio, 3 * ratio))
    context.strokeStyle = palette.mid
    context.lineWidth = ratio
    tan_dx = 0.16 * dur
    for kx, ky, ks in ((c0_x, c0_y, c0_s), (c_x, c_y, c_s), (c1_x, c1_y, c1_s)):
        context.beginPath()
        context.moveTo(to_px(kx - tan_dx), to_py(ky - ks * tan_dx))
        context.lineTo(to_px(kx + tan_dx), to_py(ky + ks * tan_dx))
        context.stroke()
    context.setLineDash(js.Array.new())

    # Left half qc0 (amber) and right half qc1 (bright)
    stroke_curve(context, to_px(xl), to_py(yl), palette.amber, 2.25 * ratio)
    stroke_curve(context, to_px(xr), to_py(yr), palette.bright, 2.25 * ratio)

    # Vertical cross-point divider and knot dots
    knot_marks = [
        Mark((c0_x - vx0) / vspan, f"c0 {c0_y:.1f}", False),
        Mark((c_x - vx0) / vspan, f"c {c_y:.1f}", True),
        Mark((c1_x - vx0) / vspan, f"c1 {c1_y:.1f}", False),
    ]
    marks(context, knot_marks, (left, 0.0, width, top + tall), palette, ratio)

    dot = 5.0 * ratio
    for kx, ky, col in ((c0_x, c0_y, palette.amber), (c_x, c_y, palette.bright), (c1_x, c1_y, palette.bright)):
        context.fillStyle = col
        context.fillRect(to_px(kx) - dot / 2.0, to_py(ky) - dot / 2.0, dot, dot)

    return f"#{stage_index + 1} · {c0_x:.1f} – {c1_x:.1f} ms (Δ{dur:.1f} ms)"


def root_label(z: float, bw: float) -> str:
    place = "nyquist" if math.isinf(z) else "DC" if z == 0.0 else hz(z)
    return f"{place} / {signif(bw * 1000.0)} Hz"


def filter_pairs(flt_row: Record | None, band_row: Record | None) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    if band_row is not None:
        center = real(band_row["band_center"])
        pairs.append(("center", hz(center)))
        pairs.append(("passband", f"{hz(center / SIXTH_OCTAVE)} – {hz(center * SIXTH_OCTAVE)}"))
        pairs.append(("power", f"{real(band_row['band_power']):.1f} dB"))
        pairs.append(("energy share", f"{real(band_row['energy']) * 100.0:.1f} %"))
    if flt_row is None:
        pairs.append(("filter", "none"))
        return pairs
    pole_z = reals(flt_row["pole_z"])
    pole_bw = reals(flt_row["pole_bw"])
    zero_z = reals(flt_row["zero_z"])
    zero_bw = reals(flt_row["zero_bw"])
    active_zero = [(z, bw) for z, bw in zip(zero_z, zero_bw) if not math.isinf(bw)]
    pairs.append(("pole order", f"{root_order(pole_z)} ({len(pole_z)} roots)"))
    pairs.append(("zero order", f"{root_order([z for z, _ in active_zero])} ({len(active_zero)} roots)"))
    sharpest = sorted(zip(pole_z, pole_bw), key=lambda item: item[1])[:5]
    for idx, (z, bw) in enumerate(sharpest, start=1):
        pairs.append((f"pole {idx}", root_label(z, bw)))
    return pairs


def adsr_pairs(adsr_row: Record | None, stages: list[Record]) -> list[tuple[str, str]]:
    if adsr_row is None:
        return [("adsr", "none")]
    offset = real(adsr_row["offset"])
    return [
        ("stages", str(len(stages))),
        ("variance", signif(real(adsr_row["variance"]))),
        ("onset", ms(real(adsr_row["bound_x0"]) + offset)),
        ("peak", ms(real(adsr_row["bound_peak"]) + offset)),
        ("sustain", ms(real(adsr_row["bound_sustain"]) + offset)),
        ("end", ms(real(adsr_row["bound_x1"]) + offset)),
        ("end level", f"{real(adsr_row['bound_y1']):.1f} dB"),
        ("center", ms(real(adsr_row["bound_center"]) + offset)),
        ("energy", f"{real(adsr_row['bound_energy']) * 100.0:.1f} %"),
    ]


def render_stage_facts(container: Any, stages: list[Record], stage_index: int | None,
                       offset: float) -> None:
    if not stages or stage_index is None or not (0 <= stage_index < len(stages)):
        container.replaceChildren()
        return
    s = stages[stage_index]
    c0_x = real(s["stage_level_c0_x"]) + offset
    c_x = real(s["stage_level_c_x"]) + offset
    c1_x = real(s["stage_level_c1_x"]) + offset
    c0_y = real(s["stage_level_c0_y"])
    c_y = real(s["stage_level_c_y"])
    c1_y = real(s["stage_level_c1_y"])
    c0_s = real(s["stage_level_c0_slope"])
    c_s = real(s["stage_level_c_slope"])
    c1_s = real(s["stage_level_c1_slope"])

    knots = [
        ("stage", f"#{stage_index + 1} / {len(stages)}"),
        ("duration", f"{c1_x - c0_x:.2f} ms"),
        ("Δ level", f"{c1_y - c0_y:+.2f} dB"),
        ("c0 start", f"{c0_x:.1f} ms · {c0_y:.1f} dB"),
        ("c0 slope", f"{c0_s:+.4g} dB/ms"),
        ("c cross", f"{c_x:.1f} ms · {c_y:.1f} dB"),
        ("c slope", f"{c_s:+.4g} dB/ms"),
        ("c1 end", f"{c1_x:.1f} ms · {c1_y:.1f} dB"),
        ("c1 slope", f"{c1_s:+.4g} dB/ms"),
    ]
    quads = [
        ("qc0 span", f"{c_x - c0_x:.2f} ms"),
        ("qc0 a (u²)", f"{real(s['stage_level_qc0_a']):+.4g}"),
        ("qc0 b (u)", f"{real(s['stage_level_qc0_b']):+.4g}"),
        ("qc0 c", f"{real(s['stage_level_qc0_c']):+.2f} dB"),
        ("qc1 span", f"{c1_x - c_x:.2f} ms"),
        ("qc1 a (u²)", f"{real(s['stage_level_qc1_a']):+.4g}"),
        ("qc1 b (u)", f"{real(s['stage_level_qc1_b']):+.4g}"),
        ("qc1 c", f"{real(s['stage_level_qc1_c']):+.2f} dB"),
    ]
    if s.get("stage_pitch_c0_y") is not None:
        quads.append(("pitch", f"{hz(real(s['stage_pitch_c0_y']))} → {hz(real(s['stage_pitch_c1_y']))}"))

    container.replaceChildren(
        section("knots", "c0 · c · c1", knots),
        section("quadratics", "qc0 · qc1", quads),
    )


def render_stage_table(container: Any, adsr_id: int | None, stages: list[Record],
                       stage_index: int | None, offset: float) -> None:
    key = "" if adsr_id is None else f"{adsr_id}:{len(stages)}"
    if container.getAttribute("data-adsr-key") == key and key != "":
        prev = container.querySelector(".stage-grid.active")
        if prev is not None:
            prev.classList.remove("active")
        if stage_index is not None:
            row = container.querySelector(f'[data-stage="{stage_index}"]')
            if row is not None:
                row.classList.add("active")
                row.scrollIntoView(to_js({"block": "nearest"}, dict_converter=js.Object.fromEntries))
        return

    container.setAttribute("data-adsr-key", key)
    container.replaceChildren()
    if not stages:
        return

    head = js.document.createElement("div")
    head.className = "stage-grid heading"
    for name in ("#", "x0 ms", "xc ms", "x1 ms", "Δt ms", "y0 dB", "yc dB", "y1 dB", "Δy dB",
                 "qc0 (a, b)", "qc1 (a, b)"):
        head.append(text_span(name))
    container.append(head)

    fragment = js.document.createDocumentFragment()
    for i, s in enumerate(stages):
        c0_x = real(s["stage_level_c0_x"]) + offset
        c_x = real(s["stage_level_c_x"]) + offset
        c1_x = real(s["stage_level_c1_x"]) + offset
        c0_y = real(s["stage_level_c0_y"])
        c_y = real(s["stage_level_c_y"])
        c1_y = real(s["stage_level_c1_y"])
        row = js.document.createElement("button")
        row.type = "button"
        row.className = "row stage-grid active" if i == stage_index else "row stage-grid"
        row.dataset.stage = str(i)
        row.append(
            text_span(f"#{i + 1}", "k"),
            text_span(f"{c0_x:.1f}"),
            text_span(f"{c_x:.1f}"),
            text_span(f"{c1_x:.1f}"),
            text_span(f"{c1_x - c0_x:.1f}"),
            text_span(f"{c0_y:.1f}"),
            text_span(f"{c_y:.1f}"),
            text_span(f"{c1_y:.1f}"),
            text_span(f"{c1_y - c0_y:+.1f}"),
            text_span(f"{real(s['stage_level_qc0_a']):+.2e}, {real(s['stage_level_qc0_b']):+.2g}"),
            text_span(f"{real(s['stage_level_qc1_a']):+.2e}, {real(s['stage_level_qc1_b']):+.2g}"),
        )
        fragment.append(row)
    container.append(fragment)


def render_components(container: Any, recon: Reconstruct, report: Component,
                      chosen_k: int | None) -> None:
    container.replaceChildren()
    for k in report.order:
        count = len(recon.band.get(k, []))
        peak_x = report.part[k]["spectral_peak_x"]
        peak_str = hz(real(peak_x)) if peak_x is not None else ""
        button = js.document.createElement("button")
        button.type = "button"
        button.className = "chip active" if k == chosen_k else "chip"
        button.dataset.component = str(k)
        button.append(f"k{k} ")
        button.append(text_span(f"{peak_str} · {count}b" if peak_str else f"{count}b"))
        container.append(button)


def share_cell(share: float) -> Any:
    holder = js.document.createElement("span")
    holder.className = "share-cell"
    bar = js.document.createElement("span")
    bar.className = "share-bar"
    fill = js.document.createElement("span")
    fill.style.width = f"{min(max(share * 100.0, 0.0), 100.0):.1f}%"
    bar.append(fill)
    holder.append(bar, text_span(f"{share * 100.0:.1f}%"))
    return holder


def render_bands(container: Any, recon: Reconstruct, report: Component, k: int,
                 chosen_band: int | None, palette: Ink) -> None:
    container.replaceChildren()
    head = js.document.createElement("div")
    head.className = "recon-band-grid heading"
    for name in ("band", "center", "passband", "power", "share", "poles", "span", "envelope"):
        head.append(text_span(name))
    container.append(head)

    broad_active = chosen_band is None
    broad_flt = recon.flt.get((k, None))
    broad_adsr = recon.adsr.get((k, None))
    broad_poles = str(root_order(reals(broad_flt["pole_z"]))) if broad_flt else "-"
    broad_span = (f"{real(broad_adsr['bound_x1']) - real(broad_adsr['bound_x0']):.0f} ms"
                  if broad_adsr else "-")
    broad_row = js.document.createElement("button")
    broad_row.type = "button"
    broad_row.className = "row recon-band-grid active" if broad_active else "row recon-band-grid"
    broad_row.dataset.band = "broadband"
    broad_color = palette.amber if broad_active else palette.bar
    broad_act = reals(report.part[k]["activation"])
    broad_peak = max(broad_act, default=1.0)
    broad_norm = peaks(np.asarray(broad_act, dtype=float) / max(broad_peak, 1e-300), SPARK_COLUMNS)
    broad_row.append(
        text_span("all", "k"),
        text_span("broadband"),
        text_span("full spectrum"),
        text_span("-"),
        share_cell(1.0),
        text_span(broad_poles),
        text_span(broad_span),
        spark(broad_norm, broad_color),
    )
    container.append(broad_row)

    for each in recon.band.get(k, []):
        b_idx = int(real(each["band_index"]))
        center = real(each["band_center"])
        active = chosen_band == b_idx
        flt_row = recon.flt.get((k, b_idx))
        adsr_row = recon.adsr.get((k, b_idx))
        p_ord = str(root_order(reals(flt_row["pole_z"]))) if flt_row else "-"
        span_text = (f"{real(adsr_row['bound_x1']) - real(adsr_row['bound_x0']):.0f} ms"
                     if adsr_row else "-")
        row = js.document.createElement("button")
        row.type = "button"
        row.className = "row recon-band-grid active" if active else "row recon-band-grid"
        row.dataset.band = str(b_idx)
        color = palette.amber if active else palette.bar
        row.append(
            text_span(f"b{b_idx}", "k"),
            text_span(hz(center)),
            text_span(f"{hz(center / SIXTH_OCTAVE)} – {hz(center * SIXTH_OCTAVE)}"),
            text_span(f"{real(each['band_power']):.1f} dB"),
            share_cell(real(each["energy"])),
            text_span(p_ord),
            text_span(span_text),
            spark(activation_spark(reals(each["activation"]), SPARK_COLUMNS), color),
        )
        container.append(row)


def clear() -> None:
    js.document.getElementById("recon-key").textContent = ""
    js.document.getElementById("recon-empty").hidden = True
    js.document.getElementById("recon-body").hidden = True
    js.document.getElementById("recon-components").replaceChildren()
    js.document.getElementById("recon-bands").replaceChildren()
    js.document.getElementById("recon-bands-meta").textContent = ""
    js.document.getElementById("recon-band-map-range").textContent = ""
    js.document.getElementById("recon-detail-title").textContent = ""
    js.document.getElementById("recon-detail-sub").textContent = ""
    js.document.getElementById("recon-filter-range").textContent = ""
    js.document.getElementById("recon-adsr-range").textContent = ""
    js.document.getElementById("recon-sections").replaceChildren()
    js.document.getElementById("recon-stage-count").textContent = ""
    js.document.getElementById("recon-stage-index").textContent = "– / –"
    js.document.getElementById("recon-stage-span").textContent = ""
    js.document.getElementById("recon-stage-plot-range").textContent = ""
    js.document.getElementById("recon-stage-facts").replaceChildren()
    stage_tbl = js.document.getElementById("recon-stage-table")
    stage_tbl.setAttribute("data-adsr-key", "")
    stage_tbl.replaceChildren()
    for cid in ("recon-band-map", "recon-filter", "recon-adsr", "recon-stage-plot"):
        fit(js.document.getElementById(cid))


def render(recon: Reconstruct | None, report: Component | None, atomization: Atomization | None,
           stft: Stft | None, sample_rho: float, k: int | None, band_index: int | None,
           stage_index: int | None, palette: Ink) -> None:
    if atomization is None or report is None or stft is None:
        clear()
        return

    empty = js.document.getElementById("recon-empty")
    body = js.document.getElementById("recon-body")
    key = js.document.getElementById("recon-key")
    if recon is None or not recon.ready:
        key.textContent = f"#{atomization.id} · not reconstructed"
        empty.hidden = False
        body.hidden = True
        for cid in ("recon-band-map", "recon-filter", "recon-adsr", "recon-stage-plot"):
            fit(js.document.getElementById(cid))
        return

    empty.hidden = True
    body.hidden = False
    key.textContent = (
        f"#{atomization.id} · {len(report.order)} comp · {recon.band_count()} bands"
        f" · {len(recon.flt)} filters · {len(recon.adsr)} adsrs"
    )

    if k is None and report.order:
        k = report.order[0]
    render_components(js.document.getElementById("recon-components"), recon, report, k)
    if k is None:
        return

    bands_k = recon.band.get(k, [])
    js.document.getElementById("recon-bands-meta").textContent = f"k{k} · {len(bands_k)} bands"
    js.document.getElementById("recon-broadband").classList.toggle("active", band_index is None)
    map_range = draw_band_map(js.document.getElementById("recon-band-map"), recon, k, band_index,
                              report, stft, palette)
    js.document.getElementById("recon-band-map-range").textContent = map_range
    render_bands(js.document.getElementById("recon-bands"), recon, report, k, band_index, palette)

    band_row = find_band_row(recon, k, band_index)
    flt_row = recon.flt.get((k, band_index))
    adsr_row = recon.adsr.get((k, band_index))
    adsr_id = int(real(adsr_row["id"])) if adsr_row is not None else None
    offset = real(adsr_row["offset"]) if adsr_row is not None else atomization.x0
    stages = recon.stage.get(adsr_id, []) if adsr_id is not None else []

    active_stage = (min(max(stage_index, 0), len(stages) - 1)
                    if stages and stage_index is not None
                    else (0 if stages else None))

    title = js.document.getElementById("recon-detail-title")
    sub = js.document.getElementById("recon-detail-sub")
    if band_row is not None:
        title.textContent = f"k{k} · b{band_index} · {hz(real(band_row['band_center']))}"
        sub.textContent = f"{real(band_row['band_power']):.1f} dB · {real(band_row['energy']) * 100.0:.1f}% share"
    else:
        title.textContent = f"k{k} · broadband"
        sub.textContent = f"{len(bands_k)} third-octave bands"

    flt_range = draw_filter(js.document.getElementById("recon-filter"), recon, k, band_index,
                            report, stft, sample_rho, palette)
    js.document.getElementById("recon-filter-range").textContent = flt_range

    adsr_range = draw_adsr(js.document.getElementById("recon-adsr"), recon, k, band_index, stages,
                           active_stage, report, atomization, palette)
    js.document.getElementById("recon-adsr-range").textContent = adsr_range

    js.document.getElementById("recon-sections").replaceChildren(
        section("filter", "pole-zero", filter_pairs(flt_row, band_row)),
        section("adsr", "contour", adsr_pairs(adsr_row, stages)),
    )

    # ADSR Stages Explorer
    js.document.getElementById("recon-stage-count").textContent = (
        f"{len(stages)} stages in db" if stages else "loading…" if adsr_id is not None else "none"
    )
    js.document.getElementById("prev-stage").disabled = not stages
    js.document.getElementById("next-stage").disabled = not stages
    js.document.getElementById("recon-stage-index").textContent = (
        f"{active_stage + 1} / {len(stages)}" if active_stage is not None else "– / –"
    )
    if active_stage is not None:
        sel = stages[active_stage]
        sx0 = real(sel["stage_level_c0_x"]) + offset
        sx1 = real(sel["stage_level_c1_x"]) + offset
        js.document.getElementById("recon-stage-span").textContent = (
            f"{sx0:.1f} – {sx1:.1f} ms · Δ{sx1 - sx0:.2f} ms"
        )
    else:
        js.document.getElementById("recon-stage-span").textContent = ""

    stage_range = draw_stage_plot(js.document.getElementById("recon-stage-plot"), recon, k,
                                  band_index, stages, active_stage, offset, report, atomization,
                                  palette)
    js.document.getElementById("recon-stage-plot-range").textContent = stage_range
    render_stage_facts(js.document.getElementById("recon-stage-facts"), stages, active_stage, offset)
    render_stage_table(js.document.getElementById("recon-stage-table"), adsr_id, stages,
                       active_stage, offset)
