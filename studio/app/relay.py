from __future__ import annotations
import json
import js # pyright: ignore[reportMissingImports]
from pyodide.http import pyfetch # pyright: ignore[reportMissingImports]
from library import Setting, Table

Argument = str | int | float
async def post(path: str, body: object) -> bytes:
    response = await pyfetch(path, method="POST", body=json.dumps(body))
    return await response.bytes()
async def cli(verb: str, *argument: Argument) -> bytes:
    return await post(f"/cli/{verb}", list(argument))
async def setting(table: str) -> dict[str, Setting]:
    raw = await post("/setting", {"table": table})
    found = {}
    for row in json.loads(raw): found[row["column"]] = Setting(row["code"], row["token"])
    return found
async def read(table: str, *parent: Argument) -> Table:
    raw = await cli("read_table", table, *parent)
    shown = await setting(table)
    return Table.parse(raw, shown)
async def clear_cache(failure: str, table: str, parent: int) -> None:
    if not js.window.confirm(f"{table} for {parent} failed:\n{failure}\n\nclear cache?"): raise RuntimeError(failure)
    await cli("clear_cache", table, parent)
async def waveform(source_id: int, x0: float, x1: float, width: int) -> bytes:
    decoded = await read("decoded", source_id)
    if not decoded.row: await cli("decode_source", source_id)
    return await cli("render_waveform", source_id, x0, x1, width)
async def read_roots(source_id: int) -> Table | None:
    extraction = await read("extraction", source_id)
    if not extraction.row: return None
    every = await read("root")
    newest = max(extraction.key_cells(row)[0] for row in extraction.row)
    key = every.name.index("extraction")
    return Table(every.column, [row for row in every.row if row[key] == newest], every.setting)
async def stft(extraction: int, index: int) -> bytes:
    response = await pyfetch("/cli/render_stft", method="POST", body=json.dumps([extraction, index]))
    if response.ok: return await response.bytes()
    failure = await response.string()
    await clear_cache(failure, "stft", extraction)
    return await stft(extraction, index)
async def play(audio: int, offset: float, pos: float) -> None:
    await post("/play/play_audio", [audio, offset, pos])
async def voice(atomization: int, component: int, mid_ch: int, pos: float) -> None:
    await post("/play/voice_component_set", [atomization, component, mid_ch, pos])
async def play_batch_pos(atomization: int, shape: str, pos: float) -> None:
    await post("/play/play_batch_pos", [atomization, shape, pos])
async def reconstruct(atomization: int, ard_id: int) -> None:
    await cli("reconstruct", atomization, ard_id)
async def render_component_batch(atomization: int, shape: str) -> bytes:
    return await cli("render_component_batch", atomization, shape)
async def render_component_list(atomization: int, width: int) -> bytes:
    return await cli("render_component_list", atomization, width)
async def mixer(master: int, channel: list[int], mono: bool) -> None:
    await post("/mixer", {"master": master, "channel": channel, "mono": mono})
async def level() -> dict:
    raw = await post("/level", {})
    return json.loads(raw)
async def pause() -> None:
    await post("/pause", {})
async def stop() -> None:
    await post("/stop", {})
