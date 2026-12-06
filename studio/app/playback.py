from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import js # pyright: ignore[reportMissingImports]

from library import integer, real
from relay import level, pause, play, play_batch_pos, stop, voice
from waveform import bounds, height, millisecond

if TYPE_CHECKING: from main import Studio

@dataclass
class Seek:
    ms: float

class Playback:
    def __init__(self, studio: Studio) -> None:
        self.studio = studio
        self.heard = 0.0
        self.heard_at = 0.0
        self.paused_at: float | None = None
        self.instrument: str | None = None
        self.looping = False
        self.metering = False
        self.following = False
    async def sound(self, pos: float) -> None:
        studio = self.studio
        scene = studio.scene
        assert scene is not None
        offset = self.play_origin()
        if self.instrument == "synth":
            assert scene.atomization is not None
            studio.status(f"synthesizing ({studio.synth_shape})")
            await play_batch_pos(scene.atomization.id, studio.synth_shape, pos)
            studio.status("")
            return
        k = studio.component_idx()
        if k is not None and self.instrument == "voice":
            assert scene.atomization is not None
            await voice(scene.atomization.id, k, 0, pos)
            return
        if k is not None:
            assert studio.report is not None
            await play(integer(studio.report.part[k]["audio"]), offset, pos)
            return
        if scene.window is not None:
            roots = scene.roots
            assert roots is not None
            await play(integer(roots.row[scene.window][roots.name.index("audio")]), offset, pos)
            return
        await play(integer(studio.source_cell("audio")), offset, pos)
    async def solo(self) -> None:
        scene = self.studio.scene
        if scene is None or scene.component is None: return
        self.clear_playhead()
        await self.play_toggle()
    async def noise_voice(self) -> None:
        if self.studio.scene is None or self.studio.component_idx() is None: return
        self.clear_playhead()
        self.instrument = "voice"
        await self.play_toggle()
    async def synth(self) -> None:
        studio = self.studio
        scene = studio.scene
        if scene is None or scene.atomization is None or studio.reconstruct_data is None or not studio.reconstruct_data.ready:
            return
        self.clear_playhead()
        self.instrument = "synth"
        await self.play_toggle()
    def play_span(self) -> tuple[float, float]:
        studio = self.studio
        scene = studio.scene
        assert scene is not None
        if self.instrument == "synth":
            if scene.selection: return bounds(scene.selection)
            assert scene.window is not None and scene.roots is not None
            roots = scene.roots
            row = roots.row[scene.window]
            return roots.source_ms(row, roots.name.index("offset")), roots.source_ms(row, roots.name.index("adsr_x1"))
        k = studio.component_idx()
        if k is not None:
            assert studio.report is not None
            part = studio.report.part[k]
            return real(part["offset"]), real(part["adsr_x1"])
        if scene.window is not None:
            roots = scene.roots
            assert roots is not None
            row = roots.row[scene.window]
            return roots.source_ms(row, roots.name.index("offset")), roots.source_ms(row, roots.name.index("adsr_x1"))
        if scene.selection: return bounds(scene.selection)
        return scene.view.src_x0, scene.view.src_x1
    def play_origin(self) -> float:
        studio = self.studio
        scene = studio.scene
        assert scene is not None
        if self.instrument == "synth":
            assert scene.window is not None and scene.roots is not None
            return real(scene.roots.row[scene.window][scene.roots.name.index("offset")])
        k = studio.component_idx()
        if k is not None:
            assert studio.report is not None
            return real(studio.report.part[k]["offset"])
        if scene.window is None: return 0.0
        roots = scene.roots
        assert roots is not None
        return real(roots.row[scene.window][roots.name.index("offset")])
    def play_target(self) -> str:
        scene = self.studio.scene
        assert scene is not None
        if self.instrument == "synth":
            return f"synth ({self.studio.synth_shape})"
        if scene.atomization is not None and scene.component is not None:
            instrument = "" if self.instrument is None else f" {self.instrument}"
            return f"component {int(scene.atomization.index[scene.component])}{instrument}"
        if scene.window is not None: return f"window {scene.window + 1}"
        return "source"
    def transport(self) -> None:
        scene = self.studio.scene
        assert scene is not None
        playing = scene.playhead is not None and self.paused_at is None
        if scene.playhead is None: scene.play_from, scene.play_until = self.play_span()
        play_button = js.document.getElementById("play")
        play_button.textContent = "❚❚" if playing else "▶"
        position = scene.playhead if scene.playhead is not None else scene.play_from
        assert position is not None
        assert scene.play_until is not None
        clock = js.document.getElementById("clock")
        clock.replaceChildren()
        clock.append(millisecond(position))
        until = js.document.createElement("span")
        until.textContent = f" / {millisecond(scene.play_until)} ms"
        clock.append(until)
        selection = "none"
        if scene.selection:
            x0, x1 = bounds(scene.selection)
            selection = f"{millisecond(x0)} – {millisecond(x1)} ms"
        js.document.getElementById("target").textContent = f"{self.play_target()} · selection {selection}"
    async def play_toggle(self) -> None:
        studio = self.studio
        if studio.busy or studio.scene is None: return
        scene = studio.scene
        if scene.playhead is not None:
            await pause()
            self.pause_toggle()
            return
        x0, x1 = self.play_span()
        await self.sound(x0 - self.play_origin())
        self.heard = x0
        self.heard_at = js.performance.now()
        self.paused_at = None
        scene.play_from = x0
        scene.play_until = x1
        scene.playhead = x0
        studio.wave.on_frame = self.tick
        studio.redraw()
    def pause_toggle(self) -> None:
        if self.paused_at is None:
            self.paused_at = js.performance.now()
            self.quiet()
            self.studio.redraw()
            return
        self.heard_at = js.performance.now()
        self.paused_at = None
        self.studio.redraw()
    def tick(self) -> bool:
        studio = self.studio
        scene = studio.scene
        if scene is None or scene.playhead is None or scene.play_from is None or scene.play_until is None or self.paused_at is not None:
            return False
        if isinstance(studio.gesture, Seek):
            return True
        position = self.heard + js.performance.now() - self.heard_at
        if position >= scene.play_until and self.looping:
            self.heard = scene.play_from
            self.heard_at = js.performance.now()
            scene.playhead = scene.play_from
            studio.spawn(self.sound(scene.play_from - self.play_origin()))
            self.transport()
            return True
        if position >= scene.play_until:
            self.halt()
            return False
        scene.playhead = position
        if not self.metering: studio.spawn(self.meter())
        view = scene.view
        if self.following and not view.x0 <= position < view.x1:
            view.pan(position - view.x0)
            studio.redraw()
        studio.spectrum.request()
        studio.ticks.request()
        self.transport()
        return True
    async def meter(self) -> None:
        self.metering = True
        shown = await level()
        self.metering = False
        studio = self.studio
        scene = studio.scene
        playing = scene is not None and scene.playhead is not None and self.paused_at is None
        if not playing or not shown: return
        self.heard = shown["x"]
        self.heard_at = js.performance.now()
        floor = studio.wave.look.floor
        left = height(shown["level"][0], floor)
        right = height(shown["level"][-1], floor)
        style = js.document.getElementById("meter").style
        style.setProperty("--l", str(left))
        style.setProperty("--r", str(right))
    def quiet(self) -> None:
        style = js.document.getElementById("meter").style
        style.setProperty("--l", "0")
        style.setProperty("--r", "0")
    def halt(self, event: object = None) -> None:
        if self.studio.scene is None or self.studio.scene.playhead is None: return
        self.studio.spawn(stop())
        self.clear_playhead()
    def clear_playhead(self) -> None:
        studio = self.studio
        scene = studio.scene
        if scene is None: return
        scene.play_from = None
        scene.play_until = None
        scene.playhead = None
        self.paused_at = None
        self.instrument = None
        studio.wave.on_frame = None
        self.quiet()
        studio.redraw()
    def seek_ms(self, client_x: float) -> float:
        scene = self.studio.scene
        assert scene is not None and scene.play_from is not None and scene.play_until is not None
        ms = self.studio.ticks.ms_at(client_x)
        return min(max(ms, scene.play_from), scene.play_until)
    def seek(self, ms: float) -> None:
        studio = self.studio
        scene = studio.scene
        assert scene is not None and scene.play_from is not None and scene.play_until is not None
        now = js.performance.now()
        paused = self.paused_at is not None
        self.heard = ms
        self.heard_at = now
        if paused: self.paused_at = now
        scene.playhead = ms
        studio.spawn(self.restart(ms - self.play_origin(), paused))
        studio.redraw()
    async def restart(self, pos: float, paused: bool) -> None:
        await self.sound(pos)
        if paused: await pause()
