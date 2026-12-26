from __future__ import annotations
import csv
import io
import struct
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal, overload
import js # pyright: ignore[reportMissingImports]

if TYPE_CHECKING:
    from waveform import Scene

Value = int | float | bool | str | bytes | datetime | list[int] | list[float] | None

INTEGER = ("int4", "int8", "oid")
DATE = ("d", "m")
MS_PER_SECOND = 1000
NEIGHBOURS = 6

def integer(value: Value) -> int:
    if isinstance(value, int) and not isinstance(value, bool): return value
    raise TypeError(type(value).__name__)
def real(value: Value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)): raise TypeError(type(value).__name__)
    return float(value)
def reals(value: Value) -> list[float]:
    if not isinstance(value, list): raise TypeError(type(value).__name__)
    return [real(each) for each in value]
def line(texts: list[str], kind: str) -> Any:
    row = js.document.createElement("button" if kind != "heading" else "div")
    row.className = f"line {kind}"
    for text in texts:
        cell = js.document.createElement("span")
        cell.textContent = text
        row.append(cell)
    return row
def heading(table: Table) -> Any:
    names = []
    for i, column in enumerate(table.column):
        if table.shown(i, False): names.append(column.name)
    return line(names, "heading")
def entry(table: Table, index: int, second: bool, kind: str) -> Any:
    texts = []
    for i in range(len(table.column)):
        text = table.cell(index, i, False, second)
        if text is not None: texts.append(text)
    return line(texts, kind)
@dataclass
class Summary:
    windows: int
    atomized: int

def arrow(name: str, sort: tuple[str, int]) -> Any:
    button = js.document.createElement("button")
    button.type = "button"
    button.dataset.sort = name
    button.className = "sorted" if sort[0] == name else ""
    button.append(name + " ")
    mark = js.document.createElement("i")
    mark.textContent = ("▲" if sort[1] > 0 else "▼") if sort[0] == name else "↕"
    button.append(mark)
    return button
def visible_column(sources: Table, hidden: set[str]) -> list[int]:
    shown = []
    for i, column in enumerate(sources.column):
        if sources.shown(i, False) and column.name not in hidden: shown.append(i)
    return shown
def extraction_index(roots: Table, row: list[Value]) -> tuple[int, int]:
    return integer(row[roots.name.index("extraction")]), integer(row[roots.name.index("index")])
def source_order(sources: Table, summary: dict[int, Summary], query: str, sort: tuple[str, int],
                 windowed: bool, atomized: bool) -> list[int]:
    order = []
    for i, row in enumerate(sources.row):
        source_id = sources.key_cells(row)[0]
        counted = summary.get(source_id, Summary(0, 0))
        if windowed and counted.windows == 0: continue
        if atomized and counted.atomized == 0: continue
        if query and not any(query in str(value).lower() for value in row if isinstance(value, (int, str))): continue
        order.append(i)
    name, direction = sort
    def source_sort_value(i: int) -> tuple[int, Any]:
        source_id = sources.key_cells(sources.row[i])[0]
        if name == "windows": return (0, summary[source_id].windows)
        if name == "atomized": return (0, summary[source_id].atomized)
        cell = sources.row[i][sources.name.index(name)]
        if cell is None: return (1, 0)
        return (0, cell if isinstance(cell, (int, float)) else str(cell).lower())
    order.sort(key=source_sort_value, reverse=direction < 0)
    return order
def source_column_menu(sources: Table, hidden: set[str]) -> None:
    holder = js.document.getElementById("column-list")
    holder.replaceChildren()
    total = 0
    for i, column in enumerate(sources.column):
        if not sources.shown(i, False): continue
        total += 1
        button = js.document.createElement("button")
        button.type = "button"
        button.className = "menu-item"
        button.dataset.column = column.name
        button.classList.toggle("active", column.name not in hidden)
        name = js.document.createElement("span")
        name.textContent = column.name
        switch = js.document.createElement("span")
        switch.className = "switch"
        button.append(name, switch)
        holder.append(button)
    js.document.getElementById("column-count").textContent = f"{total - len(hidden)} of {total}"
def duration_text(ms: float, second: bool) -> str:
    return f"{ms / MS_PER_SECOND:.1f} s" if second else f"{ms:.0f} ms"
def source_neighbours(sources: Table, summary: dict[int, Summary], order: list[int],
                      source_index: int | None, source_id: int, scene: Scene | None, second: bool) -> None:
    position = order.index(source_index) if source_index in order else -1
    js.document.getElementById("current-source").textContent = str(source_id) if source_index is not None else "pick a recording"
    left = order[max(0, position - NEIGHBOURS):position] if position >= 0 else []
    right = order[position + 1:position + 1 + NEIGHBOURS] if position >= 0 else order[:2*NEIGHBOURS]
    for holder, part in ((js.document.getElementById("left-sources"), left), (js.document.getElementById("right-sources"), right)):
        holder.replaceChildren()
        for i in part:
            each_id = sources.key_cells(sources.row[i])[0]
            counted = summary[each_id]
            button = js.document.createElement("button")
            button.type = "button"
            mark = js.document.createElement("i")
            mark.className = "atomized" if counted.atomized else "windowed" if counted.windows else ""
            button.append(mark, str(each_id))
            button.dataset.source = str(i)
            holder.append(button)
    stats = js.document.getElementById("source-stats")
    stats.replaceChildren()
    if source_index is None: return
    counted = summary[source_id]
    pair = [("windows", str(counted.windows)), ("atomized", str(counted.atomized))]
    if scene is not None:
        ms = scene.view.src_x1 - scene.view.src_x0
        pair.append(("total", duration_text(ms, second)))
    if scene is not None and scene.window is not None and scene.roots is not None:
        ms = scene.roots.ms(scene.roots.row[scene.window])
        length = max(ms) - min(ms)
        pair.append((f"window {scene.window + 1}", duration_text(length, second)))
    for name, value in pair:
        each = js.document.createElement("span")
        label = js.document.createElement("span")
        label.className = "name"
        label.textContent = " " + name
        shown = js.document.createElement("span")
        shown.className = "value"
        shown.textContent = value
        each.append(shown, label)
        stats.append(each)
def table_name_select(select: Any, table: Table, include_id: bool) -> int:
    index = max(select.selectedIndex, 0)
    select.replaceChildren()
    name = table.name.index("name")
    column = table.column[name]
    setting = table.setting[name]
    for row in table.row:
        option = js.document.createElement("option")
        label = present(row[name], column, setting, False, False)
        option.textContent = f"{table.key_cells(row)[0]} {label}" if include_id else label
        select.append(option)
    select.selectedIndex = index
    return index
def browse(list_element: Any, sources: Table, summary: dict[int, Summary], order: list[int], active: int | None,
           roots: Table | None, chosen: int | None, second: bool, sort: tuple[str, int], hidden: set[str],
           editing: bool, checked: set[tuple[int, int]]) -> None:
    shown = visible_column(sources, hidden)
    table = js.document.createElement("div")
    table.className = "table"
    table.style.setProperty("--columns", str(len(shown) + 2))
    top = js.document.createElement("div")
    top.className = "line heading"
    for i in shown: top.append(arrow(sources.column[i].name, sort))
    top.append(arrow("windows", sort), arrow("atomized", sort))
    table.append(top)
    for i in order:
        source_id = sources.key_cells(sources.row[i])[0]
        counted = summary[source_id]
        texts = []
        for column in shown:
            text = sources.cell(i, column, False, second)
            texts.append("-" if text is None else text)
        texts += [str(counted.windows or "–"), str(counted.atomized or "–")]
        rec = line(texts, "rec")
        rec.dataset.source = str(i)
        rec.classList.toggle("chosen", i == active)
        table.append(rec)
        if i != active or roots is None or not roots.row: continue
        inner = js.document.createElement("div")
        inner.className = "windows"
        names = heading(roots)
        inner.style.setProperty("--columns", str(names.childElementCount))
        inner.append(names)
        rejected = roots.name.index("rejected")
        for j in range(len(roots.row)):
            window = entry(roots, j, second, "window")
            if editing:
                box = js.document.createElement("i")
                box.className = "check"
                window.firstChild.prepend(box)
            window.classList.toggle("checked", extraction_index(roots, roots.row[j]) in checked)
            window.classList.toggle("rejected", bool(roots.row[j][rejected]))
            window.dataset.source = str(i)
            window.dataset.window = str(j)
            window.classList.toggle("active", j == chosen)
            inner.append(window)
        table.append(inner)
    list_element.replaceChildren(table)
def source_csv(sources: Table, summary: dict[int, Summary], order: list[int], hidden: set[str], second: bool) -> str:
    shown = visible_column(sources, hidden)
    text = io.StringIO()
    writer = csv.writer(text)
    names = []
    for i in shown: names.append(sources.column[i].name)
    writer.writerow(names + ["windows", "atomized"])
    for i in order:
        counted = summary[sources.key_cells(sources.row[i])[0]]
        cells = []
        for column in shown:
            found = sources.cell(i, column, False, second)
            cells.append("" if found is None else found)
        writer.writerow(cells + [counted.windows, counted.atomized])
    return text.getvalue()

@dataclass
class Column:
    name: str
    type: str
    key: bool
    reference: bool
    unit: str

@dataclass
class Setting:
    code: list[float]
    token: str

HIDE = Setting([0], "")
PLAIN = Setting([1], "")
DETAIL = Setting([2], "")
OFFSET = Setting([0], "o")
OFFSET_PLAIN = Setting([1], "o")
OFFSET_DETAIL = Setting([2], "o")
STAMP = Setting([1.0, 1.0, 1.0, 1.0, 2.0], "ddmmH")

TABLE_DEFAULT: dict[str, Setting] = {"source": DETAIL}
TABLE_EXACT: dict[str, dict[str, Setting]] = {
    "source": { "id": PLAIN },
    "dna": { "id": HIDE, "name": HIDE },
    "window": { "extraction": DETAIL, "index": DETAIL, "revision": DETAIL, "floor": DETAIL, "peak_x": DETAIL, "audio": DETAIL, "rejected": HIDE, "root_thunder_walk": HIDE, "root_thunder_floor": HIDE, "root_thunder_peak_x": HIDE, "root_thunder_peak_y": HIDE, "adsr_y0": HIDE, "adsr_peak_y": HIDE, "adsr_x1": OFFSET_PLAIN, "adsr_y1": HIDE, "adsr_center": OFFSET_DETAIL },
    "atom": {"adsr_y0": HIDE,"adsr_peak_y": PLAIN,"adsr_y1": PLAIN },
}

TABLE_PREFIX: dict[str, tuple[tuple[str, Setting], ...]] = {
    "extraction": (("factor_", DETAIL),),
    "window": (("root_", DETAIL), ("adsr_", OFFSET)),
    "atom": (("adsr_", OFFSET_PLAIN),),
}

def table_setting(table: str, column: Column) -> Setting:
    if column.type == "timestamptz": return STAMP
    exact = TABLE_EXACT.get(table)
    if exact and column.name in exact: return exact[column.name]
    for prefix, fmt in TABLE_PREFIX.get(table, ()):
        if column.name.startswith(prefix): return fmt
    return TABLE_DEFAULT.get(table, PLAIN)

@dataclass
class Appearance:
    visible: bool
    toggle: bool
    round: int | None

def appearance(code: float) -> Appearance:
    whole = int(code)
    amount = round((code - whole) * 10)
    if whole == 0: return Appearance(False, False, None)
    if whole == 1: return Appearance(True, False, None)
    if whole == 2: return Appearance(False, True, None)
    return Appearance(True, False, amount)
def included(code: float, toggle: bool) -> bool:
    look = appearance(code)
    return look.visible or (toggle and look.toggle)
def shortest(value: float) -> str:
    if float(value).is_integer(): return str(int(value))
    return repr(float(value))
def significant(value: float) -> str:
    return shortest(float(f"{value:.5e}"))
def stamp(value: datetime, token: str) -> str:
    if token == "d": return f"{value.day:02}"
    if token == "m": return f"{value.month:02}"
    return f"{value.hour:02}"
def clock(value: datetime, setting: Setting, toggle: bool) -> str:
    text = ""
    previous = ""
    for code, token in zip(setting.code, setting.token):
        if not included(code, toggle) or token == previous: continue
        if previous: text += "." if previous in DATE and token in DATE else " "
        text += stamp(value, token)
        previous = token
    return text
def plain(value: Value) -> str:
    if isinstance(value, bool): return "true" if value else "false"
    if isinstance(value, str): return value
    if isinstance(value, bytes): return f"{len(value)} B"
    if isinstance(value, list):
        each = []
        for number in value: each.append(shortest(number))
        return ",".join(each)
    if isinstance(value, int): return str(value)
    if not isinstance(value, float): raise TypeError(type(value).__name__)
    return shortest(value)
def timed(column: Column, setting: Setting) -> bool:
    return column.unit == "ms" or setting.token == "t"
def number(value: float, column: Column, setting: Setting, second: bool) -> str:
    places = appearance(setting.code[0]).round
    if places is not None: return f"{value:.{places}f}"
    if timed(column, setting) and second: return f"{value / MS_PER_SECOND:.1f}"
    if timed(column, setting): return f"{value:.0f}"
    if column.unit == "db": return f"{value:.1f} dB"
    if column.type == "float8": return significant(value)
    return plain(value)
def present(value: Value, column: Column, setting: Setting, toggle: bool, second: bool) -> str:
    if value is None: return "-"
    if isinstance(value, datetime): return clock(value, setting, toggle)
    if isinstance(value, (bool, str, bytes, list)): return plain(value)
    return number(value, column, setting, second)

class Reader:
    def __init__(self, buffer: bytes) -> None:
        self.buffer = buffer
        self.at = 0
    @overload
    def unpack(self, form: Literal["<B", "<I", "<q"]) -> int: ...
    @overload
    def unpack(self, form: Literal["<d"]) -> float: ...
    def unpack(self, form: str) -> int | float:
        value = struct.unpack_from(form, self.buffer, self.at)[0]
        self.at += struct.calcsize(form)
        return value
    def   u8(self) -> int:   return self.unpack("<B")
    def  u32(self) -> int:   return self.unpack("<I")
    def  i64(self) -> int:   return self.unpack("<q")
    def  f64(self) -> float: return self.unpack("<d")
    def blob(self) -> bytes:
        size = self.u32()
        raw = self.buffer[self.at:self.at + size]
        self.at += size
        return bytes(raw)
    def text(self) -> str:
        return self.blob().decode()
    def value(self, sql_type: str) -> Value:
        if not self.u8(): return None
        if sql_type == "bool": return self.u8() == 1
        if sql_type == "text": return self.text()
        if sql_type == "bytea": return self.blob()
        if sql_type == "timestamptz": return datetime.fromtimestamp(self.i64() / 1e6)
        if sql_type.endswith("[]"):
            count = self.u32()
            each = []
            if sql_type == "text[]":
                for _ in range(count): each.append(self.text())
                return each
            integer = sql_type[:-2] in INTEGER
            for _ in range(count): each.append(self.i64() if integer else self.f64())
            return each
        if sql_type in INTEGER: return self.i64()
        return self.f64()
    def column(self) -> Column:
        name = self.text()
        sql_type = self.text()
        key = self.u8() == 1
        reference = self.u8() == 1
        unit = self.text()
        return Column(name, sql_type, key, reference, unit)

class Table:
    def __init__(self, column: list[Column], row: list[list[Value]], setting: list[Setting]) -> None:
        self.column = column
        self.row = row
        self.setting = setting
        self.name = []
        for each in column: self.name.append(each.name)
    @staticmethod
    def parse(buffer: bytes, table: str = "") -> Table:
        reader = Reader(buffer)
        column_count = reader.u32()
        column = []
        for _ in range(column_count): column.append(reader.column())
        row_count = reader.u32()
        row = []
        for _ in range(row_count):
            values = []
            for each in column: values.append(reader.value(each.type))
            row.append(values)
        setting = [table_setting(table, each) for each in column]
        return Table(column, row, setting)
    def key_cells(self, row: list[Value]) -> list[int]:
        keys = []
        for i, value in enumerate(row):
            if self.column[i].key: keys.append(integer(value))
        return keys
    def relative(self, field: int) -> bool:
        return "o" in self.setting[field].token
    def source_ms(self, row: list[Value], field: int) -> float:
        value = real(row[field])
        if not self.relative(field): return value
        return value + real(row[self.name.index("offset")])
    def stored_ms(self, row: list[Value], field: int, ms: float) -> float:
        if not self.relative(field): return ms
        return ms - real(row[self.name.index("offset")])
    def ms(self, row: list[Value]) -> list[float]:
        return [value for _, value in self.ms_fields(row)]
    def ms_fields(self, row: list[Value]) -> list[tuple[int, float]]:
        times = []
        for i, value in enumerate(row):
            if self.column[i].unit != "ms" or not self.shown(i, True) or value is None: continue
            if self.relative(i) and row[self.name.index("offset")] is None: continue
            times.append((i, self.source_ms(row, i)))
        return times
    def real_name(self) -> list[str]:
        names = []
        for i, each in enumerate(self.column):
            if each.type == "float8" and each.unit == "" and self.shown(i, False): names.append(each.name)
        return names
    def shown(self, field: int, toggle: bool) -> bool:
        for code in self.setting[field].code:
            if included(code, toggle): return True
        return False
    def cell(self, index: int, field: int, toggle: bool, second: bool) -> str | None:
        if not self.shown(field, toggle): return None
        return present(self.row[index][field], self.column[field], self.setting[field], toggle, second)
