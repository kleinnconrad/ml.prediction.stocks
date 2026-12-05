"""Data profile for tkit: summaries of data files instead of raw reads - record JSON and JSON Lines, CSV/TSV,
Parquet (footer metadata), SQLite, XLSX - with record counts, fields, fill rates, value ranges and frequent values.

Installed into a project as .claude/tkit/profiles/data.py. Standard library only.
Plugin interface used by tkit: info(path, data), detect(root, python, source_dirs).
"""
from __future__ import annotations

import csv
import io
import json
import math
import re
import sqlite3
import struct
import time
import urllib.parse
import zipfile
from pathlib import Path

MAX_RECORDS = 300_000   # records / rows profiled; the count covers the whole file
MAX_FIELDS = 40         # fields listed
TRACK_DISTINCT = 2_000  # distinct values tracked per field
DATE_RE = re.compile(r"^\d{4}-\d\d-\d\d([T ]\d\d:\d\d(:\d\d(\.\d+)?)?(Z|[+-]\d\d:?\d\d)?)?$")


def info(path: Path, data: bytes) -> list[str] | None:
    ext = path.suffix.lower()
    handler = {".json": _json, ".jsonl": _jsonl, ".ndjson": _jsonl, ".csv": _csv, ".tsv": _csv,
               ".parquet": _parquet, ".xlsx": _xlsx, ".xlsm": _xlsx, ".sqlite": _sqlite, ".sqlite3": _sqlite,
               ".db": _sqlite}.get(ext)
    if not handler:
        return None
    try:
        return handler(data) if handler is not _sqlite else handler(path)
    except Exception as exc:  # noqa: BLE001 - a summary must never crash tkit
        return [f"could not parse it: {type(exc).__name__}: {exc}"]


# ------------------------------------------------------------------------------------------------- profiling
def _short(text: str, n: int = 40) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 3] + "..."


def _num(v: float) -> str:
    return f"{v:.6g}"


class Field:
    """Running statistics of one field: fill, types, numeric and date ranges, frequent values."""

    def __init__(self):
        self.n = 0
        self.nulls = 0
        self.types: dict[str, int] = {}
        self.lo = self.hi = None
        self.dlo = self.dhi = None
        self.counts: dict[str, int] = {}
        self.overflow = False
        self.lens: list[int] = []

    def add(self, v):
        self.n += 1
        if v is None or v == "":
            self.nulls += 1
            return
        t = "bool" if isinstance(v, bool) else "int" if isinstance(v, int) else "float" if isinstance(v, float) \
            else "str" if isinstance(v, str) else "list" if isinstance(v, list) else "dict" if isinstance(v, dict) \
            else type(v).__name__
        self.types[t] = self.types.get(t, 0) + 1
        if t in ("int", "float"):
            self.lo = v if self.lo is None else min(self.lo, v)
            self.hi = v if self.hi is None else max(self.hi, v)
        if t == "str" and DATE_RE.match(v):
            self.dlo = v if self.dlo is None else min(self.dlo, v)
            self.dhi = v if self.dhi is None else max(self.dhi, v)
        if t == "list":
            self.lens.append(len(v))
            key = None
        elif t == "dict":
            key = None
        else:
            key = str(v)
        if key is not None and not self.overflow:
            self.counts[key] = self.counts.get(key, 0) + 1
            if len(self.counts) > TRACK_DISTINCT:
                self.overflow = True
                self.counts = {}

    def describe(self) -> str:
        filled = self.n - self.nulls
        parts = ["/".join(sorted(self.types, key=lambda k: -self.types[k])) or "empty",
                 f"{100 * filled / self.n:.0f}%" if self.n else "-"]
        if self.lo is not None:
            parts.append(f"{_num(self.lo)}..{_num(self.hi)}")
        if self.dlo is not None:
            parts.append(f"{self.dlo[:19]}..{self.dhi[:19]}")
        if self.lens:
            parts.append(f"len {min(self.lens)}..{max(self.lens)}")
        if self.overflow:
            parts.append(f">{TRACK_DISTINCT} distinct")
        elif self.counts:
            k = len(self.counts)
            if k <= 12 or k < filled / 20:
                top = sorted(self.counts.items(), key=lambda kv: -kv[1])[:5]
                parts.append(f"{k} distinct: " + ", ".join(f"{_short(v, 30)} ({c})" for v, c in top))
            elif self.dlo is None and "str" in self.types:
                parts.append(f"{k} distinct, e.g. {_short(next(iter(self.counts)), 40)}")
            else:
                parts.append(f"{k} distinct")
        return ", ".join(parts)


def _profile(records, what: str = "records") -> list[str]:
    """Count all records; profile the fields of the first MAX_RECORDS (a field missing from a record counts as empty)."""
    fields: dict[str, Field] = {}
    n = 0
    for rec in records:
        n += 1
        if n > MAX_RECORDS:
            continue
        if not isinstance(rec, dict):
            rec = {"(value)": rec}
        for k, v in rec.items():
            f = fields.get(k)
            if f is None:
                f = fields[k] = Field()
                f.n = f.nulls = n - 1  # absent in the records before
            f.add(v)
        if len(rec) < len(fields):
            for f in fields.values():
                if f.n < n:
                    f.n += 1
                    f.nulls += 1  # absent in this record
    out = [f"{n} {what}" + (f" (fields profiled on the first {MAX_RECORDS})" if n > MAX_RECORDS else "")
           + f", {len(fields)} fields - field: type, filled, range, frequent values"]
    for k, f in list(fields.items())[:MAX_FIELDS]:
        out.append("  " + _short(f"{k}: {f.describe()}", 170))
    if len(fields) > MAX_FIELDS:
        out.append(f"  ... {len(fields) - MAX_FIELDS} more fields: " + ", ".join(list(fields)[MAX_FIELDS:MAX_FIELDS + 20]))
    return out


# ------------------------------------------------------------------------------------------------- JSON
def _record_lines(data: bytes):
    """Records of a JSON array written one record per line ("[", "{...},", ..., "]"), parsed line by line.
    The first line is the "[" alone (checked by the caller)."""
    for line in data.split(b"\n")[1:]:
        line = line.strip().rstrip(b",")
        if line in (b"", b"]"):
            continue
        yield json.loads(line)


def _describe(v) -> str:
    if isinstance(v, dict):
        return f"{{{len(v)} keys: {_short(', '.join(map(str, v)), 70)}}}"
    if isinstance(v, list):
        return f"[{len(v)}]"
    return _short(json.dumps(v), 70)


def _collections(obj, path: str = "", depth: int = 0) -> list[tuple[str, list]]:
    """Record collections inside a JSON value: lists of objects, and objects whose values are all objects."""
    found = []
    if isinstance(obj, list) and len(obj) >= 2 and all(isinstance(o, dict) for o in obj[:50]):
        found.append((path or "(top)", obj))
    elif isinstance(obj, dict):
        vals = list(obj.values())
        if len(vals) >= 5 and all(isinstance(v, dict) for v in vals[:50]):
            found.append(((path or "(top)") + ".*", vals))
        elif depth < 3:
            for k, v in obj.items():
                found += _collections(v, f"{path}.{k}" if path else str(k), depth + 1)
    return found


def _json(data: bytes) -> list[str]:
    first, _, rest = data.partition(b"\n")
    if first.strip() == b"[" and rest.lstrip()[:1] == b"{":
        try:
            return ["JSON array, one record per line"] + _profile(_record_lines(data))
        except ValueError:
            pass  # not one record per line: parse it whole
    obj = json.loads(data)
    out = []
    if isinstance(obj, dict):
        out.append(f"JSON object, {len(obj)} keys")
        for k, v in list(obj.items())[:25]:
            out.append("  " + _short(f"{k}: {_describe(v)}", 150))
        if len(obj) > 25:
            out.append(f"  ... {len(obj) - 25} more keys")
    elif isinstance(obj, list):
        out.append(f"JSON array of {len(obj)}")
    else:
        out.append(f"JSON {type(obj).__name__}: {_short(json.dumps(obj), 80)}")
    for where, recs in sorted(_collections(obj), key=lambda x: -len(x[1]))[:2]:
        out.append(f"records at {where}:")
        out += ["  " + ln for ln in _profile(recs)]
    return out


def _jsonl(data: bytes) -> list[str]:
    lines = [ln for ln in data.split(b"\n") if ln.strip()]
    return ["JSON Lines"] + _profile(json.loads(ln) for ln in lines)


# ------------------------------------------------------------------------------------------------- CSV
def _cast(v: str):
    if v == "":
        return None
    try:
        return int(v)
    except ValueError:
        pass
    try:
        f = float(v)
        return None if math.isnan(f) else f  # NaN counts as missing
    except ValueError:
        return v


def _layout(lines: list[str]) -> tuple[str, int, int]:
    """(delimiter, column count, index of the header line): the delimiter whose most common field count over the
    first lines is largest; lines before the first line with that count are a preamble (e.g. "Market:;XETR")."""
    best = (",", 1, 0)
    score = 0
    for d in (",", ";", "\t", "|"):
        counts = [len(r) for r in csv.reader(lines, delimiter=d)]
        if not counts:
            continue
        modal = max(set(counts), key=counts.count)
        if modal > 1 and counts.count(modal) * modal > score:
            score = counts.count(modal) * modal
            best = (d, modal, counts.index(modal))
    return best


def _csv(data: bytes) -> list[str]:
    text = data.decode("utf-8-sig", errors="replace")
    head = [ln for ln in text[:65536].splitlines() if ln.strip()][:30]
    delim, _ncols, skip = _layout(head)
    stream = io.StringIO(text)
    passed = 0  # `skip` counts non-blank lines (as _layout saw them)
    while passed < skip:
        line = stream.readline()
        if not line:
            break
        passed += bool(line.strip())
    rows = csv.reader(stream, delimiter=delim)
    header = next((r for r in rows if any(c.strip() for c in r)), [])

    def records():
        for row in rows:
            if not row:
                continue  # a blank line
            yield {h or f"col{i}": _cast(row[i]) if i < len(row) else None for i, h in enumerate(header)}

    name = {",": "comma", ";": "semicolon", "\t": "tab", "|": "pipe"}[delim]
    pre = f", {skip} preamble lines before the header" if skip else ""
    return [f"CSV, {name}-separated, {len(header)} columns{pre}"] + _profile(records(), "rows")


# ------------------------------------------------------------------------------------------------- Parquet
class _Thrift:
    """Minimal reader of the Thrift compact protocol (enough for the Parquet footer)."""

    def __init__(self, buf: bytes):
        self.b, self.i = buf, 0

    def byte(self) -> int:
        self.i += 1
        return self.b[self.i - 1]

    def varint(self) -> int:
        shift = out = 0
        while True:
            c = self.byte()
            out |= (c & 0x7F) << shift
            if not c & 0x80:
                return out
            shift += 7

    def zigzag(self) -> int:
        n = self.varint()
        return (n >> 1) ^ -(n & 1)

    def value(self, t: int):
        if t in (1, 2):
            return t == 1
        if t == 3:
            return struct.unpack("b", bytes([self.byte()]))[0]
        if t in (4, 5, 6):
            return self.zigzag()
        if t == 7:
            self.i += 8
            return struct.unpack("<d", self.b[self.i - 8:self.i])[0]
        if t == 8:
            n = self.varint()
            self.i += n
            return self.b[self.i - n:self.i]
        if t in (9, 10):
            h = self.byte()
            n, et = h >> 4, h & 0x0F
            if n == 15:
                n = self.varint()
            return [self.byte() == 1 if et in (1, 2) else self.value(et) for _ in range(n)]
        if t == 11:
            n = self.varint()
            if not n:
                return {}
            kv = self.byte()
            return {self.value(kv >> 4): self.value(kv & 0x0F) for _ in range(n)}
        if t == 12:
            return self.struct()
        raise ValueError(f"thrift type {t}")

    def struct(self) -> dict:
        out, fid = {}, 0
        while True:
            h = self.byte()
            if h == 0:
                return out
            delta, t = h >> 4, h & 0x0F
            fid = fid + delta if delta else self.zigzag()
            out[fid] = self.value(t)


PHYSICAL = ["boolean", "int32", "int64", "int96", "float", "double", "binary", "fixed_binary"]
LOGICAL = {1: "string", 2: "map", 3: "list", 4: "enum", 5: "decimal", 6: "date", 7: "time", 8: "timestamp",
           10: "int", 11: "null", 12: "json", 13: "bson", 14: "uuid", 15: "float16"}
CONVERTED = {0: "string", 1: "map", 3: "list", 4: "enum", 5: "decimal", 6: "date", 9: "timestamp_ms",
             10: "timestamp_us", 19: "json"}


def _parquet(data: bytes) -> list[str]:
    if data[:4] != b"PAR1" or data[-4:] != b"PAR1":
        return ["not a Parquet file (no PAR1 magic)"]
    n = struct.unpack("<I", data[-8:-4])[0]
    meta = _Thrift(data[-8 - n:-8]).struct()
    schema = meta.get(2, [])
    rows, groups = meta.get(3, 0), meta.get(4, [])
    created = meta.get(6, b"").decode("utf-8", "replace")
    cols, i = [], 1
    while i < len(schema):  # schema[0] is the root; nested groups count as one column with their children
        el = schema[i]
        name = el.get(4, b"?").decode("utf-8", "replace")
        kids = el.get(5, 0)
        if kids:
            typ = LOGICAL.get(next(iter(el.get(10, {})), 0)) or CONVERTED.get(el.get(6), "group")
            typ += f"<{kids} fields>"
            skip = kids
            j = i + 1
            while skip:  # step over the whole subtree
                skip -= 1
                skip += schema[j].get(5, 0)
                j += 1
            i = j
        else:
            typ = LOGICAL.get(next(iter(el.get(10, {})), 0)) or CONVERTED.get(el.get(6)) or PHYSICAL[el.get(1, 6)]
            i += 1
        opt = {0: "", 1: "?", 2: "[]"}.get(el.get(3, 0), "")
        cols.append(f"{name}: {typ}{opt}")
    out = [f"Parquet: {rows} rows, {len(groups)} row groups, {len(cols)} columns" + (f"; written by {_short(created, 60)}" if created else ""),
           _short("columns: " + ", ".join(cols[:60]) + (f" ... (+{len(cols) - 60})" if len(cols) > 60 else ""), 2000)]
    kv = {x.get(1, b"").decode("utf-8", "replace"): x.get(2, b"") for x in meta.get(5, [])}
    if kv:
        out.append("metadata keys: " + ", ".join(sorted(kv))[:200])
    out.append("values: query with the project's own tools (duckdb/pandas), aggregates only (data-probe)")
    return out


# ------------------------------------------------------------------------------------------------- XLSX, SQLite
def _xlsx(data: bytes) -> list[str]:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        wb = z.read("xl/workbook.xml").decode("utf-8", "replace")
        names = re.findall(r'<sheet\b[^>]*\bname="([^"]*)"', wb)
        rels = z.read("xl/_rels/workbook.xml.rels").decode("utf-8", "replace") if "xl/_rels/workbook.xml.rels" in z.namelist() else ""
        ids = re.findall(r'<sheet\b[^>]*\br:id="([^"]*)"', wb)
        targets = dict(re.findall(r'<Relationship\b[^>]*\bId="([^"]*)"[^>]*\bTarget="([^"]*)"', rels))
        targets.update({k: v for v, k in re.findall(r'<Relationship\b[^>]*\bTarget="([^"]*)"[^>]*\bId="([^"]*)"', rels)})
        out = [f"XLSX workbook, {len(names)} sheets"]
        for name, rid in zip(names, ids):
            target = targets.get(rid, "")
            member = "xl/" + target.lstrip("/").removeprefix("xl/") if target else ""
            dim = ""
            if member in z.namelist():
                with z.open(member) as f:
                    m = re.search(rb'<dimension ref="([^"]+)"', f.read(4096))
                dim = m.group(1).decode() if m else ""
            out.append(f"  {name}: {dim or 'size unknown'}")
    return out


def _sqlite(path: Path) -> list[str]:
    uri = "file:" + urllib.parse.quote(path.resolve().as_posix(), safe="/:")  # '#', '?' and '%' in the file name
    note = ""
    if path.with_name(path.name + "-wal").exists():  # immutable=1 would ignore the write-ahead log
        try:
            con = sqlite3.connect(f"{uri}?mode=ro", uri=True)
            con.execute("select count(*) from sqlite_master").fetchone()
        except sqlite3.Error:
            con = sqlite3.connect(f"{uri}?mode=ro&immutable=1", uri=True)
            note = "the write-ahead log (-wal) could not be read: recent writes may be missing"
    else:
        con = sqlite3.connect(f"{uri}?mode=ro&immutable=1", uri=True)
    deadline = [0.0]
    con.set_progress_handler(lambda: int(time.monotonic() > deadline[0]), 10000)  # stops a query after 3 s
    try:
        rows = list(con.execute("select name, type from sqlite_master where type in ('table','view') order by name"))
        out = [f"SQLite, {sum(t == 'table' for _, t in rows)} tables, {sum(t == 'view' for _, t in rows)} views"]
        for name, kind in rows[:30]:
            q = name.replace('"', '""')
            cols = [r[1] for r in con.execute(f'pragma table_info("{q}")')]
            if kind == "view":  # a view can be expensive or endless (WITH RECURSIVE): never counted
                out.append("  " + _short(f"{name} (view): " + ", ".join(cols), 170))
                continue
            deadline[0] = time.monotonic() + 3.0
            sql = 'select count(*) from "' + q + '"'
            try:
                n = f"{con.execute(sql).fetchone()[0]} rows"
            except sqlite3.OperationalError:
                n = "rows not counted (slow)"
            out.append("  " + _short(f"{name}: {n}; " + ", ".join(cols), 170))
        if len(rows) > 30:
            out.append(f"  ... {len(rows) - 30} more")
        if note:
            out.append(note)
        return out
    finally:
        con.close()


# ------------------------------------------------------------------------------------------------- detect
def detect(root: Path, python: str, source_dirs: list[str]) -> tuple[dict, list[str]]:
    """Notes on data folders that the profile's artifact globs do not cover."""
    notes = []
    for d in ("datasets", "dataset", "raw", "processed", "artifacts", "output", "results", "reports"):
        if (root / d).is_dir() and (any((root / d).rglob("*.json")) or any((root / d).rglob("*.csv"))):
            notes.append(f"{d}/ holds data files: add e.g. \"{d}/**/*.json\" / \"{d}/**/*.csv\" to project.artifact_globs")
    return {}, notes
