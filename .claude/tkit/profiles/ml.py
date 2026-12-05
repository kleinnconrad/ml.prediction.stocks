"""ML profile for tkit: summaries of model and array files without loading them - pickle and joblib (the classes
they reference, read from the opcodes; nothing is unpickled), PyTorch zip checkpoints, NumPy .npy/.npz headers,
safetensors headers - and detection of training and evaluation scripts.

Installed into a project as .claude/tkit/profiles/ml.py. Standard library only.
Plugin interface used by tkit: info(path, data), detect(root, python, source_dirs).
"""
from __future__ import annotations

import ast
import gzip
import io
import json
import pickletools
import re
import struct
import zipfile
import zlib
from pathlib import Path

# References that make a pickle run code when it is loaded (a model file never needs them). __builtin__ is the
# Python 2 name in protocol 0-2 pickles; pickle maps it to builtins.
UNSAFE = re.compile(r"^(os|posix|nt|subprocess|sys|socket|shutil|importlib|runpy|pty|webbrowser|ctypes|code|"
                    r"(builtins|__builtin__)\.(eval|exec|execfile|compile|open|file|__import__|getattr|setattr|"
                    r"delattr|globals|vars|breakpoint|input|reload))(\.|$)")


def info(path: Path, data: bytes) -> list[str] | None:
    ext = path.suffix.lower()
    try:
        if ext in (".pkl", ".pickle", ".joblib", ".sav"):
            return _pickle(data)
        if ext in (".pt", ".pth", ".ckpt", ".bin") and data[:2] == b"PK":
            return _torch_zip(data)
        if ext in (".pt", ".pth", ".ckpt"):
            return _pickle(data)
        if ext == ".npy":
            return _npy(data)
        if ext == ".npz":
            return _npz(data)
        if ext == ".safetensors":
            return _safetensors(data)
    except Exception as exc:  # noqa: BLE001 - a summary must never crash tkit
        return [f"could not parse it: {type(exc).__name__}: {exc}"]
    return None


# ------------------------------------------------------------------------------------------------- pickle
def _decompress(data: bytes) -> tuple[bytes, str]:
    if data[:2] == b"\x1f\x8b":
        return gzip.decompress(data), "gzip"
    if data[:1] == b"\x78" and data[1:2] in (b"\x01", b"\x5e", b"\x9c", b"\xda"):
        return zlib.decompress(data), "zlib"
    if data[:2] == b"ZF":  # old joblib zlib container: "ZF" + 0x + length + zlib data
        return zlib.decompress(data[data.index(b"x", 2):]), "joblib zlib"
    return data, ""


def _globals(data: bytes) -> tuple[dict[str, int], int, int, str]:
    """({module.name: count}, protocol, opcodes read, note) from the opcodes alone - nothing is executed."""
    refs: dict[str, int] = {}
    strings: list[str] = []
    memo: dict[int, str] = {}
    proto, n, note, memo_count, last = 0, 0, "", 0, None  # last: the string the previous opcode pushed
    try:
        for op, arg, _pos in pickletools.genops(io.BytesIO(data)):
            n += 1
            name, pushed = op.name, None
            if name == "PROTO":
                proto = arg
            elif name in ("SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "SHORT_BINSTRING",
                          "BINSTRING", "STRING"):
                pushed = arg if isinstance(arg, str) else str(arg)
            elif name == "MEMOIZE":
                if last is not None:
                    memo[memo_count] = last
                memo_count += 1
                pushed = last  # MEMOIZE leaves the value on the stack
            elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
                if last is not None:
                    memo[arg] = last
                pushed = last
            elif name in ("GET", "BINGET", "LONG_BINGET") and arg in memo:
                pushed = memo[arg]
            elif name in ("GLOBAL", "INST"):
                mod, _, cls = str(arg).partition(" ")
                key = f"{mod}.{cls}"
                refs[key] = refs.get(key, 0) + 1
            elif name == "STACK_GLOBAL" and len(strings) >= 2:
                key = f"{strings[-2]}.{strings[-1]}"
                refs[key] = refs.get(key, 0) + 1
            if pushed is not None and name not in ("MEMOIZE", "PUT", "BINPUT", "LONG_BINPUT"):
                strings.append(pushed)
            last = pushed
            if name == "STOP":
                break
    except Exception as exc:  # noqa: BLE001 - joblib writes raw array bytes between pickle opcodes; stop there
        note = (f"opcode scan stopped after {n} opcodes ({type(exc).__name__}: raw array data, as joblib writes it, "
                f"or another format): references after that point are not listed")
    return refs, proto, n, note


def _pickle(data: bytes) -> list[str]:
    raw, comp = _decompress(data)
    refs, proto, n, note = _globals(raw)
    out = [f"pickle protocol {proto}" + (f", {comp}-compressed" if comp else "") + f", {len(raw) / 1024:.0f} KB, "
           f"{n} opcodes read. Not loaded: loading a pickle runs code."]
    if refs:
        top = sorted(refs.items(), key=lambda kv: -kv[1])
        out.append("references: " + ", ".join(f"{k}" + (f" x{c}" if c > 1 else "") for k, c in top[:20])
                   + (f" ... (+{len(top) - 20})" if len(top) > 20 else ""))
    bad = sorted(k for k in refs if UNSAFE.match(k))
    if bad:
        out.append("WARNING: references code that runs on loading (" + ", ".join(bad) + "): do NOT load this file")
    else:
        out.append("no known dangerous reference found - not a proof of safety: load only pickles from a trusted source")
    if note:
        out.append(note)
    return out


def _torch_zip(data: bytes) -> list[str]:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = z.namelist()
        pk = next((nm for nm in names if nm.endswith("data.pkl")), None)
        tensors = sum(1 for nm in names if "/data/" in nm)
        out = [f"PyTorch zip checkpoint: {len(names)} members, {tensors} tensor storages"]
        if pk:
            out += _pickle(z.read(pk))[1:]
    return out


# ------------------------------------------------------------------------------------------------- arrays
def _npy_header(f) -> dict:
    magic = f.read(6)
    if magic != b"\x93NUMPY":
        raise ValueError("no NUMPY magic")
    major = f.read(2)[0]
    size = struct.unpack("<H", f.read(2))[0] if major == 1 else struct.unpack("<I", f.read(4))[0]
    return ast.literal_eval(f.read(size).decode("latin-1"))


def _npy(data: bytes) -> list[str]:
    h = _npy_header(io.BytesIO(data))
    return [f"NumPy array: shape {tuple(h['shape'])}, dtype {h['descr']}"
            + (", Fortran order" if h.get("fortran_order") else "") + f", {len(data) / 1024:.0f} KB"]


def _npz(data: bytes) -> list[str]:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = [n for n in z.namelist() if n.endswith(".npy")]
        out = [f"NumPy .npz: {len(names)} arrays"]
        for n in names[:25]:
            with z.open(n) as f:
                h = _npy_header(f)
            out.append(f"  {n[:-4]}: shape {tuple(h['shape'])}, dtype {h['descr']}")
    return out


def _safetensors(data: bytes) -> list[str]:
    size = struct.unpack("<Q", data[:8])[0]
    head = json.loads(data[8:8 + size])
    meta = head.pop("__metadata__", {})
    params = 0
    for t in head.values():
        k = 1
        for d in t.get("shape", []):
            k *= d
        params += k
    out = [f"safetensors: {len(head)} tensors, {params:,} parameters"]
    for name, t in list(head.items())[:15]:
        out.append(f"  {name}: {t.get('dtype')} {tuple(t.get('shape', []))}")
    if len(head) > 15:
        out.append(f"  ... {len(head) - 15} more tensors")
    if meta:
        out.append("metadata: " + ", ".join(f"{k}={v}" for k, v in list(meta.items())[:8])[:200])
    return out


# ------------------------------------------------------------------------------------------------- detect
SCRIPT_PATTERNS = ("train*.py", "fit*.py", "evaluate*.py", "eval_*.py", "backtest*.py", "predict*.py", "score*.py",
                   "run_pipeline*.py", "pipeline*.py", "tune*.py")


def detect(root: Path, python: str, source_dirs: list[str]) -> tuple[dict, list[str]]:
    """Notes on training/evaluation scripts: they fetch data and run long, so they are not made targets blindly."""
    found = []
    for d in source_dirs:
        for pat in SCRIPT_PATTERNS:
            found += [p.relative_to(root).as_posix() for p in sorted((root / d).glob(pat)) if p.is_file()]
    notes = []
    if found:
        notes.append("training/evaluation scripts found (" + ", ".join(sorted(set(found))[:8]) + "): add them as "
                     "`manual = true` targets with `metrics` = the JSON they write, after checking that they "
                     "don't download data or write committed files on every run (/tkit-tune)")
    return {}, notes
