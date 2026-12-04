"""Cross-pipeline cache for expensive, repeated file reads (shared by all worker processes).

Design (no hard-coded files, no extra RAM):

* **What is cached is decided at run time.** Every read call is keyed by reader, absolute path,
  file size + mtime (all files of a parquet directory) and its arguments. A per-key hit counter
  (one append-only file per key, safe across processes) records how often the same read happens.
  An entry is admitted when the key was seen ``min_hits`` times *and* the read took at least
  ``min_seconds``. One-off and cheap reads are never cached.
* **Entries live on disk** as Arrow IPC files (written atomically with ``os.replace``), never in
  a long-lived in-memory store. Loading an entry gives exactly the frame the pipeline would have
  built anyway, so caching never adds resident memory and cannot cause OOM. The disk footprint is
  bounded by ``budget_bytes`` with LRU eviction.
* **Exactness:** before an entry is admitted it is read back and compared with the original frame
  (values, dtypes, index, columns). Keys that do not round-trip are marked uncacheable.

Workers call :func:`configure` once, then :func:`patch_pandas`. Helpers (e.g. the fused
read+sample) use :func:`lookup` / :func:`store` directly.
"""

from __future__ import annotations

import collections
import functools
import hashlib
import json
import os
import time
from pathlib import Path

STATS: collections.Counter = collections.Counter()


class _Config:
    enabled = False
    directory: Path | None = None
    budget_bytes = 20 * 1024**3
    min_hits = 2
    min_seconds = 0.5
    min_gain_ratio = 0.6  # admit only if loading the entry takes < 60 % of the original read


CONFIG = _Config()


def configure(directory, budget_bytes: int | None = None, min_hits: int = 2, min_seconds: float = 0.5,
              enabled: bool = True) -> None:
    CONFIG.directory = Path(directory)
    CONFIG.directory.mkdir(parents=True, exist_ok=True)
    if budget_bytes is not None:
        CONFIG.budget_bytes = int(budget_bytes)
    CONFIG.min_hits, CONFIG.min_seconds, CONFIG.enabled = int(min_hits), float(min_seconds), enabled


def default_budget(directory) -> int:
    """Half of the free disk space, at most 20 GB."""
    import shutil

    Path(directory).mkdir(parents=True, exist_ok=True)
    return int(min(20 * 1024**3, shutil.disk_usage(directory).free * 0.5))


# --------------------------------------------------------------------------------------------
# keys
# --------------------------------------------------------------------------------------------

def _file_signature(path: Path) -> list | None:
    try:
        if path.is_dir():
            sig = []
            for root, _dirs, files in sorted(os.walk(path)):
                for name in sorted(files):
                    st = os.stat(os.path.join(root, name))
                    sig.append([os.path.relpath(os.path.join(root, name), path), st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino])
            return sig
        st = path.stat()
        return [st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino]
    except OSError:
        return None


def make_key(reader: str, path, kwargs: dict, extra: dict | None = None) -> str | None:
    """Stable key, or None when the call cannot be keyed safely (file objects, callables, ...)."""
    if not isinstance(path, (str, os.PathLike)):
        return None
    p = Path(path).resolve()
    sig = _file_signature(p)
    if sig is None:
        return None
    try:
        blob = json.dumps({"r": reader, "p": str(p), "s": sig, "k": kwargs, "x": extra or {}},
                          sort_keys=True)
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]


# --------------------------------------------------------------------------------------------
# storage
# --------------------------------------------------------------------------------------------

def _paths(key):
    d = CONFIG.directory
    return d / f"{key}.arrow", d / f"{key}.hits", d / f"{key}.nocache"


def _count_hit(key) -> int:
    hits = _paths(key)[1]
    fd = os.open(hits, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, b".")
    finally:
        os.close(fd)
    return hits.stat().st_size


def _load(path: Path):
    import pyarrow as pa

    with pa.OSFile(str(path), "rb") as f:  # no memory map: nothing stays locked on Windows
        table = pa.ipc.open_file(f).read_all()
    return table.to_pandas()


def frames_identical(a, b) -> bool:
    try:
        return (type(a) is type(b) and a.shape == b.shape and a.columns.equals(b.columns)
                and type(a.index) is type(b.index) and a.index.equals(b.index)
                and a.index.dtype == b.index.dtype and a.dtypes.equals(b.dtypes) and a.equals(b))
    except Exception:  # noqa: BLE001
        return False


def lookup(reader: str, path, kwargs: dict, extra: dict | None = None):
    """Return the cached frame or None. Also counts the access for admission."""
    if not CONFIG.enabled:
        return None
    key = make_key(reader, path, kwargs, extra)
    if key is None:
        return None
    return lookup_key(key)


def lookup_key(key):
    _count_hit(key)
    frame = load_key(key)
    if frame is None:
        STATS["misses"] += 1
    return frame


def load_key(key):
    """Retry a lookup without counting another request."""
    entry = _paths(key)[0]
    if entry.exists():
        t0 = time.perf_counter()
        try:
            frame = _load(entry)
        except Exception:  # noqa: BLE001 - corrupt/partial entry: ignore it
            STATS["errors"] += 1
            return None
        try:
            os.utime(entry)  # LRU
        except OSError:
            pass
        STATS["hits"] += 1
        STATS["hit_load_s_x1000"] += int((time.perf_counter() - t0) * 1000)
        return frame
    return None


def store(reader: str, path, kwargs: dict, extra: dict | None, frame, read_seconds: float) -> bool:
    """Admit ``frame`` if the key is frequent and expensive enough; returns True if written."""
    if not CONFIG.enabled:
        return False
    key = make_key(reader, path, kwargs, extra)
    if key is None:
        return False
    return store_key(key, frame, read_seconds)


def store_key(key, frame, read_seconds: float) -> bool:
    import pandas as pd

    if not isinstance(frame, pd.DataFrame) or read_seconds < CONFIG.min_seconds:
        return False
    entry, hits, nocache = _paths(key)
    if entry.exists() or nocache.exists():
        return False
    seen = hits.stat().st_size if hits.exists() else 0
    if seen < CONFIG.min_hits:
        return False
    import pyarrow as pa

    tmp = entry.with_suffix(f".tmp{os.getpid()}")
    try:
        table = pa.Table.from_pandas(frame)
        if table.nbytes > CONFIG.budget_bytes:
            nocache.touch()
            return False
        with pa.OSFile(str(tmp), "wb") as f, pa.ipc.new_file(f, table.schema) as w:
            w.write_table(table)
        t_load = time.perf_counter()
        back = _load(tmp)
        t_load = time.perf_counter() - t_load
        if not frames_identical(frame, back):
            nocache.touch()
            STATS["not_roundtrip"] += 1
            return False
        if t_load >= CONFIG.min_gain_ratio * read_seconds:  # loading is not clearly cheaper than reading
            nocache.write_text(f"load {t_load:.2f}s vs read {read_seconds:.2f}s\n", encoding="utf-8")
            STATS["not_beneficial"] += 1
            return False
        os.replace(tmp, entry)
    except Exception:  # noqa: BLE001 - concurrent writer, unsupported dtype, disk full, ...
        STATS["store_errors"] += 1
        return False
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    STATS["stores"] += 1
    _evict()
    return True


def _evict() -> None:
    entries = []
    for p in CONFIG.directory.glob("*.arrow"):
        try:
            st = p.stat()
            entries.append((st.st_mtime, st.st_size, p))
        except OSError:
            pass
    total = sum(e[1] for e in entries)
    for _mtime, size, p in sorted(entries):
        if total <= CONFIG.budget_bytes:
            break
        try:
            p.unlink()
            total -= size
            STATS["evictions"] += 1
        except OSError:  # in use by another process (Windows): skip
            pass


def disk_usage() -> int:
    return sum(p.stat().st_size for p in CONFIG.directory.glob("*.arrow")) if CONFIG.directory else 0


# --------------------------------------------------------------------------------------------
# pandas integration
# --------------------------------------------------------------------------------------------

def _wrap_reader(func, name):
    if getattr(func, "_deai_cached", False):
        return func

    @functools.wraps(func)
    def wrapper(path, *args, **kwargs):
        if args or not CONFIG.enabled:
            return func(path, *args, **kwargs)
        cached = lookup(name, path, kwargs)
        if cached is not None:
            return cached
        t0 = time.perf_counter()
        result = func(path, **kwargs)
        store(name, path, kwargs, None, result, time.perf_counter() - t0)
        return result

    wrapper._deai_cached = True
    wrapper.__wrapped__ = func
    return wrapper


def patch_pandas() -> None:
    import pandas as pd

    for name in ("read_csv", "read_parquet", "read_feather", "read_json", "read_excel"):
        if hasattr(pd, name):
            setattr(pd, name, _wrap_reader(getattr(pd, name), name))
