"""Cross-pipeline cache for expensive, repeated file reads (shared by all worker processes).

Design (no hard-coded files, no extra RAM):

* **What is cached is decided at run time.** Every read call is keyed by reader, absolute path,
  file size + mtime (all files of a parquet directory) and its arguments. An entry is admitted when
  the planner expects the file to be read by several tasks, or when the same read has been seen
  ``min_hits`` times, and only if the read took at least ``min_seconds``.
* **Single-flight:** concurrent tasks that need the same entry wait for the first reader instead
  of all reading the file (:class:`deai.orchestration.flight.SingleFlight`).
* **Entries live on disk** as Arrow IPC files written atomically (``os.replace``), served through
  the OS file cache on every OS. A load produces exactly the frame the task would have built, as a
  fresh object, so tasks never share mutable data and caching never adds resident memory.
* **Liveness:** with planner-provided consumer counts (``expected_reads``: path → number of reads)
  all entries of a file are deleted after its last expected read; otherwise the disk budget is kept
  by the eviction policy (LRU by default, same interface as a cost-aware policy would have).
* **Exactness and benefit:** before admission the entry is read back and compared with the
  original frame, and it must load in under ``min_gain_ratio`` of the original read time.
"""

from __future__ import annotations

import collections
import functools
import hashlib
import json
import os
import time
from pathlib import Path

from .flight import SingleFlight

STATS: collections.Counter = collections.Counter()


class LRUPolicy:
    """Eviction ranking over on-disk entries: least recently used (written or read) first.

    Same role as an in-memory policy's ``victims()``; a cost-aware policy could rank by
    ``size / recompute_seconds`` instead (recompute time is stored next to every entry).
    """

    def victims(self, entries: list[dict]) -> list[dict]:
        return sorted(entries, key=lambda e: e["mtime"])


class _Config:
    enabled = False
    directory: Path | None = None
    budget_bytes = 20 * 1024**3
    min_hits = 2
    min_seconds = 0.5
    min_gain_ratio = 0.6  # admit only if loading the entry takes < 60 % of the original read
    expected_reads: dict = {}  # resolved path -> expected number of reads (planner consumer counts)
    policy = LRUPolicy()


CONFIG = _Config()


def configure(directory, budget_bytes: int | None = None, min_hits: int = 2, min_seconds: float = 0.5,
              enabled: bool = True, expected_reads: dict | None = None) -> None:
    CONFIG.directory = Path(directory)
    CONFIG.directory.mkdir(parents=True, exist_ok=True)
    if budget_bytes is not None:
        CONFIG.budget_bytes = int(budget_bytes)
    CONFIG.min_hits, CONFIG.min_seconds, CONFIG.enabled = int(min_hits), float(min_seconds), enabled
    CONFIG.expected_reads = {_norm(p): int(n) for p, n in (expected_reads or {}).items()}


def default_budget(directory) -> int:
    """Half of the free disk space, at most 20 GB."""
    import shutil

    Path(directory).mkdir(parents=True, exist_ok=True)
    return int(min(20 * 1024**3, shutil.disk_usage(directory).free * 0.5))


# --------------------------------------------------------------------------------------------
# keys
# --------------------------------------------------------------------------------------------

def _norm(path) -> str:
    return os.path.normcase(str(Path(path).resolve()))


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


def _digest(text: str, n: int = 16) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


def make_key(reader: str, path, kwargs: dict, extra: dict | None = None) -> str | None:
    """``<file digest>-<call digest>``, or None when the call cannot be keyed safely."""
    if not isinstance(path, (str, os.PathLike)):
        return None
    p = Path(path).resolve()
    sig = _file_signature(p)
    if sig is None:
        return None
    try:
        call = json.dumps({"r": reader, "k": kwargs, "x": extra or {}, "s": sig}, sort_keys=True)
    except (TypeError, ValueError):
        return None
    return f"{_digest(_norm(p))}-{_digest(call)}"


# --------------------------------------------------------------------------------------------
# storage
# --------------------------------------------------------------------------------------------

def _paths(key):
    d = CONFIG.directory
    return d / f"{key}.arrow", d / f"{key}.hits", d / f"{key}.nocache"


def _append(path: Path) -> int:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, b".")
    finally:
        os.close(fd)
    return path.stat().st_size


def _count_hit(key) -> int:
    return _append(_paths(key)[1])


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


def _load_entry(key):
    entry = _paths(key)[0]
    if not entry.exists():
        return None
    t0 = time.perf_counter()
    try:
        frame = _load(entry)
    except Exception:  # noqa: BLE001 - partial/corrupt/just evicted: treat as a miss
        STATS["errors"] += 1
        return None
    try:
        os.utime(entry)  # LRU
    except OSError:
        pass
    STATS["hits"] += 1
    STATS["hit_load_s_x1000"] += int((time.perf_counter() - t0) * 1000)
    return frame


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
    frame = _load_entry(key)
    if frame is None:
        STATS["misses"] += 1
    return frame


def load_key(key):
    """Load a cached entry without counting another request."""
    return _load_entry(key)


def store(reader: str, path, kwargs: dict, extra: dict | None, frame, read_seconds: float,
          force: bool = False) -> bool:
    """Admit ``frame`` if it is frequent (or ``force``: planner says it is shared) and expensive."""
    if not CONFIG.enabled:
        return False
    key = make_key(reader, path, kwargs, extra)
    if key is None:
        return False
    return store_key(key, frame, read_seconds, force=force)


def store_key(key, frame, read_seconds: float, *, force=False) -> bool:
    import pandas as pd

    if not isinstance(frame, pd.DataFrame) or read_seconds < CONFIG.min_seconds:
        return False
    entry, hits, nocache = _paths(key)
    if entry.exists() or nocache.exists():
        return False
    seen = hits.stat().st_size if hits.exists() else 0
    if seen < CONFIG.min_hits and not force:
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


def _expected(path) -> int:
    try:
        return CONFIG.expected_reads.get(_norm(path), 0)
    except OSError:
        return 0


def _consume(path) -> None:
    """Count one completed read of ``path``; drop its entries after the last expected read."""
    expected = _expected(path)
    if not expected:
        return
    digest = _digest(_norm(path))
    # One marker file per completed read: creating distinct files is atomic on every OS, while
    # concurrent appends to one file can lose increments on Windows.
    import uuid

    (CONFIG.directory / f"{digest}.use-{os.getpid()}-{uuid.uuid4().hex}").touch()
    if sum(1 for _ in CONFIG.directory.glob(f"{digest}.use-*")) >= expected:
        for entry in CONFIG.directory.glob(f"{digest}-*.arrow"):
            try:
                entry.unlink()
                STATS["released"] += 1
            except OSError:  # being read by another process (Windows): budget eviction handles it
                pass


def cached_call(reader: str, path, kwargs: dict, compute, extra: dict | None = None):
    """Full read path: hit → load; shared/frequent miss → single-flight compute + store."""
    key = make_key(reader, path, kwargs, extra) if CONFIG.enabled else None
    if key is None:
        return compute()
    seen = _count_hit(key)
    frame = _load_entry(key)
    if frame is None:
        STATS["misses"] += 1
        shared = _expected(path) >= 2
        nocache = _paths(key)[2]
        if (shared or seen >= CONFIG.min_hits) and not nocache.exists():
            flight = SingleFlight(CONFIG.directory / f"{key}.lock",
                                  lambda: _paths(key)[0].exists() or nocache.exists())
            with flight as producer:
                if producer:
                    t0 = time.perf_counter()
                    frame = compute()
                    store(reader, path, kwargs, extra, frame, time.perf_counter() - t0, force=shared)
            if not producer:
                STATS["single_flight_waits"] += 1
                STATS["single_flight_wait_s_x1000"] += int(flight.waited_s * 1000)
                frame = _load_entry(key)
        if frame is None:
            t0 = time.perf_counter()
            frame = compute()
            store(reader, path, kwargs, extra, frame, time.perf_counter() - t0)
    _consume(path)
    return frame


def _evict() -> None:
    entries = []
    for p in CONFIG.directory.glob("*.arrow"):
        try:
            st = p.stat()
            entries.append({"path": p, "size": st.st_size, "mtime": st.st_mtime})
        except OSError:
            pass
    total = sum(e["size"] for e in entries)
    for e in CONFIG.policy.victims(entries):
        if total <= CONFIG.budget_bytes:
            break
        try:
            e["path"].unlink()
            total -= e["size"]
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
        return cached_call(name, path, kwargs, lambda: func(path, **kwargs))

    wrapper._deai_cached = True
    wrapper.__wrapped__ = func
    return wrapper


def patch_pandas() -> None:
    import pandas as pd

    for name in ("read_csv", "read_parquet", "read_feather", "read_json", "read_excel"):
        if hasattr(pd, name):
            setattr(pd, name, _wrap_reader(getattr(pd, name), name))
