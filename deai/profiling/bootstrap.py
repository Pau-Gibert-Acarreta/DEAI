"""Child-process entry point: run pipeline scripts under the stage tracer.

Invoked by the profiler as::

    python -m deai.profiling.bootstrap --out result.json --trajectory <folder> \
        [--fingerprint-data] [--deep] pipeline_1_1.py [pipeline_1_2.py ...]

With one script this reproduces ``cd <folder> && python pipeline.py``
(subprocess mode). With several scripts they run back-to-back in this one
warm process (in-process mode), which shows how much import/startup work a
persistent worker would save.
"""

from __future__ import annotations

import time

BOOT_T0 = time.perf_counter()
BOOT_C0 = time.process_time()

import argparse  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import runpy  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402

from deai.common.runtime import prepare_pipeline_env  # noqa: E402
from deai.common.trajectory import parse_score  # noqa: E402
from deai.profiling import hooks  # noqa: E402


class _ScoreTee(io.TextIOBase):
    """Forward stdout unchanged while watching for the score line."""

    def __init__(self, target):
        self.target = target
        self.buffer_line = ""
        self.score = None
        self.lines = 0

    def write(self, text):
        self.target.write(text)
        self.buffer_line += text
        while "\n" in self.buffer_line:
            line, self.buffer_line = self.buffer_line.split("\n", 1)
            self.lines += 1
            score = parse_score(line)
            if score is not None:
                self.score = score
        return len(text)

    def flush(self):
        self.target.flush()

    def isatty(self):
        return False

    @property
    def encoding(self):
        return getattr(self.target, "encoding", "utf-8")

    def close_line(self):
        if self.buffer_line:
            self.write("\n")


def _peak_rss_self() -> int | None:
    """Exact peak resident memory of this process, in bytes."""
    try:
        import psutil

        info = psutil.Process().memory_info()
        if hasattr(info, "peak_wset"):  # Windows
            return int(info.peak_wset)
    except Exception:
        pass
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak if sys.platform == "darwin" else peak * 1024)
    except Exception:
        return None


def _rss_now() -> int | None:
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:
        return None


def run_script(tracer, script: str, deep: bool) -> dict:
    tracer.reset()
    tee = _ScoreTee(sys.stdout)
    real_stdout = sys.stdout
    sys.stdout = tee
    sys.argv = [script]
    status, error = "ok", None
    profiler = None
    rss_start = _rss_now()
    if deep:
        import cProfile

        profiler = cProfile.Profile()
    t0, c0 = time.perf_counter(), time.process_time()
    tracer.active = True
    try:
        if profiler:
            profiler.enable()
        runpy.run_path(script, run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (0, None):
            status, error = "error", f"SystemExit({exc.code})"
    except BaseException:  # noqa: BLE001 - report every failure
        status, error = "error", traceback.format_exc()
    finally:
        if profiler:
            profiler.disable()
        tracer.active = False
        script_wall = time.perf_counter() - t0
        script_cpu = time.process_time() - c0
        tee.close_line()
        sys.stdout = real_stdout
    if error:
        print(error, file=sys.stderr, flush=True)
    result = tracer.finalize(script_wall, script_cpu)
    result.update({
        "script": script,
        "status": status,
        "error": error,
        "score": tee.score,
        "stdout_lines": tee.lines,
        "script_wall_s": script_wall,
        "script_cpu_s": script_cpu,
        "rss_start_bytes": rss_start,
        "rss_end_bytes": _rss_now(),
    })
    if profiler:
        result["deep_top_functions"] = _top_functions(profiler)
    return result


def _top_functions(profiler, limit: int = 40) -> list[dict]:
    import pstats

    stats = pstats.Stats(profiler)
    rows = []
    for (filename, line, func), (cc, nc, tt, ct, _callers) in stats.stats.items():
        rows.append({"function": func, "file": os.path.basename(filename), "line": line,
                     "calls": nc, "tottime_s": tt, "cumtime_s": ct})
    rows.sort(key=lambda r: -r["tottime_s"])
    return rows[:limit]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--trajectory", required=True)
    parser.add_argument("--fingerprint-data", action="store_true")
    parser.add_argument("--deep", action="store_true")
    parser.add_argument("--no-hooks", action="store_true")
    parser.add_argument("scripts", nargs="+")
    args = parser.parse_args(argv)

    prepare_pipeline_env(args.trajectory)
    frame_cost = hooks.calibrate_frame_cost()
    tracer = hooks.install(fingerprint_data=args.fingerprint_data) if not args.no_hooks \
        else hooks.Tracer(sys_metrics=False)
    if args.no_hooks:
        hooks.TRACER = None
    boot_wall = time.perf_counter() - BOOT_T0
    results = []
    for script in args.scripts:
        result = run_script(tracer, script, args.deep)
        result["hook_overhead_est_s"] = result["frames"] * frame_cost
        results.append(result)
        sys.stdout.flush()
    payload = {
        "bootstrap_wall_s": boot_wall,
        "bootstrap_cpu_s": BOOT_C0,
        "process_cpu_s": time.process_time(),
        "frame_cost_s": frame_cost,
        "peak_rss_bytes": _peak_rss_self(),
        "hooks": not args.no_hooks,
        "results": results,
        "process_wall_since_bootstrap_s": time.perf_counter() - BOOT_T0,
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    return 0 if all(r["status"] == "ok" for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
