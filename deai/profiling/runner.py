"""Parent side of the profiler: launch pipelines and monitor their processes."""

from __future__ import annotations

import fnmatch
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from deai.common.runtime import thread_env
from deai.common.trajectory import PipelineRef, Trajectory

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class RunOptions:
    mode: str = "subprocess"  # or "inprocess"
    repeat: int = 1
    fingerprint_data: bool = False
    deep: bool = False
    no_hooks: bool = False
    threads: int | None = None
    sample_interval: float = 0.2
    quiet: bool = False
    fail_fast: bool = False
    pipelines: list[str] = field(default_factory=list)  # glob patterns on pipeline ids
    steps: list[int] = field(default_factory=list)


class ProcessMonitor(threading.Thread):
    """Samples RSS, CPU, I/O and threads of a process *tree* (n_jobs workers included).

    On Windows ``children()`` and ``num_threads()`` each cost ~16 ms of CPU
    (they enumerate every process/thread on the machine), so both run only
    every ``CHILD_REFRESH_S``; the cheap counters (RSS, CPU, I/O) of the known
    processes are sampled every ``interval``. The monitor's own CPU time is
    reported as ``monitor_cpu_s``.
    """

    CHILD_REFRESH_S = 2.0

    def __init__(self, pid: int, interval: float):
        super().__init__(daemon=True)
        self.pid, self.interval = pid, interval
        self.stop_event = threading.Event()
        self.peak_tree_rss = 0
        self.max_threads = 0
        self.max_processes = 0
        self.samples = 0
        self.cpu: dict[int, float] = {}
        self.io: dict[int, tuple] = {}
        self.monitor_cpu = 0.0

    def run(self):
        if psutil is None:
            return
        cpu0 = time.thread_time()
        try:
            self._loop()
        finally:
            self.monitor_cpu = time.thread_time() - cpu0

    def _loop(self):
        try:
            root = psutil.Process(self.pid)
        except (psutil.Error, PermissionError):
            return
        procs, next_refresh = [root], 0.0
        while not self.stop_event.is_set():
            now = time.monotonic()
            if now >= next_refresh:
                try:
                    procs = [root] + root.children(recursive=True)
                except (psutil.AccessDenied, PermissionError):
                    procs = [root]
                except psutil.Error:
                    break
                next_refresh = now + self.CHILD_REFRESH_S
                threads = 0
                for p in procs:
                    try:
                        threads += p.num_threads()
                    except (psutil.Error, PermissionError):
                        pass
                self.max_threads = max(self.max_threads, threads)
            elif not root.is_running():
                break
            rss = 0
            for p in procs:
                try:
                    with p.oneshot():
                        rss += p.memory_info().rss
                        ct = p.cpu_times()
                        self.cpu[p.pid] = ct.user + ct.system
                        try:
                            c = p.io_counters()
                            self.io[p.pid] = (getattr(c, "read_chars", c.read_bytes), c.read_bytes,
                                              getattr(c, "write_chars", c.write_bytes),
                                              c.read_count, c.write_count)
                        except (AttributeError, psutil.Error, PermissionError):
                            pass
                except (psutil.Error, PermissionError):
                    continue
            self.peak_tree_rss = max(self.peak_tree_rss, rss)
            self.max_processes = max(self.max_processes, len(procs))
            self.samples += 1
            self.stop_event.wait(self.interval)

    def summary(self) -> dict:
        io = [sum(v[i] for v in self.io.values()) for i in range(5)] if self.io else [None] * 5
        return {
            "peak_tree_rss_bytes": self.peak_tree_rss or None,
            "max_threads": self.max_threads or None,
            "max_processes": self.max_processes or None,
            "tree_cpu_s_sampled": sum(self.cpu.values()) if self.cpu else None,
            "logical_read_bytes": io[0], "disk_read_bytes": io[1], "logical_write_bytes": io[2],
            "read_syscalls": io[3], "write_syscalls": io[4],
            "monitor_samples": self.samples,
            "monitor_cpu_s": self.monitor_cpu,
        }


def select_pipelines(trajectory: Trajectory, opts: RunOptions) -> list[PipelineRef]:
    refs = trajectory.pipelines()
    if opts.steps:
        refs = [r for r in refs if r.step in opts.steps]
    if opts.pipelines:
        refs = [r for r in refs if any(fnmatch.fnmatch(r.pipeline_id, pat) for pat in opts.pipelines)]
    return refs


def _child_env(opts: RunOptions) -> dict:
    env = dict(os.environ)
    env.update(thread_env(opts.threads))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO_ROOT), env.get("PYTHONPATH")]))
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return env


def launch(trajectory: Trajectory, scripts: list[str], opts: RunOptions) -> dict:
    """Run scripts in one child process under the bootstrap; return raw measurements."""
    fd, out_path = tempfile.mkstemp(prefix="deai_profile_", suffix=".json")
    os.close(fd)
    cmd = [sys.executable, "-m", "deai.profiling.bootstrap", "--out", out_path,
           "--trajectory", str(trajectory.folder)]
    if opts.fingerprint_data:
        cmd.append("--fingerprint-data")
    if opts.deep:
        cmd.append("--deep")
    if opts.no_hooks:
        cmd.append("--no-hooks")
    cmd += scripts
    started = time.perf_counter()
    proc = subprocess.Popen(cmd, cwd=trajectory.folder, env=_child_env(opts),
                            stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    monitor = ProcessMonitor(proc.pid, opts.sample_interval)
    monitor.start()
    for line in proc.stdout:
        if not opts.quiet:
            print("    " + line, end="", flush=True)
    returncode = proc.wait()
    wall = time.perf_counter() - started
    monitor.stop_event.set()
    monitor.join(timeout=2)
    try:
        with open(out_path, encoding="utf-8") as fh:
            child = json.load(fh)
    except (OSError, json.JSONDecodeError):
        child = {"results": [], "error": f"child crashed (exit code {returncode})"}
    finally:
        try:
            os.remove(out_path)
        except OSError:
            pass
    return {"wall_s": wall, "returncode": returncode, "child": child, "monitor": monitor.summary()}


def _pipeline_record(ref: PipelineRef, result: dict | None, process: dict, shared_process: bool) -> dict:
    """Merge child-side tracer results with parent-side process measurements."""
    record = {"pipeline_id": ref.pipeline_id, "file": ref.file, "step": ref.step,
              "step_name": ref.step_name, "variant_index": ref.variant_index}
    if result is None:
        record.update({"status": "error", "error": process["child"].get("error", "no result"),
                       "wall_s": process["wall_s"]})
        return record
    stage_wall = dict(result["stage_wall_s"])
    child = process["child"]
    if shared_process:
        wall = result["script_wall_s"]
        stage_wall["startup"] = 0.0
    else:
        wall = process["wall_s"]
        stage_wall["startup"] = max(0.0, wall - result["script_wall_s"])
    mon = process["monitor"]
    record.update({
        "status": result["status"],
        "error": result.get("error"),
        "score": result["score"],
        "wall_s": wall,
        "script_wall_s": result["script_wall_s"],
        "script_cpu_s": result["script_cpu_s"],
        "stage_wall_s": stage_wall,
        "stage_cpu_s": result["stage_cpu_s"],
        "stage_calls": result["stage_calls"],
        "counters": result["counters"],
        "ops": result["ops"],
        "events": result["events"],
        "profiler_overhead_s": result["profiler_overhead_s"] + result.get("hook_overhead_est_s", 0.0),
        "profiler_measured_overhead_s": result["profiler_overhead_s"],
        "hook_overhead_est_s": result.get("hook_overhead_est_s", 0.0),
        "frames": result["frames"],
        "rss_start_bytes": result.get("rss_start_bytes"),
        "rss_end_bytes": result.get("rss_end_bytes"),
        "deep_top_functions": result.get("deep_top_functions"),
        "process": {
            "returncode": process["returncode"],
            "shared": shared_process,
            "peak_rss_bytes": child.get("peak_rss_bytes"),
            "bootstrap_wall_s": child.get("bootstrap_wall_s"),
            "child_cpu_s": child.get("process_cpu_s"),
            **mon,
        },
    })
    cpu = mon.get("tree_cpu_s_sampled") or child.get("process_cpu_s") or result["script_cpu_s"]
    record["cpu_s"] = cpu
    record["cpu_utilization"] = cpu / wall if wall > 0 else None
    return record


def run_trajectory(trajectory: Trajectory, opts: RunOptions) -> list[list[dict]]:
    """Profile the selected pipelines ``opts.repeat`` times; one list per repetition."""
    refs = select_pipelines(trajectory, opts)
    if not refs:
        raise SystemExit("no pipelines selected")
    repetitions = []
    for rep in range(opts.repeat):
        print(f"[deai.profiling] {trajectory.name}: repetition {rep + 1}/{opts.repeat}, "
              f"{len(refs)} pipelines, mode={opts.mode}", flush=True)
        records = []
        if opts.mode == "inprocess":
            process = launch(trajectory, [r.file for r in refs], opts)
            by_script = {res["script"]: res for res in process["child"].get("results", [])}
            for ref in refs:
                records.append(_pipeline_record(ref, by_script.get(ref.file), process, True))
            records_wall = process["wall_s"]
        else:
            records_wall = 0.0
            current_step = None
            for ref in refs:
                if ref.step != current_step:
                    current_step = ref.step
                    print(f"  Step {ref.step}: {ref.step_name}", flush=True)
                process = launch(trajectory, [ref.file], opts)
                results = process["child"].get("results", [])
                record = _pipeline_record(ref, results[0] if results else None, process, False)
                records.append(record)
                records_wall += process["wall_s"]
                score = record.get("score")
                print(f"  -> {ref.pipeline_id}: {record['status']} in {record['wall_s']:.2f}s"
                      + (f", score={score}" if score is not None else ""), flush=True)
                if record["status"] != "ok" and opts.fail_fast:
                    raise SystemExit(f"{ref.pipeline_id} failed:\n{record.get('error')}")
        for record in records:
            record["repetition"] = rep
        repetitions.append(records)
        print(f"[deai.profiling] repetition {rep + 1} finished in {records_wall:.2f}s", flush=True)
    return repetitions
