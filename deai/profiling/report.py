"""Write profiles as JSON + CSV + Markdown and print a terminal summary."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from . import stages as S

SCHEMA_VERSION = 1


def _mb(value):
    return f"{value / 2**20:,.0f} MB" if value else "n/a"


def _pct(value):
    return f"{100 * value:5.1f}%" if value is not None else "  n/a"


def _sec(value):
    return f"{value:,.2f}s" if value is not None else "n/a"


def _table(headers, rows) -> str:
    rows = [[str(c) for c in r] for r in rows]
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    line = "| " + " | ".join(h.ljust(w) for h, w in zip(headers, widths)) + " |"
    sep = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    body = ["| " + " | ".join(c.ljust(w) for c, w in zip(r, widths)) + " |" for r in rows]
    return "\n".join([line, sep, *body])


def _write_csv(path: Path, rows: list[dict], fields: list[str]):
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fields})


def write_reports(profile: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "profile.json").write_text(json.dumps(profile, indent=1, default=str), encoding="utf-8")
    pipelines = profile["pipelines"]

    pipe_rows = []
    for p in pipelines:
        row = {k: p.get(k) for k in ("pipeline_id", "step", "status", "score", "wall_s", "wall_s_std",
                                     "cpu_s", "cpu_utilization", "profiler_overhead_s")}
        proc = p.get("process", {})
        row.update({"peak_rss_mb": (proc.get("peak_rss_bytes") or 0) / 2**20,
                    "peak_tree_rss_mb": (proc.get("peak_tree_rss_bytes") or 0) / 2**20,
                    "max_threads": proc.get("max_threads"),
                    "logical_read_mb": (proc.get("logical_read_bytes") or 0) / 2**20,
                    "disk_read_mb": (proc.get("disk_read_bytes") or 0) / 2**20})
        for st in S.ALL_STAGES:
            row[f"{st}_s"] = (p.get("stage_wall_s") or {}).get(st)
        pipe_rows.append(row)
    _write_csv(out_dir / "pipelines.csv", pipe_rows, list(pipe_rows[0].keys()) if pipe_rows else [])

    stage_rows = []
    for p in pipelines:
        for st in S.ALL_STAGES:
            counters = (p.get("counters") or {}).get(st, {})
            stage_rows.append({"pipeline_id": p["pipeline_id"], "step": p["step"], "stage": st,
                               "wall_s": (p.get("stage_wall_s") or {}).get(st),
                               "cpu_s": (p.get("stage_cpu_s") or {}).get(st),
                               "traced_calls": (p.get("stage_calls") or {}).get(st),
                               "counters": json.dumps(counters, default=str) if counters else ""})
    _write_csv(out_dir / "stages.csv", stage_rows,
               ["pipeline_id", "step", "stage", "wall_s", "cpu_s", "traced_calls", "counters"])

    op_rows = [dict(op, pipeline_id=p["pipeline_id"]) for p in pipelines for op in (p.get("ops") or [])]
    _write_csv(out_dir / "ops.csv", op_rows,
               ["pipeline_id", "stage", "op", "calls", "excl_s", "incl_s", "cpu_excl_s"])

    ev_rows = [dict(ev, pipeline_id=p["pipeline_id"], step=p["step"])
               for p in pipelines for ev in (p.get("events") or [])]
    _write_csv(out_dir / "reuse_events.csv", ev_rows,
               ["pipeline_id", "step", "kind", "op", "key", "data_key", "t_end", "wall_s", "rows", "cols",
                "bytes_on_disk", "in_memory_bytes", "path", "params"])

    static = profile["analysis"].get("reuse_static")
    if static:
        _write_csv(out_dir / "static_reuse.csv", static["per_pipeline"],
                   list(static["per_pipeline"][0].keys()) if static["per_pipeline"] else [])

    (out_dir / "summary.md").write_text(render_markdown(profile), encoding="utf-8")
    return out_dir


def render_markdown(profile: dict) -> str:
    meta, sysinfo, an = profile["meta"], profile["system"], profile["analysis"]
    s, m, q = an["summary"], an["metrics"], an["quality"]
    out = [f"# Profile: {meta['trajectory']}",
           "",
           f"- Host: `{sysinfo['hostname']}`, {sysinfo['os']} {sysinfo['os_release']}, {sysinfo['cpu_model']} "
           f"({sysinfo.get('physical_cpus')} cores / {sysinfo['logical_cpus']} threads), "
           f"RAM {_mb(sysinfo.get('total_ram_bytes'))}, Python {sysinfo['python']}",
           f"- Run: {meta['created']}, mode `{meta['mode']}`, repetitions {meta['repeat']}, "
           f"data fingerprints {'on' if meta['fingerprint_data'] else 'off'}, "
           f"thread cap {meta['threads'] or 'none'}",
           f"- Workload env: `{meta['workload_env'] or {}}`",
           "",
           "## Headline metrics",
           "",
           _table(["metric", "value"], [
               ["trajectory wall time (sum of pipelines)", _sec(s["total_wall_s"])],
               ["pipelines (failed)", f"{s['pipelines']} ({s['failed']})"],
               ["CPU utilization (cpu/wall)", f"{s['cpu_utilization']:.2f}" if s["cpu_utilization"] else "n/a"],
               ["peak RAM, single pipeline (process / process tree)",
                f"{_mb(s['peak_rss_bytes_max'])} / {_mb(s['peak_tree_rss_bytes_max'])}"],
               [f"best score ({profile['meta']['metric']})", f"{q['best_score']} ({q['best_pipeline']})"],
               ["speedup vs baseline", f"{m['trajectory_speedup_vs_baseline']:.3f}x"
                if m["trajectory_speedup_vs_baseline"] else "n/a (no baseline given)"],
               ["predictive quality invariance / ranking preserved",
                f"{m['predictive_quality_invariance']} / {m['ranking_preserved']}"],
               ["potential cache hit ratio (fingerprinted events)", _pct(m["cache_hit_ratio_potential"])],
               ["profiler overhead fraction", _pct(m["profiler_overhead_fraction"])],
           ]),
           "",
           "## Where the time goes (stage breakdown)",
           "",
           _table(["stage", "group", "wall", "share", "cpu/wall", "traced calls"], [
               [r["stage"], r["group"], _sec(r["wall_s"]), _pct(r["share"]),
                f"{r['cpu_per_wall']:.2f}" if r["cpu_per_wall"] else "", r["traced_calls"]]
               for r in an["stages"]["stages"]]),
           "",
           _table(["stage group", "wall", "share"],
                  [[g["group"], _sec(g["wall_s"]), _pct(g["share"])] for g in an["stages"]["groups"]]),
           "",
           "## Per-stage workload counters",
           ""]
    c = an["counters"]
    io = c.get(S.IO_READ, {})
    tr = c.get(S.TRAIN, {})
    pr = c.get(S.PREDICT, {})
    pp = c.get(S.PREPROCESS, {})
    sp = c.get(S.SPLIT, {})
    out += [_table(["counter", "value"], [
        ["files read / bytes on disk", f"{io.get('files_read', 0):.0f} / {_mb(io.get('bytes_on_disk'))}"],
        ["rows read / in-memory size of loaded frames",
         f"{io.get('rows_read', 0):,.0f} / {_mb(io.get('in_memory_bytes'))}"],
        ["OS read counters during I/O, lower bound (logical / disk)",
         f"{_mb(io.get('logical_read_bytes'))} / {_mb(io.get('disk_read_bytes'))}"],
        ["fit calls (train) / rows fitted", f"{tr.get('fit_calls', 0):.0f} / {tr.get('fit_rows', 0):,.0f}"],
        ["max features seen by a model", f"{tr.get('fit_max_features', 0):.0f}"],
        ["predict calls / rows predicted", f"{pr.get('predict_calls', 0):.0f} / {pr.get('predict_rows', 0):,.0f}"],
        ["transformer fit / fit_transform / transform calls",
         f"{pp.get('fit_calls', 0):.0f} / {pp.get('fit_transform_calls', 0):.0f} / {pp.get('transform_calls', 0):.0f}"],
        ["preprocess: explicit traced ops vs residual python/pandas",
         f"{_sec(pp.get('explicit_ops_s'))} vs {_sec(pp.get('residual_s'))}"],
        ["CV splitters created / folds", f"{sp.get('splits_created', 0):.0f} / {sp.get('n_folds', 0):.0f}"],
    ]), "",
        "## Hottest operations (exclusive time, all pipelines)", "",
        _table(["stage", "operation", "calls", "time", "share", "cpu/wall", "pipelines"], [
            [o["stage"], o["op"], o["calls"], _sec(o["excl_s"]), _pct(o["share"]),
             f"{o['cpu_excl_s'] / o['excl_s']:.2f}" if o["excl_s"] else "", o["pipelines"]]
            for o in an["top_ops"][:20]]),
        "",
        "## Steps", "",
        _table(["step", "name", "pipelines", "sum", "max", "min"], [
            [r["step"], r["name"], r["pipelines"], _sec(r["sum_wall_s"]), _sec(r["max_wall_s"]),
             _sec(r["min_wall_s"])] for r in an["steps"]]),
        "",
        "## Reuse potential", ""]
    rd = an["reuse_dynamic"]
    out.append(_table(["event", "events", "unique", "duplicates", "dup. time", "share of trajectory",
                       "within step / across steps / same pipeline"], [
        [kind, k["events"], k["unique"], k["duplicates"], _sec(k["duplicate_s"]),
         _pct(k["duplicate_share_of_trajectory"]),
         f"{k['dup_within_step']} / {k['dup_across_steps']} / {k['dup_within_pipeline']}"]
        for kind, k in rd["by_kind"].items()]))
    pr_ = rd["prefix_reuse"]
    out += ["",
            f"- **Prefix cache upper bound:** {_sec(pr_['saved_s'])} ({_pct(pr_['share_of_trajectory']).strip()} of "
            f"trajectory time) across {pr_['shared_prefix_nodes']} shared prefix nodes "
            f"(deepest shared prefix: {pr_['deepest_shared_prefix']} events).",
            f"- **Warm workers** (no repeated interpreter start + imports): save up to "
            f"{_sec(rd['warm_worker_saving_s'])} ({_pct(rd['warm_worker_saving_share']).strip()}).",
            ]
    if not meta["fingerprint_data"]:
        out.append("- Data fingerprints were off: only file reads are keyed. Re-run with "
                   "`--fingerprint-data` to detect identical split/fit/transform inputs.")
    st = an.get("reuse_static")
    if st:
        out += ["", "### Static code overlap (AST)", "",
                _table(["pair set", "pairs", "mean shared prefix", "mean statement similarity"], [
                    [name, st[name]["pairs"], _pct(st[name].get("mean_prefix_share")),
                     _pct(st[name].get("mean_statement_similarity"))]
                    for name in ("within_step", "consecutive_steps", "all_pairs")]),
                "",
                f"- {_pct(st['statements_shared_share']).strip()} of all statements appear in more than one "
                f"pipeline; {st['distinct_import_blocks']} distinct import blocks for {st['pipelines']} pipelines.",
                "- Functions shared verbatim: " + ", ".join(
                    f"`{'/'.join(f['names'])}` ({f['pipelines']}x)" for f in st["shared_functions"][:8]),
                "- Most frequent calls: " + ", ".join(f"`{n}` {c}" for n, c in st["top_calls"][:15])]
    par = an["parallelism"]
    out += ["", "## Inter-pipeline parallelism (projected from measured costs, step barriers)", "",
            _table(["workers", "makespan", "projected speedup", "worker idle fraction"], [
                [r["workers"], _sec(r["makespan_s"]), f"{r['projected_speedup']:.2f}x",
                 _pct(r["worker_idle_fraction"])] for r in par["by_workers"]]),
            "",
            f"- Critical path {_sec(par['critical_path_s'])}: at most "
            f"{par['max_speedup_unlimited_workers']:.2f}x from parallel execution alone.",
            "", "## Pipelines", "",
            _table(["pipeline", "step", "status", "score", "wall", "±", "peak RAM", "cpu/wall",
                    "top stage"], [
                [p["pipeline_id"], p["step"], p["status"], p.get("score"), _sec(p.get("wall_s")),
                 _sec(p.get("wall_s_std")), _mb((p.get("process") or {}).get("peak_rss_bytes")),
                 f"{p['cpu_utilization']:.2f}" if p.get("cpu_utilization") else "",
                 max((p.get("stage_wall_s") or {"-": 0}).items(), key=lambda kv: kv[1] or 0)[0]]
                for p in profile["pipelines"]]),
            ""]
    if q["failed_pipelines"]:
        out += [f"**Failed:** {', '.join(q['failed_pipelines'])}", ""]
    if q["nondeterministic_pipelines"]:
        out += [f"**Non-deterministic scores across repetitions:** {', '.join(q['nondeterministic_pipelines'])}", ""]
    return "\n".join(out)


def print_summary(profile: dict, out_dir: Path):
    an = profile["analysis"]
    s = an["summary"]
    print("\n" + "=" * 72)
    print(f"{profile['meta']['trajectory']}: {s['pipelines']} pipelines, total {_sec(s['total_wall_s'])}, "
          f"peak RAM {_mb(s['peak_tree_rss_bytes_max'] or s['peak_rss_bytes_max'])}")
    print(_table(["stage", "wall", "share"], [[r["stage"], _sec(r["wall_s"]), _pct(r["share"])]
                                              for r in an["stages"]["stages"]]))
    rd = an["reuse_dynamic"]
    print(f"prefix-cache upper bound: {_sec(rd['prefix_reuse']['saved_s'])} "
          f"({_pct(rd['prefix_reuse']['share_of_trajectory']).strip()}), "
          f"warm-worker saving: {_sec(rd['warm_worker_saving_s'])}, "
          f"potential cache hit ratio: {_pct(rd['potential_cache_hit_ratio']).strip()}")
    print(f"reports written to {out_dir}")
