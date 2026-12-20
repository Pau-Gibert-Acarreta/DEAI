"""Regression coverage for graph merging and dependency pruning across workers."""

import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from pathlib import Path

import pandas as pd

from deai.codeopt.dag_analysis import analyze, attach_profile
from deai.codeopt.rewrite import rewrite_source
from deai.common.trajectory import load_trajectory
from deai.orchestration import cache, dag
from deai.profiling.static_reuse import prefix_dag

ROOT = Path(__file__).resolve().parents[2]


def _single_flight_worker(directory, start, queue):
    folder = Path(directory)
    cache.configure(folder / "cache", min_hits=1, min_seconds=0)
    cache.CONFIG.min_gain_ratio = float("inf")
    dag.begin_pipeline({})
    start.wait(10)
    node = {"id": "shared", "operation": "fixture", "parents": [], "arguments": {}}

    def compute():
        with (folder / "computations").open("a") as log:
            log.write("computed\n")
        time.sleep(0.35)
        return pd.DataFrame({"value": [42]})

    result = dag._evaluate(node, compute, lambda: True, single_flight=True)
    queue.put((result.value.tolist(), dag.NODES["shared"]["single_flight_hits"]))


class DagTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "advisory file locking is POSIX-specific")
    def test_concurrent_requests_share_a_single_producer(self):
        with tempfile.TemporaryDirectory() as directory:
            ctx = multiprocessing.get_context("spawn")
            start = ctx.Barrier(2)
            queue = ctx.Queue()
            workers = [ctx.Process(target=_single_flight_worker, args=(directory, start, queue))
                       for _ in range(2)]
            for worker in workers:
                worker.start()
            try:
                results = [queue.get(timeout=15) for _ in workers]
            finally:
                for worker in workers:
                    worker.join(5)
                    if worker.is_alive():
                        worker.terminate()
                        worker.join()
            self.assertTrue(all(result[0] == [42] for result in results))
            self.assertEqual(sum(result[1] for result in results), 1)
            self.assertEqual((Path(directory) / "computations").read_text().splitlines(), ["computed"])

    def test_dynamic_graph_prunes_read_and_preserves_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            rows = 200_000
            pd.DataFrame({"value": range(rows), "text": ["shared input"] * rows}).to_csv(
                folder / "data.csv", index=False,
            )
            steps = []
            for index, seed in enumerate((42, 42, 42, 43), start=1):
                file = f"pipeline_{index}_1.py"
                (folder / file).write_text(
                    "import pandas as pd\n"
                    "from unittest.mock import patch\n"
                    "from deai.orchestration import cache\n"
                    "with patch.object(cache.CONFIG, 'min_gain_ratio', float('inf')):\n"
                    "    frame = pd.read_csv('data.csv')\n"
                    f"    frame = frame.sample(n=20, random_state={seed})\n"
                    "print('Final Validation Score:', frame.value.sum())\n",
                    encoding="utf-8",
                )
                steps.append({"step": index, "pipelines": [file]})
            (folder / "trajectory.json").write_text(json.dumps({"steps": steps}), encoding="utf-8")

            static = prefix_dag([load_trajectory(folder)])
            self.assertGreater(static["shared_nodes"], 0)
            for node in static["nodes"]:
                self.assertTrue(all(parent < node["id"] for parent in node["parents"]))

            def run(output, *options):
                return subprocess.run(
                    [sys.executable, "-m", "deai.optimize", "run", str(folder),
                     "--out", str(folder / output), "--cache-dir", os.path.relpath(folder / "cache", ROOT), *options],
                    cwd=ROOT, check=True, capture_output=True, text=True, timeout=90,
                )

            run("baseline", "--config", "baseline")
            run("optimized", "--only", "dag", "--cache-min-seconds", "0",
                "--baseline", str(folder / "baseline" / "results.json"))
            result = json.loads((folder / "optimized" / "results.json").read_text())
            graph = json.loads((folder / "optimized" / "dag.json").read_text())
            self.assertTrue(result["summary"]["score_parity"])
            self.assertTrue(result["summary"]["ranking_preserved"])
            self.assertEqual(result["summary"]["rollbacks"], 0)
            samples = {node["arguments"]["random_state"]: node for node in graph["nodes"]
                       if node["operation"] == "sample"}
            self.assertEqual(samples[42]["computations"], 2)
            self.assertEqual(samples[42]["hits"], 1)
            self.assertEqual(samples[43]["computations"], 1)
            self.assertEqual(samples[42]["parents"], samples[43]["parents"])
            self.assertEqual(graph["read_dependencies_skipped"], 1)
            self.assertEqual(len({entry["pid"] for entry in result["results"]}), len(steps))

    def test_parquet_cache_isolated_from_mutations_and_invalidated_by_input_change(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            path = folder / "data.parquet"
            frame = pd.DataFrame({"value": [10, 20, 30, 40]})
            frame.to_parquet(path)
            reader = dag._wrap_reader(pd.read_parquet, "read_parquet")
            sample = {"n": 2, "random_state": 5}

            def read():
                return dag.read_sample(reader, "read_parquet", path, {}, sample)

            config = cache._Config()
            with patch.object(cache, "CONFIG", config), patch.object(dag, "NODES", {}):
                cache.configure(folder / "cache", min_hits=1, min_seconds=0)
                cache.CONFIG.min_gain_ratio = float("inf")
                first = read()
                first.iloc[0, 0] = -1
                pd.testing.assert_frame_equal(read(), frame.sample(**sample))
                self.assertEqual(sum(node["hits"] for node in dag.NODES.values()), 1)
                frame["value"] += 100
                frame.to_parquet(path)
                pd.testing.assert_frame_equal(read(), frame.sample(**sample))
                self.assertEqual(len(dag.NODES), 4)

    def test_operator_passes_reach_worker_and_preserve_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            path = folder / "data.csv"
            frame = pd.DataFrame({"value": [10, None, 30, 40]})
            frame.to_csv(path, index=False)
            source = (
                "import pandas as pd\n"
                "def prepare():\n"
                "    frame = pd.read_csv(PATH)\n"
                "    frame = frame.dropna(subset=['value']).dropna(subset=['value'])\n"
                "    frame = frame.sample(n=2, random_state=5)\n"
                "    return frame.reset_index(drop=True)\n"
            )
            script = folder / "pipeline.py"
            script.write_text(source)
            (folder / "trajectory.json").write_text(json.dumps({"steps": [{"step": 1, "pipelines": ["pipeline"]}]}))
            trajectory = load_trajectory(folder)
            policy = analyze([trajectory])
            self.assertEqual(policy["elided_operations"], 1)
            self.assertEqual(policy["sample_index_fusions"], 1)
            self.assertEqual(policy["regions"], 1)
            self.assertEqual(analyze([trajectory], ("cse", "prune"))["sample_index_fusions"], 0)
            self.assertEqual(analyze([trajectory], ("cse", "prune"))["fused_nodes"], 0)
            self.assertEqual(analyze([trajectory], ("deduplicate",))["elided_operations"], 1)
            self.assertFalse(any(node["materialize"] for node in analyze([trajectory], ())["nodes"]))

            rewritten, applied, errors = rewrite_source(source, script, ("dag",))
            self.assertEqual(applied, {"dag": [3]})
            self.assertFalse(errors)
            expected = pd.read_csv(path).dropna(subset=["value"]).sample(n=2, random_state=5).reset_index(drop=True)
            config = cache._Config()
            wrapped = dag._wrap_reader(pd.read_csv, "read_csv")
            with (patch.object(cache, "CONFIG", config), patch.object(dag, "NODES", {}),
                  patch.object(dag, "POLICY", {}), patch.object(pd, "read_csv", wrapped)):
                cache.configure(folder / "cache", min_hits=1, min_seconds=0)
                cache.CONFIG.min_gain_ratio = float("inf")
                dag.begin_pipeline(policy["policies"][str(trajectory.folder)]["pipeline"])
                globals_ = {"PATH": path}
                exec(rewritten, globals_)
                pd.testing.assert_frame_equal(globals_["prepare"](), expected)
                pd.testing.assert_frame_equal(globals_["prepare"](), expected)
                self.assertEqual(sum(node["sample_index_fusions"] for node in dag.NODES.values()), 1)
                self.assertEqual(sum(node["elided"] for node in dag.NODES.values()), 1)
                self.assertEqual(sum(node["pruned"] for node in dag.NODES.values()), 1)
                self.assertEqual(len(list((folder / "cache").glob("*.arrow"))), 1)

    def test_existing_parquet_rule_fuses_under_dag_with_safe_index_fallback(self):
        for stored_index in (False, True):
            with self.subTest(stored_index=stored_index), tempfile.TemporaryDirectory() as directory:
                folder = Path(directory)
                frame = pd.DataFrame({"value": [10, 20, 30, 40]})
                if stored_index:
                    frame.index = pd.Index(["a", "b", "c", "d"], name="original")
                path = folder / "data.parquet"
                frame.to_parquet(path)
                reader = dag._wrap_reader(pd.read_parquet, "read_parquet")
                operators = [("sample", {"n": 2, "random_state": 5}), ("reset_index", {"drop": True})]
                policy = {"site": {"materialize": [False, False, True], "sample_index": [2], "prune": True}}
                conditional = [("sample_if_fraction", {"frac": 0.5, "random_state": 5})]
                full = [("sample_if_fraction", {"frac": 1.0, "random_state": 5})]
                cases = (
                    (operators, policy["site"], frame.sample(n=2, random_state=5).reset_index(drop=True), True),
                    (conditional, {"materialize": [False, True]}, frame.sample(frac=0.5, random_state=5)
                     .reset_index(drop=True), True),
                    (full, {"materialize": [False, True]}, frame, False),
                )
                for operations, site_policy, expected, can_push_down in cases:
                    config = cache._Config()
                    with (patch.object(cache, "CONFIG", config), patch.object(dag, "NODES", {}),
                          patch.object(dag, "POLICY", {}), patch.object(dag, "PARQUET_PUSHDOWN", True)):
                        cache.configure(folder / "cache")
                        dag.begin_pipeline({"site": site_policy})
                        actual = dag.run_region(reader, "read_parquet", path, {}, operations, "site")
                        pd.testing.assert_frame_equal(actual, expected)
                        self.assertEqual(sum(node["parquet_pushdowns"] for node in dag.NODES.values()),
                                         can_push_down and not stored_index)


    def test_housing_region_reuses_normalized_parquet_output_with_r4_enabled(self):
        import ast

        housing = ROOT / "nyc_housing_students" / "pipeline_1_1.py"
        tree = ast.parse(housing.read_text(encoding="utf-8"))
        helper = next(stmt for stmt in tree.body
                      if isinstance(stmt, ast.FunctionDef) and stmt.name == "clean_bbl_to_int")
        source = "import pandas as pd\nimport numpy as np\n" + ast.unparse(helper) + "\n" + (
            "def prepare(path):\n"
            "    frame = pd.read_parquet(path)\n"
            "    frame = frame.sample(frac=1.0, random_state=42)\n"
            "    frame['bbl_int'] = clean_bbl_to_int(frame)\n"
            "    frame = frame[frame['bbl_int'] > 0].copy()\n"
            "    frame['insp_dt'] = pd.to_datetime(frame['inspectiondate'], errors='coerce', utc=True).dt.tz_localize(None)\n"
            "    frame = frame[frame['insp_dt'].notna()].copy()\n"
            "    return frame\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            original = folder / "pipeline.py"
            original.write_text(source)
            (folder / "trajectory.json").write_text(json.dumps({"steps": [{"step": 1, "pipelines": ["pipeline"]}]}))
            path = folder / "input.parquet"
            pd.DataFrame({
                "bbl": ["1000010001", None, "invalid", "1000010002"],
                "boroid": [None, "MANHATTAN", None, None],
                "block": [1, 2, 1, 1],
                "lot": [1, 2, 1, 2],
                "inspectiondate": ["2020-03-01T04:30:00+02:00", "2020-03-02", "2020-03-03", "bad"],
            }).to_parquet(path)
            trajectory = load_trajectory(folder)
            graph = analyze([trajectory])
            self.assertEqual(graph["max_chain_length"], 6)
            self.assertEqual(graph["fuse_bbl_filter"], 1)
            self.assertEqual(graph["fuse_date_filter"], 1)
            without_fusion = analyze([trajectory], ("cse", "fuse", "prune"))
            self.assertEqual(without_fusion["fuse_bbl_filter"], 0)
            self.assertEqual(without_fusion["fuse_date_filter"], 0)
            policy = graph["policies"][str(trajectory.folder)]["pipeline"]
            before = {}
            exec(compile(source, str(original), "exec"), before)
            expected = before["prepare"](path)

            rewritten, applied, errors = rewrite_source(source, original, ("dag", "R4"))
            self.assertEqual(set(applied), {"dag", "R4"})
            self.assertFalse(errors)
            target = folder / "optimized.py"
            target.write_text(rewritten)
            observed = {}
            reader = dag._wrap_reader(pd.read_parquet, "read_parquet")
            with (patch.object(cache, "CONFIG", cache._Config()), patch.object(dag, "NODES", {}),
                  patch.object(dag, "POLICY", {}), patch.object(pd, "read_parquet", reader)):
                cache.configure(folder / "cache", min_hits=1, min_seconds=0)
                cache.CONFIG.min_gain_ratio = float("inf")
                dag.begin_pipeline(policy)
                exec(compile(rewritten, str(target), "exec"), observed)
                for _ in range(2):
                    pd.testing.assert_frame_equal(observed["prepare"](path), expected, check_exact=True)
                operators = {node["operation"]: node for node in dag.NODES.values()}
                self.assertEqual(operators["normalize_bbl"]["computations"], 0)
                self.assertEqual(operators["normalize_utc_date"]["computations"], 0)
                self.assertEqual(operators["filter_notna"]["hits"], 1)
                self.assertEqual(operators["filter_positive"]["fuse_bbl_filter"], 1)
                self.assertEqual(operators["filter_notna"]["fuse_date_filter"], 1)
                if int(pd.__version__.split(".", 1)[0]) >= 3:
                    self.assertEqual(operators["filter_positive"]["cow_filter"], 1)
                    self.assertEqual(operators["filter_notna"]["cow_filter"], 1)
                self.assertEqual(operators["read_parquet"]["computations"], 1)

    def test_fused_date_filter_keeps_index_order_and_copy_isolation(self):
        frame = pd.DataFrame({"value": [1, 2, 3], "raw": [
            "2020-03-01T04:30:00+02:00", "bad", "2020-03-02T04:30:00+02:00"]}, index=[8, 8, 2])
        before = ("normalize_utc_date", {"column": "date", "source": "raw"})
        after = ("filter_notna", {"column": "date"})
        expected = dag.apply_operator(dag.apply_operator(frame.copy(), *before), *after)
        for cow in (False, int(pd.__version__.split(".", 1)[0]) >= 3):
            actual, fused = dag._apply_filter_fusion(frame, "fuse_date_filter", before, after, None, cow)
            self.assertTrue(fused)
            pd.testing.assert_frame_equal(actual, expected, check_exact=True)
            actual.iloc[0, 0] = 100
            self.assertEqual(frame.iloc[0, 0], 1)
        frame["date"] = 0
        expected = dag.apply_operator(dag.apply_operator(frame.copy(), *before), *after)
        actual, fused = dag._apply_filter_fusion(frame, "fuse_date_filter", before, after, None, False)
        self.assertFalse(fused)
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)

    def test_home_credit_path_aliases_follow_the_configured_root(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "settings.py").write_text(
                'DATA_ROOT = Path(os.environ.get("HC_DATA_ROOT", Path(__file__).parent / "input")).resolve()'
            )
            (folder / "a.py").write_text('import pandas as pd\napp = pd.read_parquet("./input/lake/application")')
            (folder / "b.py").write_text(
                'import pandas as pd\nfrom settings import DATA_ROOT\n'
                'LAKE = DATA_ROOT / "lake"\napp = pd.read_parquet(LAKE / "application")'
            )
            (folder / "trajectory.json").write_text(json.dumps({"steps": [
                {"step": 1, "pipelines": ["a.py", "b.py"]},
            ]}))
            trajectory = load_trajectory(folder)
            with patch.dict(os.environ, {"HC_DATA_ROOT": str(folder / "input")}):
                self.assertEqual(analyze([trajectory])["shared_nodes"], 1)
            with patch.dict(os.environ, {"HC_DATA_ROOT": str(folder / "alternate")}):
                self.assertEqual(analyze([trajectory])["shared_nodes"], 0)

    def test_profile_cost_is_based_on_exclusive_time_per_call(self):
        plan = {"sites": [{"pipeline": "a"}, {"pipeline": "b"}],
                "nodes": [{"operation": "sample", "sites": [0, 1]}]}
        profile = {"pipelines": [
            {"pipeline_id": "a", "ops": [{"op": "pandas.NDFrame.sample", "excl_s": 6, "calls": 3}]},
            {"pipeline_id": "b", "ops": [{"op": "pandas.NDFrame.sample", "excl_s": 4, "calls": 1}]},
        ]}
        attach_profile(plan, profile)
        self.assertEqual(plan["profiled_nodes"], 1)
        self.assertEqual(plan["estimated_repeat_s"], 2)
        self.assertEqual(plan["nodes"][0]["estimated_compute_s"], 6)

    def test_rewriter_keeps_assignments_visible_to_exception_handlers(self):
        source = (
            "import pandas as pd\n"
            "try:\n"
            "    frame = pd.read_csv('a.csv')\n"
            "    frame = frame.drop(columns=['missing'])\n"
            "except KeyError:\n"
            "    print(len(frame))\n"
        )
        _, applied, errors = rewrite_source(source, Path("pipeline.py"), ("dag",))
        self.assertEqual(applied, {})
        self.assertEqual(errors, {})

    def test_rewriter_normalizes_columns_in_a_guarded_auxiliary_loader(self):
        source = (
            "import pandas as pd\n"
            "def safe_load_aux_bbl():\n"
            "    try:\n"
            "        frame = pd.read_parquet('a.parquet')\n"
            "        frame.columns = [c.lower().replace(' ', '_') for c in frame.columns]\n"
            "        return frame\n"
            "    except Exception:\n"
            "        return None\n"
        )
        rewritten, applied, errors = rewrite_source(source, Path("pipeline.py"), ("dag",))
        self.assertIn("normalize_column_names", rewritten)
        self.assertIn("dag", applied)
        self.assertEqual(errors, {})
        original = pd.DataFrame([[3, 4]], columns=["A B", "UPPER_case"])
        expected = pd.DataFrame([[3, 4]], columns=["a_b", "upper_case"])
        pd.testing.assert_frame_equal(
            dag.apply_operator(original.copy(), "normalize_column_names", {}), expected
        )

        observable = source.replace("return None", "return frame")
        _, applied, errors = rewrite_source(observable, Path("pipeline.py"), ("dag",))
        self.assertEqual(applied, {})
        self.assertEqual(errors, {})

    def test_rewriter_preserves_dependent_or_unseeded_samples(self):
        for arguments in ("n=len(frame), random_state=42", "n=1", "random_state=frame"):
            source = f"import pandas as pd\nframe = pd.read_csv('a.csv')\nframe = frame.sample({arguments})"
            _, applied, errors = rewrite_source(source, Path("pipeline.py"), ("dag",))
            self.assertEqual(applied, {})
            self.assertEqual(errors, {})
