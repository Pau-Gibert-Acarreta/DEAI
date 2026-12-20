"""Exercise the DAG and the original optimizer through the CLI and worker."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


class CombinedOptimizerTests(unittest.TestCase):
    def run_optimizer(self, folder, name, *options):
        output = folder / name
        command = [
            sys.executable, "-m", "deai.optimize", "run", str(folder),
            "--out", str(output), "--cache-dir", str(output / "cache"), *options,
        ]
        run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=90)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        return json.loads((output / "results.json").read_text())

    def test_dag_shares_output_with_legacy_rewrites_cache_and_warm_workers(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            pd.DataFrame({"value": range(300_000), "key": [0, 1, 2] * 100_000}).to_parquet(
                folder / "data.parquet", row_group_size=20_000,
            )
            pd.DataFrame({"offset": [3, 5, 7]}).to_json(folder / "offsets.json")
            steps = []
            for step in (1, 2):
                script = f"pipeline_{step}_1.py"
                (folder / script).write_text(
                    "import pandas as pd\n"
                    "from sklearn.ensemble import RandomForestRegressor\n"
                    "from sklearn.preprocessing import StandardScaler\n"
                    "from unittest.mock import patch\n"
                    "from deai.orchestration import cache\n"
                    "with patch.object(cache.CONFIG, 'min_gain_ratio', float('inf')):\n"
                    "    frame = pd.read_parquet('data.parquet')\n"
                    "    frame = frame.sample(n=20_000, random_state=42).reset_index(drop=True)\n"
                    "    offsets = pd.read_json('offsets.json')\n"
                    "labels = frame['key'].map({0: 'NYC', 1: 'LA', 2: 'NYC'})\n"
                    "features = frame[['key']].head(100)\n"
                    "model = RandomForestRegressor(n_estimators=5, n_jobs=1, random_state=42)\n"
                    "model.fit(features, frame['value'].head(100))\n"
                    "score = int(frame['value'].sum() + labels.str.lower().str.contains('nyc').sum())\n"
                    "score += int(offsets['offset'].sum()) + float(model.predict(features).sum())\n"
                    f"print('Final Validation Score:', score + {step})\n",
                    encoding="utf-8",
                )
                steps.append({"step": step, "pipelines": [script]})
            (folder / "trajectory.json").write_text(json.dumps({"steps": steps}), encoding="utf-8")

            baseline = self.run_optimizer(folder, "baseline", "--config", "baseline")
            optimized = self.run_optimizer(
                folder, "combined", "--only", "dag,R1,R2,R3,R4,R6,cache,warm", "--threads", "2",
                "--cache-min-hits", "1", "--cache-min-seconds", "0",
                "--baseline", str(folder / "baseline" / "results.json"),
            )
            self.assertEqual([r["score"] for r in optimized["results"]],
                             [r["score"] for r in baseline["results"]])
            self.assertTrue(optimized["summary"]["ranking_preserved"])
            self.assertEqual(optimized["summary"]["rollbacks"], 0)
            self.assertEqual(len({r["pid"] for r in optimized["results"]}), 1)
            self.assertTrue(all({"cache", "dag"} <= set(worker["patches"])
                                for worker in optimized["worker_setup"]))
            self.assertEqual(optimized["summary"]["dag"]["parquet_pushdowns"], 1)
            self.assertEqual(optimized["summary"]["dag"]["read_dependencies_skipped"], 1)
            for rules in optimized["rewrites"].values():
                self.assertEqual(rules, {"dag": 1, "R3": 1, "R4": 1, "R6": 1})
            for result in optimized["results"]:
                self.assertEqual(result["counters"]["helpers"]["map.fast"], 1)
                self.assertEqual(result["counters"]["patches"]["forest_fit.threads"], 1)
            # One hit is the DAG result. The other is read_json through the original cache.
            self.assertEqual(optimized["results"][1]["counters"]["cache"]["hits"], 2)

    def test_elo_sampling_reuses_sorted_rows_and_pushes_down_conversion(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            pd.DataFrame({"value": range(1000)}).to_parquet(folder / "cards.parquet")
            (folder / "settings.py").write_text("SAMPLE_FRACTION = 0.2\nSAMPLE_SEED = 42\n")
            pipelines = ["pipeline_1_1.py", "pipeline_1_2.py"]
            script = """import numpy as np
import pandas as pd
from settings import SAMPLE_FRACTION, SAMPLE_SEED
from deai.orchestration import cache

cache.CONFIG.min_gain_ratio = float("inf")
train = pd.read_parquet("cards.parquet")
if SAMPLE_FRACTION < 1:
    rows = np.sort(np.random.default_rng(SAMPLE_SEED).choice(
        len(train), size=round(len(train) * SAMPLE_FRACTION), replace=False))
    train = train.iloc[rows].reset_index(drop=True)
print("Final Validation Score:", int((train["value"] * (train.index + 1)).sum()))
"""
            for name in pipelines:
                (folder / name).write_text(script)
            (folder / "trajectory.json").write_text(json.dumps({"steps": [{"step": 1, "pipelines": pipelines}]}))

            self.run_optimizer(folder, "baseline", "--config", "baseline")
            result = self.run_optimizer(
                folder, "combined", "--only", "dag,R2,cache,warm",
                "--cache-min-hits", "1", "--cache-min-seconds", "0",
                "--baseline", str(folder / "baseline" / "results.json"),
            )
            self.assertTrue(result["summary"]["score_parity"])
            self.assertEqual(result["summary"]["rollbacks"], 0)
            self.assertEqual(result["summary"]["dag"]["parquet_pushdowns"], 1)
            self.assertEqual(result["summary"]["dag"]["read_dependencies_skipped"], 1)

    def test_dag_and_r2_preserve_stored_parquet_index_when_pushdown_falls_back(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            frame = pd.DataFrame({"value": range(30)}, index=pd.Index(list(range(100, 130)), name="original_id"))
            frame.to_parquet(folder / "data.parquet")
            (folder / "pipeline.py").write_text(
                "import pandas as pd\n"
                "frame = pd.read_parquet('data.parquet')\n"
                "frame = frame.sample(n=7, random_state=42)\n"
                "print('Final Validation Score:', sum(frame.index))\n",
                encoding="utf-8",
            )
            (folder / "trajectory.json").write_text(
                json.dumps({"steps": [{"step": 1, "pipelines": ["pipeline.py"]}]}), encoding="utf-8",
            )

            result = self.run_optimizer(folder, "combined", "--only", "dag,R2")
            pipeline, = result["results"]
            self.assertEqual(pipeline["score"], sum(frame.sample(n=7, random_state=42).index))
            self.assertEqual(pipeline["counters"]["helpers"]["read_parquet_sample.fallback"], 1)
            self.assertEqual(result["summary"]["dag"]["parquet_pushdowns"], 0)


if __name__ == "__main__":
    unittest.main()
