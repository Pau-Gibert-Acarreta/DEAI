import csv
import importlib
import json
import re
import runpy
import subprocess
import sys
import tempfile
import time
from pathlib import Path

LOG = []
STATE = {"depth": 0}

# sklearn modules that hold models; imported so their classes can be found
SKLEARN_MODULES = [
    "sklearn.ensemble", "sklearn.linear_model", "sklearn.svm", "sklearn.tree",
    "sklearn.neighbors", "sklearn.naive_bayes", "sklearn.neural_network",
    "sklearn.discriminant_analysis", "sklearn.gaussian_process",
]
# libraries with their own sklearn-style classes (found automatically below)
LIBRARIES = ["lightgbm", "xgboost", "catboost"]
# models that are NOT sklearn-style, so they must be named
EXTRA_CLASSES = [
    ("catboost", "CatBoost"),
    ("catboost", "CatBoostClassifier"),
    ("catboost", "CatBoostRegressor"),
]


# ---------------------------------------------------------------
# Part 1: runs inside ONE pipeline process (python file.py --probe ...)
# ---------------------------------------------------------------

#Returns the shape of the training data
def shape_of(data):
    shape = getattr(data, "shape", None)
    if shape is not None and len(shape) == 2:
        return list(shape)
    return None


def record(name, get_shape, call):
    """Run call(); log it only if it is the outermost fit/train call."""
    STATE["depth"] += 1
    start = time.perf_counter()
    try:
        #run the training
        return call()    
    finally:
        seconds = time.perf_counter() - start
        STATE["depth"] -= 1
        if STATE["depth"] == 0:
            LOG.append({"model": name, "shape": get_shape(), "seconds": seconds})

#For functions of model class
def wrap_fit(cls):
    original = cls.fit

    def fit(self, X, *args, **kwargs):
        return record(type(self).__name__, lambda: shape_of(X),
                      lambda: original(self, X, *args, **kwargs))

    cls.fit = fit


def lightgbm_shape(dataset):
    try:
        return [dataset.num_data(), dataset.num_feature()]
    except Exception:
        return None


def xgboost_shape(dataset):
    try:
        return [dataset.num_row(), dataset.num_col()]
    except Exception:
        return None

#For functions of a specific library
def wrap_train(module, shape_func):
    original = module.train

    def train(*args, **kwargs):
        if len(args) > 1:
            dataset = args[1]
        else:
            dataset = kwargs.get("train_set") or kwargs.get("dtrain")
        return record(module.__name__ + ".train", lambda: shape_func(dataset),
                      lambda: original(*args, **kwargs))

    module.train = train

#Imports libraries
def import_if_possible(name):
    try:
        return importlib.import_module(name)
    except ImportError:
        return None

#Finding all sublasses of a model class
def all_subclasses(cls):
    for sub in cls.__subclasses__():
        yield sub
        yield from all_subclasses(sub)


def fit_owner(cls):
    # the class in the family tree that actually defines fit(); None if cls is no model
    if not (hasattr(cls, "fit") and hasattr(cls, "predict")):
        return None
    for parent in cls.__mro__:
        if "fit" in parent.__dict__:
            return parent
    return None

#Puts the watchers on the .fit() of used models.
def install_probes():
    for name in SKLEARN_MODULES + LIBRARIES:
        import_if_possible(name)

    models = set()
    base = import_if_possible("sklearn.base")
    if base is not None:
        for cls in all_subclasses(base.BaseEstimator):
            owner = fit_owner(cls)
            if owner is not None:
                models.add(owner)

    for module_name, class_name in EXTRA_CLASSES:
        module = import_if_possible(module_name)
        cls = getattr(module, class_name, None) if module else None
        if cls is not None and "fit" in cls.__dict__:
            models.add(cls)

    for cls in models:
        wrap_fit(cls)

    for module_name, shape_func in (("lightgbm", lightgbm_shape), ("xgboost", xgboost_shape)):
        module = import_if_possible(module_name)
        if module is not None and hasattr(module, "train"):
            wrap_train(module, shape_func)


def run_probe(pipeline, out_file):
    install_probes()
    sys.argv = [str(pipeline)]
    start = time.perf_counter()
    try:
        runpy.run_path(str(pipeline), run_name="__main__")
    finally:
        info = {"total_seconds": time.perf_counter() - start, "fits": LOG}
        out_file.write_text(json.dumps(info))


# ---------------------------------------------------------------
# Part 2: starts one probe process per pipeline and collects results
# ---------------------------------------------------------------

def raw_columns(workdir):
    train = workdir / "input" / "train.csv"
    if not train.exists():
        return None
    with open(train, newline="") as f:
        return len(next(csv.reader(f)))


def find_score(text):
    found = None
    for line in text.splitlines():
        if re.search(r"auc|score", line, re.IGNORECASE):
            numbers = re.findall(r"\d+\.\d+", line)
            if numbers:
                found = float(numbers[-1])
    return found


def summarize(info):
    fits = info["fits"]
    widths = [f["shape"][1] for f in fits if f["shape"]]
    fit_seconds = sum(f["seconds"] for f in fits)
    return {
        "total_seconds": round(info["total_seconds"], 1),
        "fit_seconds": round(fit_seconds, 1),
        "other_seconds": round(info["total_seconds"] - fit_seconds, 1),
        "fit_calls": len(fits),
        "final_width": max(widths) if widths else None,
        "models": sorted({f["model"] for f in fits}),
    }


def run_one(pipeline, workdir, timeout):
    (workdir / "working").mkdir(exist_ok=True)
    out_file = Path(tempfile.mkdtemp()) / "probe.json"
    command = [sys.executable, str(Path(__file__).resolve()), "--probe",
               str(pipeline.resolve()), str(out_file)]
    try:
        proc = subprocess.run(command, cwd=workdir, capture_output=True,
                              text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"status": "timeout"}

    if not out_file.exists():
        last_line = (proc.stderr.strip().splitlines() or ["no error text"])[-1]
        return {"status": "failed", "error": last_line}

    result = summarize(json.loads(out_file.read_text()))
    result["status"] = "ok" if proc.returncode == 0 else "failed"
    result["printed_score"] = find_score(proc.stdout)
    if proc.returncode != 0:
        result["error"] = (proc.stderr.strip().splitlines() or ["no error text"])[-1]
    return result


def format_table(results, raw_cols):
    lines = [f"Raw columns in train.csv: {raw_cols}\n",
             f"{'pipeline':42s} {'status':8s} {'total_s':>8s} {'fit_s':>8s} {'other_s':>8s} {'width':>6s} {'score':>8s}"]
    for name, r in results.items():
        if r["status"] == "ok":
            lines.append(f"{name:42s} {r['status']:8s} {r['total_seconds']:8.1f} {r['fit_seconds']:8.1f} "
                         f"{r['other_seconds']:8.1f} {str(r['final_width']):>6s} {str(r['printed_score']):>8s}")
        else:
            lines.append(f"{name:42s} {r['status']:8s} {r.get('error', '')}")
    return "\n".join(lines)


def main():
    folder = Path(sys.argv[1])
    workdir = Path(sys.argv[2]).expanduser()
    pattern = sys.argv[3] if len(sys.argv) > 3 else "*.py"
    timeout = int(sys.argv[4]) if len(sys.argv) > 4 else 1200

    out_path = folder / "analysis_dynamic.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}

    for pipeline in sorted(folder.glob(pattern)):
        if results.get(pipeline.name, {}).get("status") == "ok":
            continue
        print("running", pipeline.name, flush=True)
        results[pipeline.name] = run_one(pipeline, workdir, timeout)
        out_path.write_text(json.dumps(results, indent=2))

    table = format_table(results, raw_columns(workdir))
    table_path = folder / "analysis_dynamic.txt"
    table_path.write_text(table + "\n")
    print("\n" + table)
    print(f"\nSaved to {out_path} and {table_path}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--probe":
        run_probe(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        main()