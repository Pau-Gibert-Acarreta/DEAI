import ast
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

# class names that end like this are counted as models
MODEL_ENDINGS = ("Classifier", "Regressor", "Regression", "Ridge", "Lasso", "ElasticNet", "SVC", "SVR", "NB")


def md5(data):
    return hashlib.md5(data).hexdigest()


# Libraries imported by the pipeline
def libraries_used(tree):
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
    return found


# Name of the function or class that is being called
def call_name(node):
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


# Models created in the pipeline, with their parameters
def models_used(tree):
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = call_name(node)
            if name.endswith(MODEL_ENDINGS):
                settings = {kw.arg: ast.unparse(kw.value) for kw in node.keywords}
                found.append({"model": name, "settings": settings})
    return found


# AIDE nodes are named node_<step>_<score>.py, so the score can be read from the name
def score_from_name(name):
    match = re.search(r"_(\d+\.\d+)\.py$", name)
    return float(match.group(1)) if match else None


def analyze_file(file):
    text = file.read_text()
    info = {
        "lines": len(text.splitlines()),
        "md5": md5(file.read_bytes()),
        "name_score": score_from_name(file.name),
    }
    try:
        tree = ast.parse(text)
    except SyntaxError:
        info["status"] = "failed"
        info["error"] = "could not parse"
        return info
    models = models_used(tree)
    info["status"] = "ok"
    # fingerprint of the code structure; comments and formatting are ignored
    info["ast_md5"] = md5(ast.dump(tree).encode())
    info["libraries"] = sorted(libraries_used(tree))
    info["models"] = sorted({m["model"] for m in models})
    info["model_settings"] = models
    return info


# For every pipeline, lists the other pipelines that have the same value for `key`
def add_groups(results, key, field):
    groups = defaultdict(list)
    for name, info in results.items():
        if info.get(key) is not None:
            groups[info[key]].append(name)
    for name, info in results.items():
        others = [n for n in groups.get(info.get(key), []) if n != name]
        info[field] = sorted(others)


def format_table(results):
    lines = [f"{'pipeline':45s} {'status':8s} {'lines':>6s}  models | libraries"]
    for name, r in results.items():
        if r["status"] == "ok":
            lines.append(f"{name:45s} {r['status']:8s} {r['lines']:6d}  "
                         f"{','.join(r['models']) or '-'} | {','.join(r['libraries'])}")
        else:
            lines.append(f"{name:45s} {r['status']:8s} {r['lines']:6d}  {r.get('error', '')}")
    for title, field in (("Byte-identical files", "same_file_as"),
                         ("Same code after ignoring comments and formatting", "same_code_as"),
                         ("Same score in the file name", "same_score_as")):
        lines.append(f"\n{title}:")
        shown = {tuple(sorted([n] + r[field])) for n, r in results.items() if r.get(field)}
        for group in sorted(shown):
            lines.append(f"   {list(group)}")
        if not shown:
            lines.append("   none")
    return "\n".join(lines)


def main():
    folder = Path(sys.argv[1])
    pattern = sys.argv[2] if len(sys.argv) > 2 else "*.py"

    results = {}
    for pipeline in sorted(folder.glob(pattern)):
        results[pipeline.name] = analyze_file(pipeline)

    add_groups(results, "md5", "same_file_as")
    add_groups(results, "ast_md5", "same_code_as")
    add_groups(results, "name_score", "same_score_as")

    out_path = folder / "analysis_static.json"
    out_path.write_text(json.dumps(results, indent=2))

    table = format_table(results)
    table_path = folder / "analysis_static.txt"
    table_path.write_text(table + "\n")

    print(table)
    print(f"\nSaved to {out_path} and {table_path}")


if __name__ == "__main__":
    main()