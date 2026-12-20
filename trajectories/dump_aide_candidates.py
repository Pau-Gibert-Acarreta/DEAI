import json,glob,os,argparse

parser = argparse.ArgumentParser()
parser.add_argument("run", help="folder name under ~/aide_runs/logs/")
parser.add_argument("out", nargs="?", help="output folder (default ~/aide_runs/candidates_<run>)")
args = parser.parse_args()

out = os.path.expanduser(args.out or f"~/aide_runs/candidates_{args.run}")
os.makedirs(out, exist_ok=True)

pattern = os.path.expanduser(f"~/aide_runs/logs/{args.run}/*/journal.json")
paths = glob.glob(pattern)
if not paths:
    raise SystemExit(f"No journal for {pattern}")

written= 0
for path in paths:
    journal = json.load(open(path))
    nodes = {n["id"] : n for n in journal["nodes"]}
    parent = journal.get("node2parent", {})
    print("journal: ", path, "| nodes: ", len(nodes))
    for n in journal["nodes"]:
        metric = n.get("metric")
        score = metric.get("value") if isinstance(metric,dict) else None
        if n.get("is_buggy") or score is None:
            continue
        p = nodes.get(parent.get(n["id"]))
        parent_step = p["step"] if p else "-"
        name = f"node_{n["step"]:02d}_{score:.4f}.py"
        with open(os.path.join(out, name), "w") as f:
            f.write(n["code"])
        written += 1
        print(f"step {n["step"]:>3} | {parent_step: >3} | auc {score:.4f} | time {n.get("exec_time")} or 0:.0f | name {name}")
            
print(f"\n{written} files written to {out}")
