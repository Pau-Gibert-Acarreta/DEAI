import sys
from pathlib import Path
import ast 
import hashlib
import re
from collections import defaultdict
import json 

#Static analysis of the generated pipelines

MODEL_ENDINGS = ("Classifier", "Regressor", "Regression", "Ridge", "Lasso", "ElasticNet", "SVC", "SVR", "NB")

#Computing fingerprints of the pipelines to check duplicates/variablitiy of the whole script.
def md5(data):
    return hashlib.md5(data).hexdigest()

#Comparing the fingerprints of the core logic of the pipelines.
def tree_fingerprint(file):
    tree = ast.parse(file.read_text())
    return md5(ast.dump(tree).encode())

#Comapring the used libraries among pipelines
def libraries_used(file):
    tree = ast.parse(file.read_text())
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
    return found

#Checks the name of the model used in the pipeline.
def call_name(node):
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""

#Checks the model name and the parameters.
def models_used(file):
    tree = ast.parse(file.read_text())
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = call_name(node)
            if name.endswith(MODEL_ENDINGS):
                settings = {kw.arg: ast.unparse(kw.value) for kw in node.keywords}
                found.append((name, settings))
    
    return found

#Groups the pipelines with the same md5 fingerprints.
def print_groups(title, groups, show_key=False):
    print(f"\n{title}")
    found = False
    for key,names in groups.items():
        if len(names) > 1:
            found = True
            print("  ", key, names) if show_key else print("  ", names)
    if not found:
        print("  none")
            
#Groups the pipelines with the same score.        
def score_groups(folder, digits = 6):
    for path in (folder/"scores.json", folder/"results"/"summary.json"):
        if path.exists():
            results = json.loads(path.read_text())
            break
    else:
        print("\nNo scores found (expected scores.json or results/summary.json).")
        return
        
    groups = defaultdict(list)
    for result in results:
        if result["score"] is not None:
            groups[round(result["score"], digits)].append(result["pipeline_id"])
    
    print_groups("Pipelines with the same score:", groups, show_key=True)  
            
    

def main():
    folder = Path(sys.argv[1])
    files = sorted(folder.glob("*.py"))
    print(f"{len(files)} pipeline files in {folder}\n")
    
    exact = defaultdict(list)
    same_code = defaultdict(list)
    
    for file in files:
        exact[md5(file.read_bytes())].append(file.name)
        line_count = len(file.read_text().splitlines())
        
        try:
            same_code[tree_fingerprint(file)].append(file.name)
            libraries = ",".join(sorted(libraries_used(file)))
            models = ",".join(sorted({name for name, _ in models_used(file)}))
        except SyntaxError:
            print(f"{file.name:45s} {line_count:4d} lines  (could not parse)")
            continue
        
        print(f"{file.name:45s} {line_count:4d} lines  models: {models or '-'}  | libraries: {libraries}")
    
    print_groups("Byte-identical files:", exact)
    print_groups("Same code after ignoring comments and formatting:", same_code)
    score_groups(folder)
if __name__ == "__main__":
    main()