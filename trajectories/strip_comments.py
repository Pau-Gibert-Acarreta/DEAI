"""Remove the comments from every pipeline file in a folder.

"""
import ast
import io
import sys
import tokenize
from pathlib import Path


def strip_comments(text):
    cut_at = {}
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.COMMENT:
            row, col = tok.start
            cut_at[row] = col

    kept = []
    for number, line in enumerate(text.splitlines(keepends=True), start=1):
        if number in cut_at:
            code = line[:cut_at[number]].rstrip()
            if not code:          # the whole line was a comment
                continue
            line = code + ("\n" if line.endswith("\n") else "")
        kept.append(line)
    return "".join(kept)


def main():
    folder = Path(sys.argv[1])
    pattern = sys.argv[2] if len(sys.argv) > 2 else "pipeline_*.py"
    for file in sorted(folder.glob(pattern)):
        old = file.read_text()
        new = strip_comments(old)
        # safety check: the code itself must be exactly the same
        if ast.dump(ast.parse(old)) != ast.dump(ast.parse(new)):
            print("SKIPPED (code would change):", file.name)
            continue
        file.write_text(new)
        print(f"{file.name}: {len(old.splitlines())} -> {len(new.splitlines())} lines")


if __name__ == "__main__":
    main()