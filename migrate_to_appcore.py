#!/usr/bin/env python3
"""
migrate_to_appcore.py

Rewrites imports of the product package (e.g. GRIME_AI) to the "appcore" alias.

  .py : "from GRIME_AI.x import y"  -> "from appcore.x import y"
        "import GRIME_AI.x as y"     -> "import appcore.x as y"
        "from GRIME_AI import y"     -> "from appcore import y"
        (indented / lazy imports included)
  .ui : <header location="global">GRIME_AI.x</header> -> appcore.x

Only import statements and .ui headers are changed. Every other remaining
occurrence of the package name in .py files is listed for manual review.

Usage (from the repo root):
    python migrate_to_appcore.py src/GRIME_AI GRIME_AI            # dry run
    python migrate_to_appcore.py src/GRIME_AI GRIME_AI --write    # apply
"""
import re
import sys
from pathlib import Path

ALIAS = "appcore"


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    root, pkg = Path(sys.argv[1]), sys.argv[2]
    write = "--write" in sys.argv

    py_import = re.compile(rf"^(\s*(?:from|import)\s+){re.escape(pkg)}(?=[.\s])", re.M)
    ui_header = re.compile(rf"(<header[^>]*>){re.escape(pkg)}\.")
    leftover = re.compile(rf"\b{re.escape(pkg)}\b")

    changed_files, changed_lines, review = 0, 0, []

    for path in sorted(root.rglob("*")):
        if path.suffix not in (".py", ".ui") or "__pycache__" in path.parts:
            continue
        if path.suffix == ".py" and path.parent == root and path.name == "__init__.py":
            continue  # the alias is defined here

        raw = path.read_bytes()
        text = raw.decode("utf-8")
        if path.suffix == ".py":
            new, n = py_import.subn(rf"\g<1>{ALIAS}", text)
        else:
            new, n = ui_header.subn(rf"\g<1>{ALIAS}.", text)

        if n:
            changed_files += 1
            changed_lines += n
            print(f"{'UPDATED' if write else 'would update'}: {path.relative_to(root)} ({n})")
            if write:
                path.write_bytes(new.encode("utf-8"))

        if path.suffix == ".py":
            for i, line in enumerate(new.splitlines(), 1):
                s = line.strip()
                if leftover.search(line) and not s.startswith("#"):
                    review.append(f"{path.relative_to(root)}:{i}: {s[:120]}")

    print(f"\n{changed_lines} imports/headers in {changed_files} files "
          f"{'updated' if write else 'would be updated'}.")
    if review:
        print(f"\nRemaining '{pkg}' references to review ({len(review)}):")
        print("\n".join(review))


if __name__ == "__main__":
    main()
