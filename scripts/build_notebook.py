"""Concatenate src/*.py into the single-cell notebook (and a plain script used by the tests).

    python scripts/build_notebook.py
"""
import glob
import html
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build() -> str:
    parts = [open(p, encoding="utf-8").read().strip("\n") for p in sorted(glob.glob(os.path.join(ROOT, "src", "*.py")))]
    code = "\n\n\n".join(parts) + "\n"
    compile(code, "polaris_cell", "exec")
    # Web viewers and copy-paste can treat "<" + letter ... ">" as an HTML tag and drop it.  The cell must survive that unchanged.
    risky = [f"line {i}: {l.strip()[:80]}" for i, l in enumerate(code.split("\n"), 1) if re.search(r"<[A-Za-z/!?]", l)]
    if risky or html.unescape(code) != code:
        raise ValueError(f"the code would be damaged when it is read as HTML: {risky or 'HTML entity'}. Write \\x3c in strings, or put a space after <.")
    cell = {"cell_type": "code", "execution_count": None, "id": "polaris", "metadata": {}, "outputs": [], "source": code.splitlines(keepends=True)}
    nb = {"cells": [cell], "metadata": {"accelerator": "GPU", "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                        "language_info": {"name": "python"}, "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True}},
          "nbformat": 4, "nbformat_minor": 5}
    with open(os.path.join(ROOT, "POLARIS_single_cell.ipynb"), "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    os.makedirs(os.path.join(ROOT, "build"), exist_ok=True)
    out = os.path.join(ROOT, "build", "polaris_cell.py")
    with open(out, "w", encoding="utf-8") as f:
        f.write(code)
    return out


if __name__ == "__main__":
    p = build()
    print(p, sum(1 for _ in open(p, encoding="utf-8")), "lines")
