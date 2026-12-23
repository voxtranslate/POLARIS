"""Rebuild the paper from run outputs.

    python scripts/build_paper.py --real paper_bundle.zip      # results of the Kaggle run
    python scripts/build_paper.py --synth paper_bundle.zip     # results of the controlled study
    python scripts/build_paper.py                              # only recompile
"""
import argparse
import json
import os
import shutil
import subprocess
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper")


def numbers(res: dict, seeds: int) -> str:
    """In-text numbers, as macros used by \\num{...}."""
    ev, n = res.get("eval") or {}, {"seeds": str(seeds)}
    pl = ev.get("placement") or {}
    for key, name in (("placeCompass", "compass"), ("placeEntropy", "entropy"), ("placeNearest", "nearest"), ("placeCentroid", "centroid")):
        v = [r[name]["chrf"] for r in pl.values() if name in r]
        if v:
            n[key] = f"{sum(v) / len(v):.1f}"
    fid = [r["rho"] for r in (ev.get("fidelity") or {}).values() if r["role"] != "labelled"]
    if fid:
        n["rhoMin"], n["rhoMean"] = f"{min(fid):.2f}", f"{sum(fid) / len(fid):.2f}"
    return "\\makeatletter\n" + "".join(f"\\expandafter\\def\\csname n@{k}\\endcsname{{{v}}}\n" for k, v in n.items()) + "\\makeatother\n"


def take(bundle: str, dest: str) -> None:
    out = os.path.join(PAPER, dest)
    keep = os.path.join(out, "discussion.tex")
    text = open(keep, encoding="utf-8").read() if os.path.exists(keep) else None
    shutil.rmtree(out, ignore_errors=True)
    with zipfile.ZipFile(bundle) as z:
        z.extractall(out)
    res = json.load(open(os.path.join(out, "results.json"), encoding="utf-8"))
    seeds = len({r["seed"] for r in res.get("ablation") or []}) or 1
    if dest == "synth":
        with open(os.path.join(out, "numbers.tex"), "w", encoding="utf-8") as f:
            f.write(numbers(res, seeds))
    if text:
        with open(keep, "w", encoding="utf-8") as f:
            f.write(text)


def literature() -> None:
    """Tables of published numbers, taken from the constants in src/90_report.py, so that they exist before any GPU run."""
    import ast
    tree = ast.parse(open(os.path.join(ROOT, "src", "90_report.py"), encoding="utf-8").read())
    ns: dict = {"Dict": dict, "List": list, "Tuple": tuple, "Any": object, "Optional": {object: object}, "Callable": None, "os": os}
    src0 = ast.parse(open(os.path.join(ROOT, "src", "00_settings.py"), encoding="utf-8").read())
    want = {"PUBLISHED_SYSTEMS", "PUBLISHED", "_F", "LITERATURE"}
    for n in tree.body:
        t = getattr(n, "target", None) or (n.targets[0] if isinstance(n, ast.Assign) else None)
        if isinstance(t, ast.Name) and t.id in want:
            exec(compile(ast.Module([ast.Assign([ast.Name(t.id, ast.Store(), lineno=1, col_offset=0)], n.value, lineno=1, col_offset=0)], []), "report", "exec"), ns)
        if isinstance(n, ast.FunctionDef) and n.name in ("tex_escape", "write_table"):
            n.returns = None
            for a in n.args.args:
                a.annotation = None
            exec(compile(ast.Module([n], []), "report", "exec"), ns)
    names, roles = {}, {}
    for n in ast.walk(src0):
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "Lang":
            names[n.args[0].value] = n.args[2].value
        if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") in ("anchors", "labelfree", "dark"):
            roles.update({k: {"anchors": "labelled", "labelfree": "label-free", "dark": "unseen"}[n.target.id] for k in ast.literal_eval(n.value)})
    f = lambda v: "--" if v is None else f"{v:.1f}"
    tmp = os.path.join(PAPER, "build", "lit")
    ns["write_table"](tmp, "literature", ["System", "Task", "Metric", "Value", "Setting", "Source"], [[r[k] for k in ("system", "task", "metric", "value", "setting", "source")] for r in ns["LITERATURE"]], align="llllll")
    shutil.copy(os.path.join(tmp, "literature.tex"), os.path.join(PAPER, "literature.tex"))
    if not os.path.exists(os.path.join(PAPER, "real", "results.json")):
        rows = [[names[l], roles[l], *map(f, v), "--", "--"] for l, v in ns["PUBLISHED"].items()]
        for ro in ("labelled", "label-free", "unseen"):
            q = [v for l, v in ns["PUBLISHED"].items() if roles[l] == ro]
            rows.append([f"mean, {ro}", "", *[f(sum(x) / len(x)) if None not in x else "--" for x in zip(*q)], "--", "--"])
        ns["write_table"](os.path.join(tmp, "p"), "published", ["Language", "Role", *ns["PUBLISHED_SYSTEMS"], "spine, our run", "POLARIS"], rows, align="llrrrrrr")
        os.makedirs(os.path.join(PAPER, "real", "tables"), exist_ok=True)
        shutil.copy(os.path.join(tmp, "p", "published.tex"), os.path.join(PAPER, "real", "tables", "published.tex"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real"); ap.add_argument("--synth")
    a = ap.parse_args()
    for d in ("real", "synth"):
        if getattr(a, d):
            take(getattr(a, d), d)
    literature()
    subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "-outdir=build", "main.tex"], cwd=PAPER, check=True, stdout=subprocess.DEVNULL)
    shutil.copy(os.path.join(PAPER, "build", "main.pdf"), os.path.join(ROOT, "POLARIS_paper.pdf"))
    print(os.path.join(ROOT, "POLARIS_paper.pdf"))
