"""Rebuild the paper from run outputs.

    python scripts/build_paper.py --real paper_bundle.zip      # results of the Kaggle run
    python scripts/build_paper.py --synth a.zip [b.zip ...]    # controlled study: main world first, then independent worlds
    python scripts/build_paper.py                              # only recompile
"""
import argparse
import json
import os
import random
import shutil
import subprocess
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper")


def mean(v):
    v = list(v)
    return sum(v) / len(v)


RULES = (("Compass", "compass"), ("Entropy", "entropy"), ("Nearest", "nearest"), ("Centroid", "centroid"), ("Labels", "32 labels"))


def numbers(runs: list, seeds: int) -> str:
    """In-text numbers, as macros used by \\num{...}: means over worlds."""
    n = {"seeds": str(seeds), "worlds": {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}.get(len(runs), str(len(runs)))}
    evs = [r["eval"] for r in runs if r.get("eval")]
    cells = [r for e in evs for r in e["placement"].values()]
    for key, name in RULES:
        n["place" + key] = f"{mean(r[name]['chrf'] for r in cells):.1f}"
        n["wins" + key] = str(sum(r["compass"]["chrf"] > r[name]["chrf"] for r in cells))
    n["cells"] = str(len(cells))
    fid = [r["rho"] for e in evs for r in e["fidelity"].values() if r["role"] != "labelled"]
    n["rhoMin"], n["rhoMean"] = f"{min(fid):.2f}", f"{mean(fid):.2f}"
    px = [(r["parallax"]["bleu"] - r["polaris"]["bleu"], r["parallax"]["chrf"] - r["polaris"]["chrf"]) for e in evs for r in e["s2tt"].values() if "parallax" in r]
    ci = paired(runs)
    for key, name in RULES:
        if name in ci:
            r = ci[name]
            n["d" + key], n["dloss" + key], n["lossWins" + key] = (f"{r['chrf'][0]:+.1f} [{r['chrf'][1]:+.1f}, {r['chrf'][2]:+.1f}]", f"{r['loss'][0]:+.3f} [{r['loss'][1]:+.3f}, {r['loss'][2]:+.3f}]", str(r["wins"]))
    if px:
        n["pxBleu"], n["pxChrf"], n["pxWins"], n["pxCells"] = f"{mean(x[0] for x in px):+.1f}", f"{mean(x[1] for x in px):+.1f}", str(sum(x[0] > 0 for x in px)), str(len(px))
    return "\\makeatletter\n" + "".join(f"\\expandafter\\def\\csname n@{k}\\endcsname{{{v}}}\n" for k, v in n.items()) + "\\makeatother\n"


def paired(runs: list) -> dict:
    """Compass minus each other rule over all languages without labels.  95 % intervals: bootstrap over worlds, then over their languages."""
    W = [list(r["eval"]["placement"].values()) for r in runs if r.get("eval")]
    out = {}
    if not all("loss" in c["compass"] for w in W for c in w):
        return out
    for _, name in RULES:
        if name == "compass":
            continue
        out[name] = {"wins": sum(c["compass"]["loss"] < c[name]["loss"] for w in W for c in w), "n": sum(map(len, W)), "level": {m: mean(c[name][m] for w in W for c in w) for m in ("loss", "chrf")},
                     **{m: boot([[c["compass"][m] - c[name][m] for c in w] for w in W]) for m in ("loss", "chrf")}}
    return out


def paired_table(runs: list, path: str) -> None:
    P = paired(runs)
    if not P:
        return
    own = {m: mean(c["compass"][m] for r in runs for c in r["eval"]["placement"].values()) for m in ("loss", "chrf")}
    label = {"nearest": "nearest language", "centroid": "average adapter", "entropy": "entropy minimisation", "32 labels": "32 labelled utterances (reference)"}
    iv = lambda t, d: f"{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]"
    rows = [f"compass & {own['loss']:.3f} & & & {own['chrf']:.1f} & "] + [f"{label.get(k, k)} & {r['level']['loss']:.3f} & {iv(r['loss'], 3)} & {r['wins']}/{r['n']} & {r['level']['chrf']:.1f} & {iv(r['chrf'], 1)}" for k, r in P.items()]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\\begin{tabular}{l r r r r r}\n\\toprule\nRule & Loss & Compass minus rule [95\\%] & Compass better & chrF++ & Compass minus rule [95\\%]\\\\\n\\midrule\n" + "\\\\\n".join(rows) + "\\\\\n\\bottomrule\n\\end{tabular}\n")


def boot(groups: list) -> tuple:
    """Mean over all values and its 95 % interval; resamples the groups (worlds), then the values of each."""
    rng = random.Random(0)
    B = sorted(mean(x for g in rng.choices(groups, k=len(groups)) for x in rng.choices(g, k=len(g))) for _ in range(4000))
    return mean(x for g in groups for x in g), B[100], B[3899]


def followup(runs: list, out: str) -> str:
    """Tables and in-text numbers of studies/compass_followup.py (paper/studies.json)."""
    p = os.path.join(PAPER, "studies.json")
    if not os.path.exists(p):
        return ""
    S, iv, n = json.load(open(p)), lambda t, d: f"{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]", {}
    W = [str(r["config"]["syn_world"]) for r in runs]
    if all(w in S.get("placement", {}) for w in W):
        P = {w: r["eval"]["placement"] for w, r in zip(W, runs)}
        g = lambda name, m: [[(P[w][l][name] if name in P[w][l] else S["placement"][w][name][l])[m] for l in P[w]] for w in W]
        diff = lambda a, b, m: [[x - y for x, y in zip(u, v)] for u, v in zip(g(a, m), g(b, m))]
        rows = []
        for key, name, label in (("", "compass", "entropy + taught latent part (the compass)"), ("Again", "taught again", "the same, taught again with other random numbers"), ("Latent", "latent alone", "taught latent part alone"),
                                 ("Untaught", "not taught", "entropy + latent part, not taught"), ("RawLatent", "latent alone, not taught", "latent part alone, not taught"), ("", "entropy", "entropy alone")):
            flat = lambda m: mean(x for u in g(name, m) for x in u)
            d = None if name == "entropy" else diff(name, "entropy", "loss")
            rows.append(" & ".join([label, f"{flat('loss'):.3f}", f"{flat('chrf'):.1f}", iv(boot(d), 3) if d else "", f"{sum(x < 0 for u in d for x in u)}/{sum(map(len, d))}" if d else ""]))
            if key:
                n["v" + key + "Loss"], n["v" + key + "Chrf"], n["v" + key + "Diff"], n["v" + key + "Wins"] = f"{flat('loss'):.3f}", f"{flat('chrf'):.1f}", iv(boot(d), 3), str(sum(x < 0 for u in d for x in u))
        n["vBothLatent"] = iv(boot(diff("compass", "latent alone", "loss")), 3)
        with open(os.path.join(out, "tables", "variants.tex"), "w", encoding="utf-8") as f:
            f.write("\\begin{tabular}{l r r r r}\n\\toprule\nEnergy & Loss & chrF++ & Loss minus entropy alone [95\\%] & Better\\\\\n\\midrule\n" + "\\\\\n".join(rows) + "\\\\\n\\bottomrule\n\\end{tabular}\n")
    if all(w in S.get("selftrain", {}) for w in W):
        rows = []
        for ro in ("labelled", "label-free", "unseen"):
            c = [[(r["eval"]["s2tt"][l]["polaris"][m], x[m]) for l, x in S["selftrain"][w]["entropy"].items() if x["role"] == ro] for m in ("chrf",) for w, r in zip(W, runs)]
            d = boot([[a - b for a, b in u] for u in c])
            k = sum(a > b for u in c for a, b in u)
            rows.append(f"{ro} & {mean(a for u in c for a, _ in u):.1f} & {mean(b for u in c for _, b in u):.1f} & {iv(d, 1)} & {k}/{sum(map(len, c))}")
            n["st" + {"labelled": "Lab", "label-free": "Free", "unseen": "Dark"}[ro]] = iv(d, 1)
        with open(os.path.join(out, "tables", "selftrain.tex"), "w", encoding="utf-8") as f:
            f.write("\\begin{tabular}{l r r r r}\n\\toprule\nLanguages & Compass & Entropy & Difference in chrF++ [95\\%] & Compass better\\\\\n\\midrule\n" + "\\\\\n".join(rows) + "\\\\\n\\bottomrule\n\\end{tabular}\n")
    return "\\makeatletter\n" + "".join(f"\\expandafter\\def\\csname n@{k}\\endcsname{{{v}}}\n" for k, v in n.items()) + "\\makeatother\n"


def parallax_numbers(runs: list) -> str:
    A = [[v["aurc"] for x in r["gate"] for v in x["languages"].values()] for r in runs]
    f = [a for u in A for a in u]
    d = boot([[a["parallax"] - a["confidence"] for a in u] for u in A])
    b = boot([[x["parallax"]["bleu"] - x["polaris"]["bleu"] for x in r["eval"]["s2tt"].values() if "parallax" in x] for r in runs])
    bad = [v["error_admitted"] for r in runs for x in r["gate"] for v in x["languages"].values() if (v["error_admitted"] or 0) > r["config"]["gate_risk"]]
    n = {"gParallax": f"{mean(a['parallax'] for a in f):.3f}", "gConfidence": f"{mean(a['confidence'] for a in f):.3f}", "gDiff": f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]", "gWins": str(sum(a["parallax"] < a["confidence"] for a in f)),
         "gCells": str(len(f)), "gFour": str(sum(a["parallax"] < a["four gates"] for a in f)), "gAgree": str(sum(a["parallax"] < a["agreement"] for a in f)), "pxBleuCI": f"{b[0]:+.1f} [{b[1]:+.1f}, {b[2]:+.1f}]", "gBad": str(len(bad)), "gBadMax": f"{max(bad):.2f}" if bad else "--"}
    return "\\makeatletter\n" + "".join(f"\\expandafter\\def\\csname n@{k}\\endcsname{{{v}}}\n" for k, v in n.items()) + "\\makeatother\n"


def worlds_table(runs: list, path: str) -> None:
    f = lambda x: "--" if x is None else f"{x:.1f}"
    rows = []
    for i, r in enumerate(runs):
        e = r["eval"]
        P, S = e["placement"].values(), e["s2tt"].values()
        D = e.get("displacement") or {}
        far = [(x["1.00"]["first"]["chrf"], x["1.00"]["parallax"]["chrf"]) for x in D.values()]
        nl = [x for x in S if x["role"] != "labelled"]
        rows.append([str(r["config"].get("syn_world", i + 1)), *[mean(p[k]["chrf"] for p in P) for _, k in RULES[::-1]][::-1], mean(x["polaris"]["bleu"] for x in nl), mean(x["parallax"]["bleu"] for x in nl) if all("parallax" in x for x in nl) else None,
                     mean(x[0] for x in far) if far else None, mean(x[1] for x in far) if far else None])
    if len(rows) > 1:
        rows.append(["mean", *[mean(r[j] for r in rows) if all(r[j] is not None for r in rows) else None for j in range(1, len(rows[0]))]])
    head = r"""\begin{tabular}{l rrrrr rr rr}
\toprule
 & \multicolumn{5}{c}{placement, chrF++} & \multicolumn{2}{c}{decoding, BLEU} & \multicolumn{2}{c}{misplaced to the centre, chrF++}\\
\cmidrule(lr){2-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}
World & compass & entropy & nearest & centroid & 32 labels & best beam & parallax & best beam & parallax\\
\midrule
"""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(head + "".join(("\\midrule\n" if r[0] == "mean" else "") + " & ".join([r[0], *map(f, r[1:])]) + "\\\\\n" for r in rows) + "\\bottomrule\n\\end{tabular}\n")


def take(bundles: list, dest: str) -> None:
    out = os.path.join(PAPER, dest)
    keep = os.path.join(out, "discussion.tex")                      # hand-written text on these results survives an update
    text = open(keep, encoding="utf-8").read() if os.path.exists(keep) else None
    shutil.rmtree(out, ignore_errors=True)
    with zipfile.ZipFile(bundles[0]) as z:
        z.extractall(out)
    runs = []
    for b in bundles:
        with zipfile.ZipFile(b) as z:
            runs.append(json.loads(z.read("results.json")))
    if dest == "synth":
        with open(os.path.join(out, "numbers.tex"), "w", encoding="utf-8") as f:
            f.write(numbers(runs, len({r["seed"] for r in runs[0].get("ablation") or []}) or 1))
        worlds_table(runs, os.path.join(out, "tables", "worlds.tex"))
        paired_table(runs, os.path.join(out, "tables", "paired.tex"))
        with open(os.path.join(out, "numbers.tex"), "a", encoding="utf-8") as f:
            f.write(followup(runs, out) + parallax_numbers(runs))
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
    ap.add_argument("--real", nargs=1); ap.add_argument("--synth", nargs="+")
    a = ap.parse_args()
    for d in ("real", "synth"):
        if getattr(a, d):
            take(getattr(a, d), d)
    literature()
    subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "-outdir=build", "main.tex"], cwd=PAPER, check=True, stdout=subprocess.DEVNULL)
    shutil.copy(os.path.join(PAPER, "build", "main.pdf"), os.path.join(ROOT, "POLARIS_paper.pdf"))
    print(os.path.join(ROOT, "POLARIS_paper.pdf"))
