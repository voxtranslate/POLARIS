# ======================================================================================================================
# 21. PUBLISHED RESULTS, for the comparison table.  Protocols differ: see the last column before comparing any two numbers.
# ======================================================================================================================
# Speech to English on the FLEURS test set, BLEU, copied from Tables 65 and 66 of "Seamless" (arXiv 2312.05187):
#        Whisper large-v2, AudioPaLM-2-8B-AST, SeamlessM4T large v1, SeamlessM4T large v2 (the spine used here)
PUBLISHED_SYSTEMS = ("Whisper large-v2", "AudioPaLM-2-8B", "SeamlessM4T large v1", "SeamlessM4T large v2")
PUBLISHED: Dict[str, Tuple] = {
    "yor": (1.4, 0.7, 13.71, 14.66),
    "ibo": (None, 0.3, 1.28, 2.68),
    "swh": (7.2, 9.1, 26.16, 31.14),
    "lug": (None, 1.6, 16.86, 18.41),
    "nya": (None, 1.4, 17.3, 19.41),
    "sna": (1.8, 0.4, 2.86, 3.17),
    "zul": (None, 1.9, 6.4, 10.38),
    "luo": (None, 0.6, 0.73, 0.95),
    "amh": (1.9, 3.8, 17.11, 21.67),
    "som": (0.7, 0.9, 15.51, 17.91),
    "hau": (0.4, 0.6, 0.44, 0.69),
    "lin": (1.0, 0.7, 1.07, 1.3),
    "wol": (None, 0.3, 1.21, 1.67),
    "nso": (None, 1.1, 2.04, 2.8),
    "umb": (None, 0.9, 0.83, 0.97),
    "xho": (None, 0.2, 3.98, 7.2),
    "ful": (None, 0.29, 0.81, 0.89),
    "kam": (None, 1.6, 2.61, 2.8),
    "mri": (10.2, 1.2, 1.09, 1.28),
    "kea": (None, 29.4, 27.61, 29.96),
}
_F = "FLEURS X>eng"
LITERATURE: List[Dict[str, str]] = [dict(zip(("system", "task", "metric", "value", "setting", "source"), r)) for r in (
    ("SeamlessM4T large v2", _F, "BLEU", "23.7", "mean of 101 languages, computed from the per-language tables", "arXiv 2312.05187, Tab. 65-66"),
    ("SeamlessM4T large v1", _F, "BLEU", "21.4", "101 languages", "arXiv 2511.09690, Tab. 14"),
    ("OmniASR-LLM 7B", _F, "BLEU", "20.8", "101 languages, supervised", "arXiv 2511.09690, Tab. 14"),
    ("OmniASR-LLM 3B", _F, "BLEU", "19.4", "101 languages, supervised", "arXiv 2511.09690, Tab. 14"),
    ("OmniSONAR speech 7B", _F, "BLEU", "21.4", "101 languages, encoder trained on transcription only", "arXiv 2603.16606, Tab. 9"),
    ("Whisper large-v2", _F, "BLEU", "17.9", "81 languages", "arXiv 2511.09690, Tab. 14"),
    ("AudioPaLM-2-8B-AST", _F, "BLEU", "19.7", "81 languages", "arXiv 2511.09690, Tab. 14"),
    ("POTSA", "FLEURS X>zho", "BLEU", "31.8", "five high-resource source languages", "arXiv 2511.09232, Tab. 1"),
    ("POTSA", "FLEURS X>zho", "BLEU", "20.8", "source languages without training data (zero-shot)", "arXiv 2511.09232, Tab. 1"),
    ("SeamlessM4T v2, zero-shot", "NaijaS2ST X>eng", "chrF++", "27.4", "Hausa, Igbo, Naija, Yoruba; other test set", "arXiv 2604.16287, Tab. 4"),
    ("SeamlessM4T v2, fine-tuned on all four", "NaijaS2ST X>eng", "chrF++", "39.0", "same, with labels for every language", "arXiv 2604.16287, Tab. 4"),
)]


# ======================================================================================================================
# 22. REPORT: every table as CSV + Markdown + LaTeX, one results.json, and a bundle the paper reads directly
# ======================================================================================================================
def tex_escape(s: Any) -> str:
    s = str(s)
    for a, b in (("\\", r"\textbackslash "), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("$", r"\$"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde "), ("^", r"\^{}"),
                 (">", r"$>$"), ("<", r"$<$"), ("+-", r"$\pm$")):
        s = s.replace(a, b)
    return s


def write_table(d: str, name: str, head: List[str], rows: List[List[Any]], bold: Optional[Callable[[int, int], bool]] = None, align: str = "") -> None:
    import csv
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, name + ".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(head); w.writerows(rows)
    with open(os.path.join(d, name + ".md"), "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "".join("| " + " | ".join(str(c) for c in r) + " |\n" for r in rows))
    cell = lambda i, j, c: rf"\textbf{{{tex_escape(c)}}}" if bold and bold(i, j) else tex_escape(c)
    with open(os.path.join(d, name + ".tex"), "w", encoding="utf-8") as f:
        f.write(r"\begin{tabular}{" + (align or "l" + "r" * (len(head) - 1)) + "}\n\\toprule\n" + " & ".join(tex_escape(h) for h in head) + " \\\\\n\\midrule\n"
                + "".join(" & ".join(cell(i, j, c) for j, c in enumerate(r)) + " \\\\\n" for i, r in enumerate(rows)) + "\\bottomrule\n\\end{tabular}\n")


def build_report(cfg: Config, data: Optional[Data], abl: List[Dict]) -> Dict:
    rd, T = cfg.run_dir, os.path.join(cfg.run_dir, "tables")
    get = lambda *p: load_json(os.path.join(rd, *p)) if os.path.exists(os.path.join(rd, *p)) else None
    ev, led, desc = get("eval", "summary.json"), get("ledger", "ledger.json"), get("data.json")
    hist = get("history.json") or {"gates": []}
    res: Dict[str, Any] = {"config": asdict(cfg), "eval": ev, "gates": hist["gates"], "ablation": abl}
    if desc:
        write_table(T, "data", ["Language", "Family", "Role", "Train utt.", "Train h", "Valid utt.", "Test utt."],
                    [[lang_name(l), LANGS[l].family if l in LANGS else "--", v["role"], v["train_utts"], fmt(v["train_h"]), v["valid_utts"], v["test_utts"]] for l, v in desc["languages"].items()], align="lllrrrr")
    if get("init.json"):
        write_table(T, "init", ["Weights", "Initialisation", "Tensors", "Values", "RMS", "All-zero tensors"],
                    [[r["weights"], r["method"], r["tensors"], f"{r['values']:,}", f"{r['rms']:.4f}", r["zero"]] for r in get("init.json")], align="llrrrr")
    if ev:
        rows, S = [], ev["s2tt"]
        for l, r in S.items():
            t, c = r["test"], r.get("cascade", {})
            rows.append([lang_name(l), r["role"], fmt(r["spine"]["bleu"]), fmt(c.get("bleu")), fmt(r["polaris"]["bleu"]), f"{t['d_bleu']:+.1f} [{t['bleu_lo']:+.1f}, {t['bleu_hi']:+.1f}]",
                         fmt(r["spine"]["chrf"]), fmt(r["polaris"]["chrf"]), fmt(r.get("parallax", {}).get("chrf")), fmt(r["polaris"]["chrf_chance"])])
        for ro, v in ev["mean"].items():
            rows.append([f"mean, {ro}", "", fmt(v["spine"]["bleu"]), "--", fmt(v["polaris"]["bleu"]), f"{v['polaris']['bleu'] - v['spine']['bleu']:+.1f}", fmt(v["spine"]["chrf"]), fmt(v["polaris"]["chrf"]),
                         fmt(float(np.mean([r["parallax"]["chrf"] for r in S.values() if r["role"] == ro and "parallax" in r]))) if ro != "labelled" and any("parallax" in r for r in S.values()) else "--", "--"])
        write_table(T, "main", ["Language", "Role", "Spine BLEU", "Cascade BLEU", "POLARIS BLEU", "Diff. BLEU [95%]", "Spine chrF++", "POLARIS chrF++", "+ parallax decoding", "Chance"], rows,
                    lambda i, j: j == 7 and float(rows[i][7]) > float(rows[i][6]), "llrrrrrrrr")
        if ev.get("placement"):
            P = ev["placement"]
            names = list(dict.fromkeys(n for r in P.values() for n in r))
            free = [n for n in names if "labels" not in n]
            rows = [[lang_name(l), *[fmt(r.get(n, {}).get("chrf")) for n in names]] for l, r in P.items()]
            rows.append(["mean", *[fmt(float(np.mean([r[n]["chrf"] for r in P.values() if n in r]))) for n in names]])
            best = [max(float(r[1 + names.index(n)]) for n in free) for r in rows]
            write_table(T, "placement", ["Language", *names], rows, lambda i, j: 0 < j <= len(free) and float(rows[i][j]) == best[i])
        if ev.get("fidelity"):
            write_table(T, "fidelity", ["Language", "Role", "Rank corr.", "Regret of argmin E", "Regret of a random position", "Bound 2 eps/a"],
                        [[lang_name(l), r["role"], fmt(r["rho"], 2), fmt(r["regret"], 3), fmt(r["spread"], 3), fmt(r["bound"], 2)] for l, r in ev["fidelity"].items()], align="llrrrr")
        keys = list(dict.fromkeys(k.split("|")[0].replace(l, "X") if k.startswith("t2tt") else k.split("|")[0] for l, r in ev["directions"].items() for k in r))
        rows = []
        for k in keys:
            for ro in ("labelled", "label-free", "unseen"):
                v = {s: [r[f"{k.replace('X', l)}|{s}"] for l, r in ev["directions"].items() if role_of(cfg, l) == ro and f"{k.replace('X', l)}|{s}" in r] for s in ("spine", "polaris")}
                if v["spine"]:
                    m = "cer" if k == "asr" else "chrf"
                    paired = "yes" if k in ("asr",) or k.startswith("t2tt") or k.split("-")[-1] in cfg.train_targets else "never"
                    rows.append([k.replace("s2tt-", "speech > ").replace("t2tt-", "text ").replace("X", "low").replace("asr", "speech > own text"), ro, "CER (lower is better)" if m == "cer" else "chrF++", len(v["spine"]),
                                 paired, *[fmt(float(np.mean([x[m] for x in v[s]]))) for s in ("spine", "polaris")]])
        if rows:
            write_table(T, "directions", ["Direction", "Languages", "Metric", "#", "Paired in training", "Spine", "POLARIS"], rows, align="lllrlrr")
        if ev.get("displacement"):
            D = ev["displacement"]
            q = lambda d, f: float(np.mean([f(x[d]) for x in D.values()]))
            G = list(next(iter(next(iter(D.values())).values()))["aurc"])
            write_table(T, "displacement", ["Moved towards the centre (%)", "chrF++ best beam", "chrF++ parallax", *[f"AURC {g}" for g in G]],
                        [[f"{100 * float(d):.0f}", fmt(q(d, lambda x: x["first"]["chrf"])), fmt(q(d, lambda x: x["parallax"]["chrf"])), *[fmt(q(d, lambda x, g=g: x["aurc"][g]), 3) for g in G]]
                         for d in next(iter(D.values()))], align="r" * (3 + len(G)))
        R = ev["retrieval"]
        write_table(T, "retrieval", ["Query", "Candidates", "R@1 spine", "R@1", "R@5", "R@10"],
                    [[lang_name(l) + (" speech" if l != "photo>text" else ""), r["polaris"]["candidates"], fmt(r.get("spine", {}).get("R@1")), *[fmt(r["polaris"][f"R@{k}"]) for k in (1, 5, 10)]] for l, r in R.items()])
        write_table(T, "forgetting", ["Source", "Spine chrF++", "POLARIS at the origin", "Identical outputs (%)", "Adapters left on"],
                    [[lang_name(l), fmt(r["spine"]["chrf"]), fmt(r["origin"]["chrf"]), fmt(100 * r["identical"], 0), fmt(r["adapters left on"]["chrf"])] for l, r in ev["forgetting"].items()])
        if ev.get("images"):
            write_table(T, "images", ["Caption language", "Photo captions in training", "CIDEr", "Chance", "Photos"],
                        [[lang_name(l), "yes" if r["paired_in_training"] else "never", fmt(r["cider"], 3), fmt(r["cider_chance"], 3), r["n"]] for l, r in ev["images"].items()], align="llrrr")
    pseudo = [load_json(p)["report"] for p in sorted(glob.glob(os.path.join(rd, "pseudo_*.json")))]
    if pseudo:
        S = list(pseudo[0]["curves"])
        rows = [[f"round {i + 1}", lang_name(l), f"{r['admitted']}/{r['utterances']}", fmt(r["error_all"], 3), fmt(r["error_admitted"], 3), fmt(r["predicted_risk"], 3), *[fmt(r["aurc"][s], 3) for s in S], fmt(r["aurc_oracle"], 3)]
                for i, p in enumerate(pseudo) for l, r in p["languages"].items()]
        write_table(T, "gate", ["Round", "Language", "Admitted", "Error all", "Error adm.", "Predicted", *[f"AURC {s}" for s in S], "oracle"], rows, align="llr" + "r" * (len(S) + 4))
        res["gate"] = pseudo
    if led:
        write_table(T, "ledger", ["Language", "Role", "Loss spine", "Loss POLARIS", "Sum of credits", "Actual improvement", "Completeness error (%)"],
                    [[lang_name(l), r["role"], fmt(r["loss_spine"], 3), fmt(r["loss_polaris"], 3), fmt(r["sum"], 3), fmt(r["gain"], 3), fmt(100 * r["completeness_error"], 1)] for l, r in led["credit"].items()], align="llrrrrr")
        write_table(T, "ledger_top", ["Layer", "Share of the improvement (%)"], [[x["layer"], fmt(100 * x["share"], 1)] for x in led["top"]])
        res["ledger"] = {k: led[k] for k in ("tower_share", "top", "interventions")}
    if abl:
        by: Dict[str, List[Dict]] = defaultdict(list)
        for r in abl:
            by[r["variant"]].append(r)
        ms = lambda v: fmt(float(np.mean(v))) + (f" +- {np.std(v, ddof=1):.1f}" if len(v) > 1 else "")
        roles = [ro for ro in ("labelled", "label-free", "unseen") if ro in abl[0]["roles"]]
        rows = []
        for n, _, _ in ABLATIONS:
            if n in by:
                full = {r["seed"]: r for r in by["full"]}
                d = [np.mean([r["roles"][ro]["chrf"] - full[r["seed"]]["roles"][ro]["chrf"] for ro in roles if ro != "labelled"]) for r in by[n] if r["seed"] in full]
                pe = [r["pseudo_error"] for r in by[n] if r["pseudo_error"] is not None]
                rows.append([n, *[ms([r["roles"][ro]["chrf"] for r in by[n]]) for ro in roles], "" if n == "full" else f"{np.mean(d):+.1f}", fmt(float(np.mean(pe)), 3) if pe else "--"])
        write_table(T, "ablation", ["Variant", *[f"chrF++ {ro}" for ro in roles], "Diff. on languages without labels", "Error of admitted labels"], rows)
    s2tt = (res.get("eval") or {}).get("s2tt") or {}
    if cfg.world == "real":                                       # our run next to the published per-language scores
        rows = []
        for l in (*cfg.anchors, *cfg.labelfree, *cfg.dark):
            if l in PUBLISHED:
                r = s2tt.get(l)
                rows.append([lang_name(l), role_of(cfg, l), *[fmt(v) for v in PUBLISHED[l]], fmt(r["spine"]["bleu"]) if r else "--", fmt(r["polaris"]["bleu"]) if r else "--"])
        for ro in ("labelled", "label-free", "unseen"):
            q = [r for r in rows if r[1] == ro]
            if q:
                rows.append([f"mean, {ro}", "", *[fmt(float(np.mean([float(r[j]) for r in q]))) if all(r[j] != "--" for r in q) else "--" for j in range(2, len(q[0]))]])
        write_table(T, "published", ["Language", "Role", *PUBLISHED_SYSTEMS, "spine, our run", "POLARIS"], rows, align="llrrrrrr")
    if LITERATURE:
        rows = [[r["system"], r["task"], r["metric"], r["value"], r["setting"], r["source"]] for r in LITERATURE]
        write_table(T, "literature", ["System", "Task", "Metric", "Value", "Setting", "Source"], rows, align="llllll")
    save_json(res, os.path.join(rd, "results.json"))
    bundle = os.path.join(rd, "paper_bundle.zip")
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
        for sub, pat in (("tables", "*.tex"), ("tables", "*.md"), ("figures", "*.pdf")):
            for p in glob.glob(os.path.join(rd, sub, pat)):
                z.write(p, os.path.join(sub, os.path.basename(p)))
        z.write(os.path.join(rd, "results.json"), "results.json")
    for n in ("main", "placement", "gate", "ablation", "images"):
        p = os.path.join(T, n + ".md")
        if os.path.exists(p):
            print(f"\n--- {n} ---\n" + open(p, encoding="utf-8").read())
    LOG.info(f"[report] {len(glob.glob(os.path.join(T, '*.tex')))} tables, bundle for the paper: {bundle}")
    return res


# ======================================================================================================================
# 23. ORCHESTRATOR
# ======================================================================================================================
_FREE = {"n_gpu", "eval_bs", "keep_last", "save_every", "tts", "t2i", "grad_ckpt", "beams", "ledger_utts", "ledger_path", "abl_a", "abl_b", "abl_k", "abl_c", "abl_eval_cap", "fewshot"}


def claim_run(cfg: Config) -> None:
    """A run folder belongs to one configuration.  On Kaggle, an earlier session's output attached as input is copied in first."""
    path = os.path.join(cfg.run_dir, "config.json")
    if RESUME_FROM_INPUT and not os.path.exists(path) and os.path.isdir("/kaggle/input"):
        for p in glob.glob(f"/kaggle/input/**/{cfg.exp_name}/config.json", recursive=True):
            LOG.info(f"[setup] continuing the run found in {os.path.dirname(p)}")
            shutil.copytree(os.path.dirname(p), cfg.run_dir, dirs_exist_ok=True)
            break
    now = json.loads(json.dumps(asdict(cfg)))
    if os.path.exists(path):
        old = load_json(path)
        base = json.loads(json.dumps(asdict(Config())))           # a setting added after the run began counts as its default
        diff = {k: (old.get(k, base[k]), v) for k, v in now.items() if k not in _FREE and old.get(k, base[k]) != v}
        if diff:
            raise ValueError(f"run folder {cfg.run_dir} was started with other settings {diff}. Choose a new EXP_NAME, or restore the settings.")
    save_json(now, path)


def main() -> Dict[str, Any]:
    forget_failed_run()
    cfg = make_config()
    os.makedirs(cfg.run_dir, exist_ok=True)
    claim_run(cfg)
    get_logger(os.path.join(cfg.run_dir, "log.txt"))
    set_time_budget(TIME_BUDGET_HOURS, SESSION_START)
    seed_all(cfg.seed)
    left = time_left()
    LOG.info(f"[setup] {cfg.exp_name} | preset {PRESET} | {torch.cuda.device_count()} GPU(s) | torch {torch.__version__} | {cfg.run_dir} ({free_gb(cfg.run_dir):.0f} GB free) | data {DATA_DIR} "
             f"({free_gb(DATA_DIR):.0f} GB free) | time budget {'none' if left == float('inf') else f'{left / 3600:.1f} h'}")
    if cfg.world == "real" and not torch.cuda.is_available():
        raise RuntimeError("no GPU found: Kaggle -> Settings -> Accelerator -> GPU T4 x2 (or set PRESET = 'synth' to try the method on a CPU)")
    out: Dict[str, Any] = {"cfg": cfg}
    done_flag = lambda s: os.path.join(cfg.run_dir, f"{s}.done")
    try:
        data = out["data"] = Data(cfg, DATA_DIR)
        desc = data.describe()
        save_json(desc, os.path.join(cfg.run_dir, "data.json"))
        LOG.info("[data] " + " | ".join(f"{l} {v['role']} {v['train_h']}h/{v['valid_utts']}/{v['test_utts']}" for l, v in desc["languages"].items()) + f" | calibration {desc['calibration_utts']}")
        if set(STAGES) <= {"prepare"}:
            return out
        need_model = any(s in STAGES for s in ("train", "eval", "ledger", "infer", "ablate"))
        if need_model:
            fleet = out["fleet"] = Fleet(cfg, data, DATA_DIR)
            n = sum(p.numel() for k, p in fleet.params[0].items() if p.requires_grad)
            LOG.info(f"[setup] trainable {n / 1e6:.1f} M parameters in {len(fleet.main.units)} units; frozen {sum(p.numel() for p in fleet.spines[0].parameters() if not p.requires_grad) / 1e6:.0f} M")
            save_json(fleet.main.init_table(), os.path.join(cfg.run_dir, "init.json"))   # refuses to train when a weight starts at zero
            tr = Trainer(fleet, data, cfg.run_dir)
            final = os.path.join(tr.ckpt_dir, "final.pt")
            earlier = os.path.exists(final) and "compass.w" not in torch.load(final, map_location="cpu", weights_only=True)
            if "train" in STAGES and (earlier or not os.path.exists(final)):
                tr.fit()
                save_json(tr.hist, os.path.join(cfg.run_dir, "history.json"))
            if os.path.exists(final):
                tr.load_weights(final)
            elif any(s in STAGES for s in ("eval", "ledger", "infer")):
                raise FileNotFoundError(f"{final}: train first")
            tr.opt = None
            release_memory()
        ev = Evaluator(fleet, data, cfg.run_dir) if need_model else None
        summary = ev.everything() if "eval" in STAGES else None
        led = Ledger(fleet, data, ev, cfg.run_dir).run() if "ledger" in STAGES else None
        if "infer" in STAGES and not (os.path.exists(done_flag("infer")) and "ablate" in STAGES):
            inf = out["inferencer"] = Inferencer(fleet, data, cfg.run_dir)
            s = summary or load_json(os.path.join(ev.dir, "summary.json"))
            p = os.path.join(cfg.run_dir, "ledger", "ledger.json")
            inf.gallery(s, led or (load_json(p) if os.path.exists(p) else None), load_json(os.path.join(cfg.run_dir, "history.json")))
            save_json({"ok": 1}, done_flag("infer"))
        if "report" in STAGES:                                 # once before the long ablations, so a full report always exists
            build_report(cfg, data, [])
        abl = run_ablations(fleet, data, cfg) if "ablate" in STAGES else [load_json(p) for p in sorted(glob.glob(os.path.join(cfg.run_dir, "ablations", "*", "result.json")))]
        if "ablate" in STAGES and need_model:                  # give the full model back to the notebook
            fleet.build(cfg)
            Trainer(fleet, data, cfg.run_dir).load_weights(final)
        if "report" in STAGES and abl:
            build_report(cfg, data, abl)
        LOG.info(f"[done] everything is in {cfg.run_dir}")
    except OutOfTime as e:
        LOG.info(f"[time] stopping cleanly ({e}). State is saved; run the cell again (Kaggle: attach this output as input) to continue.")
        abl = [load_json(p) for p in sorted(glob.glob(os.path.join(cfg.run_dir, "ablations", "*", "result.json")))]
        with contextlib.suppress(Exception):
            build_report(cfg, None, abl)
    return out


if __name__ == "__main__":
    RUN = main()
