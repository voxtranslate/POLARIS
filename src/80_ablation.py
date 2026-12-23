# ======================================================================================================================
# 20. ABLATIONS: every variant, the full model included, is trained from scratch on the same short schedule and scored on the
#     same test sample.  Variants that only change stage C (placement, gate) start from the full variant's weights after stage K, so nothing
#     else differs.
# ======================================================================================================================
_NOJEPA = dict(w_jepa=0.0, w_self=0.0, w_sig=0.0, k_steps=0, hub_feedback=False, gate="confidence", locate="centroid", a_steps=0)
ABLATIONS: List[Tuple[str, Dict[str, Any], str]] = [
    # name, changed settings, what the comparison isolates
    ("full", {}, "POLARIS on the short schedule"),
    ("compass: entropy alone", dict(locate="entropy"), "innovation 1: placement by decoder entropy (EMEA-style)"),
    ("compass: latent energy alone", dict(compass="latent"), "innovation 1: the taught latent energy without the decoder's entropy"),
    ("compass: correction not taught", dict(k_steps=0), "innovation 1: entropy plus the raw self-prediction error"),
    ("compass: raw latent energy", dict(compass="latent", k_steps=0), "innovation 1: is self-prediction error a compass without being taught to order adapters?"),
    ("no placement (centroid)", dict(locate="centroid"), "innovation 1: unseen languages get the average adapter"),
    ("gate: confidence", dict(gate="confidence"), "innovation 2: standard confidence gate, same number of admitted labels"),
    ("gate: agreement", dict(gate="agreement"), "innovation 2: self-consistency of the hypotheses of all viewpoints"),
    ("gate: four gates", dict(gate="fourgate"), "innovation 2: confidence + entropy + round trip + length (the original blueprint)"),
    ("gate: none", dict(gate="none"), "innovation 2: every pseudo-label is used"),
    ("gate: one viewpoint", dict(gate_views=1), "innovation 2: the same risk model without moving the viewpoint"),
    ("gate: random viewpoints", dict(gate_dir="random"), "innovation 2: moves of the same size in random directions, as in Monte-Carlo dropout"),
    ("no label-free rounds", dict(c_rounds=0), "value of stage C"),
    ("shared LoRA", dict(adapter="shared", locate="centroid"), "chart: one adapter for all languages (ordinary fine-tuning)"),
    ("one LoRA per language", dict(adapter="separate", locate="entropy"), "chart: separate adapters, mixed by entropy for new languages (EMEA)"),
    ("no JEPA hub", _NOJEPA, "hub: no latent prediction, no feedback, confidence gate"),
    ("no hub feedback", dict(hub_feedback=False), "hub: the predicted meaning does not condition the decoder memory"),
    ("no SIGReg", dict(w_sig=0.0), "hub: no collapse protection besides the averaged teacher"),
    ("zero initialisation", dict(init="zero"), "initialisation: B, feedback output, embeddings and mask token start at zero, as in the original LoRA recipe"),
    ("no text and ASR tasks", dict(w_asr=0.0, w_mt=0.0), "auxiliary supervised tasks"),
]
STAGE_C_ONLY = ("gate", "gate_views", "gate_dir", "locate", "compass", "k_steps", "c_rounds", "pseudo_share", "c_steps")


def run_ablations(fleet: Fleet, data: Data, cfg: Config) -> List[Dict]:
    root, rows = os.path.join(cfg.run_dir, "ablations"), []
    todo = [(s, a) for s in ABLATION_SEEDS for a in ABLATIONS if (not ABLATION_ONLY or a[0] == "full" or any(k in a[0] for k in ABLATION_ONLY))
            and not (cfg.world == "synth" and a[0] == "no text and ASR tasks")]
    for seed, (name, change, why) in todo:
        d = os.path.join(root, re.sub(r"\W+", "_", name).strip("_") + f"_s{seed}")
        res = os.path.join(d, "result.json")
        if os.path.exists(res):
            rows.append(load_json(res))
            continue
        need_time(1200 if data.real else 0, f"ablation {name}")
        c = cfg.replace(a_steps=cfg.abl_a, b_steps=cfg.abl_b, k_steps=cfg.abl_k, c_steps=cfg.abl_c, c_rounds=1, v_steps=0, eval_every=max(1, cfg.abl_b // 2), save_every=max(cfg.save_every // 2, 1),
                        seed=cfg.seed + 100 + seed).replace(**change)
        t0 = time.time()
        fleet.build(c)
        full_k = os.path.join(root, f"full_s{seed}", "checkpoints", "before_c.pt")
        share = name != "full" and set(change) <= set(STAGE_C_ONLY) and os.path.exists(full_k)
        tr = Trainer(fleet, data, d, quiet=True)
        tr.fit(vision=False, start_from=full_k if share else "")
        ev = Evaluator(fleet, data, d, cap=cfg.abl_eval_cap)
        co, sc = ev.coords(), {}
        for l in c.low:
            rs = ev.test_recs(l, cfg.abl_eval_cap)
            ref = [data.ref[fleet.main.hub_lang][r["sid"]] for r in rs]
            sc[l] = ev.score(translate(fleet, data, rs, fleet.main.hub_lang, co, 1), ref, fleet.main.hub_lang)
        roles = defaultdict(list)
        for l in c.low:
            roles[role_of(c, l)].append(l)
        fid = ev.fidelity() if name == "full" or name.startswith("compass:") else {}
        pl = sorted(glob.glob(os.path.join(d, "pseudo_*.json")))
        gate = load_json(pl[0])["report"]["languages"] if pl else {}
        r = {"variant": name, "seed": seed, "why": why, "change": change, "minutes": (time.time() - t0) / 60, "languages": sc,
             "roles": {ro: {m: float(np.mean([sc[l][m] for l in ls])) for m in ("bleu", "chrf")} for ro, ls in roles.items()},
             "fidelity": {ro: float(np.nanmean([v["rho"] for v in fid.values() if v["role"] == ro])) for ro in {v["role"] for v in fid.values()}},
             "pseudo_error": float(np.mean([v["error_admitted"] for v in gate.values() if v["error_admitted"] is not None])) if gate else None}
        save_json(r, res)
        rows.append(r)
        for f in glob.glob(os.path.join(d, "checkpoints", "*.pt")):         # only the full variant's stage K weights are needed again
            if not (name == "full" and f.endswith("before_c.pt")):
                os.remove(f)
        LOG.info(f"[ablation] {name} (seed {seed}, {r['minutes']:.1f} min): " + " | ".join(f"{ro} chrF++ {v['chrf']:.1f} BLEU {v['bleu']:.1f}" for ro, v in r["roles"].items()))
    for f in glob.glob(os.path.join(root, "full_s*", "checkpoints", "before_c.pt")):
        s = re.search(r"full_s(\d+)", f).group(1)
        if all(os.path.exists(os.path.join(root, re.sub(r"\W+", "_", a[0]).strip("_") + f"_s{s}", "result.json")) for sd, a in todo if str(sd) == s):
            os.remove(f)
    return rows
