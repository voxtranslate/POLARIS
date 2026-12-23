# ======================================================================================================================
# 16. EVALUATION: frozen spine vs POLARIS on the full test sets, next to chance level, with paired significance
#     Every block writes its own file and is skipped when that file exists, so an interrupted evaluation continues.
# ======================================================================================================================
def role_of(cfg: Config, l: str) -> str:
    return "labelled" if l in cfg.anchors else "label-free" if l in cfg.labelfree else "unseen"


def lang_name(l: str) -> str:
    return LANGS[l].name if l in LANGS else l


def cached(path: str, fn: Callable[[], Any]) -> Any:
    if os.path.exists(path):
        return load_json(path)
    need_time(300, os.path.basename(path))
    r = fn()
    save_json(r, path)
    return r


class Evaluator:
    def __init__(self, fleet: Fleet, data: Data, run_dir: str, cap: Optional[int] = None):
        self.fleet, self.data, self.cfg, self.M = fleet, data, fleet.cfg, fleet.main
        self.dir = os.path.join(run_dir, "eval")
        os.makedirs(self.dir, exist_ok=True)
        self.cap = self.cfg.eval_cap if cap is None else cap
        self.hub = self.M.hub_lang

    def take(self, rs: List[Dict], cap: int) -> List[Dict]:
        return rs if not cap or len(rs) <= cap else [rs[i] for i in sorted(np.random.default_rng(0).permutation(len(rs))[:cap])]

    # ---- where unseen languages are
    def support(self, l: str) -> List[Dict]:
        """Raw audio used to place a language: its training audio, or, for a language that has none here, a third of its test
        SENTENCES without their references.  Those sentences are then excluded from that language's scores."""
        c = self.cfg
        return [r for r in self.data.train if r["lang"] == l] if l in c.anchors else self.data.unlab[l] if l in c.labelfree else self.support_split(l)[0]

    def support_split(self, l: str) -> Tuple[List[Dict], List[Dict]]:
        rs = self.data.test[l]
        a = [r for r in rs if stable_hash("sup" + r["sid"]) % 3 == 0]
        return a, [r for r in rs if stable_hash("sup" + r["sid"]) % 3 != 0]

    def coords(self) -> Dict[str, torch.Tensor]:
        """Final positions: trained ones for languages with training data, a compass fix for the dark ones.  Without label-free
        rounds nobody has moved the label-free languages from their initial value, so they get a fix from their audio here."""
        def run():
            out = {l: {"e": self.M.E[self.M.lix[l]].detach().cpu().tolist(), "method": "trained"} for l in self.M.langs}
            jobs = list(self.cfg.dark) + ([l for l in self.cfg.labelfree if self.data.unlab[l]] if self.cfg.c_rounds == 0 and self.cfg.adapter != "none" else [])
            res = self.fleet.map(jobs, lambda M, l: locate(M, self.data, self.data.unlab[l] if l in self.cfg.labelfree else self.support(l), self.cfg.locate, self.cfg.seed, trace=True), "compass fixes (unseen languages)")
            for l, r in zip(jobs, res):
                out[l] = {**{k: (v.cpu().tolist() if torch.is_tensor(v) else v) for k, v in r.items()}}
            return out
        j = cached(os.path.join(self.dir, "coords.json"), run)
        return {l: torch.tensor(r["e"], device=self.fleet.devices[0]) for l, r in j.items()}

    def test_recs(self, l: str, cap: int) -> List[Dict]:
        return self.take(self.support_split(l)[1] if l in self.cfg.dark else self.data.test[l], cap)

    def reranker(self) -> Parallax:
        """The parallax gate, calibrated on the final weights, as a test-time decoder for languages without labels."""
        if getattr(self, "_px", None) is None:
            tr = {l: self.M.E[self.M.lix[l]].detach() for l in self.cfg.anchors}
            jobs = [(a, [r for r in self.data.train if r["lang"] == a]) for a in self.cfg.anchors]
            fx = self.fleet.map(jobs, lambda M, j: locate(M, self.data, j[1], self.cfg.locate, self.cfg.seed + 9, exclude=j[0]), "compass rehearsals")
            self._px, rep = calibrate_gate(self.fleet, self.data, {j[0]: r["e"].to(tr[j[0]]) for j, r in zip(jobs, fx)})
            save_json(rep, os.path.join(self.dir, "reranker.json"))
        return self._px

    # ---- one table cell
    def score(self, h: List[str], ref: List[str], tl: str) -> Dict[str, float]:
        return {"bleu": bleu(h, ref, tl), "chrf": chrf(h, ref), "chrf_chance": chance_level(chrf, h, ref), "n": len(h)}

    def s2tt(self) -> Dict:
        """Speech -> English on every test utterance: frozen spine, frozen spine as a cascade (ASR then MT), POLARIS."""
        co, out = self.coords(), {}
        for l in self.cfg.low:
            def run(l=l):
                rs = self.test_recs(l, self.cap)
                ref = [self.data.ref[self.hub][r["sid"]] for r in rs]
                H = {"spine": translate(self.fleet, self.data, rs, self.hub, None, self.cfg.beams, f"spine {l}"),
                     "polaris": translate(self.fleet, self.data, rs, self.hub, co, self.cfg.beams, f"POLARIS {l}")}
                if self.cfg.adapter == "chart" and l not in self.cfg.anchors:
                    H["parallax"] = parallax_translate(self.fleet, self.data, self.reranker(), rs, co[l], f"parallax {l}")
                if self.data.real and LANGS[l].spine_speech and LANGS[l].spine_text:
                    asr = translate(self.fleet, self.data, rs, l, None, 1, f"spine ASR {l}")
                    H["cascade"] = translate_text(self.fleet, asr, l, self.hub, None, self.cfg.beams, f"spine MT {l}")
                r = {"role": role_of(self.cfg, l), **{s: self.score(h, ref, self.hub) for s, h in H.items()}}
                r["test"] = paired_bootstrap(H["polaris"], H["spine"], ref)
                r["outputs"] = {"sid": [x["sid"] for x in rs], "source": [x["text"] for x in rs], "ref": ref, **H}
                return r
            out[l] = cached(os.path.join(self.dir, f"s2tt_{l}.json"), run)
            r = out[l]
            LOG.info(f"[eval] {l:>4} ({r['role']}) speech->{self.hub}: spine BLEU {r['spine']['bleu']:.1f} chrF++ {r['spine']['chrf']:.1f} | POLARIS BLEU {r['polaris']['bleu']:.1f} "
                     f"chrF++ {r['polaris']['chrf']:.1f} (chance {r['polaris']['chrf_chance']:.1f}) | dBLEU {r['test']['d_bleu']:+.1f} [{r['test']['bleu_lo']:+.1f}, {r['test']['bleu_hi']:+.1f}]"
                     + (f" | with parallax decoding {r['parallax']['bleu']:.1f} / {r['parallax']['chrf']:.1f}" if "parallax" in r else ""))
        return out

    def directions(self) -> Dict:
        """The other directions on a fixed sample: speech -> other languages (including targets never paired with speech), ASR, text."""
        co, cap, out = self.coords(), self.cfg.eval_cap_other, {}
        tg = [t for t in dict.fromkeys(self.cfg.train_targets + self.cfg.zero_targets) if t != self.hub]
        for l in self.cfg.low:
            def run(l=l):
                rs, r = self.test_recs(l, cap), {}
                for t in tg:
                    q = [x for x in rs if x["sid"] in self.data.ref[t]]
                    ref = [self.data.ref[t][x["sid"]] for x in q]
                    for s, c in (("spine", None), ("polaris", co)):
                        r[f"s2tt-{t}|{s}"] = self.score(translate(self.fleet, self.data, q, t, c, 1, f"{s} {l}>{t}"), ref, t)
                if self.data.real and LANGS[l].spine_text:
                    ref = [x["text"] for x in rs]
                    en = [self.data.ref[self.hub][x["sid"]] for x in rs]
                    for s, c in (("spine", None), ("polaris", co)):
                        w, ch = wer_cer(translate(self.fleet, self.data, rs, l, c, 1, f"{s} ASR {l}"), ref)
                        r[f"asr|{s}"] = {"wer": w, "cer": ch, "n": len(rs)}
                        e = None if c is None else c[l]
                        r[f"t2tt-{l}>{self.hub}|{s}"] = self.score(translate_text(self.fleet, ref, l, self.hub, e, 1), en, self.hub)
                        r[f"t2tt-{self.hub}>{l}|{s}"] = self.score(translate_text(self.fleet, en, self.hub, l, e, 1), ref, l)
                return r
            out[l] = cached(os.path.join(self.dir, f"directions_{l}.json"), run)
            LOG.info(f"[eval] {l:>4} other directions: " + " ".join(f"{k} {fmt(v.get('chrf', v.get('cer')))}" for k, v in out[l].items() if k.endswith("polaris")))
        return out

    def retrieval(self) -> Dict:
        """Any-to-any search in the hub: a spoken query finds the English sentence / the photo caption."""
        def run():
            co, res = self.coords(), {}
            for l in self.cfg.low:
                rs = self.test_recs(l, self.cfg.eval_cap_other)
                sids = sorted({r["sid"] for r in rs})
                T = np.concatenate([flat(self.M.hub_of_text([self.data.ref[self.hub][s] for s in sids[i:i + 64]], [self.hub] * len(sids[i:i + 64]))) for i in range(0, len(sids), 64)])
                r = {}
                for s, c in (("spine", None), ("polaris", co)):
                    Z = speech_codes(self.fleet, self.data, rs, c)
                    r[s] = {**recall_at(Z @ T.T, [x["sid"] for x in rs], sids), "candidates": len(sids)}
                res[l] = r
            st, ix = self.data.images("test"), list(range(min(1000, len(self.data.images("test").items))))
            V = image_codes(self.fleet, st, ix)
            caps = [st.items[i]["caps"][self.hub][0] for i in ix]
            T = np.concatenate([flat(self.M.hub_of_text(caps[i:i + 64], [self.hub] * len(caps[i:i + 64]))) for i in range(0, len(caps), 64)])
            res["photo>text"] = {"polaris": {**recall_at(V @ T.T, ix, ix), "candidates": len(ix)}}
            return res
        r = cached(os.path.join(self.dir, "retrieval.json"), run)
        LOG.info("[eval] speech->text retrieval R@1 (hub): " + " ".join(f"{l} {v['polaris']['R@1']:.0f}" for l, v in r.items()))
        return r

    def forgetting(self) -> Dict:
        """High-resource languages use the origin of the chart: their outputs must be IDENTICAL to the spine's, not just close."""
        def run():
            hl = [t for t in dict.fromkeys(self.cfg.pivots + self.cfg.zero_targets) if t != self.hub]
            sids = list(self.data.txt[self.hub]["test"])[: self.cfg.eval_cap_other]
            r = {}
            for t in hl:
                q = [s for s in sids if s in self.data.ref[t]]
                src, ref = [self.data.ref[t][s] for s in q], [self.data.ref[self.hub][s] for s in q]
                zero = torch.zeros(self.M.dim, device=self.fleet.devices[0])
                a, b = translate_text(self.fleet, src, t, self.hub, None, 1), translate_text(self.fleet, src, t, self.hub, zero, 1)
                c = translate_text(self.fleet, src, t, self.hub, self.M.centroid(), 1)
                r[t] = {"spine": self.score(a, ref, self.hub), "origin": self.score(b, ref, self.hub), "identical": float(np.mean([x == y for x, y in zip(a, b)])),
                        "adapters left on": self.score(c, ref, self.hub)}
            return r
        r = cached(os.path.join(self.dir, "forgetting.json"), run)
        LOG.info("[eval] non-forgetting (text): " + " ".join(f"{t}: identical {100 * v['identical']:.0f}% (chrF++ {v['spine']['chrf']:.1f}; with adapters left on {v['adapters left on']['chrf']:.1f})" for t, v in r.items()))
        return r

    def images(self) -> Dict:
        """Photo -> caption on Crossmodal-3600.  Languages outside caption_langs were never paired with a photo."""
        def run():
            st, r = self.data.images("test"), {}
            ix = list(range(len(st.items)))
            ix = ix if not self.cap else ix[: 4 * self.cap]
            for t in self.cfg.caption_eval:
                q = [i for i in ix if st.items[i]["tok"].get(t)]
                h = caption(self.fleet, st, q, t, self.cfg.beams, f"photo>{t}")
                hh, rr = [caption_tokens(x) for x in h], [[caption_tokens(x) for x in st.items[i]["tok"][t]] for i in q]
                r[t] = {"cider": cider_d(hh, rr), "cider_chance": cider_d(hh, rr[7:] + rr[:7]), "n": len(q), "paired_in_training": t in self.cfg.caption_langs,
                        "examples": [{"id": st.items[i]["id"], "hyp": x, "ref": st.items[i]["caps"][t][0]} for i, x in list(zip(q, h))[:24]]}
            return r
        r = cached(os.path.join(self.dir, "images.json"), run)
        LOG.info("[eval] Crossmodal-3600 CIDEr: " + " ".join(f"{t} {v['cider']:.3f} (chance {v['cider_chance']:.3f})" for t, v in r.items()))
        return r

    # ---- does the label-free compass point to where the labels would?
    def placement(self) -> Dict:
        """Label-free and unseen languages: translation quality at the position each strategy finds, with the SAME weights: those from
        before any label-free round, because later weights were trained at the positions one of the strategies chose."""
        cfg, out = self.cfg, {}
        if cfg.adapter != "chart":
            return out
        path = os.path.join(os.path.dirname(self.dir), "checkpoints", "before_c.pt")
        P, now = self.fleet.params[0], {k: v.detach().clone() for k, v in self.fleet.params[0].items()}

        def put(w):
            with torch.no_grad():
                for k, p in P.items():
                    p.copy_(w[k].to(p.device) if k in w else p)
            self.fleet.broadcast()
        if os.path.exists(path):
            put(torch.load(path, map_location="cpu", weights_only=True))
        try:
            return self._placement(cfg, out)
        finally:
            put(now)

    def _placement(self, cfg: Config, out: Dict) -> Dict:
        for l in cfg.labelfree + cfg.dark:
            def run(l=l):
                sup, rs = self.support(l), self.test_recs(l, max(60, self.cfg.eval_cap_other // 2))
                ref = [self.data.ref[self.hub][r["sid"]] for r in rs]
                lab = [r for r in (self.data.valid[l] if l in cfg.labelfree else sup) if r["sid"] in self.data.ref[self.hub]]
                jobs = [("origin (spine)", None, 0), ("centroid", "centroid", 0), ("nearest", "nearest", 0), ("entropy", "entropy", 0), ("compass", "compass", 0)]
                jobs += [(f"{k} labels", "fewshot", k) for k in cfg.fewshot if k <= len(lab)]
                res = self.fleet.map([j for j in jobs if j[1]], lambda M, j: locate(M, self.data, lab if j[1] == "fewshot" else sup, j[1], cfg.seed, shots=j[2]), f"placement {l}")
                pos, r = {j[0]: x["e"] for j, x in zip([j for j in jobs if j[1]], res)}, {}
                test = cache_low(self.M, self.data, fixed_batches(rs, len(rs), 8 if self.data.real else 32, 0))
                for name, m, _ in jobs:
                    h = translate(self.fleet, self.data, rs, self.hub, None if m is None else {l: pos[name].to(self.fleet.devices[0])}, 1)
                    at = torch.zeros(self.M.dim, device=self.M.device) if m is None else pos[name].to(self.M.device)
                    with torch.no_grad():
                        loss = float(torch.cat([batch_loss(self.M, self.data, c, at, False) for c in test]).mean())
                    r[name] = {**self.score(h, ref, self.hub), "loss": loss, "e": None if m is None else pos[name].cpu().tolist()}
                return r
            out[l] = cached(os.path.join(self.dir, f"placement_{l}.json"), run)
            LOG.info(f"[place] {l:>4}: " + " | ".join(f"{k} {v['chrf']:.1f}" for k, v in out[l].items()))
        return out

    def displacement(self) -> Dict:
        """What if the compass were wrong?  Every language without labels is moved from its position towards the centre of the chart.
        The gate is the one calibrated for normal use: it is not told about the displacement."""
        cfg = self.cfg
        if cfg.adapter != "chart":
            return {}
        c = self.M.E[: len(cfg.anchors)].detach().mean(0)
        out: Dict[str, Dict] = {}
        for l in cfg.labelfree + cfg.dark:
            def run(l=l):
                P, e, r = self.reranker(), self.coords()[l].to(c), {}
                rs = self.test_recs(l, max(60, cfg.eval_cap_other))
                for d in (0.0, 0.33, 0.67, 1.0):
                    o = observe_all(self.fleet, self.data, [(rs, e + d * (c - e), "")], f"displaced {l} {d:.0%}")
                    gold = [self.data.ref[self.hub][x["sid"]] for x in o["recs"]]
                    pick, raw, _ = P.judge(o)
                    first, best = [x[0] for x in o["cand"]], [x[j] for x, j in zip(o["cand"], pick)]
                    err = lambda hs: np.array([1 - sent_chrf(h, g) / 100 for h, g in zip(hs, gold)])
                    S = gate_scores(o, raw, cfg.gate_beams)
                    r[f"{d:.2f}"] = {"first": self.score(first, gold, self.hub), "parallax": self.score(best, gold, self.hub),
                                     "aurc": {k: risk_coverage(v, err(best if k == "parallax" else first))[2] for k, v in S.items()}}
                return r
            out[l] = cached(os.path.join(self.dir, f"displacement_{l}.json"), run)
        for d in next(iter(out.values())):
            m = lambda f: float(np.mean([f(x[d]) for x in out.values()]))
            LOG.info(f"[displace] {float(d):.0%} towards the centre: chrF++ best beam {m(lambda x: x['first']['chrf']):.1f}, parallax {m(lambda x: x['parallax']['chrf']):.1f} | AURC confidence "
                     f"{m(lambda x: x['aurc']['confidence']):.3f}, parallax {m(lambda x: x['aurc']['parallax']):.3f}")
        return out

    def fidelity(self) -> Dict:
        """Energy against translation loss at many chart positions per language (labels are read only here, to check)."""
        cfg = self.cfg
        if cfg.adapter != "chart":
            return {}

        def one(M: Polaris, l: str) -> Dict:
            rs = [r for r in (self.data.valid.get(l) or self.support(l)) if r["sid"] in self.data.ref[self.hub]]
            cache = cache_low(M, self.data, fixed_batches(rs, 24 if self.data.real else 48, 8 if self.data.real else 24, 3))
            A = M.E[: len(cfg.anchors)].detach().float()
            if cfg.compass == "corrected":
                first_words(M, cache, A.mean(0))
            g = torch.Generator().manual_seed(5)
            pts = [A.mean(0), *A, torch.zeros_like(A[0]), 0.5 * A.mean(0)]
            while len(pts) < len(A) + 3 + 14:
                w = torch.distributions.Dirichlet(torch.ones(len(A)) * 0.4).sample().to(A) if len(pts) % 2 else torch.softmax(torch.randn(len(A), generator=g).to(A) * 2, 0)
                pts.append(w @ A + torch.randn(A.shape[1], generator=g).to(A) * A.std(0) * 0.5)
            with torch.no_grad():
                E = [float(torch.cat([batch_energy(M, c, p, 0, False) for c in cache]).mean()) for p in pts]
                L = [float(torch.cat([batch_loss(M, self.data, c, p, False) for c in cache]).mean()) for p in pts]
            a, b = np.polyfit(L, E, 1)
            eps = float(np.max(np.abs(np.array(E) - (a * np.array(L) + b))))
            return {"role": role_of(cfg, l), "E": E, "L": L, "rho": spearman(E, L), "slope": float(a), "eps": eps,
                    "regret": float(L[int(np.argmin(E))] - min(L)), "bound": 2 * eps / a if a > 0 else None, "spread": float(np.mean(L) - min(L))}

        def run():
            ls = list(cfg.low)
            seed_all(11)
            return dict(zip(ls, self.fleet.map(ls, one, "compass fidelity")))
        r = cached(os.path.join(self.dir, "fidelity.json"), run)
        LOG.info("[place] rank correlation of the label-free energy with the translation loss: " + " ".join(f"{l} {fmt(v['rho'], 2)}" for l, v in r.items()))
        return r

    def everything(self) -> Dict:
        r = {"s2tt": {l: {k: v for k, v in x.items() if k != "outputs"} for l, x in self.s2tt().items()}, "placement": self.placement(), "fidelity": self.fidelity(), "displacement": self.displacement(),
             "directions": self.directions(), "retrieval": self.retrieval(), "forgetting": self.forgetting()}
        if self.cfg.v_steps:
            r["images"] = self.images()
        roles = defaultdict(list)
        for l, x in r["s2tt"].items():
            roles[x["role"]].append(l)
        r["mean"] = {ro: {s: {m: float(np.mean([r["s2tt"][l][s][m] for l in ls])) for m in ("bleu", "chrf")} for s in ("spine", "polaris")} for ro, ls in roles.items()}
        save_json(r, os.path.join(self.dir, "summary.json"))
        for ro, v in r["mean"].items():
            LOG.info(f"[eval] mean over {ro} languages: spine BLEU {v['spine']['bleu']:.1f} / chrF++ {v['spine']['chrf']:.1f} -> POLARIS {v['polaris']['bleu']:.1f} / {v['polaris']['chrf']:.1f}")
        return r


def speech_codes(fleet: Fleet, data: Data, recs: Sequence[Dict], coords: Optional[Dict[str, torch.Tensor]]) -> np.ndarray:
    """Hub codes of speech, moved to the English view by the predictor."""
    parts = by_length(recs, min(16, fleet.cfg.eval_bs), longest_first=True)

    @torch.no_grad()
    def fn(M: Polaris, ix: List[int]) -> np.ndarray:
        M.set_train(False)
        p = [recs[i] for i in ix]
        x, m = data.feats(p)
        e = None if coords is None else torch.stack([coords[r["lang"]].to(M.device) for r in p])
        with M.amp():
            mem, mm = M.hear_up(M.hear_low(x.to(M.device), m.to(M.device)), m.to(M.device), e)
        return flat(M.predict(M.pool(mem, mm), [M.hub_lang] * len(p)))
    Z = np.concatenate(fleet.map(parts, fn))
    return Z[np.argsort([i for ix in parts for i in ix])]         # back to the order of recs


def image_codes(fleet: Fleet, st: ImageStore, ix: Sequence[int]) -> np.ndarray:
    @torch.no_grad()
    def fn(M: Polaris, p: List[int]) -> np.ndarray:
        M.set_train(False)
        return flat(M.predict(M.pool(*M.vis(st.batch(p).to(M.device))), [M.hub_lang] * len(p)))
    return np.concatenate(fleet.map([list(ix[i:i + 64]) for i in range(0, len(ix), 64)], fn))


# ======================================================================================================================
# 17. LAYER LEDGER: which layers produce the improvement?
#     The adapter output of layer u is multiplied by s_u in [0, 1].  s = 0 is the frozen spine, s = 1 is POLARIS, and because
#     adapters are linear in e, s = t (for all layers) is the chart position t e.  Along that ray
#         credit_u = - integral_0^1  dL/ds_u (t 1) dt ,      sum_u credit_u = L(0) - L(1)   (completeness, checked below).
#     A credit is a claim, so it is tested: remove the top layers and the improvement must go, keep only them and it must stay.
# ======================================================================================================================
class Ledger:
    def __init__(self, fleet: Fleet, data: Data, ev: Evaluator, run_dir: str):
        self.fleet, self.data, self.ev, self.cfg, self.M = fleet, data, ev, fleet.cfg, fleet.main
        self.dir = os.path.join(run_dir, "ledger")
        os.makedirs(self.dir, exist_ok=True)
        self.units = [f"{t} {i}" if t != "hub" else "hub feedback" for t, i in self.M.units]
        self.active = [u for u, (t, _) in enumerate(self.M.units) if t != "reader"]     # speech translation never uses the text reader

    def recs(self, l: str) -> List[Dict]:
        rs = self.data.valid.get(l) or self.ev.support(l)
        return [r for r in rs if r["sid"] in self.data.ref[self.M.hub_lang]][: self.cfg.ledger_utts]

    def loss(self, M: Polaris, cache: List[Dict], e: torch.Tensor, s: Optional[torch.Tensor], grad: bool = False):
        M.ctx.s = s
        try:
            return torch.cat([batch_loss(M, self.data, c, e, grad) for c in cache])
        finally:
            if not grad:
                M.ctx.s = None

    def credit(self, M: Polaris, l: str, e: torch.Tensor) -> Dict:
        M.set_train(False)
        cache = cache_low(M, self.data, fixed_batches(self.recs(l), 10 ** 6, 4 if self.data.real else 48, 0))
        n, U = sum(len(c["recs"]) for c in cache), len(M.units)
        xs, ws = np.polynomial.legendre.leggauss(self.cfg.ledger_path)         # Gauss-Legendre nodes on [0, 1]
        tot = np.zeros(U)
        for t, w in zip((xs + 1) / 2, ws / 2):
            for c in cache:
                s = torch.full((U,), float(t), device=M.device, requires_grad=True)
                M.ctx.s = s
                L = batch_loss(M, self.data, c, e, True).sum()
                g, = torch.autograd.grad(L * 256.0, s)
                M.ctx.s = None
                tot -= w * g.double().cpu().numpy() / 256.0 / n
        with torch.no_grad():
            l0 = float(self.loss(M, cache, e, torch.zeros(U, device=M.device)).mean())
            l1 = float(self.loss(M, cache, e, None).mean())
        return {"credit": tot.tolist(), "loss_spine": l0, "loss_polaris": l1, "gain": l0 - l1, "sum": float(tot.sum()),
                "completeness_error": abs(float(tot.sum()) - (l0 - l1)) / max(1e-6, abs(l0 - l1)), "role": role_of(self.cfg, l), "n": n}

    def interventions(self, M: Polaris, l: str, e: torch.Tensor, credit: np.ndarray) -> Dict:
        """Share of the improvement left after switching layers off (knock-out) or leaving only some on (keep-only)."""
        cache = cache_low(M, self.data, fixed_batches(self.recs(l), 10 ** 6, 8 if self.data.real else 48, 0))
        U, act = len(M.units), self.active
        order = [u for u in np.argsort(-credit) if u in act]
        ks = [k for k in (1, 2, 4, 8, 12, 16, 24, 32) if k < len(act)] + [len(act)]
        rng = np.random.default_rng(0)
        with torch.no_grad():
            f = lambda s: float(self.loss(M, cache, e, s).mean())
            zero, one = torch.zeros(U, device=M.device), torch.ones(U, device=M.device)
            l0, l1 = f(zero), f(one)
            share = lambda v: (l0 - v) / (l0 - l1) if abs(l0 - l1) > 1e-6 else float("nan")

            def without(us):
                s = one.clone(); s[list(us)] = 0.0
                return share(f(s))

            def only(us):
                s = zero.clone(); s[list(us)] = 1.0
                return share(f(s))
            out = {"k": ks, "knock_top": [without(order[:k]) for k in ks], "knock_bottom": [without(order[-k:]) for k in ks],
                   "knock_random": [float(np.mean([without(rng.permutation(act)[:k]) for _ in range(3)])) for k in ks],
                   "keep_top": [only(order[:k]) for k in ks], "keep_random": [float(np.mean([only(rng.permutation(act)[:k]) for _ in range(3)])) for k in ks]}
            single = {self.units[u]: 1.0 - without([u]) for u in order[:12]}
        return {**out, "single_removal": single, "order": [self.units[u] for u in order]}

    def bypass(self, M: Polaris, l: str, e: torch.Tensor) -> Dict:
        """Which layers of the SPINE carry the language?  Each frozen layer is skipped (its input is passed on) and the loss is
        measured with POLARIS on: a layer that matters makes the loss jump."""
        cache = cache_low(M, self.data, fixed_batches(self.recs(l), 16 if self.data.real else 48, 8 if self.data.real else 48, 0))
        towers = {"speech": list(M.spine.speech.encoder.layers)[M.start:], "decoder": list(M.spine.t2t.text_decoder.layers)}
        with torch.no_grad():
            base = float(self.loss(M, cache, e, None).mean())
            r: Dict[str, List[float]] = {}
            for t, layers in towers.items():
                r[t] = []
                for layer in layers:
                    def skip(mod, args, kw, out):
                        x = args[0] if args else kw["hidden_states"]
                        return (x, *out[1:]) if isinstance(out, tuple) else x
                    h = layer.register_forward_hook(skip, with_kwargs=True)
                    try:
                        r[t].append(float(self.loss(M, cache, e, None).mean()) - base)
                    finally:
                        h.remove()
        return {"base": base, "first": {"speech": M.start, "decoder": 0}, "increase": r}

    def run(self) -> Dict:
        co = self.ev.coords()
        ls = list(self.cfg.low)
        cr = cached(os.path.join(self.dir, "credit.json"), lambda: dict(zip(ls, self.fleet.map(ls, lambda M, l: self.credit(M, l, co[l].to(M.device)), "ledger: credits"))))
        mean = np.mean([cr[l]["credit"] for l in self.cfg.anchors], 0)
        pick = [self.cfg.anchors[0], *self.cfg.labelfree[:2], *self.cfg.dark[:1]]
        iv = cached(os.path.join(self.dir, "interventions.json"),
                    lambda: dict(zip(pick, self.fleet.map(pick, lambda M, l: self.interventions(M, l, co[l].to(M.device), np.array(cr[l]["credit"])), "ledger: interventions"))))
        by = cached(os.path.join(self.dir, "bypass.json"), lambda: dict(zip(pick, self.fleet.map(pick, lambda M, l: self.bypass(M, l, co[l].to(M.device)), "ledger: bypass"))))
        tower = defaultdict(float)
        for u, (t, _) in enumerate(self.M.units):
            tower[t] += float(mean[u])
        tot = sum(tower.values()) or 1.0
        out = {"units": self.units, "towers": [t for t, _ in self.M.units], "credit": cr, "interventions": iv, "bypass": by, "tower_share": {t: v / tot for t, v in tower.items()},
               "top": [{"layer": self.units[u], "share": float(mean[u] / (mean.sum() or 1.0))} for u in np.argsort(-mean)[:10]]}
        save_json(out, os.path.join(self.dir, "ledger.json"))
        LOG.info("[ledger] improvement by tower: " + ", ".join(f"{t} {100 * v:.0f}%" for t, v in out["tower_share"].items()) + " | top layers: "
                 + ", ".join(f"{x['layer']} ({100 * x['share']:.0f}%)" for x in out["top"][:6]))
        LOG.info("[ledger] completeness error: " + " ".join(f"{l} {100 * v['completeness_error']:.1f}%" for l, v in cr.items()))
        for l, v in iv.items():
            i = min(range(len(v["k"])), key=lambda i: abs(v["k"][i] - 4))
            LOG.info(f"[ledger] {l}: improvement left without the top {v['k'][i]} layers {100 * v['knock_top'][i]:.0f}%, without {v['k'][i]} random ones {100 * v['knock_random'][i]:.0f}%, "
                     f"with only the top {v['k'][i]} {100 * v['keep_top'][i]:.0f}%")
        return out
