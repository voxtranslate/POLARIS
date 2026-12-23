# ======================================================================================================================
# 13. COMPASS FIX: find a language nobody labelled, from raw audio, by minimising an energy over e
# ======================================================================================================================
def fixed_batches(recs: Sequence[Dict], n: int, bs: int, seed: int) -> List[List[Dict]]:
    """n utterances, the same for every method, in batches of similar length."""
    rng = np.random.default_rng(seed)
    pick = [recs[i] for i in rng.permutation(len(recs))[:n]]
    pick.sort(key=lambda r: r["n"])
    return [pick[i:i + bs] for i in range(0, len(pick), bs)]


def by_length(recs: Sequence[Dict], size: int, longest_first: bool = False) -> List[List[int]]:
    """Indices of utterances in batches of similar length: at most ``size``, fewer when they are long, because the memory of
    attention grows with batch x length^2 (never more than 8 clips of 30 s, or the same cost)."""
    order, out = sorted(range(len(recs)), key=lambda i: -recs[i]["n"] if longest_first else recs[i]["n"]), []
    for i in order:
        b = out[-1] if out else None
        if b is None or len(b) >= size or (len(b) + 1) * max(recs[b[0]]["n"], recs[i]["n"]) ** 2 > 8 * 1500 ** 2:
            out.append([i])
        else:
            b.append(i)
    return out


@torch.no_grad()
def cache_low(M: Polaris, data: Data, batches: List[List[Dict]]) -> List[Dict]:
    out = []
    for k, b in enumerate(batches):
        x, m = data.feats(b)
        m = m.to(M.device)
        with M.amp():
            h0 = M.hear_low(x.to(M.device), m)
        out.append({"h0": h0, "m": m, "recs": b, "k": k})
    return out


@torch.no_grad()
def first_words(M: Polaris, cache: List[Dict], e: torch.Tensor) -> None:
    """What the model writes at position e.  Entropy is read along this text at every other position."""
    for c in cache:
        if "words" not in c:
            with M.amp():
                mem, mm = M.hear_up(c["h0"], c["m"], e[None].expand(len(c["m"]), -1))
                mem = M.with_hub(mem, mm)
            c["words"] = [h or "." for h in M.write(mem, mm, M.hub_lang)]


def batch_energy(M: Polaris, c: Dict, e: torch.Tensor, mask_seed: int, grad: bool) -> torch.Tensor:
    """Per-utterance compass energy at one chart position e (dim,), in nats: entropy + taught latent correction."""
    gen = torch.Generator().manual_seed(1000 * c["k"] + mask_seed)
    ee = e[None].expand(len(c["m"]), -1)
    with torch.set_grad_enabled(grad), M.amp():
        mem, mm = M.hear_up(c["h0"], c["m"], ee, ckpt=grad and (M.cfg.world == "real" or M.device.type == "cuda"))
        memm, _ = M.hear_up(M.latent_mask(c["h0"], c["m"], gen), c["m"], ee, ckpt=grad and (M.cfg.world == "real" or M.device.type == "cuda"))
    with torch.set_grad_enabled(grad):
        J = M.energy(mem, mm, memm)
        if M.cfg.compass != "corrected":
            return J
        with M.amp():
            H = M.nll(M.with_hub(mem, mm), mm, c["words"], [M.hub_lang] * len(c["m"]), want_entropy=True)[1]
        return H + (M.c_w[1] - M.c_w[0]).exp().detach() * J


def batch_loss(M: Polaris, data: Data, c: Dict, e: torch.Tensor, grad: bool, texts: Optional[List[str]] = None, entropy: bool = False) -> torch.Tensor:
    """Per-utterance translation loss (gold English unless texts are given) or token entropy at chart position e."""
    ee = e[None].expand(len(c["m"]), -1)
    texts = texts or [data.ref[M.hub_lang][r["sid"]] for r in c["recs"]]
    with torch.set_grad_enabled(grad), M.amp():
        mem, mm = M.hear_up(c["h0"], c["m"], ee, ckpt=grad and (M.cfg.world == "real" or M.device.type == "cuda"))
        out = M.nll(M.with_hub(mem, mm), mm, texts, [M.hub_lang] * len(texts), want_entropy=entropy)
    return out[1] if entropy else out


def nearest_anchor(M: Polaris, data: Data, cache: List[Dict], seed: int) -> str:
    """The labelled language whose frozen low-level speech statistics are closest (no labels involved)."""
    def stat(cs):
        num = sum((c["h0"].float() * c["m"][..., None]).sum((0, 1)) for c in cs)
        return num / sum(c["m"].sum() for c in cs)
    means = torch.stack([stat(cache_low(M, data, fixed_batches([r for r in data.train if r["lang"] == a], 32, 8, seed))) for a in M.cfg.anchors])
    sd = means.std(0).clamp_min(1e-5)
    d = (((means - stat(cache)) / sd) ** 2).mean(1)
    return M.cfg.anchors[int(d.argmin())]


def locate(M: Polaris, data: Data, recs: Sequence[Dict], method: str, seed: int = 0, shots: int = 0, exclude: str = "", trace: bool = False) -> Dict:
    """Chart position of a language from ``recs``.
    compass   minimise entropy + taught latent correction (this work)   entropy  minimise the decoder's token entropy (EMEA-style)
    centroid  mean of the labelled languages                         nearest  position of the acoustically closest labelled one
    fewshot   minimise the translation loss on ``shots`` labelled utterances (an oracle, for reference)
    ``exclude`` removes one anchor from every prior: used to rehearse the unseen-language case on labelled languages."""
    cfg = M.cfg
    if M.langs and cfg.adapter == "none":
        return {"e": M.E[0].detach().float().clone(), "method": method}
    M.set_train(False)
    keep = [i for i, a in enumerate(cfg.anchors) if a != exclude]
    A = M.E[keep].detach().float()
    center, sd = A.mean(0), A.std(0, unbiased=False).clamp_min(0.05)
    info: Dict[str, Any] = {"method": method}
    if method == "centroid" or cfg.adapter == "shared":
        return {**info, "e": center}
    bs = 8 if cfg.world == "real" else 32
    n = shots if method == "fewshot" else cfg.fix_utts
    cache = cache_low(M, data, fixed_batches(recs, n, bs, seed))
    if method == "nearest":
        a = nearest_anchor(M, data, cache, seed)
        return {**info, "e": M.E[M.lix[a]].detach().float().clone(), "anchor": a}
    if method == "entropy" or (method == "compass" and cfg.compass == "corrected"):
        first_words(M, cache, center)

    def objective(c: Dict, e: torch.Tensor, step: int, grad: bool) -> torch.Tensor:
        if method == "compass":
            return batch_energy(M, c, e, step, grad).mean()
        if method == "fewshot":
            return batch_loss(M, data, c, e, grad).mean()
        return batch_loss(M, data, c, e, grad, c["words"], entropy=True).mean()

    # 1. coarse look: the centre, every anchor, half-way points; 2. gradient descent from the best one
    cand = torch.cat([center[None], A, 0.5 * (A + center)])
    probe = cache[:: max(1, len(cache) // 3)][:3]
    with torch.no_grad():
        look = torch.stack([torch.stack([objective(c, e, 0, False) for c in probe]).mean() + cfg.fix_prior * (((e - center) / sd) ** 2).mean() for e in cand])
    start = cand[int(look.argmin())]
    e = start.clone().requires_grad_(True)
    opt = torch.optim.Adam([e], lr=cfg.fix_lr)
    path, tail = [start.clone()], []
    for it in range(cfg.fix_steps):
        c = cache[it % len(cache)]
        prior = cfg.fix_prior * (((e - center) / sd) ** 2).mean()
        obj = objective(c, e, it, True)
        g, = torch.autograd.grad((obj + prior) * 1024.0, e)       # scaled: fp16 activations flush tiny gradients to zero
        e.grad = g / 1024.0
        if not torch.isfinite(e.grad).all():
            continue
        for q in opt.param_groups:
            q["lr"] = cfg.fix_lr * (1 - 0.8 * it / max(1, cfg.fix_steps))
        opt.step()
        path.append(e.detach().clone())
        if it >= cfg.fix_steps // 2:
            tail.append(e.detach().clone())
    out = torch.stack(tail).mean(0) if tail else e.detach().clone()   # averaged iterates: batches are small
    with torch.no_grad():                                         # never worse than the starting point on the same utterances
        f = lambda v: torch.stack([objective(c, v, 7, False) for c in probe]).mean().item()
        a, b = f(start), f(out)
        info.update(start=a, end=b)
        if b > a:
            out = start
    if trace:
        info["path"] = torch.stack(path).cpu()
    return {**info, "e": out.detach()}


# ======================================================================================================================
# 14. PARALLAX GATE: does a translation stand still when the viewpoint moves?
#     One model reading one recording agrees with itself even when it is wrong, so its confidence is weak evidence.  The chart
#     offers something better: other VIEWPOINTS.  The same audio is encoded at the language's position e and at positions moved
#     towards its nearest labelled neighbours, e_v = e + eta (a_v - e).  Every viewpoint proposes translations, and every
#     viewpoint judges all proposals:  l_v(c) = mean token negative log-likelihood of candidate c seen from e_v.
#     A right translation keeps its likelihood when the viewpoint moves; an artefact of one position does not.  The witnesses
#     l_0 .. l_V are strongly correlated, so they are fused by a regression whitened by their joint covariance (ridge), fitted
#     on held-out gold sentences.  Its output, the expected error of c, both picks the translation and gates it.
# ======================================================================================================================
EVIDENCE = ("own", "side mean", "side min", "side max", "shift", "posterior")


def viewpoints(M: Polaris, e: torch.Tensor, exclude: str = "") -> List[torch.Tensor]:
    """e and its neighbours.  ``exclude``: a labelled language used for calibration must not look from its own position."""
    A = M.E[: len(M.cfg.anchors)].detach().float()
    d = ((A - e) ** 2).sum(1)
    ban = M.cfg.anchors.index(exclude) if exclude else -1
    near = [i for i in d.argsort().tolist() if i != ban and float(d[i]) > 1e-6][: M.cfg.gate_views - 1]
    to = A[near] if near else torch.zeros_like(e)[None]           # no other labelled language left: look towards the spine
    # always gate_views viewpoints: with few labelled languages, the same directions are used again at half the distance
    step = [M.cfg.gate_eta * 0.5 ** (j // len(to)) * (to[j % len(to)] - e) for j in range(M.cfg.gate_views - 1)]
    if M.cfg.gate_dir == "random":                                # control: the same distances without the languages' directions
        g = torch.Generator().manual_seed(17)
        step = [F.normalize(torch.randn(len(e), generator=g), dim=0).to(e) * s.norm() for s in step]
    return [e] + [e + s for s in step]


def flat(h: torch.Tensor) -> np.ndarray:
    return F.normalize(h.float(), dim=-1).flatten(1).cpu().numpy()


@torch.no_grad()
def observe(M: Polaris, data: Data, recs: List[Dict], e: torch.Tensor, exclude: str = "", target: str = "") -> Dict[str, Any]:
    """Proposals of every viewpoint for a batch of utterances, and the likelihood of every proposal from every viewpoint."""
    cfg, tl = M.cfg, target or M.hub_lang
    M.set_train(False)
    x, m = data.feats(recs)
    x, m, B, k = x.to(M.device), m.to(M.device), len(recs), cfg.gate_beams
    P = viewpoints(M, e.to(M.device).float(), exclude)
    with M.amp():
        h0 = M.hear_low(x, m)
    mems, props = [], []
    for v, p in enumerate(P):
        with M.amp():
            mem, mm = M.hear_up(h0, m, p[None].expand(B, -1))
            if v == 0:
                h = M.pool(mem, mm)
            mems.append(M.with_hub(mem, mm))
        n = k if v == 0 else 1
        w = M.write(mems[v], mm, tl, beams=n, n_best=n)
        props.append([w[i * n:(i + 1) * n] for i in range(B)])
    cand = [[t or "." for q in props for t in q[i]] for i in range(B)]
    K, tx = len(cand[0]), [t for c in cand for t in c]
    nll = []
    for v, p in enumerate(P):
        M.ctx.e = p[None].expand(B * K, -1)
        with M.amp():
            r = M.nll(mems[v].repeat_interleave(K, 0), mm.repeat_interleave(K, 0), tx, [tl] * (B * K), want_entropy=v == 0)
        if v == 0:
            r, ent = r
        nll.append(r.cpu().numpy().reshape(B, K))
    out = {"cand": cand, "nll": np.stack(nll, -1), "ent": ent.cpu().numpy().reshape(B, K)[:, 0], "recs": recs}
    if tl == M.hub_lang:                                          # round trip through the hub, used by the blueprint's gate only
        out["trip"] = (flat(M.predict(h, [tl] * B)) * flat(M.hub_of_text([c[0] for c in cand], [tl] * B))).sum(1)
    return out


def observe_all(fleet: Fleet, data: Data, jobs: List[Tuple[List[Dict], torch.Tensor, str]], desc: str) -> Dict[str, Any]:
    items = []
    for recs, e, ex in jobs:
        size = max(4, fleet.cfg.eval_bs // 2) if fleet.cfg.world == "real" else fleet.cfg.eval_bs
        items += [([recs[i] for i in ix], e, ex) for ix in by_length(recs, size)]
    out = fleet.map(items, lambda M, it: observe(M, data, *it), desc)
    cat = {k: np.concatenate([o[k] for o in out]) for k in ("nll", "ent", "trip")}
    return {**cat, "recs": [r for o in out for r in o["recs"]], "cand": [c for o in out for c in o["cand"]]}


class Parallax:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def features(self, o: Dict) -> np.ndarray:
        """(n, K, f): evidence on candidate c, independent of the order of the side viewpoints."""
        L = o["nll"]
        words = np.array([[len(c.split()) + 1 for c in cs] for cs in o["cand"]], float)
        s = -L * words[..., None]                                 # log-likelihood of the sentence, up to tokens per word
        s = np.exp(s - s.max(1, keepdims=True))
        post = (s / s.sum(1, keepdims=True)).mean(-1)             # which candidate wins, averaged over viewpoints
        side = L[..., 1:] if L.shape[-1] > 1 else L
        return np.stack([L[..., 0], side.mean(-1), side.min(-1), side.max(-1), L.std(-1), np.log(post + 1e-3)], -1)

    @staticmethod
    def _ridge(X: np.ndarray, y: np.ndarray, lam: float):
        m, s = X.mean(0), X.std(0) + 1e-6
        Z = np.clip((X - m) / s, -4, 4)
        w = np.linalg.solve(Z.T @ Z / len(Z) + lam * np.eye(Z.shape[1]), Z.T @ (y - y.mean()) / len(Z))
        f = lambda Q: np.clip((Q - m) / s, -4, 4) @ w + y.mean()
        f.w = w
        return f

    def fit(self, o: Dict, E: np.ndarray, langs: np.ndarray) -> Dict:
        """E (n, K): error (1 - chrF/100) of every candidate.  The strength of the ridge and the threshold are set on predictions
        for languages LEFT OUT of the fit, and the threshold must hold for the worst of them: the unlabelled languages are new
        to the gate too."""
        from sklearn.isotonic import IsotonicRegression
        X, uniq = self.features(o), sorted(set(langs))
        n, k, nf = X.shape
        best = (np.inf, 1.0, None)
        for lam in (0.03, 0.1, 0.3, 1.0):
            p = np.zeros((n, k))
            for l in uniq:
                te = langs == l
                tr = ~te if len(uniq) > 1 else te
                p[te] = self._ridge(X[tr].reshape(-1, nf), E[tr].reshape(-1), lam)(X[te].reshape(-1, nf)).reshape(-1, k)
            a = risk_coverage(-p.min(1), E[np.arange(n), p.argmin(1)])[2]
            if a < best[0] or best[2] is None:
                best = (a, lam, p)
        aurc, self.lam, p = best
        lolo, err = p.min(1), E[np.arange(n), p.argmin(1)]
        self.raw = self._ridge(X.reshape(-1, nf), E.reshape(-1), self.lam)
        self.iso = IsotonicRegression(out_of_bounds="clip").fit(lolo, err)
        alpha, thr = self.cfg.gate_risk, -np.inf
        for t in np.unique(np.quantile(lolo, np.linspace(0.02, 1, 50))):
            worst = 0.0
            for l in uniq:
                e = err[(langs == l) & (lolo <= t)]
                if len(e) >= 3:
                    worst = max(worst, (e.sum() + 1.0) / (len(e) + 1))    # +1: finite-sample correction of conformal risk control
            if worst <= alpha:
                thr = t
        self.threshold = float(thr)
        L = o["nll"][:, 0]                                        # how correlated are the errors of the witnesses?
        R = L - L.mean(0)
        R = R - np.outer(E[:, 0] - E[:, 0].mean(), (E[:, 0] - E[:, 0].mean()) @ R / max(1e-9, ((E[:, 0] - E[:, 0].mean()) ** 2).sum()))
        return {"threshold": self.threshold, "ridge": self.lam, "weights": dict(zip(EVIDENCE, self.raw.w.tolist())), "aurc_left_out": aurc,
                "aurc_confidence": risk_coverage(-o["nll"][:, 0, 0], E[:, 0])[2], "spearman_left_out": spearman(lolo, err), "n": n,
                "error_first_beam": float(E[:, 0].mean()), "error_chosen": float(err.mean()), "error_oracle": float(E.min(1).mean()), "covered": float((lolo <= thr).mean()),
                "views": ["own"] + [f"side {i}" for i in range(1, o["nll"].shape[-1])], "corr": np.corrcoef(R.T).tolist() if R.shape[1] > 1 else [[1.0]]}

    def judge(self, o: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Chosen candidate, its raw risk (for ranking) and its calibrated risk (an expected error)."""
        X = self.features(o)
        p = self.raw(X.reshape(-1, X.shape[-1])).reshape(X.shape[:2])
        return p.argmin(1), p.min(1), self.iso.predict(p.min(1))


def _rank01(x: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(x)) / max(1, len(x) - 1)


def gate_scores(o: Dict, raw: np.ndarray, k: int) -> Dict[str, np.ndarray]:
    """Every gate as a score (higher = admit first).  All but the parallax gate judge the best beam at the language's position."""
    conf = -o["nll"][:, 0, 0]
    agree = np.array([np.mean([sent_chrf(c[0], u) for u in c[k:]]) if len(c) > k else 0.0 for c in o["cand"]])
    return {"parallax": -raw, "confidence": conf, "four gates": np.minimum(np.minimum(_rank01(conf), _rank01(-o["ent"])), _rank01(o["trip"])), "agreement": agree}


def calibrate_gate(fleet: Fleet, data: Data, coords: Dict[str, torch.Tensor], cap: int = 60) -> Tuple[Parallax, Dict]:
    """Fit the gate on calibration SENTENCES (never trained on).  Each labelled language stands where the compass puts it when it
    is treated as new, and does not look from its own trained position."""
    cfg, hub = fleet.cfg, fleet.main.hub_lang
    jobs = [([r for r in data.calib if r["lang"] == l][:cap], coords[l], l) for l in cfg.anchors]
    o = observe_all(fleet, data, [j for j in jobs if j[0]], "gate: calibration")
    gold = [data.ref[hub][r["sid"]] for r in o["recs"]]
    E = np.array([[1 - sent_chrf(c, g) / 100 for c in cs] for cs, g in zip(o["cand"], gold)])
    P = Parallax(cfg)
    return P, P.fit(o, E, np.array([r["lang"] for r in o["recs"]]))


def parallax_translate(fleet: Fleet, data: Data, P: Parallax, recs: List[Dict], e: torch.Tensor, desc: str = "") -> List[str]:
    """The gate as a decoder: translate from every viewpoint, return the proposal with the lowest expected error."""
    o = observe_all(fleet, data, [(recs, e, "")], desc)
    pick, _, _ = P.judge(o)
    by = {(r["lang"], r["split"], r["i"]): o["cand"][i][j] for i, (r, j) in enumerate(zip(o["recs"], pick))}
    return [by[r["lang"], r["split"], r["i"]] for r in recs]


def pseudo_label(fleet: Fleet, data: Data, coords: Dict[str, torch.Tensor], gate: str) -> Tuple[List[Dict], Dict]:
    """One label-free round: translate the raw audio, gate, and return training records with weights."""
    M, cfg = fleet.main, fleet.cfg
    P, rep = calibrate_gate(fleet, data, coords)
    recs: List[Dict] = []
    rep["languages"], rep["curves"] = {}, {}
    pool_s, pool_e = defaultdict(list), defaultdict(list)
    for l in cfg.labelfree:
        if not data.unlab[l]:
            continue
        o = observe_all(fleet, data, [(data.unlab[l], coords[l], "")], f"gate: viewpoints {l}")
        pick, raw, risk = P.judge(o)
        S = gate_scores(o, raw, cfg.gate_beams)
        n = len(pick)
        floor = max(1, int(cfg.gate_min_share * n))
        order = np.argsort(raw)
        k = int((raw <= P.threshold).sum())
        k = max(floor, k)
        if gate == "parallax":
            adm, w, text = order[:k], 1 - risk, [o["cand"][i][j] for i, j in enumerate(pick)]
        else:                                                      # baselines admit the same NUMBER of labels, so only the choice differs
            name = {"confidence": "confidence", "agreement": "agreement", "fourgate": "four gates"}.get(gate)
            adm = np.argsort(-S[name])[:k] if name else np.arange(n)
            w, text = np.ones(n), [c[0] for c in o["cand"]]
        adm = [int(i) for i in adm if text[i].strip()]
        wm = float(np.mean([w[i] for i in adm])) if adm else 1.0
        mt = {t: [] for t in cfg.train_targets if t != M.hub_lang}
        for t in mt:                                               # other targets: the untouched spine translates the admitted text
            parts = [adm[i:i + 32] for i in range(0, len(adm), 32)]
            res = fleet.map(parts, lambda m, ix, t=t: m.write(*m.read_text([text[i] for i in ix], [m.hub_lang] * len(ix)), t))
            mt[t] = [y for ys in res for y in ys]
        for j, i in enumerate(adm):
            r = {k2: v for k2, v in o["recs"][i].items() if k2 != "hidden_text"}
            recs.append({**r, "w": float(w[i]) / max(wm, 1e-6), "ty": {M.hub_lang: text[i], **{t: mt[t][j] for t in mt}}})
        # what the admitted labels are worth, measured afterwards on references the training never reads
        have = [i for i in range(n) if o["recs"][i]["sid"] in data.ref[M.hub_lang]]
        gold = {i: data.ref[M.hub_lang][o["recs"][i]["sid"]] for i in have}
        err = np.array([1 - sent_chrf(text[i], gold[i]) / 100 for i in have])
        first = np.array([1 - sent_chrf(o["cand"][i][0], gold[i]) / 100 for i in have])
        for s, v in S.items():
            pool_s[s] += list(_rank01(v)[have])
            pool_e[s] += list(err if s == "parallax" else first)      # every gate is judged on the translation it would admit
        A = set(adm)
        rep["languages"][l] = {"utterances": n, "admitted": len(adm), "error_all": float(first.mean()), "error_chosen": float(err.mean()), "predicted_risk": float(np.mean(risk[adm])) if adm else None,
                               "error_admitted": float(np.mean([e for e, i in zip(err, have) if i in A])) if A & set(have) else None,
                               "aurc": {s: risk_coverage(v[have], err if s == "parallax" else first)[2] for s, v in S.items()}, "aurc_oracle": risk_coverage(-err, err)[2],
                               "example": {"hypothesis": text[adm[0]] if adm else "", "reference": gold.get(adm[0], "") if adm else ""}}
        LOG.info(f"[gate] {l}: {len(adm)}/{n} admitted | error admitted {fmt(rep['languages'][l]['error_admitted'], 3)} vs all {first.mean():.3f} (analysis only) | "
                 + "AURC " + " ".join(f"{s} {a:.3f}" for s, a in rep["languages"][l]["aurc"].items()))
    for s, v in pool_s.items():
        cov, rk, a = risk_coverage(v, pool_e[s])
        ix = np.linspace(0, len(cov) - 1, min(60, len(cov))).astype(int)
        rep["curves"][s] = {"coverage": cov[ix].tolist(), "risk": rk[ix].tolist(), "aurc": a}
    return recs, rep
