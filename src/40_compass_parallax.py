# ======================================================================================================================
# 13. COMPASS FIX: find a language nobody labelled, from raw audio, by minimising an energy over e
# ======================================================================================================================
def fixed_batches(recs: Sequence[Dict], n: int, bs: int, seed: int) -> List[List[Dict]]:
    """n utterances, the same for every method, in batches of similar length."""
    rng = np.random.default_rng(seed)
    pick = [recs[i] for i in rng.permutation(len(recs))[:n]]
    pick.sort(key=lambda r: r["n"])
    return [pick[i:i + bs] for i in range(0, len(pick), bs)]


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


def batch_energy(M: Polaris, c: Dict, e: torch.Tensor, mask_seed: int, grad: bool) -> torch.Tensor:
    """Per-utterance JEPA energy at one chart position e (dim,)."""
    gen = torch.Generator().manual_seed(1000 * c["k"] + mask_seed)
    ee = e[None].expand(len(c["m"]), -1)
    with torch.set_grad_enabled(grad), M.amp():
        mem, mm = M.hear_up(c["h0"], c["m"], ee, ckpt=grad)
        memm, _ = M.hear_up(M.latent_mask(c["h0"], c["m"], gen), c["m"], ee, ckpt=grad)
    with torch.set_grad_enabled(grad):
        return M.energy(mem, mm, memm)


def batch_loss(M: Polaris, data: Data, c: Dict, e: torch.Tensor, grad: bool, texts: Optional[List[str]] = None, entropy: bool = False) -> torch.Tensor:
    """Per-utterance translation loss (gold English unless texts are given) or token entropy at chart position e."""
    ee = e[None].expand(len(c["m"]), -1)
    texts = texts or [data.ref[M.hub_lang][r["sid"]] for r in c["recs"]]
    with torch.set_grad_enabled(grad), M.amp():
        mem, mm = M.hear_up(c["h0"], c["m"], ee, ckpt=grad)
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
    compass   minimise the label-free JEPA energy (this work)        entropy  minimise the decoder's token entropy (EMEA-style)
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
    hyp: Dict[int, List[str]] = {}

    def objective(c: Dict, e: torch.Tensor, step: int, grad: bool) -> torch.Tensor:
        if method == "compass":
            return batch_energy(M, c, e, step, grad).mean()
        if method == "fewshot":
            return batch_loss(M, data, c, e, grad).mean()
        if c["k"] not in hyp:                                    # entropy along the model's own greedy output at the centre
            with torch.no_grad(), M.amp():
                mem, mm = M.hear_up(c["h0"], c["m"], center[None].expand(len(c["m"]), -1))
                mem = M.with_hub(mem, mm)
            hyp[c["k"]] = [h or "." for h in M.write(mem, mm, M.hub_lang)]
        return batch_loss(M, data, c, e, grad, hyp[c["k"]], entropy=True).mean()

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
# 14. PARALLAX GATE: triangulating the meaning of an unlabelled utterance from correlated views
#     View m gives X_m = mu + b_m + eps_m.  The errors of the views are NOT independent (they come from one model reading one
#     audio), so their covariance across views C and across hub directions S is estimated on held-out gold data:
#     cov(vec eps) = C (x) S.  Then  mu_hat = sum_m w_m (X_m - b_m),  w = C^-1 1 / (1' C^-1 1),  and the misfit
#     T = tr(S^-1 R' C^-1 R) / ((M - 1) q)  says how well one single meaning explains all views.
# ======================================================================================================================
def _inv_shrunk(S: np.ndarray, a: float) -> np.ndarray:
    return np.linalg.inv((1 - a) * S + a * np.trace(S) / len(S) * np.eye(len(S)))


class Parallax:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.views = list(cfg.pivots) + ["speech"]

    # ---- geometry
    def fit_geometry(self, V: np.ndarray, G: np.ndarray, basis: np.ndarray) -> None:
        """V (n, M, d) hub codes of the views, G (n, d) of the gold translation, basis (N, d) codes of training sentences."""
        q = min(self.cfg.gate_dim, basis.shape[1], len(basis) - 1)
        self.mu0 = basis.mean(0)
        _, s, Vt = np.linalg.svd(basis - self.mu0, full_matrices=False)
        self.P = Vt[:q].T / (s[:q] / math.sqrt(len(basis)) + 1e-6)      # whitened principal directions of meaning
        X, g = self.project(V), self.project(G)
        eps = X - g[:, None]
        self.b = eps.mean(0)
        eps = eps - self.b
        n, M, q = eps.shape
        C, S = np.eye(M), np.eye(q)
        for _ in range(20):                                             # flip-flop estimate of the Kronecker covariance
            Si = _inv_shrunk(S, 0.1)
            C = np.einsum("nma,ab,nkb->mk", eps, Si, eps) / (n * q)
            Ci = _inv_shrunk(C, 0.05)
            S = np.einsum("nma,mk,nkb->ab", eps, Ci, eps) / (n * M)
            S = S * q / np.trace(S)                                     # the scale lives in C
        self.C, self.S = C, S
        self.Ci, self.Si = _inv_shrunk(C, 0.05), _inv_shrunk(S, 0.1)
        w = self.Ci.sum(1)
        self.w = w / w.sum()

    def project(self, Z: np.ndarray) -> np.ndarray:
        return (Z - self.mu0) @ self.P

    def triangulate(self, V: np.ndarray, independent: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        X = self.project(V) - self.b
        M, q = X.shape[1:]
        Ci = np.diag(1.0 / np.diag(self.C)) if independent else self.Ci
        w = Ci.sum(1) / Ci.sum()
        mu = np.einsum("m,nmq->nq", w, X)
        R = X - mu[:, None]
        T = np.einsum("nma,mk,nkb,ab->n", R, Ci, R, self.Si) / ((M - 1) * q)
        return mu, T

    def cand_dist(self, C: np.ndarray, mu: np.ndarray) -> np.ndarray:
        """Distance of every candidate translation (n, k, d) to the triangulated meaning."""
        D = self.project(C) - mu[:, None]
        return np.einsum("nka,ab,nkb->nk", D, self.Si, D) / D.shape[-1]

    # ---- risk
    def features(self, r: Dict[str, np.ndarray]) -> np.ndarray:
        cols = [np.log(r["T"] + 1e-3), r["nll"], r["ent"], r["energy"], np.log(r["dist"] + 1e-3), r["len"]]
        return np.stack([c.astype(float) for c in cols], 1)

    @staticmethod
    def _ridge(X: np.ndarray, y: np.ndarray, lam: float = 3.0):
        m, s = X.mean(0), X.std(0) + 1e-6
        Z = np.c_[(X - m) / s, np.ones(len(X))]
        A = Z.T @ Z + lam * np.diag([1.0] * X.shape[1] + [0.0])
        w = np.linalg.solve(A, Z.T @ y)
        return lambda Q: np.c_[(Q - m) / s, np.ones(len(Q))] @ w

    def fit_risk(self, r: Dict[str, np.ndarray], err: np.ndarray, langs: np.ndarray) -> Dict:
        """Risk = expected error (1 - chrF/100) of the chosen translation.  The threshold is set on predictions for languages
        LEFT OUT of the risk model, and must hold for the worst of them: the unlabelled languages are new to the gate too."""
        from sklearn.isotonic import IsotonicRegression
        X, uniq = self.features(r), sorted(set(langs))
        lolo = np.zeros(len(err))
        for l in uniq:
            tr = langs != l if len(uniq) > 1 else np.ones(len(err), bool)
            lolo[langs == l] = self._ridge(X[tr], err[tr])(X[langs == l])
        self.raw = self._ridge(X, err)
        self.iso = IsotonicRegression(out_of_bounds="clip").fit(lolo, err)
        alpha, best = self.cfg.gate_risk, -np.inf
        for t in np.unique(np.quantile(lolo, np.linspace(0.02, 1, 50))):
            worst = 0.0
            for l in uniq:
                e = err[(langs == l) & (lolo <= t)]
                if len(e) >= 3:
                    worst = max(worst, (e.sum() + 1.0) / (len(e) + 1))    # +1: finite-sample correction of conformal risk control
            if worst <= alpha:
                best = t
        self.threshold = float(best)
        _, _, a = risk_coverage(-lolo, err)
        return {"threshold": self.threshold, "aurc_left_out": a, "spearman_left_out": spearman(lolo, err), "n": len(err),
                "mean_error": float(err.mean()), "covered": float((lolo <= best).mean())}

    def risk(self, r: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        raw = self.raw(self.features(r))
        return raw, self.iso.predict(raw)


def flat(h: torch.Tensor) -> np.ndarray:
    return F.normalize(h.float(), dim=-1).flatten(1).cpu().numpy()


@torch.no_grad()
def observe(M: Polaris, data: Data, recs: List[Dict], e: torch.Tensor) -> Dict[str, Any]:
    """Everything the gates look at for one batch of utterances: a translation per pivot, n-best English, hub codes, scores."""
    cfg = M.cfg
    M.set_train(False)
    x, m = data.feats(recs)
    x, m, B = x.to(M.device), m.to(M.device), len(recs)
    ee = e.to(M.device)[None].expand(B, -1)
    with M.amp():
        h0 = M.hear_low(x, m)
        mem, mm = M.hear_up(h0, m, ee)
        memm, _ = M.hear_up(M.latent_mask(h0, m, torch.Generator().manual_seed(1)), m, ee)
    E = M.energy(mem, mm, memm)
    h = M.pool(mem, mm)
    full = M.with_hub(mem, mm, h)
    k = cfg.gate_beams
    nb = M.write(full, mm, M.hub_lang, beams=k, n_best=k)
    texts = {M.hub_lang: nb[::k]}
    for p in cfg.pivots:
        if p != M.hub_lang:
            texts[p] = M.write(full, mm, p)
    M.ctx.e = ee.repeat_interleave(k, 0)
    with M.amp():
        nl, ent = M.nll(full.repeat_interleave(k, 0), mm.repeat_interleave(k, 0), [t or "." for t in nb], [M.hub_lang] * (B * k), want_entropy=True)
    hub = lambda ts, l: M.predict(M.hub_of_text([t or "." for t in ts], [l] * len(ts)), [M.hub_lang] * len(ts)) if l != M.hub_lang else M.hub_of_text([t or "." for t in ts], [l] * len(ts))
    views = [flat(hub(texts[p], p)) for p in cfg.pivots] + [flat(M.predict(h, [M.hub_lang] * B))]
    cand = flat(hub(nb, M.hub_lang))
    return {"texts": texts, "nbest": [nb[i * k:(i + 1) * k] for i in range(B)], "views": np.stack(views, 1), "cand": cand.reshape(B, k, -1),
            "nll": nl.cpu().numpy().reshape(B, k), "ent": ent.cpu().numpy().reshape(B, k), "energy": E.cpu().numpy(), "recs": recs}


def observe_all(fleet: Fleet, data: Data, jobs: List[Tuple[List[Dict], torch.Tensor]], desc: str) -> Dict[str, Any]:
    items = []
    for recs, e in jobs:
        rs = sorted(recs, key=lambda r: r["n"])
        items += [(rs[i:i + fleet.cfg.eval_bs], e) for i in range(0, len(rs), fleet.cfg.eval_bs)]
    out = fleet.map(items, lambda M, it: observe(M, data, it[0], it[1]), desc)
    cat = {k: np.concatenate([o[k] for o in out]) for k in ("views", "cand", "nll", "ent", "energy")}
    cat["recs"] = [r for o in out for r in o["recs"]]
    cat["nbest"] = [n for o in out for n in o["nbest"]]
    cat["texts"] = {p: [t for o in out for t in o["texts"][p]] for p in fleet.cfg.pivots}
    return cat


def _choose(P: Parallax, o: Dict, lam: float) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    mu, T = P.triangulate(o["views"])
    d = P.cand_dist(o["cand"], mu)
    pick = (lam * o["nll"] + d).argmin(1)
    r = np.arange(len(pick))
    ntok = np.array([len(o["nbest"][i][j].split()) for i, j in enumerate(pick)], float)
    dur = np.array([x["n"] for x in o["recs"]], float)
    return pick, {"T": T, "nll": o["nll"][r, pick], "ent": o["ent"][r, pick], "energy": o["energy"], "dist": d[r, pick], "len": np.abs(np.log((ntok + 1) / (dur / 20 + 1)))}


def _rank01(x: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(x)) / max(1, len(x) - 1)


def gate_scores(P: Parallax, o: Dict, f: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Every gate as a score (higher = admit first), on the same candidates."""
    V = o["views"] / np.linalg.norm(o["views"], axis=-1, keepdims=True)
    G = np.einsum("nma,nka->nmk", V, V)
    M = G.shape[1]
    agree = (G.sum((1, 2)) - M) / (M * (M - 1))
    cyc = (o["cand"][:, 0] * o["views"][:, -1]).sum(-1)                  # round trip: text of the best beam against the speech
    conf, ent = -o["nll"][:, 0], -o["ent"][:, 0]
    _, T_ind = P.triangulate(o["views"], independent=True)
    raw, _ = P.risk(f)
    return {"parallax": -raw, "misfit only": -f["T"], "misfit, independent errors": -T_ind, "confidence": conf, "agreement": agree,
            "four gates": np.minimum(np.minimum(_rank01(conf), _rank01(ent)), _rank01(cyc))}


def calibrate_gate(fleet: Fleet, data: Data, coords: Dict[str, torch.Tensor], cap: int = 60) -> Tuple[Parallax, float, Dict]:
    """Fit the gate on calibration SENTENCES (never trained on), each labelled language at the position the compass finds for it."""
    M, cfg = fleet.main, fleet.cfg
    jobs = []
    for l in cfg.anchors:
        rs = [r for r in data.calib if r["lang"] == l][:cap]
        if rs:
            jobs.append((rs, coords[l]))
    o = observe_all(fleet, data, jobs, "gate: calibration views")
    gold = [data.ref[M.hub_lang][r["sid"]] for r in o["recs"]]
    ids = sorted({r["sid"] for r in data.train})[:1500]
    enc = lambda ts: np.concatenate(fleet.map([ts[i:i + 64] for i in range(0, len(ts), 64)], lambda m, t: flat(m.hub_of_text(t, [m.hub_lang] * len(t)))))
    P = Parallax(cfg)
    P.fit_geometry(o["views"], enc(gold), enc([data.ref[M.hub_lang][s] for s in ids]))
    langs = np.array([r["lang"] for r in o["recs"]])
    E = np.array([[1 - sent_chrf(c, g) / 100 for c in cs] for cs, g in zip(o["nbest"], gold)])
    best = (np.inf, 1.0)
    for lam in (0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0):
        pick, _ = _choose(P, o, lam)
        best = min(best, (E[np.arange(len(pick)), pick].mean(), lam))
    lam = best[1]
    pick, f = _choose(P, o, lam)
    err = E[np.arange(len(pick)), pick]
    rep = P.fit_risk(f, err, langs)
    rep.update(lam=lam, error_first_beam=float(E[:, 0].mean()), error_chosen=float(err.mean()), error_oracle=float(E.min(1).mean()),
               C=P.C.tolist(), w=P.w.tolist(), views=P.views,
               corr=(P.C / np.sqrt(np.outer(np.diag(P.C), np.diag(P.C)))).tolist())
    return P, lam, rep


def pseudo_label(fleet: Fleet, data: Data, coords: Dict[str, torch.Tensor], gate: str) -> Tuple[List[Dict], Dict]:
    """One label-free round: translate the raw audio, gate, and return training records with weights."""
    M, cfg = fleet.main, fleet.cfg
    P, lam, rep = calibrate_gate(fleet, data, coords)
    recs: List[Dict] = []
    rep["languages"], rep["curves"] = {}, {}
    pool_s, pool_e = defaultdict(list), []
    for l in cfg.labelfree:
        if not data.unlab[l]:
            continue
        o = observe_all(fleet, data, [(data.unlab[l], coords[l])], f"gate: views {l}")
        pick, f = _choose(P, o, lam)
        S = gate_scores(P, o, f)
        raw, risk = P.risk(f)
        n = len(pick)
        floor = max(1, int(cfg.gate_min_share * n))
        order = np.argsort(raw)
        k = int((raw <= P.threshold).sum())
        k = max(floor, k)
        if gate == "parallax":
            adm, w, text = order[:k], 1 - risk, [o["nbest"][i][j] for i, j in enumerate(pick)]
        else:                                                      # baselines admit the same NUMBER of labels, so only the choice differs
            name = {"confidence": "confidence", "agreement": "agreement", "fourgate": "four gates"}.get(gate)
            adm = np.argsort(-S[name])[:k] if name else np.arange(n)
            w, text = np.ones(n), [c[0] for c in o["nbest"]]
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
        for s, v in S.items():
            pool_s[s] += list(_rank01(v)[have])
        pool_e += list(err)
        A = set(adm)
        rep["languages"][l] = {"utterances": n, "admitted": len(adm), "error_all": float(err.mean()), "predicted_risk": float(np.mean(risk[adm])) if adm else None,
                               "error_admitted": float(np.mean([e for e, i in zip(err, have) if i in A])) if A & set(have) else None,
                               "aurc": {s: risk_coverage(v[have], err)[2] for s, v in S.items()}, "aurc_oracle": risk_coverage(-err, err)[2],
                               "example": {"hypothesis": text[adm[0]] if adm else "", "reference": gold.get(adm[0], "") if adm else ""}}
        LOG.info(f"[gate] {l}: {len(adm)}/{n} admitted | error admitted {fmt(rep['languages'][l]['error_admitted'], 3)} vs all {err.mean():.3f} (analysis only) | "
                 + "AURC " + " ".join(f"{s} {a:.3f}" for s, a in rep["languages"][l]["aurc"].items()))
    for s, v in pool_s.items():
        cov, rk, a = risk_coverage(v, pool_e)
        ix = np.linspace(0, len(cov) - 1, min(60, len(cov))).astype(int)
        rep["curves"][s] = {"coverage": cov[ix].tolist(), "risk": rk[ix].tolist(), "aurc": a}
    return recs, rep
