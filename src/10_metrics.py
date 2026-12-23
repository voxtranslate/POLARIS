# ======================================================================================================================
# 04. METRICS
# ======================================================================================================================
def bleu(hyps: Sequence[str], refs: Sequence[str], lang: str = "eng") -> float:
    import sacrebleu
    tok = "zh" if lang == "cmn" else "char" if lang in ("jpn",) else "13a"
    return sacrebleu.corpus_bleu(list(hyps), [list(refs)], tokenize=tok).score if len(hyps) else float("nan")


def chrf(hyps: Sequence[str], refs: Sequence[str]) -> float:
    """chrF++ (character 6-grams + word bigrams)."""
    import sacrebleu
    return sacrebleu.corpus_chrf(list(hyps), [list(refs)], word_order=2).score if len(hyps) else float("nan")


def sent_chrf(h: str, r: str) -> float:
    import sacrebleu
    return sacrebleu.sentence_chrf(h, [r], word_order=2).score


def _edit(a: Sequence, b: Sequence) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def norm_text(s: str) -> str:
    return " ".join(re.sub(r"[^\w\s'’]", " ", s.lower()).split())


def wer_cer(hyps: Sequence[str], refs: Sequence[str]) -> Tuple[float, float]:
    ew = nw = ec = nc = 0
    for h, r in zip(hyps, refs):
        h, r = norm_text(h), norm_text(r)
        ew += _edit(h.split(), r.split()); nw += max(1, len(r.split()))
        ec += _edit(h, r); nc += max(1, len(r))
    return 100.0 * ew / max(1, nw), 100.0 * ec / max(1, nc)


def chance_level(fn: Callable, hyps: Sequence[str], refs: Sequence[str]) -> float:
    """The same outputs scored against the reference of ANOTHER sentence: what fluent but unrelated text scores."""
    if len(set(refs)) < 2:
        return float("nan")
    n, k = len(refs), max(1, len(refs) // 3)
    other = []
    for i in range(n):
        j = (i + k) % n
        while refs[j] == refs[i]:
            j = (j + 1) % n
        other.append(refs[j])
    return fn(hyps, other)


def paired_bootstrap(a: Sequence[str], b: Sequence[str], refs: Sequence[str], n: int = 300, seed: int = 0) -> Dict[str, float]:
    """Corpus BLEU and chrF++ of system a minus system b with a 95 % interval and a two-sided p-value (paired over sentences)."""
    from sacrebleu.metrics import BLEU, CHRF
    out: Dict[str, float] = {}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(refs), (n, len(refs)))
    for name, m in (("bleu", BLEU(effective_order=False)), ("chrf", CHRF(word_order=2))):
        sa = np.array([m._extract_corpus_statistics([h], [[r]])[0] for h, r in zip(a, refs)], dtype=float)
        sb = np.array([m._extract_corpus_statistics([h], [[r]])[0] for h, r in zip(b, refs)], dtype=float)
        score = lambda s: m._compute_score_from_stats([int(v) for v in s]).score
        d = np.array([score(sa[i].sum(0)) - score(sb[i].sum(0)) for i in idx])
        lo, hi = np.percentile(d, [2.5, 97.5])
        out.update({f"d_{name}": score(sa.sum(0)) - score(sb.sum(0)), f"{name}_lo": lo, f"{name}_hi": hi,
                    f"{name}_p": min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1.0 / n)})
    return out


def cider_d(hyps: Sequence[str], refs: Sequence[Sequence[str]], sigma: float = 6.0) -> float:
    """CIDEr-D (Vedantam et al., 2015), document frequencies from the references, on whitespace tokens (scale: 1.0 = 1.0)."""
    def grams(s: str) -> List[Counter]:
        t = s.split()
        return [Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1)) for n in range(1, 5)]

    G_h, G_r = [grams(h) for h in hyps], [[grams(r) for r in rs] for rs in refs]
    df: List[Counter] = [Counter() for _ in range(4)]
    for rs in G_r:
        for n in range(4):
            df[n].update(set(g for r in rs for g in r[n]))
    logN = math.log(max(2.0, float(len(refs))))

    def vec(g: List[Counter]):
        v = [{k: c * (logN - math.log(max(1.0, df[n][k]))) for k, c in g[n].items()} for n in range(4)]
        return v, [math.sqrt(sum(x * x for x in d.values())) for d in v], sum(g[1].values())

    total = 0.0
    for h, rs in zip(G_h, G_r):
        vh, nh, lh = vec(h)
        s = 0.0
        for r in rs:
            vr, nr, lr = vec(r)
            pen = math.exp(-((lh - lr) ** 2) / (2 * sigma ** 2))
            for n in range(4):
                num = sum(min(x, vr[n].get(k, 0.0)) * vr[n].get(k, 0.0) for k, x in vh[n].items())
                if nh[n] and nr[n]:
                    s += num / (nh[n] * nr[n]) * pen
        total += 10.0 * s / (4 * max(1, len(rs)))
    return total / max(1, len(hyps))


def caption_tokens(s: str) -> str:
    return " ".join(re.findall(r"\w+|[^\w\s]", s.lower(), flags=re.UNICODE))


def recall_at(sim: np.ndarray, gold: Sequence[int], cand: Sequence[int], ks=(1, 5, 10)) -> Dict[str, float]:
    order = np.argsort(-sim, axis=1)
    cand = np.asarray(cand)
    return {f"R@{k}": 100.0 * float(np.mean([g in cand[o[:k]] for g, o in zip(gold, order)])) for k in ks}


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def risk_coverage(score: Sequence[float], err: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, float]:
    """Admit by descending score; mean error of the admitted at every coverage, and the area under it (AURC, lower is better)."""
    o = np.argsort(-np.asarray(score, float), kind="stable")
    e = np.asarray(err, float)[o]
    risk = np.cumsum(e) / np.arange(1, len(e) + 1)
    return np.arange(1, len(e) + 1) / len(e), risk, float(risk.mean())


def effective_rank(z: torch.Tensor) -> float:
    z = z.float() - z.float().mean(0, keepdim=True)
    s = torch.linalg.svdvals(z)
    p = s / s.sum().clamp_min(1e-9)
    return float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()))
