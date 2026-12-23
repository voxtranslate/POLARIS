# ======================================================================================================================
# 18. FIGURES
# ======================================================================================================================
import matplotlib
if not SHOW_FIGURES:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

INK, INK2, GRID, REST = "#191919", "#666666", "#e6e6e6", "#a3a3a3"
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]      # fixed order
ROLE_C = {"labelled": SLOT[0], "label-free": SLOT[1], "unseen": SLOT[2]}
ROLE_M = {"labelled": "o", "label-free": "s", "unseen": "D"}
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "legend.frameon": False, "lines.linewidth": 2.0, "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "pdf.fonttype": 42})


def finish(fig, out_dir: str, name: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, name + ".pdf"))
    fig.savefig(os.path.join(out_dir, name + ".png"))
    if SHOW_FIGURES and ("ipykernel" in sys.modules):
        plt.show()
    plt.close(fig)
    return name


def heat(ax, Z, xl, yl, cmap=SEQ, vmin=None, vmax=None, note=None, xrot=90, fs=7):
    im = ax.imshow(np.asarray(Z, float), aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks(range(len(xl)), xl, rotation=xrot, fontsize=fs)
    ax.set_yticks(range(len(yl)), yl, fontsize=fs)
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    if note:
        lim = (np.nanmin(Z) if vmin is None else vmin, np.nanmax(Z) if vmax is None else vmax)
        for i in range(len(yl)):
            for j in range(len(xl)):
                f = (Z[i][j] - lim[0]) / max(1e-9, lim[1] - lim[0])
                dark = f > 0.55 if cmap is SEQ else abs(f - 0.5) > 0.35
                ax.text(j, i, note.format(Z[i][j]), ha="center", va="center", fontsize=fs, color="white" if dark else INK)
    cb = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=fs, length=0)
    return im


def fig_scores(ev: Dict, cfg: Config, out: str) -> str:
    S = ev["s2tt"]
    ls = [l for l in cfg.low if l in S]
    fig, ax = plt.subplots(figsize=(max(6.5, 0.42 * len(ls) + 2), 3.3))
    x = np.arange(len(ls))
    ax.bar(x - 0.2, [S[l]["spine"]["chrf"] for l in ls], 0.36, color=REST, label="frozen spine")
    b = ax.bar(x + 0.2, [S[l]["polaris"]["chrf"] for l in ls], 0.36, color=SLOT[0], label="POLARIS")
    ax.plot(x + 0.2, [S[l]["polaris"]["chrf_chance"] for l in ls], "_", color=INK, ms=11, mew=1.5, label="chance (another sentence's reference)")
    ax.bar_label(b, fmt="%.0f", fontsize=7, color=INK2, padding=1)
    ax.set_xticks(x, [lang_name(l) for l in ls], rotation=45, ha="right")
    top = ax.get_ylim()[1] * 1.22
    ax.set_ylim(0, top)
    for ro in ("labelled", "label-free", "unseen"):
        ix = [i for i, l in enumerate(ls) if S[l]["role"] == ro]
        if ix:
            ax.text(ix[0] - 0.4, top * 0.99, ro, fontsize=8, color=INK2, va="top")
            if ix[0]:
                ax.axvline(ix[0] - 0.5, color=REST, lw=0.8)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("chrF++"); ax.set_title("Speech to English on the test set")
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    return finish(fig, out, "scores")


def fig_curves(hist: Dict, out: str) -> str:
    tr, va = hist["train"], hist["valid"]
    fig, ax = plt.subplots(1, 4, figsize=(13, 2.9))
    B = [r for r in tr if r["stage"][0] in "BC"]
    ax[0].plot([r["step"] for r in B if "st" in r], [r["st"] for r in B if "st" in r], color=REST, label="train (smoothed CE)")
    vb = [r for r in va if "loss" in r]
    ax[0].plot([r["step"] for r in vb], [r["loss"] for r in vb], color=SLOT[0], marker="o", ms=4, label="valid (CE)")
    ax[0].set_title("Translation loss"); ax[0].legend(fontsize=7, loc="center right")
    ax[1].plot([r["step"] for r in vb], [r["chrf"] for r in vb], color=SLOT[0], marker="o", ms=4, label="valid")
    ax[1].plot([r["step"] for r in vb], [r["chrf_chance"] for r in vb], color=REST, lw=1.5, ls="--", label="chance")
    ax[1].set_title("Valid chrF++ (labelled languages)"); ax[1].legend(fontsize=7)
    for i, (k, n) in enumerate((("jepa", "speech to text code"), ("self", "masked to whole"), ("jepa_txt", "text to text code"))):
        r = [x for x in tr if k in x and x["stage"] != "V"]
        ax[2].plot([x["step"] for x in r], [x[k] for x in r], color=SLOT[i], label=n)
    ax[2].set_title("JEPA terms (1 - cos)"); ax[2].legend(fontsize=7)
    r = [x for x in tr if "order_acc" in x]
    ax[3].plot([x["step"] for x in r], [100 * x["order_acc"] for x in r], color=SLOT[0], marker="o", ms=3)
    ax[3].axhline(50, color=REST, ls="--", lw=1.2)
    ax[3].set_title("Compass: pairs ordered correctly (%)")
    for a in ax:
        a.set_xlabel("step")
        for s, c in Counter(x["stage"] for x in tr).items():
            first = min(x["step"] for x in tr if x["stage"] == s)
            a.axvline(first, color=GRID, lw=1)
            if a is ax[0]:                                        # named once, inside the plot
                a.text(first, a.get_ylim()[1] * 0.99, s, fontsize=6, color=INK2, va="top", ha="left", rotation=90)
    return finish(fig, out, "training")


def fig_chart(M: Polaris, coords: Dict[str, torch.Tensor], cfg: Config, out: str) -> str:
    ls = list(coords)
    E = torch.stack([coords[l].float().cpu() for l in ls]).numpy()
    A = E[[i for i, l in enumerate(ls) if l in cfg.anchors]]
    mu = A.mean(0)
    _, s, Vt = np.linalg.svd(np.vstack([A - mu, -mu[None] * 0.0]), full_matrices=False)
    P = (E - mu) @ Vt[:2].T
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1.35, 1]})
    for ro in ("labelled", "label-free", "unseen"):
        ix = [i for i, l in enumerate(ls) if role_of(cfg, l) == ro]
        ax[0].scatter(P[ix, 0], P[ix, 1], s=42, c=ROLE_C[ro], marker=ROLE_M[ro], label=ro, edgecolors="white", linewidths=1.2, zorder=3)
    for i, l in enumerate(ls):
        ax[0].annotate(lang_name(l), P[i], xytext=(5, 4), textcoords="offset points", fontsize=7.5, color=INK2)
    ax[0].set_title("Sky chart: positions of the languages"); ax[0].legend(fontsize=7)
    v = 100 * s[:2] ** 2 / max(1e-9, (s ** 2).sum())
    ax[0].set_xlabel(f"direction 1 ({v[0]:.0f}% of the spread of labelled languages)"); ax[0].set_ylabel(f"direction 2 ({v[1]:.0f}%)")
    e = np.vstack([np.zeros_like(E[:1]), E])
    D = np.linalg.norm(e[:, None] - e[None], axis=-1)
    n = ["spine (0)"] + [lang_name(l) for l in ls]
    heat(ax[1], D, n, n, fs=6)
    ax[1].set_title("Distance in the chart")
    return finish(fig, out, "sky_chart")


def fig_compass(fid: Dict, place: Dict, cfg: Config, out: str) -> str:
    ls = sorted(fid, key=lambda l: ("unseen", "label-free", "labelled").index(fid[l]["role"]))[:8]
    k = min(4, len(ls))
    fig, ax = plt.subplots(1, k, figsize=(3.1 * k, 2.9), squeeze=False)
    for a, l in zip(ax[0], ls[:k]):
        r = fid[l]
        a.scatter(r["L"], r["E"], s=26, color=ROLE_C[r["role"]], marker=ROLE_M[r["role"]], edgecolors="white", linewidths=0.8, zorder=3)
        i = int(np.argmin(r["E"]))
        a.scatter([r["L"][i]], [r["E"][i]], s=90, facecolors="none", edgecolors=INK, linewidths=1.3, zorder=4)
        a.set_title(f"{lang_name(l)} ({r['role']}): rank corr. {fmt(r['rho'], 2)}", fontsize=8.5)
        a.set_xlabel("translation loss (needs labels)")
    ax[0][0].set_ylabel("compass energy (no labels)")
    n1 = finish(fig, out, "compass_fidelity")
    if place:
        names = list(dict.fromkeys(n for r in place.values() for n in r))
        fig, ax = plt.subplots(figsize=(max(5.5, 1.0 * len(names)), 0.42 * len(place) + 1.6))
        Z = [[place[l].get(n, {}).get("chrf", np.nan) for n in names] for l in place]
        heat(ax, np.array(Z), names, [f"{lang_name(l)}" for l in place], note="{:.1f}", xrot=30, fs=8)
        ax.set_title("chrF++ after placing a language with the same weights")
        finish(fig, out, "placement")
    return n1


def fig_gate(reports: List[Dict], out: str) -> None:
    rep = reports[0]
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.3))
    order = ["parallax", "confidence", "four gates", "agreement"]
    for i, s in enumerate(o for o in order if o in rep["curves"]):
        c = rep["curves"][s]
        ax[0].plot(100 * np.array(c["coverage"]), c["risk"], color=SLOT[i], label=f"{s} (AURC {c['aurc']:.3f})")
    ax[0].set_xlabel("pseudo-labels admitted (%)"); ax[0].set_ylabel("mean error (1 - chrF++)"); ax[0].legend(fontsize=7)
    ax[0].set_title("Risk against coverage, label-free languages")
    heat(ax[1], np.array(rep["corr"]), rep["views"], rep["views"], cmap=DIV, vmin=-1, vmax=1, note="{:.2f}", xrot=0, fs=8)
    ax[1].set_title("Error correlation of the viewpoints")
    L = rep["languages"]
    x = np.arange(len(L))
    ax[2].bar(x - 0.2, [v["error_all"] for v in L.values()], 0.36, color=REST, label="all pseudo-labels")
    ax[2].bar(x + 0.2, [v["error_admitted"] or 0 for v in L.values()], 0.36, color=SLOT[0], label="admitted")
    ax[2].plot(x + 0.2, [v["predicted_risk"] or np.nan for v in L.values()], "_", color=INK, ms=14, mew=1.5, label="predicted by the gate")
    ax[2].set_xticks(x, [lang_name(l) for l in L], rotation=30, ha="right"); ax[2].set_ylim(0, 1.5 * ax[2].get_ylim()[1]); ax[2].legend(fontsize=7, loc="upper left"); ax[2].grid(axis="x", visible=False)
    ax[2].set_title("Error of admitted labels"); ax[2].set_ylabel("1 - chrF++")
    finish(fig, out, "parallax_gate")


def fig_ledger(L: Dict, cfg: Config, out: str) -> None:
    ls = [l for l in cfg.low if l in L["credit"]]
    act = [u for u, t in enumerate(L["towers"]) if t != "reader"]
    Z = np.array([[L["credit"][l]["credit"][u] / max(1e-6, abs(L["credit"][l]["gain"])) * 100 for u in act] for l in ls])
    v = np.nanpercentile(np.abs(Z), 99)
    fig, ax = plt.subplots(figsize=(max(7, 0.27 * len(act) + 2), 0.24 * len(ls) + 1.6))
    heat(ax, Z, [L["units"][u] for u in act], [f"{lang_name(l)}" for l in ls], cmap=DIV, vmin=-v, vmax=v)
    ax.set_title("Layer ledger: share of the improvement over the frozen spine credited to each adapted layer (%)")
    finish(fig, out, "ledger")
    iv = L["interventions"]
    fig, ax = plt.subplots(1, len(iv), figsize=(3.3 * len(iv), 2.9), squeeze=False, sharey=True)
    for a, (l, r) in zip(ax[0], iv.items()):
        for k, n, c, st in (("knock_top", "remove top k", SLOT[0], "-"), ("knock_random", "remove random k", SLOT[0], ":"), ("keep_top", "keep only top k", SLOT[1], "-"),
                            ("keep_random", "keep only random k", SLOT[1], ":")):
            a.plot(r["k"], 100 * np.array(r[k]), color=c, ls=st, marker="o", ms=3.5, label=n)
        a.set_title(lang_name(l)); a.set_xlabel("layers k")
        a.axhline(0, color=REST, lw=0.8)
    ax[0][0].set_ylabel("improvement left (%)"); ax[0][0].legend(fontsize=6.5)
    finish(fig, out, "ledger_interventions")
    by = L["bypass"]
    first = next(iter(by.values()))
    cols = [f"{t} {first['first'][t] + i}" for t in first["increase"] for i in range(len(first["increase"][t]))]
    Z = np.array([[x for t in r["increase"] for x in r["increase"][t]] for r in by.values()])
    fig, ax = plt.subplots(figsize=(max(6, 0.27 * len(cols) + 2), 0.3 * len(by) + 1.5))
    heat(ax, Z, cols, [lang_name(l) for l in by], vmin=0, vmax=float(np.nanpercentile(Z, 97)))
    ax.set_title("Loss increase when a layer is skipped (POLARIS on)")
    finish(fig, out, "layer_bypass")


# ======================================================================================================================
# 19. INFERENCER
# ======================================================================================================================
MMS_TTS = {"swh": "swh", "yor": "yor", "lug": "lug", "nya": "nya", "sna": "sna", "luo": "luo", "amh": "amh", "som": "som", "hau": "hau", "eng": "eng", "fra": "fra", "por": "por",
           "spa": "spa", "umb": "umb", "ful": "fuv", "kam": None, "kea": "kea", "xho": None, "zul": None, "ibo": None, "lin": None, "wol": None, "nso": None, "mri": None}


def write_wav(path: str, x: np.ndarray, sr: int) -> None:
    x = np.clip(np.asarray(x, np.float32) / max(1e-6, float(np.abs(x).max())) * 0.9, -1, 1)
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((x * 32767).astype(np.int16).tobytes())


class Inferencer:
    """Any-to-any use of a trained run.

        inf.translate_speech("clip.wav", "hau", "eng")      inf.translate_text("Habari ya asubuhi", "swh", "fra")
        inf.caption_image("photo.jpg", "swh")               inf.speak("Habari ya asubuhi", "swh", "out.wav")
        inf.speech_to_speech / image_to_speech / speech_to_image / find_sentence
        inf.new_language("xyz", ["a.wav", "b.wav", ...])    place a language nobody labelled, from raw recordings
    """

    def __init__(self, fleet: Fleet, data: Data, run_dir: str):
        self.fleet, self.data, self.cfg, self.M = fleet, data, fleet.cfg, fleet.main
        self.ev = Evaluator(fleet, data, run_dir)
        self.co = self.ev.coords()
        self.run_dir, self.out = run_dir, os.path.join(run_dir, "figures")
        self.media = os.path.join(run_dir, "samples")
        os.makedirs(self.media, exist_ok=True)
        self._tts: Dict[str, Any] = {}

    # ---- inputs
    def _audio(self, a) -> Tuple[torch.Tensor, torch.Tensor]:
        if isinstance(a, str):
            import soundfile as sf
            a, sr = sf.read(a, dtype="float32")
            a = a.mean(1) if a.ndim > 1 else a
        else:
            a, sr = a
        f = wave_to_feats(a, sr)
        f = f[: len(f) // 2 * 2]
        return torch.from_numpy(f)[None].float(), torch.ones(1, len(f), dtype=torch.long)

    def position(self, l: str) -> Optional[torch.Tensor]:
        """High-resource languages use the untouched spine; an unknown low-resource one falls back to the middle of the chart."""
        return self.co[l] if l in self.co else None if l in self.cfg.pivots + self.cfg.zero_targets else self.M.centroid()

    # ---- the API
    def translate_speech(self, audio, lang: str, target: str = "eng", beams: int = 5) -> str:
        e = self.position(lang)
        mem, mm = self.M.memory(*self._audio(audio), None if e is None else e[None])
        return self.M.write(mem, mm, target, beams)[0]

    def translate_text(self, text: str, lang: str, target: str, beams: int = 5) -> str:
        e = self.position(lang)
        e = self.position(target) if e is None and target in self.co else e
        return translate_text(self.fleet, [text], lang, target, e, beams)[0]

    def _photo(self, img) -> torch.Tensor:
        from PIL import Image
        im = Image.open(img) if isinstance(img, str) else img
        b = io.BytesIO(); im.convert("RGB").save(b, "PNG")
        if not hasattr(self, "tower"):
            self.tower = VisionTower(self.cfg.vision, self.M.device)
        return self.tower(_img_tensor(b.getvalue())[None])

    @torch.no_grad()
    def caption_image(self, img, target: str = "eng", beams: int = 5) -> str:
        self.M.ctx.e = None
        mem, mm = self.M.vis(self._photo(img))
        return self.M.write(mem.to(self.M.amp_dtype), mm, target, beams)[0]

    @torch.no_grad()
    def speak(self, text: str, lang: str, path: str) -> Optional[str]:
        code = MMS_TTS.get(lang)
        if not code or not text.strip():
            return None
        if lang not in self._tts:
            from transformers import AutoTokenizer, VitsModel
            n = f"facebook/mms-tts-{code}"
            try:
                self._tts[lang] = (AutoTokenizer.from_pretrained(n), VitsModel.from_pretrained(n).eval())
            except Exception as e:
                LOG.info(f"[infer] no voice for {lang}: {type(e).__name__}")
                MMS_TTS[lang] = None
                return None
        tok, net = self._tts[lang]
        if getattr(tok, "is_uroman", False):
            return None                                       # needs the external uroman romaniser
        x = tok(text, return_tensors="pt")
        if x.input_ids.shape[1] < 2:
            return None
        write_wav(path, net(**x).waveform[0].numpy(), net.config.sampling_rate)
        return path

    def speech_to_speech(self, audio, lang: str, target: str, path: str) -> Tuple[str, Optional[str]]:
        t = self.translate_speech(audio, lang, target)
        return t, self.speak(t, target, path)

    def image_to_speech(self, img, target: str, path: str) -> Tuple[str, Optional[str]]:
        t = self.caption_image(img, target)
        return t, self.speak(t, target, path)

    @torch.no_grad()
    def text_to_image(self, english: str, path: str) -> str:
        if not hasattr(self, "painter"):
            from diffusers import AutoPipelineForText2Image
            self.painter = AutoPipelineForText2Image.from_pretrained(self.cfg.t2i, torch_dtype=torch.float16, variant="fp16").to(self.fleet.devices[-1])
        im = self.painter(prompt=english, num_inference_steps=2, guidance_scale=0.0, generator=torch.Generator().manual_seed(0)).images[0]
        im.save(path)
        return path

    def speech_to_image(self, audio, lang: str, path: str) -> Tuple[str, str]:
        t = self.translate_speech(audio, lang, self.M.hub_lang)
        return t, self.text_to_image(t, path)

    def find_sentence(self, audio, lang: str, candidates: Sequence[str]) -> List[Tuple[float, str]]:
        e = self.position(lang)
        x, m = self._audio(audio)
        with torch.no_grad(), self.M.amp():
            mem, mm = self.M.hear_up(self.M.hear_low(x.to(self.M.device), m.to(self.M.device)), m.to(self.M.device), None if e is None else e[None])
        z = flat(self.M.predict(self.M.pool(mem, mm), [self.M.hub_lang]))
        t = flat(self.M.hub_of_text(list(candidates), [self.M.hub_lang] * len(candidates)))
        s = (z @ t.T)[0] / self.cfg.hub_tokens
        return sorted(zip(s.tolist(), candidates), reverse=True)

    def new_language(self, name: str, wavs: Sequence[Any]) -> torch.Tensor:
        """Compass fix from raw recordings; afterwards translate_speech(..., name, ...) uses it."""
        base = os.path.join(self.run_dir, "new_languages", name)
        f = [self._audio(w)[0][0].numpy().astype(np.float16) for w in wavs]
        FeatStore.write(base, f, [{"sid": str(i), "file": "", "text": "", "sec": len(x) / 50} for i, x in enumerate(f)])
        self.data.stores[name, "test"] = st = FeatStore(base)
        recs = [{"lang": name, "split": "test", "i": i, "sid": "", "n": it["n"], "text": ""} for i, it in enumerate(st.items)]
        self.co[name] = locate(self.M, self.data, recs, "compass")["e"].to(self.fleet.devices[0])
        return self.co[name]

    # ---- explanations: what in the input does a word depend on?  (occlusion: remove a part, measure the loss of every word)
    @torch.no_grad()
    def token_nll(self, mem: torch.Tensor, mm: torch.Tensor, text: str, lang: str) -> Tuple[List[str], np.ndarray]:
        ids = self.M.tok.encode(text)[:60]
        full = [self.M.tok.eos, self.M.tok.lang(lang)] + ids
        X = torch.tensor([full], device=self.M.device).expand(len(mem), -1)
        with self.M.amp():
            h = self.M.spine.decode(X, torch.ones_like(X), mem, mm)[:, 1:-1]
            y = torch.tensor(ids, device=self.M.device)            # row by row: a full table over 256k words would need gigabytes
            nl = torch.stack([F.cross_entropy(self.M.spine.t2t.lm_head(r).float(), y, reduction="none") for r in h])
        return [self.M.tok.decode([i]) or "." for i in ids], nl.cpu().numpy()

    def explain_speech(self, rec: Dict, target: str) -> Dict:
        x, m = self.data.feats([rec])
        mem, mm = self.M.memory(x, m, self.co[rec["lang"]][None])
        text = self.M.write(mem, mm, target, self.cfg.beams)[0]
        L = int(mm.sum())
        W = min(24, L)
        edges = np.linspace(0, L, W + 1).astype(int)
        masks = mm.expand(W + 1, -1).clone()
        for i in range(W):
            masks[i + 1, edges[i]:edges[i + 1]] = 0
        words, nl = self.token_nll(mem.expand(W + 1, -1, -1), masks, text or ".", target)
        return {"words": words, "effect": np.maximum(0, nl[1:] - nl[:1]).T, "text": text, "seconds": rec["n"] / 50}

    @torch.no_grad()
    def explain_photo(self, store: ImageStore, i: int, target: str) -> Dict:
        v = store.batch([i]).to(self.M.device)
        self.M.ctx.e = None
        P = v.shape[1]
        V = v.expand(P + 1, -1, -1).clone()
        for p in range(P):
            V[p + 1, p] = v[0].mean(0)
        mem, mm = self.M.vis(V)
        text = self.M.write(mem[:1].to(self.M.amp_dtype), mm[:1], target, self.cfg.beams)[0]
        words, nl = self.token_nll(mem.to(self.M.amp_dtype), mm, text or ".", target)
        return {"words": words, "effect": (nl[1:] - nl[:1]).T, "text": text}

    # ------------------------------------------------------------------------------------------------ the full gallery
    def gallery(self, evals: Dict, ledger: Optional[Dict], hist: Dict) -> None:
        cfg, d = self.cfg, self.out
        steps: List[Tuple[str, Callable]] = [("scores", lambda: fig_scores(evals, cfg, d)), ("training", lambda: fig_curves(hist, d)),
                                             ("chart", lambda: fig_chart(self.M, self.co, cfg, d))]
        if evals.get("fidelity"):
            steps.append(("compass", lambda: fig_compass(evals["fidelity"], evals.get("placement", {}), cfg, d)))
        reps = [load_json(p)["report"] for p in sorted(glob.glob(os.path.join(self.run_dir, "pseudo_*.json")))]
        if reps:
            steps.append(("gate", lambda: fig_gate(reps, d)))
        if ledger:
            steps.append(("ledger", lambda: fig_ledger(ledger, cfg, d)))
        steps += [("hub", self.fig_hub), ("retrieval", self.fig_retrieval), ("alignment", self.fig_alignment), ("photos", self.fig_photos), ("samples", self.samples)]
        if self.data.real:
            steps.append(("media", self.media_samples))
        for name, fn in steps:                                 # one failing picture must not cost the others
            try:
                fn()
            except OutOfTime:
                raise
            except Exception as e:
                LOG.info(f"[infer] {name} skipped: {type(e).__name__}: {str(e)[:200]}")
        LOG.info(f"[infer] figures: {sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(d, '*.pdf')))}")

    def _common(self, ls: Sequence[str], n: int) -> List[str]:
        sets = [{r["sid"] for r in self.ev.test_recs(l, 0)} for l in ls]
        return sorted(set.intersection(*sets))[:n]

    def fig_hub(self) -> None:
        """The same sentences heard in many languages: points should group by sentence, not by language."""
        from sklearn.manifold import TSNE
        ls = [*self.cfg.anchors[:4], *self.cfg.labelfree[:2], *self.cfg.dark[:1]]
        sids = self._common(ls, 8)
        if len(sids) < 3:
            return
        recs = [next(r for r in self.ev.test_recs(l, 0) if r["sid"] == s) for s in sids for l in ls]
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        T = flat(self.M.hub_of_text([self.data.ref[self.M.hub_lang][s] for s in sids], [self.M.hub_lang] * len(sids)))
        for a, (t, c) in zip(ax, (("Frozen spine", None), ("POLARIS", self.co))):
            Z = np.vstack([speech_codes(self.fleet, self.data, recs, c), T])
            Y = TSNE(2, perplexity=min(10, len(Z) // 4), init="pca", random_state=0).fit_transform(Z)
            n = len(recs)
            for i, s in enumerate(sids):
                a.scatter(*Y[i * len(ls):(i + 1) * len(ls)].T, s=34, color=SLOT[i % 8], edgecolors="white", linewidths=0.8)
                a.scatter(*Y[n + i], s=130, marker="*", color=SLOT[i % 8], edgecolors=INK, linewidths=0.8)
                a.annotate(str(i + 1), Y[n + i], xytext=(6, 5), textcoords="offset points", fontsize=8)
            S = Z[:n] / np.linalg.norm(Z[:n], axis=1, keepdims=True)
            G, sid = S @ S.T, np.repeat(np.arange(len(sids)), len(ls))
            same = (sid[:, None] == sid[None]) & ~np.eye(n, dtype=bool)
            a.set_title(f"{t}: cos same sentence {G[same].mean():.2f}, other {G[sid[:, None] != sid[None]].mean():.2f}")
            a.set_xticks([]); a.set_yticks([])
        fig.text(0.5, -0.02, f"dots: one sentence spoken in {', '.join(lang_name(l) for l in ls)}; stars: the English text; numbers and colours: sentence", ha="center", fontsize=8, color=INK2)
        finish(fig, self.out, "hub_space")

    def fig_retrieval(self) -> None:
        l = (self.cfg.labelfree or self.cfg.anchors)[0]
        rs = {r["sid"]: r for r in self.ev.test_recs(l, 0)}
        sids = sorted(rs)[:16]
        fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8))
        T = flat(self.M.hub_of_text([self.data.ref[self.M.hub_lang][s] for s in sids], [self.M.hub_lang] * len(sids)))
        for a, (t, c) in zip(ax, (("Frozen spine", None), ("POLARIS", self.co))):
            S = speech_codes(self.fleet, self.data, [rs[s] for s in sids], c) @ T.T / self.cfg.hub_tokens
            heat(a, S, [str(i + 1) for i in range(len(sids))], [str(i + 1) for i in range(len(sids))], xrot=0)
            a.set_title(f"{t}: top-1 correct {100 * np.mean(S.argmax(1) == np.arange(len(sids))):.0f}%")
            a.set_xlabel("English sentence"); a.set_ylabel(f"{lang_name(l)} utterance")
        finish(fig, self.out, "retrieval")

    def fig_alignment(self) -> None:
        pick = [self.cfg.anchors[0], *self.cfg.labelfree[:1], *self.cfg.dark[:1]]
        fig, ax = plt.subplots(1, len(pick), figsize=(4.4 * len(pick), 4.2), squeeze=False)
        for a, l in zip(ax[0], pick):
            rs = sorted(self.ev.test_recs(l, 0), key=lambda r: r["n"])
            r = self.explain_speech(rs[len(rs) // 5], self.M.hub_lang)
            Z = r["effect"] / (r["effect"].max(1, keepdims=True) + 1e-6)
            T = np.linspace(0, r["seconds"], Z.shape[1] + 1)[1:]
            heat(a, Z, [f"{t:.1f}" for t in T], r["words"], fs=6, vmin=0, vmax=1)
            a.set_title(f"{lang_name(l)}"); a.set_xlabel("removed audio, up to second")
        ax[0][0].set_ylabel("output word (loss increase, scaled per word)")
        finish(fig, self.out, "speech_occlusion")

    def fig_photos(self) -> None:
        if not self.cfg.v_steps:
            return
        st = self.data.images("test")
        fig, ax = plt.subplots(1, 4, figsize=(12.5, 3.5))
        for a, i in zip(ax, (3, 50, 101, 150)):
            r = self.explain_photo(st, i % len(st.items), self.cfg.caption_eval[0])
            z = np.maximum(0, r["effect"].sum(0))
            g = int(round(len(z) ** 0.5))
            z = z.reshape(g, g) if g * g == len(z) else z[None]
            a.imshow(z, cmap=SEQ); a.set_xticks([]); a.set_yticks([]); a.grid(False)
            t = r["text"]
            a.set_title("\n".join(t[k:k + 38] for k in range(0, min(len(t), 114), 38)), fontsize=7.5, fontweight="normal")
        fig.suptitle("Which part of the photo does the caption need?  (loss increase when a patch is removed)", fontsize=10, x=0.01, ha="left")
        finish(fig, self.out, "photo_occlusion")

    def samples(self) -> None:
        rows = []
        for l in self.cfg.low:
            p = os.path.join(self.ev.dir, f"s2tt_{l}.json")
            if not os.path.exists(p):
                continue
            o = load_json(p)["outputs"]
            sc = [sent_chrf(h, r) for h, r in zip(o["polaris"], o["ref"])]
            for q in (0.5, 0.9, 0.1):                           # typical, good and bad, not hand-picked
                i = int(np.argsort(sc)[int(q * (len(sc) - 1))])
                rows.append({"lang": l, "quantile": q, "source": o["source"][i], "reference": o["ref"][i], "spine": o["spine"][i], "polaris": o["polaris"][i], "chrf": sc[i]})
        save_json(rows, os.path.join(self.run_dir, "eval", "samples.json"))
        for r in rows:
            if r["quantile"] == 0.5:
                LOG.info(f"[sample] {lang_name(r['lang'])} ({role_of(self.cfg, r['lang'])}, median quality {r['chrf']:.0f})\n      reference: {r['reference'][:140]}\n      spine    : {r['spine'][:140]}\n      POLARIS  : {r['polaris'][:140]}")

    def media_samples(self) -> None:
        """Speech out: photo -> spoken Swahili, speech -> spoken French.  Picture out: speech -> image (optional)."""
        cfg = self.cfg
        rows = []
        if cfg.tts:
            im = load_json(os.path.join(self.ev.dir, "images.json"))
            for t in ("swh", "eng"):
                for k, x in enumerate(im.get(t, {}).get("examples", [])[:2]):
                    p = self.speak(x["hyp"], t, os.path.join(self.media, f"photo_{x['id']}_{t}.wav"))
                    rows.append({"task": f"photo -> {t} speech", "text": x["hyp"], "file": p})
            for l in (*cfg.anchors[:1], *cfg.labelfree[:1]):
                rs = self.ev.test_recs(l, 0)[:2]
                for r, t in zip(rs, translate(self.fleet, self.data, rs, "fra", self.co, cfg.beams)):
                    p = self.speak(t, "fra", os.path.join(self.media, f"{l}_{r['sid']}_fra.wav"))
                    rows.append({"task": f"{l} speech -> fra speech", "text": t, "file": p})
        if cfg.t2i and torch.cuda.is_available():
            if _ilu.find_spec("diffusers") is None:
                _sp.run([_sys.executable, "-m", "pip", "install", "-q", "diffusers"], check=False)
            l = cfg.labelfree[0]
            rs = self.ev.test_recs(l, 0)[:3]
            for r, t in zip(rs, translate(self.fleet, self.data, rs, self.M.hub_lang, self.co, cfg.beams)):
                rows.append({"task": f"{l} speech -> image", "text": t, "file": self.text_to_image(t, os.path.join(self.media, f"{l}_{r['sid']}.png"))})
            self.painter = None
            release_memory()
        save_json(rows, os.path.join(self.media, "index.json"))
        LOG.info(f"[infer] {len(rows)} media samples in {self.media}")
