# ======================================================================================================================
# 05. DATA
#     Every source is downloaded once, turned into features once, and cached; raw archives are deleted afterwards.
#
#     FLEURS  (Conneau et al., 2023; CC BY 4.0)   the same ~2,000 sentences read aloud in 102 languages.  Its splits are
#             sentence-disjoint across languages (checked again at every start), so a test sentence is never seen in any
#             language during training.  train / valid (= dev) / test are the official ones; a share of the training
#             SENTENCES is set aside for calibration.
#     COCO val2014 images + captions, and their machine translations (Thapliyal et al., 2022): image bridge.
#     Crossmodal-3600 (same authors; CC BY 4.0): 3,600 photos captioned by native speakers in 36 languages, test only.
# ======================================================================================================================
FLEURS_GCS = "https://storage.googleapis.com/xtreme_translations/FLEURS102/{}.tar.gz"
XM_CAPTIONS = "https://raw.githubusercontent.com/google/crossmodal-3600/main/web-data/captions.zip"
XM_IMAGES = "https://open-images-dataset.s3.amazonaws.com/crossmodal-3600/images.tgz"
COCO_IMAGES = "https://s3.amazonaws.com/images.cocodataset.org/zips/val2014.zip"
COCO_ANN = "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2014.zip"
COCO_MT = "https://storage.googleapis.com/crossmodal-3600/coco_mt_{}.jsonl.bz2"
XM_LANG = {"eng": "en", "swh": "sw", "tel": "te", "ben": "bn", "tgl": "fil", "fra": "fr", "por": "pt", "cmn": "zh", "jpn": "ja", "spa": "es"}

_FX: Dict[str, Any] = {}


def _wav_features(job: Tuple[str, bytes]) -> Optional[Tuple[str, np.ndarray]]:
    """wav bytes -> the spine's input: 80 log-mel bins normalised per utterance, two frames stacked (50 Hz x 160)."""
    import soundfile as sf
    name, raw = job
    try:
        wav, sr = sf.read(io.BytesIO(raw), dtype="float32")
    except Exception:
        return None
    if wav.ndim > 1:
        wav = wav.mean(1)
    f = wave_to_feats(wav, sr)
    return (name, f.astype(np.float16)) if f is not None else None


def wave_to_feats(wav: np.ndarray, sr: int) -> Optional[np.ndarray]:
    if sr != 16000:
        from scipy.signal import resample_poly
        g = math.gcd(sr, 16000)
        wav = resample_poly(wav, 16000 // g, sr // g).astype(np.float32)
    if len(wav) < 3200 or not np.isfinite(wav).all():
        return None
    if "fx" not in _FX:
        from transformers import SeamlessM4TFeatureExtractor
        _FX["fx"] = SeamlessM4TFeatureExtractor()             # its defaults are the preprocessor settings of the v2 checkpoint
    o = _FX["fx"](wav, sampling_rate=16000, return_tensors="np")
    return o["input_features"][0][o["attention_mask"][0].astype(bool)]


def _pool(n: int):
    # fork: works for functions defined in a notebook cell; the children never touch CUDA
    return multiprocessing.get_context("fork").Pool(n)


class FeatStore:
    """Concatenated frames of one (language, split) on disk, read through a memory map."""

    def __init__(self, base: str):
        self.base = base
        self.items: List[Dict] = load_json(base + ".json")
        self._mm: Optional[np.ndarray] = None

    def frames(self, i: int) -> np.ndarray:
        if self._mm is None:
            self._mm = np.load(self.base + ".npy", mmap_mode="r")
        it = self.items[i]
        return np.asarray(self._mm[it["start"]:it["start"] + it["n"]], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.items)

    @staticmethod
    def write(base: str, feats: List[np.ndarray], metas: List[Dict]) -> None:
        os.makedirs(os.path.dirname(base), exist_ok=True)
        total, pos = sum(len(f) for f in feats), 0
        mm = np.lib.format.open_memmap(base + ".npy.tmp", mode="w+", dtype=np.float16, shape=(max(1, total), feats[0].shape[1]))
        for f, m in zip(feats, metas):
            mm[pos:pos + len(f)] = f
            m["start"], m["n"] = pos, len(f)
            pos += len(f)
        mm.flush()
        del mm
        os.replace(base + ".npy.tmp", base + ".npy")
        save_json(metas, base + ".json")                      # written last: its presence marks a complete store


def _read_tsv(raw: bytes) -> List[List[str]]:
    return [l.split("\t") for l in raw.decode("utf-8").split("\n") if l.count("\t") >= 5]


class FleursSource:
    """Hugging Face first (one archive per split), the authors' Google Storage bucket as a fallback (one per language)."""

    def __init__(self, root: str):
        self.root, self.raw = os.path.join(root, "fleurs"), os.path.join(root, "raw")
        os.makedirs(self.root, exist_ok=True)

    def base(self, code: str, split: str) -> str:
        return os.path.join(self.root, code, split)

    def text(self, code: str) -> Dict[str, Dict[str, str]]:
        """{split: {sentence id: text}} of a language (text only: a few hundred kB)."""
        path = os.path.join(self.root, code, "text.json")
        if not os.path.exists(path):
            out: Dict[str, Dict[str, str]] = {}
            try:
                for s in ("train", "dev", "test"):
                    with open(hf_file("google/fleurs", f"data/{LANGS[code].fleurs}/{s}.tsv"), "rb") as f:
                        out[s] = {r[0]: r[2].strip() for r in _read_tsv(f.read())}
            except Exception as e:
                LOG.info(f"[data] {code}: text from the Google Storage archive ({type(e).__name__} on the Hub)")
                tar = self._bucket_tar(code)
                with tarfile.open(tar, "r|gz") as t:
                    for m in t:
                        b = os.path.basename(m.name)
                        if b in ("train.tsv", "dev.tsv", "test.tsv"):
                            out[b[:-4]] = {r[0]: r[2].strip() for r in _read_tsv(t.extractfile(m).read())}
                        if len(out) == 3:
                            break
                os.remove(tar)
            save_json(out, path)
        return load_json(path)

    def _bucket_tar(self, code: str) -> str:
        return http_download(FLEURS_GCS.format(LANGS[code].fleurs), os.path.join(self.raw, f"{code}.tar.gz"))

    def ensure(self, code: str, splits: Sequence[str], max_sec: float, cap_train: int, workers: int) -> None:
        todo = [s for s in splits if not os.path.exists(self.base(code, s) + ".json")]
        if not todo:
            return
        t0, fl = time.time(), LANGS[code].fleurs
        try:
            tsv = {s: hf_file("google/fleurs", f"data/{fl}/{s}.tsv") for s in todo}
            for s in todo:
                tar = hf_file("google/fleurs", f"data/{fl}/audio/{s}.tar.gz")
                with open(tsv[s], "rb") as f:
                    self._build(code, {s: _read_tsv(f.read())}, tar, max_sec, cap_train, workers)
                with contextlib.suppress(OSError):            # the hub cache holds a link to the blob: remove both
                    os.remove(os.path.realpath(tar)); os.remove(tar)
        except Exception as e:
            LOG.info(f"[data] {code}: Google Storage archive ({type(e).__name__}: {str(e)[:80]} on the Hub)")
            tar = self._bucket_tar(code)
            rows = {}
            with tarfile.open(tar, "r|gz") as t:
                for m in t:
                    b = os.path.basename(m.name)
                    if b.endswith(".tsv") and b[:-4] in todo:
                        rows[b[:-4]] = _read_tsv(t.extractfile(m).read())
            self._build(code, rows, tar, max_sec, cap_train, workers)
            os.remove(tar)
        LOG.info(f"[data] {code} {LANGS[code].name}: " + ", ".join(f"{s} {len(FeatStore(self.base(code, s)))}" for s in todo) + f" utterances cached in {time.time() - t0:.0f}s")

    def _build(self, code: str, rows: Dict[str, List[List[str]]], tar: str, max_sec: float, cap: int, workers: int) -> None:
        want: Dict[str, Tuple[str, List[str]]] = {}
        for s, rs in rows.items():
            if s == "train":
                rs = [r for r in rs if int(r[5]) / 16000 <= max_sec]
                rs = sorted(rs, key=lambda r: stable_hash(r[1]))[:cap] if cap else rs
            for r in rs:
                want[r[1]] = (s, r)
        feats: Dict[str, List[np.ndarray]] = {s: [] for s in rows}
        metas: Dict[str, List[Dict]] = {s: [] for s in rows}

        def wavs():
            with tarfile.open(tar, "r|gz") as t:
                for m in t:
                    b = os.path.basename(m.name)
                    if m.isfile() and b in want:
                        yield b, t.extractfile(m).read()

        with _pool(workers) as p:
            for r in tqdm(p.imap(_wav_features, wavs(), chunksize=8), total=len(want), desc=f"features {code}", leave=False, mininterval=2.0):
                if r is None:
                    continue
                s, row = want[r[0]]
                feats[s].append(r[1])
                metas[s].append({"sid": row[0], "file": row[1], "text": row[2].strip(), "sec": int(row[5]) / 16000, "gender": row[6].strip() if len(row) > 6 else ""})
        for s in rows:
            if not feats[s]:
                raise IOError(f"no audio found for {code}/{s}")
            FeatStore.write(self.base(code, s), feats[s], metas[s])


# ---------------------------------------------------------------------------------------------------------------- images
def _img_tensor(raw: bytes, size: int = 256) -> Optional[np.ndarray]:
    from PIL import Image
    try:
        im = Image.open(io.BytesIO(raw)).convert("RGB").resize((size, size), Image.BICUBIC)
    except Exception:
        return None
    return np.asarray(im, dtype=np.uint8)


def _img_job(j: Tuple[str, bytes]):
    return j[0], _img_tensor(j[1])


class VisionTower:
    """Frozen SigLIP 2 patch tokens, pooled 2 x 2 (8 x 8 = 64 tokens per photo)."""

    def __init__(self, name: str, device: torch.device):
        from transformers import AutoModel
        self.device, self.dtype = device, compute_dtype(device)
        self.net = AutoModel.from_pretrained(name, torch_dtype=self.dtype).vision_model.to(device).eval()

    @torch.no_grad()
    def __call__(self, imgs: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(imgs).to(self.device).permute(0, 3, 1, 2).to(self.dtype) / 127.5 - 1.0
        h = self.net(pixel_values=x).last_hidden_state
        g = int(round(h.shape[1] ** 0.5))
        h = h.transpose(1, 2).reshape(len(h), -1, g, g).float()
        return F.adaptive_avg_pool2d(h, 8).flatten(2).transpose(1, 2)


class ImageStore:
    def __init__(self, base: str):
        self.items: List[Dict] = load_json(base + ".json")
        self.mm = np.load(base + ".npy", mmap_mode="r")

    def batch(self, idx: Sequence[int]) -> torch.Tensor:
        return torch.from_numpy(np.stack([np.asarray(self.mm[i], dtype=np.float32) for i in idx]))


def _cache_images(base: str, stream: Iterable[Tuple[str, bytes]], n: int, meta: Dict[str, Dict], cfg: Config, workers: int) -> None:
    if os.path.exists(base + ".json"):
        return
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tower, mm, items, buf, keys = VisionTower(cfg.vision, dev), None, [], [], []

    def flush():
        nonlocal mm
        if not buf:
            return
        h = tower(np.stack(buf)).cpu().numpy().astype(np.float16)
        if mm is None:
            os.makedirs(os.path.dirname(base), exist_ok=True)
            mm = np.lib.format.open_memmap(base + ".tmp.npy", mode="w+", dtype=np.float16, shape=(n, *h.shape[1:]))
        mm[len(items):len(items) + len(h)] = h
        items.extend({"id": k, **meta[k]} for k in keys)
        buf.clear(); keys.clear()

    with _pool(workers) as p:
        for k, im in tqdm(p.imap(_img_job, stream, chunksize=16), total=n, desc="vision features", leave=False, mininterval=2.0):
            if im is None or k not in meta or len(items) + len(buf) >= n:
                continue
            buf.append(im); keys.append(k)
            if len(buf) == 64:
                flush()
        flush()
    mm.flush()
    os.replace(base + ".tmp.npy", base + ".npy")
    save_json(items, base + ".json")
    tower = None
    release_memory()


def prepare_images(cfg: Config, root: str, workers: int) -> None:
    d, raw = os.path.join(root, "images"), os.path.join(root, "raw")
    tag = f"{cfg.vision.split('/')[-1]}_{cfg.n_images}"
    xm, coco = os.path.join(d, f"xm3600_{cfg.vision.split('/')[-1]}"), os.path.join(d, f"coco_{tag}")
    if not os.path.exists(xm + ".json"):
        z = http_download(XM_CAPTIONS, os.path.join(raw, "xm_captions.zip"))
        meta = {}
        with zipfile.ZipFile(z) as f, f.open("captions.jsonl") as g:
            for line in g:
                r = json.loads(line)
                meta[r["image/key"]] = {"caps": {k: r[v]["caption"] for k, v in XM_LANG.items() if v in r},
                                        "tok": {k: r[v]["caption/tokenized/lowercase"] for k, v in XM_LANG.items() if v in r}}
        tar = http_download(XM_IMAGES, os.path.join(raw, "xm_images.tgz"))

        def xm_stream():
            with tarfile.open(tar, "r|gz") as t:
                for m in t:
                    k = os.path.splitext(os.path.basename(m.name))[0]
                    if m.isfile() and k in meta:
                        yield k, t.extractfile(m).read()

        _cache_images(xm, xm_stream(), len(meta), meta, cfg, workers)
        LOG.info(f"[data] Crossmodal-3600: {len(load_json(xm + '.json'))} photos cached (test only)")
    if not os.path.exists(coco + ".json"):
        ann = http_download(COCO_ANN, os.path.join(raw, "coco_ann.zip"))
        with zipfile.ZipFile(ann) as f:
            a = json.loads(f.read("annotations/captions_val2014.json"))
        names = {im["id"]: im["file_name"] for im in a["images"]}
        order = sorted(names, key=lambda i: stable_hash(str(i)))[: cfg.n_images]
        keep, caps = set(order), defaultdict(list)
        for c in a["annotations"]:
            if c["image_id"] in keep:
                caps[c["image_id"]].append(" ".join(c["caption"].split()))
        meta = {os.path.splitext(names[i])[0]: {"caps": {"eng": caps[i]}, "coco": i} for i in order}
        extra = [l for l in cfg.caption_langs if l != "eng" and l in XM_LANG]
        if extra:                                            # captions translated by Google for the authors of Crossmodal-3600
            import bz2
            inv, by = {XM_LANG[l]: l for l in extra}, {str(i): os.path.splitext(names[i])[0] for i in order}
            for part in ("dev", "train"):
                p = http_download(COCO_MT.format(part), os.path.join(raw, f"coco_mt_{part}.jsonl.bz2"))
                probe = tuple(f'"trg_lang": "{k}"' for k in inv)
                with bz2.open(p, "rt", encoding="utf-8") as g:
                    for line in tqdm(g, desc=f"translated captions ({part})", leave=False, mininterval=5.0):
                        if any(s in line for s in probe):
                            r = json.loads(line)
                            k = by.get(r["image_id"].split("_")[0])
                            if k:
                                t = re.sub(r"\s+([.,!?;:])", r"\1", r["translation_tokenized"])
                                meta[k]["caps"].setdefault(inv[r["trg_lang"]], []).append(t)
                os.remove(p)
        z = http_download(COCO_IMAGES, os.path.join(raw, "coco_val2014.zip"))

        def coco_stream():
            with zipfile.ZipFile(z) as f:
                for i in order:
                    yield os.path.splitext(names[i])[0], f.read("val2014/" + names[i])

        _cache_images(coco, coco_stream(), len(meta), meta, cfg, workers)
        os.remove(z)
        LOG.info(f"[data] COCO: {len(load_json(coco + '.json'))} photos cached, caption languages {('eng', *extra)}")


# ======================================================================================================================
# 06. SYNTHETIC WORLD (preset "synth"): every factor is known, so mechanisms can be checked on a CPU
#     A sentence is a list of concepts.  A pivot language writes one word per concept in its own order.  A spoken language
#     z in R^3 says a concept as two phones whose acoustics are bent by the linear map M(z) = I + sum_k z_k G_k.  The tiny
#     spine is pre-trained on languages near z = 0; the study languages lie further out, and unseen ones inside or near the
#     span of the labelled ones.  By construction language variation is low-dimensional: this world can show whether the
#     label-free energy FINDS a language, not whether real languages vary this way.
# ======================================================================================================================
class SynthWorld:
    N_CONCEPT, N_PHONE, PD, KZ, FR = 40, 24, 16, 3, 6

    def __init__(self, cfg: Config):
        self.cfg = cfg
        w = np.random.default_rng(77 if cfg.syn_world == 1234 else 10 ** 6 + cfg.syn_world)
        syl = [a + b for a in "bdfgklmnprstvz" for b in "aeiou"]
        self.words = {}
        for k, l in enumerate(("p0", "p1", "p2")):
            ws: Dict[str, None] = {}                          # an ordered set: a word drawn twice is drawn again
            while len(ws) < self.N_CONCEPT:
                ws["".join(w.choice(syl, 2, replace=False)) + "aeiou"[k]] = None
            self.words[l] = list(ws)
        r = np.random.default_rng(cfg.syn_world)             # the world itself never depends on the run seed
        self.phones = r.normal(size=(self.N_PHONE, self.PD))
        self.phones /= np.linalg.norm(self.phones, axis=1, keepdims=True) / 1.6
        self.conc = np.stack([r.choice(self.N_PHONE, 2, replace=False) for _ in range(self.N_CONCEPT)])
        G = r.normal(size=(self.KZ, self.PD, self.PD))
        self.G = G / np.linalg.norm(G, axis=(1, 2), keepdims=True) * 2.6
        self.P = r.normal(size=(self.PD, 160)) / 4.0
        self.imgP = r.normal(size=(self.N_CONCEPT, 48))
        self.trans = r.dirichlet(np.ones(self.N_CONCEPT) * 0.25, size=self.N_CONCEPT)     # which concept follows which
        self.z: Dict[str, np.ndarray] = {}
        for i, l in enumerate(cfg.anchors):
            a = 2 * math.pi * i / len(cfg.anchors)
            self.z[l] = np.array([math.cos(a), math.sin(a), 0.6 * (-1) ** i]) * cfg.syn_far
        for i, l in enumerate(cfg.labelfree):
            w = r.dirichlet(np.ones(len(cfg.anchors)) * 0.5)
            v = sum(wi * self.z[a] for wi, a in zip(w, cfg.anchors))
            self.z[l] = v / np.linalg.norm(v) * cfg.syn_far * 1.1
        for i, l in enumerate(cfg.dark):
            v = r.normal(size=self.KZ)
            self.z[l] = v / np.linalg.norm(v) * cfg.syn_far
        S = cfg.syn_sentences
        self.sents = []
        for _ in range(S):
            s = [int(r.integers(self.N_CONCEPT))]
            while len(s) < int(r.integers(3, 7)):
                s.append(int(r.choice(self.N_CONCEPT, p=self.trans[s[-1]])))
            self.sents.append(s)

    def text(self, lang: str, s: Sequence[int]) -> str:
        i = {"p0": 0, "p1": 1, "p2": 2}.get(lang)
        s = list(s)
        if i == 1:
            s = [x for k in range(0, len(s), 2) for x in reversed(s[k:k + 2])]
        elif i == 2:
            s = s[::-1]
        return " ".join(self.words[lang][c] for c in s)

    def speech(self, z: np.ndarray, s: Sequence[int], rng, noise: float = 0.55) -> np.ndarray:
        M = np.eye(self.PD) + np.tensordot(z, self.G, 1)
        spk, out = rng.normal(size=self.PD) * 0.15, []
        for c in s:
            for p in self.conc[c]:
                out.append(np.repeat((M @ self.phones[p] + spk)[None], int(rng.integers(self.FR - 1, self.FR + 3)), 0))
        x = np.concatenate(out)
        x = (x + rng.normal(size=x.shape) * noise) @ self.P
        return ((x - x.mean(0)) / (x.std(0) + 1e-3)).astype(np.float32)

    def image(self, s: Sequence[int], rng) -> np.ndarray:
        x = np.stack([self.imgP[s[i % len(s)]] for i in range(12)])
        return (x + rng.normal(size=x.shape) * 0.6)[rng.permutation(12)].astype(np.float32)

    def build(self, root: str) -> None:
        cfg = self.cfg
        d = os.path.join(root, f"synth_{cfg.syn_sentences}_{len(cfg.anchors)}_{cfg.syn_far:g}_{cfg.syn_noise:g}" + ("" if cfg.syn_world == 1234 else f"_w{cfg.syn_world}"))
        self.dir = d
        if os.path.exists(os.path.join(d, "done.json")):
            return
        rng = np.random.default_rng(99)
        n = len(self.sents)
        split = {i: "train" if i < 0.7 * n else "dev" if i < 0.8 * n else "test" for i in range(n)}
        for l in cfg.low:
            for sp in ("train", "dev", "test"):
                ids = [i for i in range(n) if split[i] == sp]
                if l in cfg.anchors and sp == "train":
                    ids = sorted(rng.choice(ids, max(4, len(ids) // 2), replace=False).tolist())   # labels are scarce
                f = [self.speech(self.z[l], self.sents[i], rng, cfg.syn_noise) for i in ids]
                FeatStore.write(os.path.join(d, l, sp), f, [{"sid": str(i), "file": f"{l}_{i}", "text": self.text("p0", self.sents[i]), "sec": len(x) / 50} for i, x in zip(ids, f)])
        for l in ("p0", "p1", "p2"):
            save_json({sp: {str(i): self.text(l, self.sents[i]) for i in range(n) if split[i] == sp} for sp in ("train", "dev", "test")}, os.path.join(d, l, "text.json"))
        for name, sp, m in (("coco", "train", cfg.n_images), ("xm3600", "test", 200)):
            ids = [i for i in range(n) if split[i] == sp]
            pick = [ids[int(k)] for k in rng.integers(0, len(ids), m)]
            np.save(os.path.join(d, name + ".npy"), np.stack([self.image(self.sents[i], rng) for i in pick]).astype(np.float16))
            save_json([{"id": f"{name}{j}", "caps": {l: [self.text(l, self.sents[i])] for l in ("p0", "p1", "p2")},
                        "tok": {l: [self.text(l, self.sents[i])] for l in ("p0", "p1", "p2")}} for j, i in enumerate(pick)], os.path.join(d, name + ".json"))
        save_json({"ok": 1}, os.path.join(d, "done.json"))


class SynthTokenizer:
    def __init__(self, langs: Sequence[str], world: SynthWorld):
        self.words = ["\x3cpad>", "\x3cunk>", "\x3cs>", "\x3c/s>"] + [f"__{l}__" for l in langs] + [w for l in ("p0", "p1", "p2") for w in world.words[l]]
        if len(set(self.words)) < len(self.words):
            raise ValueError("two synthetic words are the same")
        self.ix = {w: i for i, w in enumerate(self.words)}
        self.pad, self.eos, self.vocab = 0, 3, len(self.words)

    def encode(self, s: str) -> List[int]:
        return [self.ix.get(w, 1) for w in s.split()]

    def decode(self, ids: Sequence[int]) -> str:
        return " ".join(self.words[i] for i in ids if 4 <= i < self.vocab and not self.words[i].startswith("__"))

    def lang(self, l: str) -> int:
        return self.ix[f"__{l}__"]


class RealTokenizer:
    def __init__(self, name: str):
        from transformers import AutoTokenizer
        self.t = AutoTokenizer.from_pretrained(name)
        self.pad, self.eos = self.t.pad_token_id, self.t.eos_token_id

    def encode(self, s: str) -> List[int]:
        return self.t(s, add_special_tokens=False).input_ids

    def decode(self, ids: Sequence[int]) -> str:
        return self.t.decode([int(i) for i in ids], skip_special_tokens=True).strip()

    def lang(self, l: str) -> int:
        i = self.t.convert_tokens_to_ids(f"__{l}__")
        if i is None or i == self.t.unk_token_id:
            raise KeyError(f"the spine has no language token for {l}")
        return int(i)


# ======================================================================================================================
# 07. DATASET VIEW: roles, splits, batches
# ======================================================================================================================
class Data:
    """Everything the stages read.  ``utts[split]`` is a list of records {lang, i, sid, n, text}; targets are looked up by
    sentence id.  Rules enforced here: label-free languages expose audio only; dark languages exist for the test alone."""

    def __init__(self, cfg: Config, root: str, download: bool = True):
        self.cfg, self.real = cfg, cfg.world == "real"
        workers = max(1, min(8, os.cpu_count() or 1))
        self.stores: Dict[Tuple[str, str], FeatStore] = {}
        if self.real:
            src = FleursSource(root)
            need = [(l, ("train", "dev", "test") if l in cfg.anchors + cfg.labelfree else ("test",)) for l in cfg.low]
            if download:
                for l, sp in need:
                    src.ensure(l, sp, cfg.max_train_sec, cfg.unlabeled_cap if l in cfg.labelfree else 0, workers)
                    need_time(120, "prepare")
            tl = sorted(set(cfg.train_targets + cfg.pivots + cfg.zero_targets + ("eng",)))
            self.txt = {l: src.text(l) for l in tl}
            for l, sp in need:
                for s in sp:
                    self.stores[l, s] = FeatStore(src.base(l, s))
            if download:
                prepare_images(cfg, root, workers)
            v = cfg.vision.split("/")[-1]
            self.img = {"train": os.path.join(root, "images", f"coco_{v}_{cfg.n_images}"), "test": os.path.join(root, "images", f"xm3600_{v}")}
            self.hub_lang = "eng"
        else:
            self.world = SynthWorld(cfg)
            self.world.build(root)
            d = self.world.dir
            self.txt = {l: load_json(os.path.join(d, l, "text.json")) for l in ("p0", "p1", "p2")}
            for l in cfg.low:
                for s in ("train", "dev", "test"):
                    self.stores[l, s] = FeatStore(os.path.join(d, l, s))
            self.img = {"train": os.path.join(d, "coco"), "test": os.path.join(d, "xm3600")}
            self.hub_lang = "p0"
        self.ref: Dict[str, Dict[str, str]] = {l: {k: v for s in t.values() for k, v in s.items()} for l, t in self.txt.items()}
        self._splits()
        self._images: Dict[str, ImageStore] = {}

    def _splits(self) -> None:
        cfg, hub = self.cfg, self.ref[self.hub_lang]
        tr = {it["sid"] for (l, s), st in self.stores.items() if s == "train" for it in st.items}
        held = {it["sid"] for (l, s), st in self.stores.items() if s != "train" for it in st.items}
        leak = tr & held
        if leak:                                             # never expected with the official splits; enforced anyway
            LOG.info(f"[data] {len(leak)} sentences occur in training and in a held-out split: removed from training")
        cal = {s for s in tr if (stable_hash("cal" + s) % 1000) < 1000 * cfg.calib_frac}
        rec = lambda l, s, ok: [{"lang": l, "split": s, "i": i, "sid": it["sid"], "n": it["n"], "text": it["text"]}
                                for i, it in enumerate(self.stores[l, s].items) if ok(it["sid"])]
        self.train = [r for l in cfg.anchors for r in rec(l, "train", lambda x: x in hub and x not in leak and x not in cal)]
        self.calib = [r for l in cfg.anchors for r in rec(l, "train", lambda x: x in hub and x in cal and x not in leak)]
        self.unlab = {l: rec(l, "train", lambda x: x not in leak and x not in cal) for l in cfg.labelfree}
        for rs in self.unlab.values():
            for r in rs:
                r["hidden_text"] = r.pop("text")            # only ever read by the gate analysis, never by training
        self.valid = {l: rec(l, "dev", lambda x: x in hub) for l in cfg.anchors + cfg.labelfree}
        self.test = {l: rec(l, "test", lambda x: x in hub) for l in cfg.low}

    def describe(self) -> Dict:
        h = lambda rs: round(sum(r["n"] for r in rs) / 50 / 3600, 2)
        rows = {}
        for l in self.cfg.low:
            role = "anchor" if l in self.cfg.anchors else "label-free" if l in self.cfg.labelfree else "dark"
            tr = [r for r in self.train if r["lang"] == l] if role == "anchor" else self.unlab.get(l, [])
            rows[l] = {"role": role, "train_utts": len(tr), "train_h": h(tr), "valid_utts": len(self.valid.get(l, [])), "test_utts": len(self.test[l]), "test_h": h(self.test[l])}
        return {"languages": rows, "calibration_utts": len(self.calib), "images_train": len(self.images("train").items), "images_test": len(self.images("test").items)}

    def images(self, split: str) -> ImageStore:
        if split not in self._images:
            self._images[split] = ImageStore(self.img[split])
        return self._images[split]

    # ---- tensors
    def feats(self, recs: Sequence[Dict], aug: Optional[np.random.Generator] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        xs = [self.stores[r["lang"], r["split"]].frames(r["i"]) for r in recs]
        if aug is not None:
            xs = [self._specaugment(x, aug) for x in xs]
        T = max(len(x) for x in xs)
        T += T % 2
        X, M = np.zeros((len(xs), T, xs[0].shape[1]), np.float32), np.zeros((len(xs), T), np.int64)
        for k, x in enumerate(xs):
            X[k, :len(x)], M[k, :len(x)] = x, 1
        return torch.from_numpy(X), torch.from_numpy(M)

    def _specaugment(self, x: np.ndarray, rng) -> np.ndarray:
        x = x.copy()
        half = x.shape[1] // 2
        for _ in range(2):
            w = int(rng.integers(0, max(2, half // 6)))
            f = int(rng.integers(0, half - w))
            if self.real:
                x[:, f:f + w] = 0.0; x[:, half + f:half + f + w] = 0.0      # both stacked frames
            else:
                x[:, f:f + w] = 0.0
        for _ in range(2):
            w = int(rng.integers(0, max(2, int(0.06 * len(x)))))
            t = int(rng.integers(0, max(1, len(x) - w)))
            x[t:t + w] = 0.0
        return x


class SpeechSampler:
    """Batch for (stage, step, gpu) as a pure function of the seed: nothing to restore when training resumes.  Languages are
    drawn uniformly, lengths come from the same quantile of every language, so batches are balanced and barely padded."""

    def __init__(self, recs: Sequence[Dict], cfg: Config, tag: str):
        self.cfg, self.tag = cfg, tag
        by = defaultdict(list)
        for r in recs:
            by[r["lang"]].append(r)
        self.by = {l: sorted(rs, key=lambda r: r["n"]) for l, rs in sorted(by.items())}

    def __call__(self, step: int, gpu: int, share: float = 1.0) -> List[Dict]:
        rng = np.random.default_rng(stable_hash(f"{self.cfg.seed}|{self.tag}|{step}|{gpu}") % (2 ** 32))
        q, langs = rng.uniform(), list(self.by)
        longest = max(rs[min(len(rs) - 1, int(min(1.0, q + 0.03) * len(rs)))]["n"] for rs in self.by.values())
        B = max(2, int(round(share * min(self.cfg.max_bs, max(2, self.cfg.max_frames // longest)))))
        out = []
        order = [langs[k] for k in rng.permutation(len(langs))]
        for b in range(B):
            rs = self.by[order[b % len(order)]]
            p = np.clip(q + rng.uniform(-0.03, 0.03), 0, 0.99999)
            out.append(rs[int(p * len(rs))])
        return out


class Prefetcher:
    """Builds the next batches in background threads (numpy and memory maps release the GIL most of the time)."""

    def __init__(self, fn: Callable[[int], Any], start: int, stop: int, depth: int = 4):
        from concurrent.futures import ThreadPoolExecutor
        self.fn, self.next, self.stop_at = fn, start, stop
        self.ex, self.q, self.depth = ThreadPoolExecutor(2), [], depth

    def get(self) -> Any:
        while len(self.q) < self.depth and self.next < self.stop_at:
            self.q.append(self.ex.submit(self.fn, self.next)); self.next += 1
        return self.q.pop(0).result()

    def close(self) -> None:
        for f in self.q:
            f.cancel()
        self.ex.shutdown(wait=True)
