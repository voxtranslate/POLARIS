# ======================================================================================================================
# 15. TRAINER: stages A -> B -> C (rounds) -> V, resumable at any step
# ======================================================================================================================
def make_batch(M: Polaris, data: Data, recs: List[Dict], step: int, seed_tag: str, augment: bool) -> Dict:
    """Host-side batch for loss_hub / loss_bridge (runs in a background thread)."""
    cfg = M.cfg
    seed = stable_hash(f"{cfg.seed}|{seed_tag}|{step}") % (2 ** 31)
    rng = np.random.default_rng(seed)
    x, m = data.feats(recs, rng if augment else None)
    tl, ty, ul, uy, sy, w, asr, gold, mt, hub = [], [], [], [], [], [], [], [], [], []
    for i, r in enumerate(recs):
        pseudo = "ty" in r
        bank = r["ty"] if pseudo else {l: data.ref[l][r["sid"]] for l in M.texts if r["sid"] in data.ref[l]}
        tg = [l for l in cfg.train_targets if l in bank] or [M.hub_lang]
        t = M.hub_lang if (len(tg) == 1 or rng.uniform() < 0.65) else tg[1 + int(rng.integers(len(tg) - 1))]
        other = [l for l in bank if l != t] or [t]
        u = other[int(rng.integers(len(other)))]
        hub.append(bank.get(M.hub_lang, ""))
        tl.append(t); ty.append(bank[t]); ul.append(u); uy.append(bank[u])
        sy.append("" if pseudo else r["text"]); w.append(r.get("w", 1.0))
        if not pseudo:
            gold.append(i)
            if data.real and LANGS[r["lang"]].spine_text:
                if cfg.w_asr and rng.uniform() < 0.5:
                    asr.append(i)
                if cfg.w_mt and len(mt) < 6:
                    mt.append((r["text"], r["lang"], bank[t], t, r["lang"]) if rng.uniform() < 0.5 else (bank[t], t, r["text"], r["lang"], r["lang"]))
    return {"x": x, "m": m, "lang": [r["lang"] for r in recs], "tl": tl, "ty": ty, "ul": ul, "uy": uy, "sy": sy, "w": torch.tensor(w, dtype=torch.float32),
            "hub": hub, "words": [r.get("words") or "." for r in recs], "asr": asr, "mt": mt, "gold": gold, "step": step, "rng": rng, "gen": torch.Generator().manual_seed(seed)}


def image_batch(M: Polaris, data: Data, step: int, gpu: int, n_train: int) -> Dict:
    cfg, st = M.cfg, data.images("train")
    rng = np.random.default_rng(stable_hash(f"{cfg.seed}|V|{step}|{gpu}") % (2 ** 31))
    ix = rng.integers(0, n_train, cfg.v_bs)
    tl, ty = [], []
    for i in ix:
        caps = st.items[int(i)]["caps"]
        have = [l for l in cfg.caption_langs if caps.get(l)]
        l = have[int(rng.integers(len(have)))]
        tl.append(l); ty.append(caps[l][int(rng.integers(len(caps[l])))])
    return {"v": st.batch([int(i) for i in ix]), "tl": tl, "ty": ty}


class Trainer:
    def __init__(self, fleet: Fleet, data: Data, run_dir: str, eval_cap: int = 0, quiet: bool = False):
        self.fleet, self.data, self.cfg, self.dir = fleet, data, fleet.cfg, run_dir
        self.ckpt_dir = os.path.join(run_dir, "checkpoints")
        os.makedirs(self.ckpt_dir, exist_ok=True)
        cfg, P = self.cfg, fleet.params[0]
        dev = fleet.devices[0]
        self.train_keys = [k for k, p in P.items() if p.requires_grad]
        def group(f, lr, wd):
            return {"params": [P[k] for k in self.train_keys if f(k)], "lr": lr, "base": lr, "weight_decay": wd}
        is_chart = lambda k: k == "chart.E" or k.endswith(".H")
        self.groups = [group(lambda k: k.startswith("lora.") and not is_chart(k), cfg.lr, cfg.weight_decay), group(is_chart, cfg.lr_chart, 0.0),
                       group(lambda k: not k.startswith(("lora.", "compass.")) and not is_chart(k), cfg.lr_hub, cfg.weight_decay),
                       group(lambda k: k.startswith("compass.") and k != "compass.w", cfg.lr_compass, cfg.weight_decay), group(lambda k: k == "compass.w", 5 * cfg.lr_compass, 0.0)]
        self.opt = torch.optim.AdamW([g for g in self.groups if g["params"]], betas=(0.9, 0.98), eps=1e-6)
        self.fp16 = compute_dtype(dev) == torch.float16
        self.scaler = torch.amp.GradScaler(dev.type, init_scale=2.0 ** 13, growth_interval=500, enabled=self.fp16)
        self.scaler.scale(torch.zeros(1, device=dev))              # creates the scale on the GPU; the losses are multiplied by hand in _step
        self.ema = {k: P[k].detach().clone() for k in P}
        self.hist: Dict[str, List[Dict]] = {"train": [], "valid": [], "gates": []}
        self.step, self.stage, self.k, self.best = 0, "", 0, {}
        self.share, self.quiet = 1.0, quiet
        self.done: List[str] = []

    # ---- checkpoints: the trainable part only; at most cfg.keep_last (2) step files exist at any time
    def step_files(self) -> List[str]:
        return sorted(glob.glob(os.path.join(self.ckpt_dir, "step_*.pt")))

    def save_step(self) -> None:
        for old in self.step_files()[: max(0, len(self.step_files()) - (min(2, self.cfg.keep_last) - 1))]:
            os.remove(old)                                        # make room first: the disk quota counts both
        path = os.path.join(self.ckpt_dir, f"step_{self.step:07d}.pt")
        obj = {"params": {k: v.detach().cpu() for k, v in self.fleet.params[0].items()}, "ema": {k: v.cpu() for k, v in self.ema.items()},
               "opt": self.opt.state_dict(), "scaler": self.scaler.state_dict(), "step": self.step, "stage": self.stage, "k": self.k, "best": self.best,
               "hist": self.hist, "done": self.done, "share": self.share}
        torch.save(obj, path + ".tmp")
        os.replace(path + ".tmp", path)
        if not self.quiet:
            LOG.info(f"[ckpt] {os.path.basename(path)} ({os.path.getsize(path) / 1e6:.0f} MB), kept {[os.path.basename(p) for p in self.step_files()]}")

    def save_weights(self, name: str, w: Dict[str, torch.Tensor]) -> None:
        path = os.path.join(self.ckpt_dir, name)
        torch.save({k: v.detach().cpu() for k, v in w.items()}, path + ".tmp")
        os.replace(path + ".tmp", path)

    def load_weights(self, name_or_path: str) -> None:
        path = name_or_path if os.path.isabs(name_or_path) else os.path.join(self.ckpt_dir, name_or_path)
        w = torch.load(path, map_location="cpu", weights_only=True)
        w.setdefault("compass.w", self.fleet.main.c_w.detach().cpu().clone())     # files written before the compass corrected entropy
        self.set_weights(w)
        self.ema = {k: v.detach().clone() for k, v in self.fleet.params[0].items()}

    @torch.no_grad()
    def set_weights(self, w: Dict[str, torch.Tensor]) -> None:
        for k, p in self.fleet.params[0].items():
            p.copy_(w[k].to(p.device))
        self.fleet.broadcast()

    @contextlib.contextmanager
    def averaged(self):
        """Evaluate the exponential moving average of the weights."""
        keep = {k: v.detach().clone() for k, v in self.fleet.params[0].items()}
        self.set_weights(self.ema)
        try:
            yield
        finally:
            self.set_weights(keep)

    def resume(self) -> bool:
        for path in reversed(self.step_files()):
            try:
                s = torch.load(path, map_location="cpu", weights_only=False)
            except Exception as e:                                # cut off while writing: use the one before
                LOG.info(f"[ckpt] {os.path.basename(path)} is unreadable ({type(e).__name__}), trying the previous one")
                continue
            old = "compass.w" not in s["params"]                  # written before the compass corrected entropy
            if old:
                w = self.fleet.main.c_w.detach().cpu()
                s["params"]["compass.w"], s["ema"]["compass.w"] = w.clone(), w.clone()
                new = self.opt.state_dict()["param_groups"]
                s["opt"]["param_groups"] += new[len(s["opt"]["param_groups"]):]
            self.set_weights(s["params"])
            self.ema = {k: v.to(self.fleet.devices[0]) for k, v in s["ema"].items()}
            self.opt.load_state_dict(s["opt"]); self.scaler.load_state_dict(s["scaler"])
            self.step, self.stage, self.k, self.best, self.hist, self.done, self.share = (s[k] for k in ("step", "stage", "k", "best", "hist", "done", "share"))
            LOG.info(f"[ckpt] resumed {os.path.basename(path)}: stage {self.stage}, step {self.k}")
            if old and "B-loaded" in self.done:                   # stages A and B are kept, everything that used the old compass is redone
                LOG.info("[ckpt] this run used the earlier compass: continuing from the end of stage B")
                self.load_weights("best_b.pt")
                self.opt.state.clear()
                self.done, self.stage, self.k = ["A", "B", "B-loaded"], "B", 0
                for f in glob.glob(os.path.join(self.dir, "pseudo_*.json")) + glob.glob(os.path.join(self.ckpt_dir, "before_c.*")) + glob.glob(os.path.join(self.ckpt_dir, "final.pt")):
                    os.remove(f)
                for d in ("eval", "ledger", "infer.done"):        # results of the earlier compass are set aside, not mixed in
                    p = os.path.join(self.dir, d)
                    if os.path.exists(p):
                        os.replace(p, p + f".earlier{int(time.time())}")
            return True
        return False

    # ---- one optimisation step over all GPUs
    def _step(self, batches: List[Dict], which: str, frac: float, warm: float) -> Dict[str, float]:
        for g in self.opt.param_groups:
            g["lr"] = g["base"] * (self.cfg.c_lr if self.stage.startswith("C") else 1.0) * warm * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
        scale = self.scaler.get_scale() if self.fp16 else 1.0

        def work(M: Polaris, i: int) -> Dict[str, float]:
            b = batches[i]
            for k in ("x", "m", "v", "w"):
                if k in b:
                    b[k] = b[k].to(M.device, non_blocking=True)
            M.set_train(True)
            loss, logs = getattr(M, "loss_" + which)(b)
            (loss * scale / len(batches)).backward()
            return {k: float(v.detach()) for k, v in logs.items()}

        self.opt.zero_grad(set_to_none=True)
        for p in self.fleet.params[1:]:
            for v in p.values():
                v.grad = None
        logs = self.fleet.run(work)
        P0 = self.fleet.params[0]
        with torch.no_grad():
            for p in self.fleet.params[1:]:
                for k in self.train_keys:
                    if p[k].grad is not None:
                        g = p[k].grad.to(P0[k].device)
                        P0[k].grad = g if P0[k].grad is None else P0[k].grad.add_(g)
        self.scaler.unscale_(self.opt)
        have = [P0[k] for k in self.train_keys if P0[k].grad is not None]
        gn = float(nn.utils.clip_grad_norm_(have, self.cfg.clip))
        if math.isfinite(gn) or self.fp16:                        # with a scaler, bad steps are skipped and the scale is lowered
            self.scaler.step(self.opt)
        self.scaler.update()
        self.fleet.main.step_teacher()
        self.fleet.broadcast()
        with torch.no_grad():
            d = min(self.cfg.ema_eval, (1 + self.k) / (10 + self.k))
            for k, v in P0.items():
                self.ema[k].lerp_(v.detach(), 1 - d) if v.requires_grad else self.ema[k].copy_(v)
        out = {k: float(np.mean([l[k] for l in logs if k in l])) for k in {k for l in logs for k in l}}
        out["gnorm"] = gn
        return out

    def run_stage(self, name: str, steps: int, which: str, build: Callable[[int, int], Dict], on_eval: Optional[Callable[[int], None]] = None) -> None:
        """Steps self.k .. steps of one stage.  ``build(step, gpu)`` makes a batch; both are deterministic."""
        if name in self.done:
            return
        if self.stage != name:
            self.stage, self.k = name, 0
        cfg, n = self.cfg, len(self.fleet.models)
        seed_all(cfg.seed + stable_hash(name) % 10 ** 6 + self.k)  # dropout does not depend on what ran before this stage
        pre = Prefetcher(lambda s: [build(s, g) for g in range(n)], self.k, steps)
        bar = tqdm(total=steps, initial=self.k, desc=f"stage {name}", mininterval=2.0, leave=not self.quiet, disable=self.quiet)
        avg: Dict[str, float] = {}
        cnt: Counter = Counter()
        t0, k0 = time.time(), self.k
        try:
            while self.k < steps:
                b = pre.get()
                for attempt in range(4):
                    try:
                        logs = self._step(b, which, self.k / steps, min(1.0, (self.k + 1) / max(1, min(cfg.warmup, steps // 5))))
                        break
                    except torch.OutOfMemoryError:
                        release_memory()
                        if not cfg.grad_ckpt:
                            for M in self.fleet.models:
                                M.cfg = cfg = cfg.replace(grad_ckpt=True)
                            LOG.info("[train] GPU memory is short: gradient checkpointing switched on")
                        else:
                            self.share *= 0.7
                            b = [build(self.k, g) for g in range(n)]
                            LOG.info(f"[train] GPU memory is short: batches scaled to {self.share:.2f}")
                else:
                    raise RuntimeError("the batch does not fit on the GPU; lower max_frames")
                self.k += 1
                self.step += 1
                for k, v in logs.items():
                    if math.isfinite(v):
                        avg[k] = avg.get(k, 0.0) + v
                        cnt[k] += 1
                bar.update(1)
                if self.k % 5 == 0:
                    bar.set_postfix({k: f"{v:.3f}" for k, v in logs.items() if k != "gnorm"})
                every = max(10, steps // 40)
                if self.k % every == 0 or self.k == steps:
                    rec = {k: avg[k] / cnt[k] for k in avg}
                    self.hist["train"].append({"stage": name, "k": self.k, "step": self.step, **rec})
                    avg, cnt = {}, Counter()
                    if not self.quiet and self.k % (4 * every) == 0:
                        LOG.info(f"[train] {name} {self.k}/{steps} | " + " ".join(f"{k} {v:.3f}" for k, v in rec.items()) + f" | {(self.k - k0) / (time.time() - t0):.2f} it/s")
                if on_eval and (self.k % cfg.eval_every == 0 or self.k == steps):
                    on_eval(self.k)
                if self.k % cfg.save_every == 0 and self.k < steps:
                    self.save_step()
                if time_left() < 240:
                    self.save_step()
                    raise OutOfTime(f"stage {name}, step {self.k}/{steps}")
        finally:
            bar.close()
            pre.close()
        self.done.append(name)
        self.save_step()

    # ---- validation on labelled languages only; label-free languages never influence a decision through their references
    def validate(self, tag: str) -> Dict:
        cfg, M = self.cfg, self.fleet.main
        recs = [r for l in cfg.anchors for r in self.data.valid[l][: cfg.valid_per_lang]]
        with self.averaged():
            h = translate(self.fleet, self.data, recs, M.hub_lang, {l: M.E[M.lix[l]] for l in cfg.anchors} if cfg.adapter != "none" else None, beams=1)
            ref = [self.data.ref[M.hub_lang][r["sid"]] for r in recs]
            loss = valid_loss(self.fleet, self.data, recs)
            rank = hub_rank(self.fleet, self.data, recs)
        out = {"stage": tag, "step": self.step, "k": self.k, "loss": loss, "bleu": bleu(h, ref), "chrf": chrf(h, ref), "chrf_chance": chance_level(chrf, h, ref), "eff_rank": rank}
        self.hist["valid"].append(out)
        if not self.quiet:
            LOG.info(f"[valid] {tag} {self.k}: loss {loss:.3f} | BLEU {out['bleu']:.1f} chrF++ {out['chrf']:.1f} (chance {out['chrf_chance']:.1f}) | hub effective rank {rank:.0f}")
            for i in np.random.default_rng(self.step).permutation(len(recs))[:2]:
                LOG.info(f"[sample] {recs[i]['lang']} | {h[i][:110]} || {ref[i][:110]}")
        return out

    def exit_gate(self, name: str, ok: bool, detail: str) -> None:
        self.hist["gates"].append({"gate": name, "passed": bool(ok), "detail": detail})
        LOG.info(f"[exit gate] {name}: {'passed' if ok else 'NOT passed'} ({detail})")

    # ------------------------------------------------------------------------------------------------ the whole schedule
    def fit(self, vision: bool = True, start_from: str = "") -> None:
        cfg, data, M = self.cfg, self.data, self.fleet.main
        gold = SpeechSampler(data.train, cfg, "gold")
        if not self.resume() and start_from:                      # ablations of stage C only: share stages A, B and K
            self.load_weights(start_from)
            self.best = load_json(start_from[:-3] + ".json")      # the guard after stage C compares with the same score as in the full variant
            self.done = ["A", "B", "B-loaded"] + (["K"] if cfg.k_steps and cfg.compass == Config.compass else [])
            self.keep_before_c()
        gb = lambda tag, aug: lambda s, g: make_batch(M, data, gold(s + 7 * stable_hash(tag) % 10 ** 6, g, self.share), s, f"{tag}{g}", aug)

        # A. the hub learns to read the frozen spine
        if cfg.w_jepa and "A" not in self.done:
            self.run_stage("A", cfg.a_steps, "hub", gb("A", False))
            r = hub_rank(self.fleet, data, [x for l in cfg.anchors for x in data.valid[l][: cfg.valid_per_lang]])
            if not self.quiet:
                self.exit_gate("A: hub does not collapse", r > 0.2 * min(cfg.hub_dim, 64), f"effective rank {r:.0f} of {cfg.hub_dim}")

        # B. supervised bridge
        def on_eval(tag):
            def f(k):
                v = self.validate(tag)
                if v["chrf"] > self.best.get("chrf", -1.0):
                    self.best = {"chrf": v["chrf"], "bleu": v["bleu"], "loss": v["loss"], "step": self.step}
                    self.save_weights("best_b.pt", self.ema)
            return f

        if "B" not in self.done:
            self.run_stage("B", cfg.b_steps, "bridge", gb("B", True), on_eval("B"))
            self.load_weights("best_b.pt")
            self.opt.state.clear()
            self.done.append("B-loaded")
            self.save_step()
        # K. the compass, on frozen weights
        self.stage_k("K", cfg.k_steps)
        if not self.stage.startswith("C") and not any(d.startswith("C") for d in self.done) and not os.path.exists(os.path.join(self.ckpt_dir, "before_c.pt")):
            self.keep_before_c()
        if not self.stage.startswith("C") and not any(d.startswith("C") for d in self.done):
            self.set_weights(self.ema)                            # stage C starts from the averaged weights, exactly as its ablations do
        # C. label-free rounds
        n_c = cfg.c_rounds if cfg.labelfree and cfg.adapter != "none" else 0
        for r in range(n_c):
            name, pl = f"C{r + 1}", os.path.join(self.dir, f"pseudo_{r + 1}.json")
            if name in self.done:
                continue
            if not os.path.exists(pl):
                need_time(900 if data.real else 0, name)
                self.locate_all(r)
                with self.averaged():
                    coords = {l: self.fixes[l]["e"] for l in self.fixes}
                    recs, rep = pseudo_label(self.fleet, data, coords, cfg.gate)
                save_json({"recs": recs, "report": rep, "coords": {l: c.cpu().tolist() for l, c in coords.items()}}, pl)
            pack = load_json(pl)
            if self.stage != name:                                # move the label-free languages to where the compass put them
                with torch.no_grad():
                    for l in cfg.labelfree:
                        M.E[M.lix[l]] = torch.tensor(pack["coords"][l], device=M.device)
                self.fleet.broadcast()
                self.ema["chart.E"].copy_(M.E.detach())
            pseudo = SpeechSampler(pack["recs"], cfg, f"pseudo{r}")

            def mixed(s, g, tag=name, ps=pseudo):
                share = cfg.pseudo_share if ps.by else 0.0        # nothing usable was admitted: keep training on gold
                rs = gold(s + 7 * stable_hash(tag) % 10 ** 6, g, (1 - share) * self.share) + (ps(s, g, share * self.share) if share else [])
                return make_batch(M, data, rs, s, f"{tag}{g}", True)

            self.run_stage(name, cfg.c_steps, "bridge", mixed, lambda k, tag=name: self.validate(tag))
            self.set_weights(self.ema)
            self.opt.state.clear()
            self.stage_k(f"K{r + 1}", cfg.k_steps // 2, fresh=False)      # the adapters moved a little: so does the compass
        if n_c and "C-guard" not in self.done:                    # self-training must not cost the labelled languages anything
            v = [x for x in self.hist["valid"] if "chrf" in x][-1]
            ok = v["chrf"] >= self.best.get("chrf", 0) - 1.0
            if not self.quiet:
                self.exit_gate("C: labelled languages keep their quality", ok, f"valid chrF++ {v['chrf']:.1f} vs {self.best.get('chrf', 0):.1f} after B")
            if not ok:
                E = self.ema["chart.E"].clone()
                back = "before_c.pt" if os.path.exists(os.path.join(self.ckpt_dir, "before_c.pt")) else "best_b.pt"
                self.load_weights(back)                           # the adapters of stage B together with the compass trained on them
                with torch.no_grad():
                    M.E.copy_(E)
                self.fleet.broadcast()
                self.ema["chart.E"].copy_(E)
            else:
                self.set_weights(self.ema)
            self.done.append("C-guard")
            self.save_step()
        # V. images: only the bridge is trained, so nothing learned before can change
        if vision and cfg.v_steps and "V" not in self.done:
            nt = max(1, len(data.images("train").items) - min(500, len(data.images("train").items) // 10))
            frozen = [k for k in self.train_keys if not k.startswith("vis.")]
            for m in self.fleet.models:
                for k in frozen:
                    m.trainables()[k].requires_grad_(False)
            try:
                self.run_stage("V", cfg.v_steps, "vision", lambda s, g: image_batch(M, data, s, g, nt),
                               lambda k: self.validate_images(nt))
            finally:
                for m in self.fleet.models:
                    for k in frozen:
                        m.trainables()[k].requires_grad_(True)
        self.set_weights(self.ema)
        self.save_weights("final.pt", self.ema)

    def stage_k(self, name: str, steps: int, fresh: bool = True) -> None:
        cfg, data, M = self.cfg, self.data, self.fleet.main
        if name in self.done:
            return
        steps = steps if cfg.adapter == "chart" and cfg.w_jepa else 0
        if fresh and self.stage != name:
            for m in self.fleet.models:
                m.reset_compass()
            for k, v in self.fleet.params[0].items():
                if k.startswith("compass."):
                    self.ema[k].copy_(v.detach())
        if steps:
            gold = SpeechSampler(self.compass_pool(name), cfg, "gold" + name)
            self.run_stage(name, steps, "compass", lambda s, g: make_batch(M, data, gold(s, g, 0.7 * self.share), s, f"{name}{g}", False))
            tail = [h for h in self.hist["train"] if h["stage"] == name][-8:]
            acc = float(np.mean([h["order_acc"] for h in tail]))
            if not self.quiet:
                self.exit_gate(f"{name}: the energy orders chart positions like the translation loss", acc > 0.65, f"{100 * acc:.0f}% of pairs, 50% by chance")
            self.opt.state.clear()
        else:
            self.done.append(name)

    def compass_pool(self, name: str) -> List[Dict]:
        """Labelled utterances for stage K, with the text the model writes for them at the centre of the chart, as for a new language."""
        cfg, M = self.cfg, self.fleet.main
        by = defaultdict(list)
        for r in self.data.train:
            by[r["lang"]].append(r)
        rng = np.random.default_rng(stable_hash(f"{cfg.seed}|{name}") % (2 ** 32))
        recs = [by[l][i] for l in cfg.anchors for i in sorted(rng.permutation(len(by[l]))[: math.ceil(cfg.k_pool / len(cfg.anchors))])]
        if cfg.compass != "corrected":
            return recs
        with self.averaged():
            center = M.E[: len(cfg.anchors)].detach().mean(0)
            words = translate(self.fleet, self.data, recs, M.hub_lang, {l: center for l in cfg.anchors}, 1)
        return [{**r, "words": h} for r, h in zip(recs, words)]

    def keep_before_c(self) -> None:
        """Weights after stage K and before any label-free round: where the guard returns to and where the ablations of stage C start."""
        save_json(self.best, os.path.join(self.ckpt_dir, "before_c.json"))
        self.save_weights("before_c.pt", self.ema)

    def validate_images(self, first: int) -> None:
        M, st = self.fleet.main, self.data.images("train")
        ix = list(range(first, min(first + 192, len(st.items))))
        with self.averaged():
            h = caption(self.fleet, st, ix, M.hub_lang, 1)
        refs = [st.items[i]["caps"][M.hub_lang] for i in ix]
        c = cider_d([caption_tokens(x) for x in h], [[caption_tokens(r) for r in rs] for rs in refs])
        ch = cider_d([caption_tokens(x) for x in h], [[caption_tokens(r) for r in rs] for rs in refs[1:] + refs[:1]])
        self.hist["valid"].append({"stage": "V", "step": self.step, "k": self.k, "cider": c, "cider_chance": ch})
        if not self.quiet:
            LOG.info(f"[valid] V {self.k}: CIDEr {c:.3f} (chance {ch:.3f})")
            LOG.info(f"[sample] photo | {h[0][:100]} || {refs[0][0][:100]}")

    def locate_all(self, rnd: int = 0) -> None:
        """Compass fixes of the label-free languages, and rehearsals on the labelled ones (each treated as if it were new)."""
        cfg, t0 = self.cfg, time.time()
        jobs = [(l, self.data.unlab[l], "") for l in cfg.labelfree if self.data.unlab[l]]
        jobs += [(a, [r for r in self.data.train if r["lang"] == a], a) for a in cfg.anchors]
        with self.averaged():
            res = self.fleet.map(jobs, lambda M, j: locate(M, self.data, j[1], cfg.locate, cfg.seed + rnd, exclude=j[2]), "compass fixes" if not self.quiet else "")
        dev = self.fleet.devices[0]
        self.fixes = {j[0]: {**r, "e": r["e"].to(dev)} for j, r in zip(jobs, res)}
        if not self.quiet:
            LOG.info(f"[compass] {len(jobs)} languages located from raw audio in {time.time() - t0:.0f}s: "
                     + ", ".join(f"{l} {r.get('start', float('nan')):.3f}->{r.get('end', float('nan')):.3f}" for l, r in self.fixes.items() if l in cfg.labelfree))


# ---------------------------------------------------------------------------------------------------- decoding helpers
def translate(fleet: Fleet, data: Data, recs: Sequence[Dict], tl: str, coords: Optional[Dict[str, torch.Tensor]], beams: int, desc: str = "") -> List[str]:
    """Speech -> text in tl.  coords: chart position per language, None = the frozen spine."""
    parts = by_length(recs, fleet.cfg.eval_bs, longest_first=True)

    def fn(M: Polaris, ix: List[int]) -> List[str]:
        M.set_train(False)
        rs = [recs[i] for i in ix]
        e = None if coords is None else torch.stack([coords[r["lang"]].to(M.device) for r in rs])
        half = [slice(0, len(rs))]
        while True:
            try:
                out = []
                for s in half:
                    mem, mm = M.memory(*data.feats(rs[s]), None if e is None else e[s])
                    out += M.write(mem, mm, tl, beams)
                return out
            except torch.OutOfMemoryError:
                release_memory()
                step = max(1, (half[0].stop - half[0].start) // 2)
                if half[0].stop - half[0].start == 1:
                    raise
                half = [slice(a, min(a + step, len(rs))) for a in range(0, len(rs), step)]

    res = fleet.map(parts, fn, desc)
    out = [""] * len(recs)
    for ix, hs in zip(parts, res):
        for i, h in zip(ix, hs):
            out[i] = h
    return out


def translate_text(fleet: Fleet, texts: Sequence[str], sl: str, tl: str, e: Optional[torch.Tensor], beams: int, desc: str = "") -> List[str]:
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    parts = [order[i:i + 24] for i in range(0, len(order), 24)]

    def fn(M: Polaris, ix: List[int]) -> List[str]:
        M.set_train(False)
        with torch.no_grad(), M.amp():
            mem, mm = M.read_text([texts[i] for i in ix], [sl] * len(ix), None if e is None else e.to(M.device)[None].expand(len(ix), -1))
        return M.write(mem, mm, tl, beams)

    out = [""] * len(texts)
    for ix, hs in zip(parts, fleet.map(parts, fn, desc)):
        for i, h in zip(ix, hs):
            out[i] = h
    return out


def caption(fleet: Fleet, store: ImageStore, ix: Sequence[int], tl: str, beams: int, desc: str = "") -> List[str]:
    parts = [list(ix[i:i + 48]) for i in range(0, len(ix), 48)]

    @torch.no_grad()
    def fn(M: Polaris, p: List[int]) -> List[str]:
        M.set_train(False)
        M.ctx.e = None
        mem, mm = M.vis(store.batch(p).to(M.device))
        return M.write(mem.to(M.amp_dtype), mm, tl, beams)

    return [h for hs in fleet.map(parts, fn, desc) for h in hs]


def valid_loss(fleet: Fleet, data: Data, recs: Sequence[Dict]) -> float:
    rs = sorted(recs, key=lambda r: r["n"])
    parts = [rs[i:i + 16] for i in range(0, len(rs), 16)]

    @torch.no_grad()
    def fn(M: Polaris, p: List[Dict]) -> Tuple[float, int]:
        M.set_train(False)
        mem, mm = M.memory(*data.feats(p), M.coords([r["lang"] for r in p]) if M.cfg.adapter != "none" else None)
        with M.amp():
            l = M.nll(mem, mm, [data.ref[M.hub_lang][r["sid"]] for r in p], [M.hub_lang] * len(p))
        return float(l.sum()), len(p)

    r = fleet.map(parts, fn)
    return sum(a for a, _ in r) / max(1, sum(b for _, b in r))


def hub_rank(fleet: Fleet, data: Data, recs: Sequence[Dict]) -> float:
    rs = sorted(recs, key=lambda r: r["n"])
    parts = [rs[i:i + 16] for i in range(0, len(rs), 16)]

    @torch.no_grad()
    def fn(M: Polaris, p: List[Dict]) -> torch.Tensor:
        M.set_train(False)
        x, m = data.feats(p)
        with M.amp():
            mem, mm = M.hear_up(M.hear_low(x.to(M.device), m.to(M.device)), m.to(M.device), M.coords([r["lang"] for r in p]) if M.cfg.adapter != "none" else None)
        return M.pool(mem, mm).flatten(0, 1).cpu()

    return effective_rank(torch.cat(fleet.map(parts, fn)))
