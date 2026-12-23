# ======================================================================================================================
# 08. SKY CHART: adapters that are linear in a language's coordinates
#     dW(e) = B diag(H e) A.  The origin e = 0 is the untouched spine; e -> t e walks from the spine to the language.
# ======================================================================================================================
INIT_STD = 0.02                                         # BERT, GPT-2 and ViT: tokens and position embeddings ~ N(0, 0.02^2)


def small_normal(*shape, depth: int = 0, zero: bool = False, dev=None) -> torch.Tensor:
    """N(0, 0.02^2); layers that write into a residual stream of ``depth`` layers use 0.02 / sqrt(2 depth), as in GPT-2.
    The model starts next to the spine because these weights are small, not because they are zero: with B = 0 the gradients of
    A, H and E would all be zero at the first step."""
    if zero:
        return torch.zeros(*shape, device=dev)
    return torch.randn(*shape, device=dev) * (INIT_STD / math.sqrt(2 * depth) if depth else INIT_STD)


class Ctx:
    """What the adapters of one model replica need to know about the current batch."""

    def __init__(self):
        self.e: Optional[torch.Tensor] = None          # (batch, chart_dim); None = frozen spine
        self.s: Optional[torch.Tensor] = None          # (units,) multiplies each layer's adapter output (ledger, knock-outs)

    def frozen_in(self, f: Callable) -> Callable:
        """f, always run with the position of this moment: gradient checkpointing runs a layer again during the backward pass, when
        the training step has moved on to other positions."""
        e, s = self.e, self.s

        def g(*a):
            now = self.e, self.s
            self.e, self.s = e, s
            try:
                return f(*a)
            finally:
                self.e, self.s = now
        return g


class ChartLoRA(nn.Module):
    def __init__(self, base: nn.Linear, ctx: Ctx, unit: int, cfg: Config, dim: int, depth: int = 1):
        super().__init__()
        self.base, self.ctx, self.unit = base, ctx, unit
        r, dev = cfg.rank, base.weight.device
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=dev))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))          # the usual choice for LoRA's A and for nn.Linear
        self.B = nn.Parameter(small_normal(base.out_features, r, depth=depth, zero=cfg.init == "zero", dev=dev))
        H = torch.zeros(r, dim, device=dev)
        if cfg.adapter == "chart":                      # axis 0 is what all languages share, the others start small
            H = torch.randn(r, dim, device=dev) * 0.3
            H[:, 0] = 1.0
        elif cfg.adapter == "separate":                 # one block of ranks per labelled language
            for k in range(r):
                H[k, k % dim] = 1.0
        else:                                           # plain LoRA shared by all languages
            H[:, 0] = 1.0
        self.H = nn.Parameter(H, requires_grad=cfg.adapter == "chart")
        self.scale, self.drop = cfg.lora_scale, cfg.lora_dropout

    @property
    def weight(self) -> torch.Tensor:                   # some transformers layers look at the type of the wrapped weight
        return self.base.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, e = self.base(x), self.ctx.e
        if e is None:
            return y
        g = e.to(self.H.dtype) @ self.H.t()             # (batch, r)
        if len(g) != len(x):                            # beam search repeats every item `beams` times
            g = g.repeat_interleave(len(x) // len(g), 0)
        u = F.dropout(x, self.drop, self.training) if self.drop and self.training else x
        u = F.linear(u.to(self.A.dtype) if not torch.is_autocast_enabled(x.device.type) else u, self.A)
        u = u * g.view(len(g), *([1] * (u.dim() - 2)), -1).to(u.dtype)
        d = F.linear(u, self.B) * self.scale
        if self.ctx.s is not None:
            d = d * self.ctx.s[self.unit].to(d.dtype)
        return y + d.to(y.dtype)


# ======================================================================================================================
# 09. THE SPINE: SeamlessM4T v2 (frozen), taken apart so that any modality can write the decoder's memory
# ======================================================================================================================
class Spine(nn.Module):
    def __init__(self, cfg: Config, device: torch.device, state: Optional[Dict] = None):
        super().__init__()
        from transformers import SeamlessM4Tv2Config, SeamlessM4Tv2ForSpeechToText, SeamlessM4Tv2ForTextToText, logging as hf_logging
        hf_logging.set_verbosity_error()                          # the checkpoint also holds the voice decoder, which is not loaded
        dt = compute_dtype(device)
        if cfg.world == "real":
            t2t = SeamlessM4Tv2ForTextToText.from_pretrained(cfg.spine, torch_dtype=dt)
            s2t = SeamlessM4Tv2ForSpeechToText.from_pretrained(cfg.spine, torch_dtype=dt)
            speech = s2t.speech_encoder
            del s2t
        else:
            d = cfg.syn_dim
            c = SeamlessM4Tv2Config(vocab_size=4 + len(cfg.low) + 3 + 3 * SynthWorld.N_CONCEPT, hidden_size=d, encoder_layers=2, encoder_ffn_dim=2 * d,
                                    encoder_attention_heads=4, decoder_layers=3, decoder_ffn_dim=2 * d, decoder_attention_heads=4, speech_encoder_layers=4,
                                    speech_encoder_attention_heads=4, speech_encoder_intermediate_size=2 * d, max_position_embeddings=256,
                                    left_max_position_embeddings=16, right_max_position_embeddings=8, conv_depthwise_kernel_size=7, dropout=0.0,
                                    attention_dropout=0.0, activation_dropout=0.0, speech_encoder_dropout=0.0, speech_encoder_layerdrop=0.0, adaptor_dropout=0.0,
                                    encoder_layerdrop=0.0, decoder_layerdrop=0.0, t2u_encoder_layers=1, t2u_decoder_layers=1, pad_token_id=0, bos_token_id=2,
                                    eos_token_id=3, decoder_start_token_id=3, scale_embedding=True)
            t2t, speech = SeamlessM4Tv2ForTextToText(c), SeamlessM4Tv2ForSpeechToText(c).speech_encoder
        self.t2t, self.speech, self.c = t2t, speech, t2t.config
        if state is not None:
            self.load_state_dict(state)
        self.requires_grad_(False)
        self.eval()
        self.to(device)
        self.dim = self.c.hidden_size

    # ---- speech: lower layers (frozen, run once) and upper layers (adapted, run as often as needed)
    def _attn_mask(self, m: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(m.shape, dtype=dtype, device=m.device).masked_fill(m == 0, torch.finfo(dtype).min)[:, None, None, :].expand(-1, 1, m.shape[1], -1)

    def _run(self, layers, h, m, ckpt: bool, tap: Optional[Callable] = None, first: int = 0):
        # conformer attention runs in the compute type of the model; the mask must fit that type
        a = self._attn_mask(m, self.speech.feature_projection.projection.weight.dtype)
        for k, layer in enumerate(layers):
            if ckpt and torch.is_grad_enabled():
                h = grad_checkpoint(self.ctx.frozen_in(lambda x, L=layer: L(x, attention_mask=a, conv_attention_mask=m)), h, use_reentrant=False)
            else:
                h = layer(h, attention_mask=a, conv_attention_mask=m)
            h = h[0] if isinstance(h, tuple) else h
            if tap is not None:
                tap(first + k, h)
        return h

    def lower(self, x: torch.Tensor, m: torch.Tensor, upto: int, tap: Optional[Callable] = None) -> torch.Tensor:
        with torch.no_grad():
            h = self.speech.feature_projection(x.to(self.speech.feature_projection.projection.weight.dtype))
            h = h.masked_fill(m[..., None] == 0, 0.0)
            return self._run(self.speech.encoder.layers[:upto], h, m, False, tap)

    def upper(self, h: torch.Tensor, m: torch.Tensor, start: int, ckpt: bool = False, tap: Optional[Callable] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        enc = self.speech
        h = enc.encoder.layer_norm(self._run(enc.encoder.layers[start:], h, m, ckpt, tap, start))
        h = h + 0.5 * enc.intermediate_ffn(h)
        h = enc.inner_layer_norm(enc.adapter(h, attention_mask=m))
        k, s = self.c.adaptor_kernel_size, self.c.adaptor_stride
        L = m.sum(1)
        for _ in range(self.c.num_adapter_layers):
            L = torch.div(L + 2 * (k // 2) - k, s, rounding_mode="floor") + 1
        mm = (torch.arange(h.shape[1], device=h.device)[None] < L[:, None]).long()
        return h, mm

    def read(self, ids: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return self.t2t.text_encoder(input_ids=ids, attention_mask=m).last_hidden_state

    def decode(self, dec_in: torch.Tensor, dec_m: torch.Tensor, mem: torch.Tensor, mm: torch.Tensor) -> torch.Tensor:
        return self.t2t.text_decoder(input_ids=dec_in, attention_mask=dec_m, encoder_hidden_states=mem, encoder_attention_mask=mm, use_cache=False).last_hidden_state

    @torch.no_grad()
    def generate(self, mem: torch.Tensor, mm: torch.Tensor, eos: int, pad: int, lang_id: int, beams: int, max_new: int, n_best: int = 1) -> torch.Tensor:
        from transformers import GenerationMixin
        from transformers.modeling_outputs import BaseModelOutput
        dec = torch.tensor([[eos, lang_id]] * len(mem), device=mem.device)
        # GenerationMixin's own method: the class's override only looks up language ids, which is done above
        return GenerationMixin.generate(self.t2t, encoder_outputs=BaseModelOutput(last_hidden_state=mem), attention_mask=mm, decoder_input_ids=dec, num_beams=beams,
                                        num_return_sequences=n_best, do_sample=False, max_new_tokens=max_new, eos_token_id=eos, pad_token_id=pad, decoder_start_token_id=eos)[:, 2:]


# ======================================================================================================================
# 10. THE JEPA HUB
# ======================================================================================================================
class Pooler(nn.Module):
    """Decoder memory of any modality -> K meaning tokens."""

    def __init__(self, d_in: int, d: int, K: int):
        super().__init__()
        self.q = nn.Parameter(small_normal(K, d))
        self.inp = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d))
        self.att = nn.MultiheadAttention(d, max(1, d // 64), batch_first=True)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.out = nn.Linear(d, d)

    def forward(self, mem: torch.Tensor, mm: torch.Tensor, weights: bool = False):
        k = self.inp(mem.float())
        q = self.q[None].expand(len(mem), -1, -1)
        a, w = self.att(self.n1(q), k, k, key_padding_mask=mm == 0, need_weights=weights)
        h = q + a
        h = self.out(h + self.ff(self.n2(h)))
        return (h, w) if weights else h


class Predictor(nn.Module):
    """g(h, condition): what the meaning tokens of another view of the same sentence will be."""

    def __init__(self, d: int, n_cond: int, layers: int = 2, zero: bool = False):
        super().__init__()
        self.cond = nn.Embedding(n_cond, d)
        nn.init.normal_(self.cond.weight, std=INIT_STD)
        self.pos = nn.Parameter(small_normal(1, 64, d, zero=zero))
        self.net = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, max(1, d // 64), 2 * d, 0.0, "gelu", batch_first=True, norm_first=True), layers)
        self.out = nn.Linear(d, d)

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.cond(cond)[:, None], h + self.pos[:, :h.shape[1]]], 1)
        return self.out(self.net(x)[:, 1:]) + h


class Feedback(nn.Module):
    """Lets the predicted meaning condition the decoder memory.  Its output is multiplied by a linear function of the position."""

    def __init__(self, d_mem: int, d: int, zero: bool = False):
        super().__init__()
        self.q, self.kv = nn.Linear(d_mem, d), nn.Linear(d, d)
        self.nq, self.nk = nn.LayerNorm(d_mem), nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, max(1, d // 64), batch_first=True)
        self.out = nn.Linear(d, d_mem)
        nn.init.zeros_(self.out.bias)
        self.out.weight.data = small_normal(d_mem, d, depth=1, zero=zero)

    def forward(self, mem: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        k = self.kv(self.nk(p))
        return self.out(self.att(self.q(self.nq(mem.float())), k, k, need_weights=False)[0])


class ImageBridge(nn.Module):
    """64 frozen vision tokens -> 32 tokens of decoder memory."""

    def __init__(self, d_img: int, d_mem: int, d: int, M: int = 32, layers: int = 3, zero: bool = False):
        super().__init__()
        self.q = nn.Parameter(small_normal(M, d))
        self.inp = nn.Sequential(nn.LayerNorm(d_img), nn.Linear(d_img, d))
        self.pos = nn.Parameter(small_normal(1, 256, d, zero=zero))
        self.net = nn.TransformerDecoder(nn.TransformerDecoderLayer(d, max(1, d // 64), 4 * d, 0.1, "gelu", batch_first=True, norm_first=True), layers)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d_mem))
        self.gain = nn.Parameter(torch.ones(d_mem))

    def forward(self, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        k = self.inp(v.float()) + self.pos[:, :v.shape[1]]
        h = self.out(self.net(self.q[None].expand(len(v), -1, -1), k))
        h = F.layer_norm(h, h.shape[-1:]) * self.gain
        return h, torch.ones(h.shape[:2], dtype=torch.long, device=h.device)


def sigreg(z: torch.Tensor, slices: int = 256) -> torch.Tensor:
    """Sketched isotropic Gaussian regulariser (Balestriero & LeCun, 2025): every random 1-d projection of the codes should have
    the characteristic function of N(0, 1).  Prevents collapse without negatives."""
    z = z.reshape(-1, z.shape[-1]).float()
    d = F.normalize(torch.randn(z.shape[1], slices, device=z.device), dim=0)
    t = torch.linspace(-4, 4, 17, device=z.device)
    x = (z @ d)[..., None] * t
    phi = torch.exp(-0.5 * t ** 2)
    err = (x.cos().mean(0) - phi) ** 2 + x.sin().mean(0) ** 2
    return torch.trapezoid(err * phi, t, dim=-1).mean()


def code_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Mean over tokens of 1 - cos, one number per item (fp32)."""
    return (1.0 - (F.normalize(a.float(), dim=-1) * F.normalize(b.float(), dim=-1)).sum(-1)).mean(-1)


# ======================================================================================================================
# 11. POLARIS
# ======================================================================================================================
LORA_SPEECH = ("self_attn.linear_q", "self_attn.linear_k", "self_attn.linear_v", "self_attn.linear_out", "ffn1.intermediate_dense", "ffn1.output_dense",
               "ffn2.intermediate_dense", "ffn2.output_dense", "ffn.intermediate_dense", "ffn.output_dense")
LORA_TEXT = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj", "cross_attention.q_proj", "cross_attention.k_proj",
             "cross_attention.v_proj", "cross_attention.out_proj", "ffn.fc1", "ffn.fc2")


class Polaris(nn.Module):
    def __init__(self, cfg: Config, spine: Spine, tok, d_img: int, device: torch.device):
        super().__init__()
        self.cfg, self.tok, self.device = cfg, tok, device
        self.spine, self.ctx = spine, Ctx()
        spine.ctx = self.ctx
        self.amp_dtype = compute_dtype(device)
        self.start = min(cfg.speech_from, len(spine.speech.encoder.layers))
        self.langs = list(cfg.anchors + cfg.labelfree)                    # languages with a trainable position in the chart
        self.lix = {l: i for i, l in enumerate(self.langs)}
        self.dim = {"chart": cfg.chart_dim, "separate": len(cfg.anchors)}.get(cfg.adapter, 1)
        self.texts = sorted(set(cfg.train_targets + cfg.pivots + (("eng",) if cfg.world == "real" else ("p0",))))
        self.cond = {l: i + 1 for i, l in enumerate(self.texts)}         # 0 = "the same sentence, unmasked"
        self.hub_lang = "eng" if cfg.world == "real" else "p0"
        self._inject()
        g = torch.Generator().manual_seed(cfg.seed)
        E = torch.randn(len(self.langs), self.dim, generator=g) * 0.15
        if cfg.adapter == "chart":
            E[:, 0] = 1.0
        elif cfg.adapter == "separate":
            E = torch.eye(self.dim)[torch.arange(len(self.langs)) % self.dim]
            E[len(cfg.anchors):] = 1.0 / self.dim
        else:
            E = torch.ones(len(self.langs), 1)
        self.E = nn.Parameter(E.to(device), requires_grad=cfg.adapter == "chart")
        d, D, zero = cfg.hub_dim, spine.dim, cfg.init == "zero"
        self.pool = Pooler(D, d, cfg.hub_tokens)
        self.teacher = copy.deepcopy(self.pool).requires_grad_(False)
        self.pred = Predictor(d, len(self.texts) + 1, zero=zero)
        self.c_pool, self.c_pred = Pooler(D, d, cfg.hub_tokens), Predictor(d, 1, zero=zero)      # the compass: its own JEPA pair
        self.c_w = nn.Parameter(torch.log(torch.tensor([3.0, 20.0], device=device)))   # log-weights of the decoder entropy and of the latent correction
        self.feed = Feedback(D, d, zero)
        h = torch.ones(self.dim)
        if cfg.adapter == "chart":
            h = torch.cat([h[:1], torch.randn(self.dim - 1, generator=g) * 0.3])
        self.feed_H = nn.Parameter(h.to(device), requires_grad=cfg.adapter == "chart")   # the hub feedback is linear in e too: off at the origin
        self.mask_tok = nn.Parameter(small_normal(D, zero=zero))
        self.vis = ImageBridge(d_img, D, min(D, 768), zero=zero)
        for m in (self.pool, self.teacher, self.pred, self.feed, self.vis, self.c_pool, self.c_pred):
            m.to(device)
        self.mask_tok.data = self.mask_tok.data.to(device)
        self.eval()

    # ---- adapters
    def _inject(self) -> None:
        """Wrap the chosen linear layers.  A unit is one layer of one tower: the resolution of the ledger."""
        cfg, sp = self.cfg, self.spine
        towers = [("speech", sp.speech.encoder.layers, LORA_SPEECH, self.start), ("adaptor", sp.speech.adapter.layers, LORA_SPEECH, 0)]
        if cfg.adapt_text:
            towers.append(("reader", sp.t2t.text_encoder.layers, LORA_TEXT, 0))
        if cfg.adapt_decoder:
            towers.append(("decoder", sp.t2t.text_decoder.layers, LORA_TEXT, 0))
        self.units: List[Tuple[str, int]] = []
        self.lora: Dict[str, ChartLoRA] = {}
        for name, layers, targets, first in towers:
            for i, layer in enumerate(layers):
                for t in targets:                                        # undo a previous model's adapters on the same spine
                    self._swap(layer, t, None, 0)
                if i < first or cfg.adapter == "none":
                    continue
                u = len(self.units)
                self.units.append((name, i))
                for t in targets:
                    m = self._swap(layer, t, self.ctx, u, len(layers) - first)
                    if m is not None:
                        self.lora[f"{name}.{i}.{t}"] = m
        if not cfg.adapt_text:
            for layer in sp.t2t.text_encoder.layers:
                for t in LORA_TEXT:
                    self._swap(layer, t, None, 0)
        self.hub_unit = len(self.units)
        self.units.append(("hub", 0))

    def _swap(self, layer: nn.Module, path: str, ctx: Optional[Ctx], unit: int, depth: int = 1) -> Optional[ChartLoRA]:
        parent, leaf = layer, path.split(".")
        for p in leaf[:-1]:
            if not hasattr(parent, p):
                return None
            parent = getattr(parent, p)
        if not hasattr(parent, leaf[-1]):
            return None
        cur = getattr(parent, leaf[-1])
        base = cur.base if isinstance(cur, ChartLoRA) else cur
        new = base if ctx is None else ChartLoRA(base, ctx, unit, self.cfg, self.dim, depth)
        setattr(parent, leaf[-1], new)
        return new if ctx is not None else None

    def trainables(self) -> Dict[str, nn.Parameter]:
        """Everything that is not the frozen spine, under stable names (also what a checkpoint holds)."""
        out = {f"lora.{k}.{n}": p for k, m in self.lora.items() for n, p in (("A", m.A), ("B", m.B), ("H", m.H))}
        out["chart.E"], out["hub.mask_tok"], out["hub.feed.H"] = self.E, self.mask_tok, self.feed_H
        for n, m in (("hub.pool", self.pool), ("hub.pred", self.pred), ("hub.feed", self.feed), ("vis", self.vis), ("teacher", self.teacher),
                     ("compass.pool", self.c_pool), ("compass.pred", self.c_pred)):
            out.update({f"{n}.{k}": p for k, p in m.named_parameters()})
        out["compass.w"] = self.c_w
        return out

    def init_table(self) -> List[Dict]:
        """How every group of trainable weights starts.  Raises when a weight is all zero (biases may be, as is usual)."""
        G = (("adapter A", r"^lora\..*\.A$", "Kaiming uniform (He et al., 2015)"), ("adapter B", r"^lora\..*\.B$", "normal, 0.02 / sqrt(2 depth) (GPT-2)"),
             ("adapter H, feedback H", r"\.H$", "first axis 1, others N(0, 0.3^2)"), ("language positions E", r"^chart\.E$", "first axis 1, others N(0, 0.15^2)"),
             ("hub feedback, output layer", r"^hub\.feed\.out\.weight$", "normal, 0.02 / sqrt(2) (GPT-2)"), ("mask token", r"^hub\.mask_tok$", "N(0, 0.02^2) (BERT)"),
             ("position, query and condition embeddings", r"\.(pos|q|cond\.weight)$", "N(0, 0.02^2) (BERT, ViT)"),
             ("weights of the two compass parts", r"^compass\.w$", "log 3 and log 20"), ("attention projections", r"in_proj_weight$", "Xavier uniform (Glorot and Bengio, 2010)"), ("normalisation gains", r"^1d:", "1"),
             ("other linear weights", r"weight$", "Kaiming uniform (He et al., 2015)"), ("biases", r"bias", "uniform (linear layers) or 0 (attention, normalisation)"))
        rows: Dict[str, Dict] = {}
        zero = []
        for k, p in self.trainables().items():
            if k.startswith("teacher."):
                continue                                          # a copy of the hub pooler
            one = p.dim() == 1 and k.endswith((".weight", ".gain"))   # LayerNorm
            n, _, how = next(g for g in G if re.search(g[1], "1d:" if one else k))
            v = p.detach().float()
            r = rows.setdefault(n, {"weights": n, "method": how, "tensors": 0, "values": 0, "sq": 0.0, "zero": 0})
            r["tensors"] += 1; r["values"] += v.numel(); r["sq"] += float((v ** 2).sum())
            if not v.any():
                r["zero"] += 1
                if n != "biases":
                    zero.append(k)
        if zero and self.cfg.init != "zero":
            raise ValueError(f"weights that start at zero: {zero[:5]}")
        return [{"weights": r["weights"], "method": r["method"] if self.cfg.init != "zero" else "zero-init ablation", "tensors": r["tensors"], "values": r["values"],
                 "rms": math.sqrt(r["sq"] / r["values"]), "zero": r["zero"]} for r in (rows[g[0]] for g in G if g[0] in rows)]

    def set_train(self, on: bool) -> None:
        for m in self.lora.values():
            m.training = on
        self.vis.train(on)

    @contextlib.contextmanager
    def amp(self):
        half = self.amp_dtype != torch.float32
        with torch.autocast(self.device.type, dtype=self.amp_dtype if half else torch.bfloat16, enabled=half):
            yield

    def coords(self, langs: Sequence[str]) -> torch.Tensor:
        return self.E[torch.tensor([self.lix[l] for l in langs], device=self.device)]

    def centroid(self) -> torch.Tensor:
        return self.E[: len(self.cfg.anchors)].mean(0)

    # ---- views
    def hear_low(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return self.spine.lower(x, m, self.start)

    def latent_mask(self, h0: torch.Tensor, m: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        """Replace spans of the first adapted layer's input by a learned vector (a mask in latent space, not in the audio)."""
        B, T = m.shape
        span = max(2, min(20, T // 8))
        cells = (T + span - 1) // span
        drop = torch.rand(B, cells, generator=gen) < self.cfg.mask_ratio
        drop = drop.repeat_interleave(span, 1)[:, :T].to(h0.device)
        return torch.where(drop[..., None], self.mask_tok.to(h0.dtype), h0)

    def hear_up(self, h0: torch.Tensor, m: torch.Tensor, e: Optional[torch.Tensor], ckpt: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        self.ctx.e = e
        return self.spine.upper(h0, m, self.start, ckpt)

    def with_hub(self, mem: torch.Tensor, mm: torch.Tensor, h: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Memory conditioned on the predicted meaning (off for the bare spine: ctx.e is None)."""
        if not self.cfg.hub_feedback or self.ctx.e is None:
            return mem
        with torch.autocast(self.device.type, enabled=False):
            h = self.pool(mem, mm) if h is None else h
            c = torch.full((len(mem),), self.cond[self.hub_lang], device=self.device)
            f = self.feed(mem, self.pred(h, c)) * (self.ctx.e.float() @ self.feed_H)[:, None, None]
            if self.ctx.s is not None:
                f = f * self.ctx.s[self.hub_unit]
        return mem + f.to(mem.dtype)

    def text_batch(self, texts: Sequence[str], lang: Sequence[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        ids = [[self.tok.lang(l)] + self.tok.encode(t)[:250] + [self.tok.eos] for t, l in zip(texts, lang)]
        T = max(map(len, ids))
        X = torch.full((len(ids), T), self.tok.pad)
        for i, s in enumerate(ids):
            X[i, :len(s)] = torch.tensor(s)
        return X.to(self.device), (X != self.tok.pad).long().to(self.device)

    def read_text(self, texts: Sequence[str], lang: Sequence[str], e: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        self.ctx.e = e
        X, M = self.text_batch(texts, lang)
        return self.spine.read(X, M), M

    def hub_of_text(self, texts: Sequence[str], lang: Sequence[str], teacher: bool = True) -> torch.Tensor:
        """Meaning tokens of a high-resource sentence, read by the frozen spine (never by an adapter)."""
        with torch.no_grad(), self.amp():
            mem, mm = self.read_text(texts, lang, None)
        with torch.autocast(self.device.type, enabled=False):
            if teacher:
                with torch.no_grad():
                    return self.teacher(mem, mm)
            return self.pool(mem, mm)

    def predict(self, h: torch.Tensor, langs: Sequence[str]) -> torch.Tensor:
        with torch.autocast(self.device.type, enabled=False):
            return self.pred(h.float(), torch.tensor([self.cond[l] for l in langs], device=self.device))

    # ---- token losses
    def nll(self, mem: torch.Tensor, mm: torch.Tensor, texts: Sequence[str], lang: Sequence[str], smooth: float = 0.0, want_entropy: bool = False):
        """Per-item mean negative log-likelihood of target sentences given the memory (adapters follow ctx)."""
        ids = [[self.tok.eos, self.tok.lang(l)] + self.tok.encode(t)[: self.cfg.max_new_tokens - 1] + [self.tok.eos] for t, l in zip(texts, lang)]
        T = max(map(len, ids)) - 1
        X, Y = torch.full((len(ids), T), self.tok.pad), torch.full((len(ids), T), -100)
        for i, s in enumerate(ids):
            X[i, :len(s) - 1] = torch.tensor(s[:-1])
            Y[i, 1:len(s) - 1] = torch.tensor(s[2:])               # the language token is given, not predicted
        A = torch.zeros_like(X)
        for i, s in enumerate(ids):
            A[i, :len(s) - 1] = 1
        X, Y, A = X.to(self.device), Y.to(self.device), A.to(self.device)
        h = self.spine.decode(X, A, mem, mm)
        keep = Y != -100
        row = torch.arange(len(ids), device=self.device)[:, None].expand_as(Y)[keep]
        lp = F.log_softmax(self.spine.t2t.lm_head(h[keep]).float(), -1)
        nl = -lp.gather(1, Y[keep][:, None])[:, 0]
        if smooth:
            nl = (1 - smooth) * nl - smooth * lp.mean(-1)
        cnt = keep.sum(1).clamp_min(1).float()
        per = torch.zeros(len(ids), device=self.device).index_add(0, row, nl) / cnt
        if want_entropy:
            ent = torch.zeros(len(ids), device=self.device).index_add(0, row, -(lp.exp() * lp).sum(-1)) / cnt
            return per, ent
        return per

    # ---- energy: how badly the masked utterance predicts the meaning of the whole one
    def energy(self, mem: torch.Tensor, mm: torch.Tensor, mem_masked: torch.Tensor) -> torch.Tensor:
        """The latent part of the compass.  Label-free at its input; what it is trained for is in loss_compass."""
        with torch.autocast(self.device.type, enabled=False):
            z = torch.zeros(len(mem), dtype=torch.long, device=self.device)
            return code_dist(self.c_pred(self.c_pool(mem_masked, mm), z), self.c_pool(mem, mm))

    @torch.no_grad()
    def reset_compass(self) -> None:
        """Start from the hub: this is the plain JEPA energy, before it has been taught anything about adapters."""
        self.c_pool.load_state_dict(self.pool.state_dict())
        sd = self.pred.state_dict()
        sd["cond.weight"] = sd["cond.weight"][:1]
        self.c_pred.load_state_dict(sd)
        self.c_w.copy_(torch.log(torch.tensor([3.0, 20.0])))

    # ------------------------------------------------------------------------------------------------ training losses
    def loss_hub(self, b: Dict) -> Tuple[torch.Tensor, Dict]:
        """Stage A: the hub learns on the frozen spine (no adapter, no gradient in the spine)."""
        c = self.cfg
        with torch.no_grad(), self.amp():
            h0 = self.hear_low(b["x"], b["m"])
            mem, mm = self.hear_up(h0, b["m"], None)
            memm, _ = self.hear_up(self.latent_mask(h0, b["m"], b["gen"]), b["m"], None)
        h = self.pool(mem, mm)
        l_x = code_dist(self.predict(h, b["tl"]), self.hub_of_text(b["ty"], b["tl"])).mean()
        l_t, h_t = self._text_jepa(b)
        l_s = code_dist(self.pred(self.pool(memm, mm), torch.zeros(len(h), dtype=torch.long, device=self.device)), h.detach()).mean()
        l_g = sigreg(torch.cat([h, h_t]))
        loss = c.w_jepa * (l_x + l_t) + c.w_self * l_s + c.w_sig * l_g
        return loss, {"jepa": l_x, "jepa_txt": l_t, "self": l_s, "sig": l_g}

    def _text_jepa(self, b: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
        """Translations of one sentence are views of one meaning: predict the hub code of one from another."""
        h = self.hub_of_text(b["ty"], b["tl"], teacher=False)
        return code_dist(self.predict(h, b["ul"]), self.hub_of_text(b["uy"], b["ul"])).mean(), h

    def loss_bridge(self, b: Dict) -> Tuple[torch.Tensor, Dict]:
        """Stages B and C: translation through the frozen decoder + JEPA terms."""
        c, logs = self.cfg, {}
        e = self.coords(b["lang"])
        w = b["w"]
        with self.amp():
            h0 = self.hear_low(b["x"], b["m"])
            mem, mm = self.hear_up(h0, b["m"], e, c.grad_ckpt)
        h = self.pool(mem, mm)
        with self.amp():
            ce = (self.nll(self.with_hub(mem, mm, h), mm, b["ty"], b["tl"], c.label_smoothing) * w).sum() / w.sum().clamp_min(1e-6)
        loss = ce
        logs["st"] = ce
        if b["asr"]:                                              # own transcript, for languages the spine can write
            ix = torch.tensor(b["asr"], device=self.device)
            self.ctx.e = e[ix]
            with self.amp():
                l = self.nll(self.with_hub(mem[ix], mm[ix], h[ix]), mm[ix], [b["sy"][i] for i in b["asr"]], [b["lang"][i] for i in b["asr"]], c.label_smoothing).mean()
            loss, logs["asr"] = loss + c.w_asr * l, l
        if b["mt"]:                                               # text to text, both directions, same chart position
            src, sl, tgt, tl, ll = zip(*b["mt"])
            em = self.coords(ll)
            with self.amp():
                tm, tmm = self.read_text(src, sl, em)
                l = self.nll(tm, tmm, tgt, tl, c.label_smoothing).mean()
            loss, logs["mt"] = loss + c.w_mt * l, l
        if c.w_jepa:
            l_x = (code_dist(self.predict(h, b["tl"]), self.hub_of_text(b["ty"], b["tl"])) * w).sum() / w.sum().clamp_min(1e-6)
            l_t, h_t = self._text_jepa(b)
            loss, logs["jepa"], logs["jepa_txt"] = loss + c.w_jepa * (l_x + l_t), l_x, l_t
            if c.w_sig:
                l_g = sigreg(torch.cat([h, h_t]))
                loss, logs["sig"] = loss + c.w_sig * l_g, l_g
        logs["loss"] = loss
        return loss, logs

    def random_position(self, rng: np.random.Generator) -> torch.Tensor:
        """Chart positions a search may visit: between and beyond languages, mixtures, towards the origin, and off the map."""
        A = self.E[: len(self.cfg.anchors)].detach()
        a, b, k = A[int(rng.integers(len(A)))], A[int(rng.integers(len(A)))], int(rng.integers(4))
        if k == 0:
            return a + float(rng.uniform(0.3, 1.3)) * (b - a)
        if k == 1:
            return torch.tensor(rng.dirichlet(np.ones(len(A)) * 0.5), dtype=A.dtype, device=A.device) @ A
        if k == 2:
            return a * float(rng.uniform(0, 1))
        return a + torch.tensor(rng.normal(size=A.shape[1]), dtype=A.dtype, device=A.device) * A.std(0, unbiased=False) * float(rng.uniform(0.3, 1.5))

    def loss_compass(self, b: Dict) -> Tuple[torch.Tensor, Dict]:
        """Stage K: teach the label-free energy to order chart positions the way the translation loss orders them.

        Every utterance is encoded at two positions; labels say which one translates better, and the energy must be lower
        there.  The energy is the decoder's entropy plus the latent energy, so the latent part learns what entropy gets wrong: a
        decoder can be certain of a wrong translation, but the memory it reads then looks different.  Everything but the compass is
        frozen and runs without gradient, so nothing can be gained by moving the translation loss."""
        B, rng = len(b["lang"]), b["rng"]
        e0 = torch.stack([self.random_position(rng) if rng.uniform() < 0.7 else self.E[self.lix[l]].detach() for l in b["lang"]])
        e1 = torch.stack([self.random_position(rng) for _ in range(B)])
        views, L, H = [], [], []
        ty, tl = [h or y for h, y in zip(b["hub"], b["ty"])], [self.hub_lang if h else t for h, t in zip(b["hub"], b["tl"])]
        with torch.no_grad(), self.amp():
            h0 = self.hear_low(b["x"], b["m"])
            hm = self.latent_mask(h0, b["m"], b["gen"])
            for e in (e0, e1):
                mem, mm = self.hear_up(h0, b["m"], e)
                memm, _ = self.hear_up(hm, b["m"], e)
                full = self.with_hub(mem, mm)
                L.append(self.nll(full, mm, ty, tl).float())
                if self.cfg.compass == "corrected":
                    H.append(self.nll(full, mm, b["words"], [self.hub_lang] * B, want_entropy=True)[1].float())
                views.append((mem, mm, memm))
        dE, dL = self.c_w[1].exp() * (self.energy(*views[1]) - self.energy(*views[0])), L[1] - L[0]
        if H:
            dE = dE + self.c_w[0].exp() * (H[1] - H[0])
        wt = (dL.abs() / dL.abs().mean().clamp_min(1e-6)).clamp_max(3.0)
        loss = (wt * F.softplus(-torch.sign(dL) * dE)).mean()
        return loss, {"loss": loss, "order_acc": ((dE * dL) > 0).float().mean(), "order_corr": torch.corrcoef(torch.stack([dE.detach(), dL]))[0, 1].nan_to_num(),
                      **({"entropy_acc": (((H[1] - H[0]) * dL) > 0).float().mean()} if H else {})}

    def loss_vision(self, b: Dict) -> Tuple[torch.Tensor, Dict]:
        """Stage V: the image bridge learns to write memory the frozen decoder can read, near the hub code of the caption."""
        self.ctx.e = None
        mem, mm = self.vis(b["v"])
        with self.amp():
            ce = self.nll(mem.to(self.amp_dtype), mm, b["ty"], b["tl"], self.cfg.label_smoothing).mean()
        hub = [i for i, l in enumerate(b["tl"]) if l in self.cond]
        j = mem.new_zeros(())
        if hub and self.cfg.w_jepa:
            ix = torch.tensor(hub, device=self.device)
            j = code_dist(self.predict(self.pool(mem[ix], mm[ix]), [b["tl"][i] for i in hub]), self.hub_of_text([b["ty"][i] for i in hub], [b["tl"][i] for i in hub])).mean()
        loss = ce + self.cfg.w_jepa * j
        return loss, {"loss": loss, "cap": ce, "jepa": j}

    @torch.no_grad()
    def step_teacher(self) -> None:
        for t, s in zip(self.teacher.parameters(), self.pool.parameters()):
            t.lerp_(s, 1.0 - self.cfg.ema)

    # ------------------------------------------------------------------------------------------------ inference
    @torch.no_grad()
    def memory(self, x: torch.Tensor, m: torch.Tensor, e: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        with self.amp():
            mem, mm = self.hear_up(self.hear_low(x.to(self.device), m.to(self.device)), m.to(self.device), e)
            return self.with_hub(mem, mm), mm

    @torch.no_grad()
    def write(self, mem: torch.Tensor, mm: torch.Tensor, lang: str, beams: int = 1, n_best: int = 1) -> List[str]:
        """Adapters of the decoder follow ctx.e, which the caller has set through memory() / read_text()."""
        with self.amp():
            out = self.spine.generate(mem, mm, self.tok.eos, self.tok.pad, self.tok.lang(lang), beams, self.cfg.max_new_tokens, n_best)
        return [self.tok.decode([t for t in o.tolist() if t not in (self.tok.eos, self.tok.pad)]) for o in out]


# ======================================================================================================================
# 12. LOADING, AND TWO GPUs AS TWO WORKERS
# ======================================================================================================================
def pretrain_synth_spine(cfg: Config, data: Data, tok, root: str) -> Dict:
    """The synthetic study needs a 'foundation model': a tiny Seamless trained on the pivot languages and on speech near z = 0."""
    path = os.path.join(root, f"synth_spine_{cfg.syn_dim}_{cfg.syn_spine_steps}_{cfg.syn_sentences}" + ("" if cfg.syn_world == 1234 else f"_w{cfg.syn_world}") + ".pt")
    if os.path.exists(path):
        return torch.load(path, weights_only=True)
    LOG.info("[synth] pre-training the tiny spine (once, cached)")
    seed_all(7)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sp, W, rng = Spine(cfg, dev), data.world, np.random.default_rng(5)
    if dev.type == "cuda":
        sp.float()
    sp.requires_grad_(True); sp.train()
    ctc = nn.Linear(sp.dim, W.N_CONCEPT + 1).to(dev)              # temporary head: tells the speech encoder what to listen for
    opt = torch.optim.AdamW([*sp.parameters(), *ctc.parameters()], 3e-3 if cfg.syn_dim < 64 else 1.5e-3, weight_decay=0.01)
    probe = Polaris.__new__(Polaris)
    nn.Module.__init__(probe)
    probe.cfg, probe.tok, probe.device, probe.spine = cfg, tok, dev, sp
    bar = tqdm(range(cfg.syn_spine_steps), desc="spine", mininterval=2.0)
    for it in bar:
        for g in opt.param_groups:
            g["lr"] = g.get("initial", g.setdefault("initial", g["lr"])) * min(1, (it + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * it / cfg.syn_spine_steps)))
        S = []
        for _ in range(48):                                       # fresh sentences: the spine never sees the study's own
            s = [int(rng.integers(W.N_CONCEPT))]
            while len(s) < int(rng.integers(3, 7)):
                s.append(int(rng.choice(W.N_CONCEPT, p=W.trans[s[-1]])))
            S.append(s)
        pick = lambda: [f"p{k}" for k in rng.integers(0, 3, len(S))]
        a, c = pick(), pick()
        X, M = Polaris.text_batch(probe, [W.text(l, s) for l, s in zip(a, S)], a)
        l1 = Polaris.nll(probe, sp.read(X, M), M, [W.text(l, s) for l, s in zip(c, S)], c).mean()
        xs = [W.speech(rng.normal(size=W.KZ) * 0.22, s, rng) for s in S]
        T = max(map(len, xs)); T += T % 2
        x, m = np.zeros((len(xs), T, 160), np.float32), np.zeros((len(xs), T), np.int64)
        for k, f in enumerate(xs):
            x[k, :len(f)], m[k, :len(f)] = f, 1
        x, m = torch.from_numpy(x).to(dev), torch.from_numpy(m).to(dev)
        h = sp.speech.feature_projection(x).masked_fill(m[..., None] == 0, 0.0)
        mem, mm = sp.upper(h, m, 0)
        l2 = Polaris.nll(probe, mem, mm, [W.text(l, s) for l, s in zip(c, S)], c).mean()
        lp = F.log_softmax(ctc(mem), -1).transpose(0, 1)
        l3 = F.ctc_loss(lp, torch.tensor([q for s in S for q in s]) + 1, mm.sum(1).cpu(), torch.tensor([len(s) for s in S]), zero_infinity=True)
        opt.zero_grad(); (l1 + l2 + 0.5 * l3).backward()
        nn.utils.clip_grad_norm_(sp.parameters(), 1.0); opt.step()
        if it % 20 == 0:
            bar.set_postfix(text=f"{l1.item():.3f}", speech=f"{l2.item():.3f}")
    st = {k: v.cpu() for k, v in sp.state_dict().items()}
    torch.save(st, path + ".tmp"); os.replace(path + ".tmp", path)
    LOG.info(f"[synth] tiny spine ready: text loss {l1.item():.3f}, speech loss {l2.item():.3f}")
    return st


def pick_devices(cfg: Config) -> List[torch.device]:
    n = torch.cuda.device_count()
    n = min(n, cfg.n_gpu) if cfg.n_gpu else n
    return [torch.device(f"cuda:{i}") for i in range(n)] or [torch.device("cpu")]


class Fleet:
    """One full replica per GPU.  The spine is frozen, so replicas only exchange the small trainable part: gradients are
    summed on the first GPU, one optimiser step is taken there, and the new values are copied out."""

    def __init__(self, cfg: Config, data: Data, root: str):
        self.devices = pick_devices(cfg)
        self.data = data
        self.tok = RealTokenizer(cfg.spine) if cfg.world == "real" else SynthTokenizer(list(cfg.low) + ["p0", "p1", "p2"], data.world)
        state = pretrain_synth_spine(cfg, data, self.tok, root) if cfg.world != "real" else None
        self.spines = []
        for d in self.devices:                                    # one after the other: host memory holds one copy at a time
            self.spines.append(Spine(cfg, d, state))
            release_memory()
        for d in self.devices:
            if d.type == "cuda":
                a, b = torch.cuda.get_device_capability(d)
                LOG.info(f"[setup] {d} {torch.cuda.get_device_name(d)} (sm{a}{b}), {compute_dtype(d)}, spine uses {torch.cuda.memory_allocated(d) / 1e9:.1f} GB")
        self.models: List[Polaris] = []
        self.build(cfg)

    def build(self, cfg: Config) -> None:
        """(Re)create the trainable part on the same frozen spines."""
        d_img = self.data.images("train").mm.shape[-1]
        self.models = []
        release_memory()
        for s, d in zip(self.spines, self.devices):
            seed_all(cfg.seed)
            self.models.append(Polaris(cfg, s, self.tok, d_img, d))
        self.cfg = cfg
        self.params = [m.trainables() for m in self.models]
        self.broadcast()

    @property
    def main(self) -> Polaris:
        return self.models[0]

    @torch.no_grad()
    def broadcast(self) -> None:
        for p in self.params[1:]:
            for k, v in p.items():
                v.copy_(self.params[0][k])

    def run(self, fn: Callable[[Polaris, int], Any]) -> List[Any]:
        """fn(model, i) on every GPU at the same time (autocast and grad mode are per thread, so fn sets its own)."""
        if len(self.models) == 1:
            return [fn(self.models[0], 0)]
        out: List[Any] = [None] * len(self.models)
        err: List[BaseException] = []

        def work(i: int) -> None:
            try:
                if self.devices[i].type == "cuda":
                    torch.cuda.set_device(self.devices[i])
                out[i] = fn(self.models[i], i)
            except BaseException as e:
                err.append(e)

        ts = [threading.Thread(target=work, args=(i,)) for i in range(len(self.models))]
        [t.start() for t in ts]
        [t.join() for t in ts]
        if err:
            raise err[0]
        return out

    def map(self, items: Sequence[Any], fn: Callable[[Polaris, Any], Any], desc: str = "") -> List[Any]:
        """fn(model, item) over items, spread over the GPUs, results in order."""
        q: "queue.Queue" = queue.Queue()
        for i, x in enumerate(items):
            q.put((i, x))
        out: List[Any] = [None] * len(items)
        bar = tqdm(total=len(items), desc=desc, leave=False, mininterval=2.0, disable=not desc)

        def work(m: Polaris, _: int) -> None:
            while True:
                try:
                    i, x = q.get_nowait()
                except queue.Empty:
                    return
                out[i] = fn(m, x)
                bar.update(1)

        self.run(work)
        bar.close()
        return out
