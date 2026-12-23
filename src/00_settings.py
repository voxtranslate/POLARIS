# ======================================================================================================================
#  POLARIS - Pseudo-labeled Omnimodal Latent-predictive Adapter-bridged Representation & Interlingua Synthesis
#
#  Low-resource speech / text / image translation around ONE frozen multilingual spine and ONE shared meaning space.
#
#     speech ─ frozen conformer (+ chart adapters) ─┐                         ┌─▶ text in ~96 languages ─▶ speech (MMS-TTS)
#     text   ─ frozen text encoder (+ adapters) ────┼─▶ decoder memory ───────┤
#     image  ─ frozen SigLIP 2 + small bridge ──────┘        │                └─▶ image (optional diffusion decoder)
#                                                     JEPA hub (K tokens)
#
#  What is new here (docs/LITERATURE.md says what is not):
#   1. SKY CHART + COMPASS   Every language is a point e in a 16-d chart; its adapter is linear in e and the frozen spine
#                            is the origin (e = 0), so high-resource languages cannot be forgotten.  A small JEPA pair
#                            (the compass) is then taught to ORDER chart positions the way the translation loss orders
#                            them, without ever seeing a label at its input.  A language nobody labelled is located by
#                            minimising that energy over 16 numbers on raw audio.
#   2. CHART PARALLAX        A model that reads one recording once agrees with itself even when it is wrong.  Here the same
#                            audio is translated from several viewpoints, i.e. nearby positions of the chart, and every
#                            viewpoint judges all proposals.  How the likelihood of a translation shifts with the viewpoint
#                            predicts its error, which picks pseudo-labels and admits them at a calibrated risk.
#   3. LAYER LEDGER          The gain over the frozen spine is split over layers along the ray from e = 0 to e_language
#      (analysis)            (completeness is checked), then verified by knocking layers out.
#
#  Kaggle: Accelerator "GPU T4 x2", Internet ON.  Run the cell; run it again to continue where it stopped.
# ======================================================================================================================
from __future__ import annotations

# ======================================================================================================================
# 00. SETTINGS
# ======================================================================================================================
PRESET = "kaggle_t4x2"           # "kaggle_t4x2"  : the real study (FLEURS + COCO + Crossmodal-3600), 2 x T4 (1 GPU works)
                                 # "kaggle_quick" : same code path on 4 languages and short stages, about 1.5 h
                                 # "synth"        : controlled world with known ground truth, CPU, no downloads, ~10 min
                                 # "synth_tiny"   : the same in about a minute (used by the tests)
STAGES = ("prepare", "train", "eval", "ledger", "infer", "ablate", "report")   # run in this order; each one resumes
OVERRIDES = {}                   # any Config field, e.g. {"b_steps": 6000, "seed": 1}
EXP_NAME = "polaris_v1"          # run folder.  A folder is only resumed with the settings it was started with.

ABLATION_ONLY = ()               # () = all variants, else parts of their names, e.g. ("compass", "gate")
ABLATION_SEEDS = (0,)            # e.g. (0, 1, 2) for mean +- std

TIME_BUDGET_HOURS = 11.0         # stop cleanly this long after the session started (0 = never)
WORK_DIR = ""                    # runs: checkpoints, tables, figures ("" = /kaggle/working/polaris, /content/... or .)
DATA_DIR = ""                    # downloads + caches ("" = /kaggle/temp/polaris_data: scratch disk, about 45 GB peak)
RESUME_FROM_INPUT = True         # Kaggle: if an attached dataset / notebook output holds this run, continue from it
HF_TOKEN = ""                    # not needed: every model and dataset used here is public
SHOW_FIGURES = True

# ======================================================================================================================
# 01. ENVIRONMENT
# ======================================================================================================================
import importlib.util as _ilu
import os as _os
import subprocess as _sp
import sys as _sys
import time as _time

PRESET = _os.environ.get("POLARIS_PRESET", PRESET)
EXP_NAME = _os.environ.get("POLARIS_EXP", EXP_NAME)
WORK_DIR = _os.environ.get("POLARIS_WORK", WORK_DIR)
DATA_DIR = _os.environ.get("POLARIS_DATA", DATA_DIR)
if _os.environ.get("POLARIS_STAGES"):
    STAGES = tuple(_os.environ["POLARIS_STAGES"].split(","))
if _os.environ.get("POLARIS_OVERRIDES"):
    import json as _json
    OVERRIDES = {**OVERRIDES, **_json.loads(_os.environ["POLARIS_OVERRIDES"])}
if _os.environ.get("POLARIS_ABLATION_SEEDS"):
    ABLATION_SEEDS = tuple(int(s) for s in _os.environ["POLARIS_ABLATION_SEEDS"].split(","))
if _os.environ.get("POLARIS_ABLATION_ONLY"):
    ABLATION_ONLY = tuple(_os.environ["POLARIS_ABLATION_ONLY"].split(","))

IN_KAGGLE = _os.path.isdir("/kaggle/working")
IN_COLAB = "google.colab" in _sys.modules and not IN_KAGGLE


def _session_start() -> float:
    """The hosted limit counts from the start of the container, not from the moment the cell is run."""
    now = _time.time()
    try:
        import psutil
        kernel = psutil.Process().create_time()
        box = psutil.Process(1).create_time() if (IN_KAGGLE or IN_COLAB) else kernel
        start = box if 0 <= now - box < 12 * 3600 else kernel
        return start if 0 <= now - start < 12 * 3600 else now
    except Exception:
        return now


SESSION_START = _session_start()


def _first_writable(*candidates: str) -> str:
    for c in candidates:
        try:
            _os.makedirs(c, exist_ok=True)
            return c
        except OSError:
            continue
    raise OSError(f"none of {candidates} is writable")


if not WORK_DIR:
    WORK_DIR = "/kaggle/working/polaris" if IN_KAGGLE else "/content/polaris" if IN_COLAB else _os.path.abspath("polaris_runs")
if not DATA_DIR:
    DATA_DIR = (_first_writable("/kaggle/temp/polaris_data", "/tmp/polaris_data") if IN_KAGGLE else
                "/content/polaris_data" if IN_COLAB else _os.path.abspath("polaris_data"))
_os.makedirs(WORK_DIR, exist_ok=True)
_os.makedirs(DATA_DIR, exist_ok=True)
_os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
_os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
_os.environ.setdefault("HF_HOME", _os.path.join(DATA_DIR, "hf"))          # weights go to the scratch disk
_os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
if HF_TOKEN:
    _os.environ["HF_TOKEN"] = HF_TOKEN

_NEEDED = {"transformers": "transformers", "sentencepiece": "sentencepiece", "sacrebleu": "sacrebleu", "tqdm": "tqdm",
           "matplotlib": "matplotlib", "sklearn": "scikit-learn", "soundfile": "soundfile", "PIL": "pillow",
           "huggingface_hub": "huggingface_hub", "scipy": "scipy"}
_missing = [pip for mod, pip in _NEEDED.items() if _ilu.find_spec(mod) is None]
if _missing:
    print(f"[setup] installing {_missing}")
    _sp.run([_sys.executable, "-m", "pip", "install", "-q", *_missing], check=True)

import contextlib
import copy
import gc
import glob
import hashlib
import io
import json
import logging
import math
import multiprocessing
import os
import queue
import random
import re
import shutil
import sys
import tarfile
import threading
import time
import urllib.request
import warnings
import wave
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, fields
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from tqdm.auto import tqdm

warnings.filterwarnings("ignore", message=".*lr_scheduler.step.*")
warnings.filterwarnings("ignore", message=".*Glyph.*missing.*")
warnings.filterwarnings("ignore", message=".*enable_nested_tensor.*")
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.WARNING)


# ======================================================================================================================
# 02. SMALL TOOLS: logging, json, time budget, downloads
# ======================================================================================================================
class OutOfTime(RuntimeError):
    """The session's time budget is used up.  Raised right after the state was saved; run the cell again to go on."""


_BUDGET: Dict[str, float] = {}


def set_time_budget(hours: float, since: float) -> None:
    _BUDGET.clear()
    if hours and hours > 0:
        _BUDGET["deadline"] = since + 3600.0 * hours


def time_left() -> float:
    return _BUDGET.get("deadline", float("inf")) - time.time()


def need_time(seconds: float, what: str) -> None:
    if time_left() < seconds:
        raise OutOfTime(f"{what}: {max(0.0, time_left()) / 60:.0f} min left")


def get_logger(path: Optional[str] = None) -> logging.Logger:
    log = logging.getLogger("polaris")
    log.setLevel(logging.INFO)
    log.propagate = False
    if not any(getattr(h, "_pol", "") == "out" for h in log.handlers):
        h = logging.StreamHandler(sys.stdout)
        h._pol = "out"
        h.setFormatter(logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S"))
        log.addHandler(h)
    if path:
        for h in [h for h in log.handlers if getattr(h, "_pol", "") == "file"]:
            log.removeHandler(h)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        h = logging.FileHandler(path, encoding="utf-8")
        h._pol = "file"
        h.setFormatter(logging.Formatter("%(asctime)s | %(message)s"))
        log.addHandler(h)
    return log


LOG = get_logger()


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if torch.is_tensor(o):
        return o.detach().cpu().tolist()
    return str(o)


def save_json(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=_json_default)
    os.replace(tmp, path)


def load_json(path: str) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)


def stable_hash(s: str) -> int:
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:12], 16)


def release_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def free_gb(path: str) -> float:
    return shutil.disk_usage(path).free / 1e9


def http_download(url: str, path: str, min_free_gb: float = 2.0, tries: int = 6) -> str:
    """Resumable download with a progress bar (idempotent: a finished file is never fetched twice)."""
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    part = path + ".part"
    for k in range(tries):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", **({"Range": f"bytes={have}-"} if have else {})})
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:                     # the server ignored the range: start over
                    have = 0
                total = have + int(r.headers.get("Content-Length") or 0)
                if (total - have) / 1e9 + min_free_gb > free_gb(os.path.dirname(path)):
                    raise RuntimeError(f"not enough disk for {url} ({total / 1e9:.1f} GB, {free_gb(os.path.dirname(path)):.1f} GB free)")
                with open(part, "ab" if have else "wb") as f, tqdm(total=total, initial=have, unit="B", unit_scale=True, leave=False,
                                                                    desc=os.path.basename(path), mininterval=2.0) as bar:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        f.write(b)
                        bar.update(len(b))
            if total and os.path.getsize(part) < total:
                raise IOError("connection closed early")
            os.replace(part, path)
            return path
        except RuntimeError:
            raise
        except Exception as e:
            if getattr(e, "code", None) == 416 and have:          # everything is already there
                os.replace(part, path)
                return path
            if getattr(e, "code", None) in (401, 403, 404) or k == tries - 1:
                raise
            time.sleep(2 ** k)
    raise IOError(url)


def hf_file(repo: str, name: str, repo_type: str = "dataset") -> str:
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, name, repo_type=repo_type)


def forget_failed_run() -> None:
    """After an error, Python and IPython keep the traceback, and with it the models of the failed run in GPU memory.
    Called first, so that the cell can simply be run again in the same session (the cached data stays on disk)."""
    import traceback
    globals().pop("RUN", None)
    ip = getattr(sys.modules.get("IPython"), "get_ipython", lambda: None)()
    held = [getattr(sys, "last_exc", None), getattr(sys, "last_value", None), getattr(getattr(ip, "last_execution_result", None), "error_in_exec", None)]
    while held:
        e = held.pop()
        if e is not None:
            traceback.clear_frames(e.__traceback__)               # drops the local variables, whoever still holds the traceback
            held += [e.__context__, e.__cause__]
    release_memory()
    used = sum(torch.cuda.memory_allocated(i) for i in range(torch.cuda.device_count())) / 1e9
    if used > 0.5:
        print(f"[setup] an earlier run still holds {used:.1f} GB of GPU memory. If memory runs out, restart the kernel (not the session: the cached data stays).")


def compute_dtype(device: torch.device) -> torch.dtype:
    """fp16 on T4 / V100, bf16 only where the chip has it (is_bf16_supported() is also True where it is emulated, and slow)."""
    if device.type != "cuda":
        return torch.float32
    major, minor = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def fmt(x: Any, nd: int = 1) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    return f"{x:.{nd}f}" if isinstance(x, (float, np.floating)) else str(x)


# ======================================================================================================================
# 03. LANGUAGES AND CONFIG
# ======================================================================================================================
@dataclass(frozen=True)
class Lang:
    code: str              # 3-letter code used by the spine ("yor")
    fleurs: str            # FLEURS folder ("yo_ng")
    name: str
    family: str
    spine_speech: bool     # the spine was trained to understand its speech
    spine_text: bool       # the spine can read and write it
    lat: float = 0.0
    lon: float = 0.0


# Support flags: language table of SeamlessM4T v2 (facebookresearch/seamless_communication, docs/m4t/README.md).
_L = [
    # low-resource languages of the study
    Lang("yor", "yo_ng", "Yoruba", "Volta-Niger", True, True, 7.2, 3.7), Lang("ibo", "ig_ng", "Igbo", "Volta-Niger", True, True, 5.8, 7.3),
    Lang("swh", "sw_ke", "Swahili", "Bantu", True, True, -6.5, 39.2), Lang("lug", "lg_ug", "Ganda", "Bantu", True, True, 0.6, 32.6),
    Lang("nya", "ny_mw", "Nyanja", "Bantu", True, True, -14.0, 33.8), Lang("sna", "sn_zw", "Shona", "Bantu", True, True, -18.7, 31.1),
    Lang("zul", "zu_za", "Zulu", "Bantu", True, True, -28.5, 30.9), Lang("luo", "luo_ke", "Luo", "Nilotic", True, True, -0.5, 34.4),
    Lang("amh", "am_et", "Amharic", "Semitic", True, True, 11.7, 39.5), Lang("som", "so_so", "Somali", "Cushitic", True, True, 4.8, 45.9),
    Lang("hau", "ha_ng", "Hausa", "Chadic", False, False, 11.2, 7.8), Lang("lin", "ln_cd", "Lingala", "Bantu", False, False, 0.0, 19.0),
    Lang("wol", "wo_sn", "Wolof", "Atlantic", False, False, 15.3, -15.4), Lang("nso", "nso_za", "Northern Sotho", "Bantu", False, False, -24.0, 29.5),
    Lang("umb", "umb_ao", "Umbundu", "Bantu", False, False, -12.5, 15.0), Lang("xho", "xh_za", "Xhosa", "Bantu", True, False, -31.0, 28.0),
    Lang("ful", "ff_sn", "Fula", "Atlantic", False, False, 14.5, -14.0), Lang("kam", "kam_ke", "Kamba", "Bantu", True, False, -1.6, 38.0),
    Lang("mri", "mi_nz", "Maori", "Polynesian", False, False, -38.3, 176.0), Lang("kea", "kea_cv", "Kabuverdianu", "Romance creole", True, False, 15.1, -23.6),
    # high-resource pivots (text only)
    Lang("eng", "en_us", "English", "Germanic", True, True, 52.0, 0.0), Lang("fra", "fr_fr", "French", "Romance", True, True, 47.0, 2.5),
    Lang("por", "pt_br", "Portuguese", "Romance", True, True, 39.5, -8.0), Lang("spa", "es_419", "Spanish", "Romance", True, True, 40.0, -4.0),
    Lang("cmn", "cmn_hans_cn", "Chinese", "Sinitic", True, True, 35.0, 105.0), Lang("jpn", "ja_jp", "Japanese", "Japonic", True, True, 36.0, 138.0),
]
LANGS: Dict[str, Lang] = {l.code: l for l in _L}


@dataclass
class Config:
    exp_name: str = "polaris"
    world: str = "real"                       # real | synth
    seed: int = 0
    # --- models
    spine: str = "facebook/seamless-m4t-v2-large"
    vision: str = "google/siglip2-base-patch16-256"
    # --- languages (roles)
    anchors: Tuple[str, ...] = ("yor", "ibo", "swh", "lug", "nya", "sna", "zul", "luo", "amh", "som")   # labelled
    labelfree: Tuple[str, ...] = ("hau", "lin", "wol", "nso", "umb", "xho")     # raw audio only, never a label
    dark: Tuple[str, ...] = ("ful", "kam", "mri", "kea")                        # never seen at all before the test
    train_targets: Tuple[str, ...] = ("eng", "fra")                             # languages speech is translated into in training
    pivots: Tuple[str, ...] = ("eng", "fra", "por")                             # text languages of the hub (views of one meaning)
    zero_targets: Tuple[str, ...] = ("por", "cmn", "jpn")                       # no speech translation pair is ever shown
    # --- data
    max_train_sec: float = 25.0
    unlabeled_cap: int = 1200                 # utterances per label-free language
    calib_frac: float = 0.06                  # share of training SENTENCES kept for calibration (never trained on)
    n_images: int = 40000
    caption_langs: Tuple[str, ...] = ("eng", "swh")   # caption languages of training (swh: Google's machine translation)
    caption_eval: Tuple[str, ...] = ("eng", "swh", "tel", "ben", "tgl")          # Crossmodal-3600
    # --- sky chart
    adapter: str = "chart"                    # chart | shared (plain LoRA) | separate (one LoRA per language) | none
    rank: int = 16
    chart_dim: int = 16
    lora_scale: float = 1.0
    lora_dropout: float = 0.05
    speech_from: int = 10                     # first adapted conformer layer (the ones below stay exactly frozen)
    adapt_text: bool = True
    adapt_decoder: bool = True
    # --- hub
    init: str = "common"                      # common: Kaiming / Xavier / scaled normal, no weight starts at zero | zero: only for the ablation
    hub_tokens: int = 8
    hub_dim: int = 512
    hub_feedback: bool = True                 # the predicted meaning conditions the decoder memory (scaled by the position: off at the origin)
    mask_ratio: float = 0.45                  # latent mask of the self-predictive energy
    ema: float = 0.996
    # --- losses
    w_jepa: float = 0.5
    w_self: float = 0.25                      # masked -> whole prediction, hub warm-up only
    w_sig: float = 0.05
    w_asr: float = 0.3
    w_mt: float = 0.3
    label_smoothing: float = 0.1
    # --- schedule
    a_steps: int = 700                        # A: hub warm-up on the frozen spine
    b_steps: int = 9000                       # B: supervised bridge (chart + hub + compass)
    k_steps: int = 600                        # K: the compass learns to order chart positions (everything else frozen); 0 = not taught
    c_rounds: int = 2                         # C: label-free rounds (locate, pseudo-label, gate, train)
    c_steps: int = 1200
    v_steps: int = 4000                       # V: image bridge
    max_frames: int = 4800                    # 50 Hz frames per GPU batch (96 s of audio)
    max_bs: int = 16
    v_bs: int = 48
    lr: float = 2e-4
    lr_chart: float = 2e-3
    lr_hub: float = 3e-4
    lr_compass: float = 1e-3
    c_lr: float = 0.3                         # learning rates of stage C relative to stage B
    warmup: int = 300
    clip: float = 1.0
    weight_decay: float = 0.01
    ema_eval: float = 0.998
    grad_ckpt: bool = False
    n_gpu: int = 0                            # 0 = all
    # --- parallax
    gate: str = "parallax"                    # parallax | confidence | fourgate | agreement | none
    gate_views: int = 4                       # viewpoints: the language's position and gate_views - 1 neighbours
    gate_dir: str = "neighbours"              # neighbours | random (same distance, random direction: the control experiment)
    gate_eta: float = 0.5                     # how far each viewpoint moves towards its neighbour
    gate_risk: float = 0.45                   # admitted-label error the calibration must stay under (1 - chrF/100)
    gate_beams: int = 4
    gate_min_share: float = 0.05
    pseudo_share: float = 0.5
    # --- compass fix
    locate: str = "compass"                   # compass | centroid | nearest | entropy
    compass: str = "corrected"                # corrected: decoder entropy + a latent correction taught on labelled languages | latent: the latent energy alone
    k_pool: int = 1536                        # utterances the compass learns from (each is translated once before the stage)
    fix_steps: int = 40
    fix_utts: int = 96
    fix_lr: float = 0.05
    fix_prior: float = 0.02
    fewshot: Tuple[int, ...] = (8, 32, 128)
    # --- evaluation, checkpoints
    eval_every: int = 1000
    save_every: int = 500
    keep_last: int = 2                        # step checkpoints kept on disk (never more than two)
    valid_per_lang: int = 24
    beams: int = 5
    eval_bs: int = 16
    eval_cap: int = 0                         # test utterances per language for speech -> English (0 = all)
    eval_cap_other: int = 200                 # for all other directions
    max_new_tokens: int = 128
    ledger_utts: int = 24
    ledger_path: int = 8
    # --- ablation (every trained variant, the full model included, uses this same short schedule)
    abl_a: int = 300
    abl_b: int = 1500
    abl_k: int = 300
    abl_c: int = 400
    abl_eval_cap: int = 120
    # --- extras of the inferencer
    tts: bool = True                          # speech output in low-resource languages (MMS-TTS)
    t2i: str = "stabilityai/sd-turbo"         # speech / text -> image, "" = off
    # --- synthetic world
    syn_sentences: int = 700
    syn_spine_steps: int = 1400
    syn_dim: int = 96
    syn_world: int = 1234                     # another number is another world: new words, sounds, languages and spine
    syn_noise: float = 1.1                    # recording noise of the study languages (the spine was trained with 0.55)
    syn_far: float = 3.0                      # how far the study languages are from what the spine was trained on

    @property
    def run_dir(self) -> str:
        return os.path.join(WORK_DIR, self.exp_name)

    @property
    def low(self) -> Tuple[str, ...]:
        return self.anchors + self.labelfree + self.dark

    def replace(self, **kw) -> "Config":
        d = asdict(self)
        known = {f.name: f for f in fields(self)}
        for k, v in kw.items():
            if k not in known:
                raise KeyError(f"unknown setting {k!r}")
            d[k] = tuple(v) if isinstance(d[k], tuple) else type(d[k])(v) if d[k] is not None else v
        return Config(**d)


_SYN = dict(world="synth", anchors=("a0", "a1", "a2", "a3", "a4", "a5"), labelfree=("u0", "u1", "u2"), dark=("d0", "d1"),
            train_targets=("p0", "p1"), pivots=("p0", "p1", "p2"), zero_targets=("p2",), caption_langs=("p0", "p1"), caption_eval=("p0", "p2"),
            rank=8, chart_dim=8, speech_from=1, hub_tokens=4, hub_dim=64, unlabeled_cap=400, n_images=1200, max_train_sec=1e9,
            eval_cap_other=240, a_steps=150, b_steps=700, k_steps=250, c_rounds=2, c_steps=200, v_steps=300, max_frames=3200, max_bs=32, v_bs=32, lr=2e-3, lr_chart=1e-2, lr_hub=1e-3, lr_compass=2e-3,
            warmup=40, eval_every=175, save_every=175, valid_per_lang=24, beams=1, eval_bs=64, gate_beams=2, eval_cap=0, eval_cap_other=100, max_new_tokens=14,
            fix_steps=40, fix_utts=96, ledger_utts=48, abl_a=100, abl_b=400, abl_k=150, abl_c=150, abl_eval_cap=100, tts=False, t2i="", label_smoothing=0.05,
            gate_risk=0.15, ema=0.99, ema_eval=0.98, lora_dropout=0.0)

PRESETS: Dict[str, Dict[str, Any]] = {
    "kaggle_t4x2": {},
    "kaggle_quick": dict(anchors=("yor", "swh", "nya", "ibo"), labelfree=("hau", "xho"), dark=("kam",), a_steps=200, b_steps=1200, k_steps=200, c_rounds=1, c_steps=300,
                         v_steps=600, n_images=6000, eval_every=400, save_every=200, unlabeled_cap=300, eval_cap=120, eval_cap_other=60, abl_a=100, abl_b=400,
                         abl_k=100, abl_c=150, abl_eval_cap=60, t2i=""),
    "synth": _SYN,
    "synth_tiny": {**_SYN, "anchors": ("a0", "a1", "a2"), "labelfree": ("u0",), "dark": ("d0",), "syn_sentences": 160, "syn_spine_steps": 60, "syn_dim": 32,
                   "a_steps": 10, "b_steps": 24, "k_steps": 8, "c_rounds": 1, "c_steps": 8, "v_steps": 10, "eval_every": 12, "save_every": 6, "unlabeled_cap": 60,
                   "n_images": 120, "valid_per_lang": 6, "fix_steps": 4, "fix_utts": 16, "ledger_utts": 8, "ledger_path": 3, "fewshot": (8,), "abl_a": 4, "abl_b": 8,
                   "abl_k": 4, "abl_c": 4, "abl_eval_cap": 12, "eval_cap": 24, "eval_cap_other": 12, "hub_dim": 32, "max_frames": 1200, "max_bs": 12, "warmup": 4},
}


def make_config() -> Config:
    return Config().replace(**PRESETS[PRESET]).replace(exp_name=EXP_NAME, **OVERRIDES)
