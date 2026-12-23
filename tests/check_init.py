"""Initial weights: none is zero, every one gets a gradient at the first step, and the chart origin is still the frozen spine.
Run after scripts/build_notebook.py:  python tests/check_init.py   (CPU, under a minute, tiny synthetic model)"""
import os, sys, tempfile
from dataclasses import replace
W = tempfile.mkdtemp()
os.environ.update(POLARIS_PRESET="synth_tiny", POLARIS_EXP="init", POLARIS_WORK=W + "/runs", POLARIS_DATA=os.environ.get("POLARIS_DATA", W + "/data"))
src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "polaris_cell.py")
import types
mod = types.ModuleType("polaris_cell"); sys.modules["polaris_cell"] = mod
exec(compile(open(src, encoding="utf-8").read(), src, "exec"), mod.__dict__)
globals().update({k: v for k, v in mod.__dict__.items() if not k.startswith("__")})


def first_step(init):
    """Share of trainable tensors with a non-zero gradient at the first step of each loss that trains them."""
    cfg = replace(make_config(), init=init)
    os.makedirs(cfg.run_dir, exist_ok=True)
    seed_all(0)
    data = Data(cfg, DATA_DIR)
    M = Fleet(cfg, data, DATA_DIR).main
    table = M.init_table()
    recs = [r for r in data.train if r["lang"] in cfg.anchors][:16]
    c = cache_low(M, data, fixed_batches(recs, 16, 16, 0))[0]
    e = M.coords([r["lang"] for r in c["recs"]])
    mem, mm = M.hear_up(c["h0"], c["m"], e)
    M.nll(M.with_hub(mem, mm), mm, [data.ref[M.hub_lang][r["sid"]] for r in c["recs"]], [M.hub_lang] * len(c["recs"])).mean().backward()
    P = {k: p for k, p in M.trainables().items() if k.startswith(("lora.speech", "lora.decoder", "hub.feed", "chart"))}
    dead = [k for k, p in P.items() if p.requires_grad and (p.grad is None or not p.grad.any())]
    with torch.no_grad():                                         # origin = spine, for speech, with trained-size hub feedback
        a = M.memory(*data.feats(c["recs"]), None)[0]
        b = M.memory(*data.feats(c["recs"]), torch.zeros(len(c["recs"]), M.dim))[0]
        s = M.memory(*data.feats(c["recs"]), e)[0]
    return table, dead, len(P), float((a - b).abs().max()), float((s - a).norm() / a.norm())


for init in ("common", "zero"):
    table, dead, n, gap, rel = first_step(init)
    print(f"{init}: {n - len(dead)}/{n} tensors get a gradient at step 1 | origin vs spine: max difference {gap} | start vs spine: {100 * rel:.2f}% of the memory's norm")
    if init == "common":
        for r in table:
            print("   ", r)
        assert not dead, dead[:8]
        assert gap == 0.0
# the gate needs the same number of viewpoints for every language, also when a position coincides with a labelled language
cfg = make_config()
M = Fleet(cfg, Data(cfg, DATA_DIR), DATA_DIR).main
for keep in (1, 2, len(cfg.anchors)):
    M.cfg = cfg.replace(anchors=cfg.anchors[:keep])
    for a in M.cfg.anchors:
        for e in (M.E[0].detach(), M.E[M.lix[a]].detach(), M.E[-1].detach()):
            for direction in ("neighbours", "random"):
                M.cfg = M.cfg.replace(gate_dir=direction)
                v = viewpoints(M, e, a)
                assert len(v) == cfg.gate_views and all(float((x - e).norm()) > 1e-3 for x in v[1:]), (keep, a, direction, len(v))
print("initialisation and viewpoint tests passed")
