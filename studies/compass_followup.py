"""Follow-up of the controlled study.  Needs the finished runs new11 ... new16 (see studies/run_controlled.sh).

    python studies/compass_followup.py placement 11     # only the compass differs: untaught, latent part alone, taught again with other random numbers
    python studies/compass_followup.py selftrain 11     # the whole of stage C with entropy placement, from the same weights and seed as the main run

Both add to paper/studies.json, from which scripts/build_paper.py makes two tables."""
import json, os, shutil, sys, types
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK, DATA = os.environ.get("POLARIS_WORK", os.path.join(ROOT, "build", "runs")), os.environ.get("POLARIS_DATA", os.path.join(ROOT, "build", "data"))
OUT = os.path.join(ROOT, "paper", "studies.json")


def load(world):
    """The notebook cell as a module, prepared for one finished run of the controlled study (experiment new<world>)."""
    os.environ.update(POLARIS_PRESET="synth", POLARIS_EXP=f"new{world}", POLARIS_WORK=WORK, POLARIS_DATA=DATA, POLARIS_OVERRIDES=json.dumps({"seed": world, "syn_world": world}), POLARIS_STAGES="prepare")
    mod = types.ModuleType("polaris_cell"); sys.modules["polaris_cell"] = mod
    exec(compile(open(os.path.join(ROOT, "build", "polaris_cell.py"), encoding="utf-8").read(), "cell", "exec"), mod.__dict__)
    cfg = mod.make_config(); mod.seed_all(cfg.seed)
    data = mod.Data(cfg, mod.DATA_DIR)
    return mod, cfg, data, mod.Fleet(cfg, data, mod.DATA_DIR)


def store(kind, world, name, r):
    d = json.load(open(OUT)) if os.path.exists(OUT) else {}
    d.setdefault(kind, {}).setdefault(str(world), {})[name] = r
    with open(OUT, "w") as f:
        json.dump(d, f, indent=0)


def placement(w):
    mod, cfg, data, fleet = load(w)
    start = os.path.join(WORK, f"new{w}", "checkpoints", "before_c.pt")
    for name, comp, steps in (("not taught", "corrected", 0), ("latent alone", "latent", 250), ("taught again", "corrected", 250), ("latent alone, not taught", "latent", 0)):
        d = os.path.join(WORK, f"_followup{w}")
        shutil.rmtree(d, ignore_errors=True)
        for c in {id(c): c for c in (fleet.cfg, *(m.cfg for m in fleet.models))}.values():
            object.__setattr__(c, "compass", comp)
        tr = mod.Trainer(fleet, data, d, quiet=True)
        tr.load_weights(start)
        if steps:
            tr.stage_k("K" if comp == "latent" else "Kb", steps)
            tr.set_weights(tr.ema)
        else:
            for m in fleet.models:
                m.reset_compass()
        ev, r = mod.Evaluator(fleet, data, d), {}
        for l in cfg.labelfree + cfg.dark:
            rs = ev.test_recs(l, max(60, cfg.eval_cap_other // 2))
            e = mod.locate(ev.M, data, ev.support(l), "compass", cfg.seed)["e"]
            with torch.no_grad():
                loss = float(torch.cat([mod.batch_loss(ev.M, data, c, e, False) for c in mod.cache_low(ev.M, data, mod.fixed_batches(rs, len(rs), 32, 0))]).mean())
            r[l] = {"loss": loss, "chrf": ev.score(mod.translate(fleet, data, rs, ev.hub, {l: e}, 1), [data.ref[ev.hub][x["sid"]] for x in rs], ev.hub)["chrf"]}
        store("placement", w, name, r)
        shutil.rmtree(d, ignore_errors=True)


def selftrain(w):
    mod, cfg, data, fleet = load(w)
    d = os.path.join(WORK, f"_followup{w}")
    shutil.rmtree(d, ignore_errors=True)
    mod.seed_all(cfg.seed)
    fleet.build(cfg.replace(locate="entropy"))
    mod.Trainer(fleet, data, d, quiet=True).fit(vision=False, start_from=os.path.join(WORK, f"new{w}", "checkpoints", "before_c.pt"))
    ev = mod.Evaluator(fleet, data, d)
    co, r = ev.coords(), {}
    for l in cfg.low:
        rs = ev.test_recs(l, ev.cap)
        r[l] = {"role": mod.role_of(cfg, l), **ev.score(mod.translate(fleet, data, rs, ev.hub, co, cfg.beams), [data.ref[ev.hub][x["sid"]] for x in rs], ev.hub)}
    store("selftrain", w, "entropy", r)
    shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    {"placement": placement, "selftrain": selftrain}[sys.argv[1]](int(sys.argv[2]))
