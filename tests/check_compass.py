"""The compass: what stage K trains, what a fix uses, and a run that an earlier notebook started (without the weights of the two parts).
python scripts/build_notebook.py && python tests/check_compass.py"""
import glob, os, sys, tempfile, types
W = tempfile.mkdtemp()
os.environ.update(POLARIS_PRESET="synth_tiny", POLARIS_EXP="compass", POLARIS_WORK=W + "/runs", POLARIS_DATA=os.environ.get("POLARIS_DATA", W + "/data"),
                  POLARIS_STAGES="prepare,train")
src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "polaris_cell.py")
mod = types.ModuleType("polaris_cell"); sys.modules["polaris_cell"] = mod
exec(compile(open(src, encoding="utf-8").read(), src, "exec"), mod.__dict__)
import torch
R = mod.main()
M, data, cfg = R["fleet"].main, R["data"], R["cfg"]
C = cfg.run_dir + "/checkpoints/"
before, best = torch.load(C + "before_c.pt", weights_only=True), torch.load(C + "best_b.pt", weights_only=True)
moved = {k for k in before if not k.startswith("teacher.") and not torch.equal(before[k], best[k])}   # the teacher follows its student at every step
assert moved and all(k.startswith("compass.") for k in moved) and "compass.w" in moved, f"stage K must train the compass only: {sorted(k for k in moved if not k.startswith('compass.'))[:5]}"
cache = mod.cache_low(M, data, mod.fixed_batches(data.unlab[cfg.labelfree[0]], 8, 8, 0))
mod.first_words(M, cache, M.E[0].detach())
e = M.E[0].detach().clone().requires_grad_(True)
E = mod.batch_energy(M, cache[0], e, 0, True)
H = mod.batch_loss(M, data, cache[0], e.detach(), False, cache[0]["words"], entropy=True)
M.cfg = cfg.replace(compass="latent"); J = mod.batch_energy(M, cache[0], e.detach(), 0, False); M.cfg = cfg
assert torch.allclose(E.detach(), H + (M.c_w[1] - M.c_w[0]).exp().detach() * J, atol=1e-4)
assert torch.autograd.grad(E.mean(), e)[0].abs().sum() > 0
print("PASSED the energy is entropy plus the weighted latent correction, and can be descended")

for f in glob.glob(C + "*.pt"):                                   # the same files as an earlier notebook would have written them
    s = torch.load(f, weights_only=False)
    if "params" in s:
        s["params"].pop("compass.w"); s["ema"].pop("compass.w"); s["opt"]["param_groups"].pop()
    else:
        s.pop("compass.w")
    torch.save(s, f)
b0 = {k: v for k, v in torch.load(C + "best_b.pt", weights_only=True).items() if k.startswith("lora.")}
mod.main()
assert all(torch.equal(b0[k], torch.load(C + "best_b.pt", weights_only=True)[k]) for k in b0), "stage B was repeated"
assert "compass.w" in torch.load(C + "final.pt", weights_only=True)
print("PASSED a run of the earlier notebook continues from the end of stage B with the new compass")
