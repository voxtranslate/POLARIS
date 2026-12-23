"""Ablations of stage C must differ from the full variant only in the setting they change.
python scripts/build_notebook.py && python tests/check_ablation.py"""
import json, os, sys, tempfile, types
W = tempfile.mkdtemp()
os.environ.update(POLARIS_PRESET="synth_tiny", POLARIS_EXP="abl", POLARIS_WORK=W + "/runs", POLARIS_DATA=os.environ.get("POLARIS_DATA", W + "/data"),
                  POLARIS_STAGES="prepare,train,ablate")
src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "polaris_cell.py")
mod = types.ModuleType("polaris_cell"); sys.modules["polaris_cell"] = mod
exec(compile(open(src, encoding="utf-8").read(), src, "exec"), mod.__dict__)
import torch

mod.ABLATIONS = [("full", {}, ""), ("same settings", {"gate": "parallax"}, ""), ("no label-free rounds", {"c_rounds": 0}, ""), ("gate: none", {"gate": "none"}, "")]
seen, start = {}, {}
fit = mod.Trainer.fit
def spy(self, vision=True, start_from=""):
    before = torch.load(start_from, weights_only=True) if start_from else None
    fit(self, vision=vision, start_from=start_from)
    v = os.path.basename(self.dir)
    seen[v], start[v] = {k: t.detach().cpu().clone() for k, t in self.ema.items()}, before
    if v == "full_s0":                                            # the shared file still holds the weights from before stage C
        seen["before"] = torch.load(os.path.join(self.ckpt_dir, "before_c.pt"), weights_only=True)
        seen["fleet"], seen["data"] = self.fleet, self.data
mod.Trainer.fit = spy
mod.main()
gap = lambda a, b, skip=(): max(float((a[k] - b[k]).abs().max()) for k in a if k not in skip)
full, before = seen["full_s0"], seen["before"]
print("gap to the full variant:", sorted(((round(float((seen["same_settings_s0"][k] - full[k]).abs().max()), 6), k) for k in full), reverse=True)[:8])
assert gap(full, before) > 0, "stage C changed nothing"
assert gap(seen["same_settings_s0"], full) < 1e-5, f"a variant with the full settings differs from the full variant by {gap(seen['same_settings_s0'], full)}"
assert gap(seen["no_label_free_rounds_s0"], before) == 0, "without label-free rounds the weights must be those of stage K"
assert all(gap(start[v], before) == 0 for v in start if start[v] is not None), "a variant started from other weights"
print("PASSED ablations of stage C start before stage C and differ in one setting")

# the guard: if stage C costs the labelled languages quality, adapters and compass of stage K come back
p = W + "/runs/guard"
os.makedirs(p)
torch.save(before, p + "/start.pt")
json.dump({"chrf": 999.0}, open(p + "/start.json", "w"))
t = mod.Trainer(seen["fleet"], seen["data"], p + "/run", quiet=True)
fit(t, vision=False, start_from=p + "/start.pt")
now = {k: v.detach().cpu() for k, v in t.ema.items()}
assert gap(now, before, skip=("chart.E",)) == 0 and gap(now, before) > 0
print("PASSED the guard restores the adapters and the trained compass, and keeps the new positions")
