"""The code path of two T4s, on a CPU: two workers in threads, float16 autocast and the gradient scaler, every stage, a resume
from a step checkpoint, and gradient checkpointing.   python scripts/build_notebook.py && python tests/check_gpu_path.py"""
import os, sys, tempfile, types
from dataclasses import replace
W = tempfile.mkdtemp()
os.environ.update(POLARIS_PRESET="synth_tiny", POLARIS_EXP="gpu", POLARIS_WORK=W + "/runs", POLARIS_DATA=os.environ.get("POLARIS_DATA", W + "/data"),
                  POLARIS_STAGES="prepare,train,eval,ledger,infer,report")
src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "polaris_cell.py")
mod = types.ModuleType("polaris_cell"); sys.modules["polaris_cell"] = mod
exec(compile(open(src, encoding="utf-8").read(), src, "exec"), mod.__dict__)
import torch
cfg = mod.make_config()
os.makedirs(cfg.run_dir, exist_ok=True)
mod.seed_all(0)
data = mod.Data(cfg, mod.DATA_DIR)
mod.pretrain_synth_spine(cfg, data, mod.SynthTokenizer(list(cfg.low) + ["p0", "p1", "p2"], data.world), mod.DATA_DIR)   # in float32, cached

# 1. gradient checkpointing must not change the gradients, although a step uses several chart positions
M = mod.Fleet(cfg, data, mod.DATA_DIR).main
def grads(ckpt):
    M.cfg = replace(cfg, grad_ckpt=ckpt)
    recs = [r for r in data.train if r["lang"] in cfg.anchors][:12]
    for p in M.trainables().values():
        p.grad = None
    mod.seed_all(3)                                               # the collapse regulariser draws random directions
    M.loss_bridge(mod.make_batch(M, data, recs, 0, "test", False))[0].backward()
    return {k: p.grad.clone() for k, p in M.trainables().items() if p.grad is not None}
a, b = grads(False), grads(True)
assert a.keys() == b.keys() and max(float((a[k] - b[k]).norm() / (a[k].norm() + 1e-9)) for k in a) < 1e-4, "gradient checkpointing changes the gradients"
print("PASSED checkpointing keeps the gradients of", len(a), "tensors")
del M

# 2. the whole pipeline with two workers in float16
mod.compute_dtype = lambda device: torch.float16
mod.pick_devices = lambda cfg: [torch.device("cpu"), torch.device("cpu")]
mod.main()
files = os.listdir(cfg.run_dir + "/checkpoints")
print("PASSED two workers, float16, all stages:", files)

# 3. the session ends after stage K: the next one continues from the step checkpoint, with the scaler's state
os.remove(cfg.run_dir + "/checkpoints/final.pt")
import shutil
shutil.rmtree(cfg.run_dir + "/eval")
mod.main()
print("PASSED resume")
