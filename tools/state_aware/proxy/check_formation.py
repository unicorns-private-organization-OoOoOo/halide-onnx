"""Parity check: v3ref.render float64 vs proxy.formation float32 CUDA on 2 train stills."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "C:/converter-project/halide-onnx-lib/tools/state_aware/proxy")
sys.path.insert(0, "C:/converter-project/halide-onnx-lib/tools/state_aware")
import stages
from formation import formation as tformation

MAN = Path("G:/state-aware/frames-v2/manifest.json")
entries = [e for e in json.loads(MAN.read_text()) if e.get("split") == "train"][:2]
PQ = stages.pq_encode


def pq(nits):
    m1, m2, c1, c2, c3 = 0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875
    p = np.clip(nits, 0, 10000) / 10000.0
    return ((c1 + c2 * p ** m1) / (1 + c3 * p ** m1)) ** m2


for e in entries:
    x = stages.load_frame(e["path"] if "path" in e else e["file"])
    ref = stages.formation(x)[0]
    xt = torch.as_tensor(np.ascontiguousarray(x.transpose(2, 0, 1)), dtype=torch.float32, device="cuda")
    with torch.no_grad():
        got = tformation(xt, stages.formation(x)[1]["A"]).cpu().numpy().transpose(1, 2, 0)
    d = np.abs(got - ref)
    pqd = np.abs(PQ(got) * 1023 - pq(ref) * 1023)
    print(e.get("id", e.get("file")), "nits max %.4g p99 %.4g | PQ max %.4g p99 %.4g"
          % (d.max(), np.quantile(d, 0.99), pqd.max(), np.quantile(pqd, 0.99)))
    H, W = x.shape[:2]
    cy, cx = H // 2 - 32, W // 2 - 32
    crop = x[cy:cy + 64, cx:cx + 64].transpose(2, 0, 1)
    ct = torch.as_tensor(np.ascontiguousarray(crop), dtype=torch.float32, device="cuda")
    A = torch.tensor(stages.formation(x)[1]["A"], dtype=torch.float32, device="cuda", requires_grad=True)
    out = tformation(ct, A)
    out.mean().backward()
    eps = 1e-2
    Av = float(A.detach().cpu())
    with torch.no_grad():
        mp = tformation(ct, torch.tensor(Av + eps, device="cuda")).mean().item()
        mm = tformation(ct, torch.tensor(Av - eps, device="cuda")).mean().item()
    print("  dmean/dA autograd %.6g fd %.6g" % (float(A.grad.cpu()), (mp - mm) / (2 * eps)))
