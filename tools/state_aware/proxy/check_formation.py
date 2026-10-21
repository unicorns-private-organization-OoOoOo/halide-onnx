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

entries = [e for e in json.loads(MAN.read_text())
            if e.get("split") == "train" and e.get("kind", "still") == "still"][:2]
PQ = stages.pq_encode


def label(e):
    if "path" in e:
        return e["path"]
    return "%s/%s/%s" % (e.get("title"), e.get("scene"), e.get("frame"))


for e in entries:
    x = stages.load_frame(e["path"] if "path" in e else e["file"])
    ref, info = stages.formation(x)[0], stages.formation(x)[1]
    A0 = info["A"]
    xt = torch.as_tensor(np.ascontiguousarray(x.transpose(2, 0, 1)), dtype=torch.float32, device="cuda")
    with torch.no_grad():
        got = tformation(xt, A0).cpu().numpy().transpose(1, 2, 0)
    d = np.abs(got - ref)
    pqd = np.abs(PQ(got) * 1023 - PQ(ref) * 1023)
    print(label(e), "nits max %.4g p99 %.4g | PQ max %.4g p99 %.4g"
          % (d.max(), np.quantile(d, 0.99), pqd.max(), np.quantile(pqd, 0.99)))
    H, W = x.shape[:2]
    cy, cx = H // 2 - 32, W // 2 - 32
    crop = x[cy:cy + 64, cx:cx + 64].transpose(2, 0, 1)
    ct = torch.as_tensor(np.ascontiguousarray(crop), dtype=torch.float32, device="cuda")
    A = torch.tensor(A0, dtype=torch.float32, device="cuda", requires_grad=True)
    out = tformation(ct, A)
    out.mean().backward()
    eps = 0.5
    with torch.no_grad():
        mp = tformation(ct, torch.tensor(A0 + eps, device="cuda")).mean().item()
        mm = tformation(ct, torch.tensor(A0 - eps, device="cuda")).mean().item()
    print("  dmean/dA autograd %.6g fd %.6g" % (float(A.grad.cpu()), (mp - mm) / (2 * eps)))
