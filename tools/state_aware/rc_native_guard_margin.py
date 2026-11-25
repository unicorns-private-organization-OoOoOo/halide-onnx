import json
from pathlib import Path

import numpy as np

import rc_calibrate as C
import rc_preservation as P
from rc_encoder_guard_experiment import roundtrip

base=C.ROOT/"cmake-build-director/rc-v1/phase2/minecraft"
work=base/"native-guard-margin-left-v2"
work.mkdir(parents=True,exist_ok=True)
if any(work.iterdir()):raise ValueError("retained experiment exists; use a fresh work directory")
width,height=1920,1036
original=np.fromfile(base/"native-guard/source.f32","<f4").reshape(3,height,width)
protocol={"scope":"unqualified rc-left/2 guard margin characterization; retained source capture",
          "source_sha256":C.sha(base/"native-guard/source.f32"),"probe_sha256":C.sha(C.BIN/"rc_guard_probe.exe"),
          "requested_ceiling":1000,"model_targets":[700,600],"iterations":8,"model_chroma_hpos":0,
          "decoded_positions":[0],"packing":"rc-left/2","output_siting":"left","no_quality_tolerance_or_runtime_policy_selected":True}
(work/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
reports=[]
for target in protocol["model_targets"]:
    prefix=work/f"target-{target}"
    native=C.run([C.BIN/"rc_guard_probe.exe",width,height,base/"native-guard/source.f32",prefix,target,8,0],prefix.with_suffix(".log"))
    image=np.fromfile(prefix.with_suffix(".guarded.f32"),"<f4").reshape(3,height,width)
    encoded=work/f"encoded-{target}"
    roundtrip(image,encoded)
    bounds={str(pos):C.decoded_bounds(encoded.with_suffix(".mkv"),width,height,chroma_hpos=pos) for pos in protocol["decoded_positions"]}
    y0=np.einsum("c,cyx->yx",C.W,original);y=np.einsum("c,cyx->yx",C.W,image)
    ratio=np.divide(y,y0,out=np.ones_like(y),where=y0>0)
    result={"model_target":target,"native":json.loads(native.stdout),"decoded_bounds":bounds,
            "all_tested_caps_hold":all(r["decoded_max_channel"]<=1000 and r["decoded_max_y"]<=1000 for r in bounds.values()),
            "affected_fraction":float(np.mean(ratio<.99999)),"mean_luminance_loss":float(np.mean(y0-y)),
            "minimum_ray_scale":float(ratio.min()),"measurement_schema":P.SCHEMA,
            "measurement_sha256":C.sha(P.__file__),"structure":P.structure(y0,y0,y)}
    reports.append(result)
    (work/"results.json").write_text(json.dumps({"protocol":protocol,"rows":reports},indent=2)+"\n")
    print(json.dumps(result),flush=True)
