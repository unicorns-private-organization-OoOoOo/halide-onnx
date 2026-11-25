import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"ext/maths/experiments/v4_formation"))
import shadow_lift
import sky_pastel_protect as sky


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("probe",type=Path)
    parser.add_argument("--work",type=Path,default=ROOT/"cmake-build-director/rc-v1/phase2")
    args=parser.parse_args();args.work.mkdir(parents=True,exist_ok=True)
    records=[]
    with tempfile.TemporaryDirectory(dir=args.work) as directory:
        work=Path(directory)
        def render(image,look,fixes):
            h,w=image.shape[:2]
            np.ascontiguousarray(image.transpose(2,0,1),np.float32).tofile(work/"input.f32")
            command=[str(args.probe),str(w),str(h),str(work/"input.f32"),str(work),str(look),fixes,
                     "--ptw-strength","0.25"]
            process=subprocess.run(command,capture_output=True,text=True,timeout=60,
                                   creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 0)
            if process.returncode:raise RuntimeError(process.stderr)
            return np.fromfile(work/"v4.f32",np.float32).reshape(3,h,w).transpose(1,2,0).astype(np.float64)
        for name,image,enabled,disabled in (("shadow",shadow_lift.grid(),"ptw,taper,sky","ptw,sky"),
                                           ("sky",sky.grid()[0],"ptw,taper,sky","ptw,taper")):
            image=image.astype(np.float32)
            for look in (1.25,1.5):
                on=render(image,look,enabled);off=render(image,look,disabled)
                effect=float(np.max(np.abs(on-off)))
                if name=="shadow" and look==1.25 and effect!=0:
                    raise AssertionError("shadow switch changed request at LOOK reference")
                if (look==1.5 or name=="sky") and effect<=1e-5:
                    raise AssertionError(f"meaningful {name} fixture did not exercise switch")
                w=np.array([.2627002120112671,.6779980715188708,.0593017164698620])
                yo=on@w;yf=off@w
                chroma=lambda rgb,y:np.linalg.norm(np.divide(rgb,y[...,None],out=np.zeros_like(rgb),where=y[...,None]>0)-1,axis=-1)
                co,cf=chroma(on,yo),chroma(off,yf)
                affected=np.max(np.abs(on-off),axis=-1)>1e-5
                records.append({"fixture":name,"look":look,"max_rgb_change_nits":effect,
                                "affected_pixels":int(affected.sum()),"max_luminance_change_nits":float(np.max(np.abs(yo-yf))),
                                "mean_chroma_change_on_minus_off":float(np.mean((co-cf)[affected])) if affected.any() else None})
    result={"status":"pass","scope":"static meaningful protection-switch and reference-look no-op semantics",
            "rows":records}
    (args.work/"protection-semantics.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


if __name__=="__main__":main()
