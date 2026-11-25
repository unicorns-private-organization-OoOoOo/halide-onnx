import argparse
import json
from pathlib import Path

import numpy as np

import rc_calibrate as C


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--work",type=Path,default=C.ROOT/"cmake-build-director/rc-v1/phase2")
    parser.add_argument("--source",default="face_fixture")
    args=parser.parse_args()
    manifest=json.loads((args.work/"manifest.json").read_text())
    if C.sha(C.BIN/"state_aware_gpu.exe")!=manifest["renderer_sha256"]:raise RuntimeError("renderer identity changed")
    source=next(s for s in manifest["sources"] if s["name"]==args.source)
    base=args.work/source["name"]
    observed=C.rows(base/"analysis");reference=C.rows(base/"reference")
    flags=np.loadtxt(base/"flags.txt",dtype=int,ndmin=2).tolist()
    recipe={"purpose":"characterize internal-ceiling margin only; not an approved headroom law",
            "requested_ceiling":1000,"internal_ceiling_candidates":[950,900,850,800,700,500],
            "source_sha256":source["source_sha256"],"renderer_sha256":manifest["renderer_sha256"],
            "controls":"same endpoint1500/detail1.6/chroma1.25/PTWOn.25, shadow/skyOn",
            "limitation":"changing formation ceiling also changes JD4/PTW; output-only guard needs separate validation"}
    (base/"headroom-protocol.json").write_text(json.dumps(recipe,indent=2)+"\n")
    records=[]
    result_path=base/"headroom-results.json"
    completed=json.loads(result_path.read_text())["rows"] if result_path.exists() else []
    for index,ceiling in enumerate(recipe["internal_ceiling_candidates"]):
        if index<len(completed):
            if completed[index]["internal_ceiling"]!=ceiling:raise ValueError("headroom settings mismatch")
            records.append(completed[index])
            continue
        prefix=base/f"headroom-{index:02d}"
        C.plan(prefix.with_suffix(".plan"),source,observed,flags,[[1,1]]*len(observed),ceiling=ceiling)
        if all(prefix.with_suffix(suffix).exists() for suffix in (".stages",".jsonl",".mkv")):
            output=C.rows(prefix)
        else:output=C.render(source,prefix,prefix.with_suffix(".plan"),dump_every=6)[0]
        result={"internal_ceiling":ceiling,"requested_ceiling":1000,
                **C.measure(source,prefix,output,base/"reference",reference,1)}
        result["measured_decoded_bound_holds"]=result["decoded_max_channel"]<=1000 and result["decoded_max_y"]<=1000
        records.append(result)
        (base/"headroom-results.json").write_text(json.dumps({"protocol":recipe,"rows":records},indent=2)+"\n")
        prefix.with_suffix(".stages").unlink()
        print(ceiling,result["decoded_max_channel"],result["decoded_max_y"],result["measured_decoded_bound_holds"],flush=True)


if __name__=="__main__":main()
