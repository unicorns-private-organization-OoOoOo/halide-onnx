import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import rc_preservation as P

ROOT = Path(__file__).resolve().parents[2]
PYTHON = Path(os.sys.executable)
BIN = ROOT / "cmake-build-director/bin/Release"
W = np.array([0.2627002120112671, 0.6779980715188708, 0.0593017164698620])


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def run(command, log, timeout=180):
    result = subprocess.run(list(map(str,command)),capture_output=True,text=True,timeout=timeout)
    log.write_text(result.stdout+result.stderr)
    if result.returncode:
        raise RuntimeError(f"native calibration command failed: {log}\n{result.stderr}")
    return result


def make_manifest(work):
    path = work / "manifest.json"
    if path.exists():
        return json.loads(path.read_text())
    inventory = json.loads(Path("G:/state-aware/inventory-v2.json").read_text())
    sources = []
    for name,title,part,start in (("minecraft","a_minecraft_movie","Final Trailer",80.5),
                                  ("hunger_games","the_hunger_games_sunrise_on_the_reaping","Trailer #2 [4K",17.27)):
        matches = [s for s in inventory["sources"] if s["title"]==title and part in s["path"] and s["role"]=="sdr"]
        if len(matches)!=1:
            raise ValueError(f"ambiguous calibration source: {name}")
        source = matches[0]
        origin = max([0]+[t for t in source["cuts"] if t<=start])
        sources.append({"name":name,"title":title,"path":source["path"],"source_sha256":sha(source["path"]),
                        "start":origin,"seconds":start-origin+0.5+3/source["fps"],"requested_start":start,
                        "crop":source["crop"],"width":1920})
    fixture = ROOT/"cmake-build-director/rc-v1/phase1/face-lifecycle/source.mp4"
    sources.append({"name":"face_fixture","title":"synthetic_face_fixture","path":str(fixture),
                    "source_sha256":sha(fixture),"start":0,"seconds":16/24,"requested_start":0,
                    "crop":[320,180,0,0],"width":320})
    pattern = ROOT/"cmake-build-director/rc-v1/phase1/native-smoke-r3/source.mp4"
    sources.append({"name":"moving_pattern","title":"synthetic_moving_pattern","path":str(pattern),
                    "source_sha256":sha(pattern),"start":0,"seconds":16/24,"requested_start":0,
                    "crop":[320,180,0,0],"width":640})
    manifest = {"schema":"rc-calibration/1","protocol_sha256":sha(ROOT/"docs/research/rc-v1-calibration-protocol.md"),
                "renderer_sha256":sha(BIN/"state_aware_gpu.exe"),"sources":sources,
                "excluded_qualification_titles":[s["title"] for s in sources],
                "amounts":[0,.25,.5,.75,1],"endpoint_grid":[203,527.25,851.5,1175.75,1500],
                "detail_grid":[1,1.3,1.6],"status":"calibration only, no teacher labels"}
    path.write_text(json.dumps(manifest,indent=2)+"\n")
    return manifest


def rows(prefix):
    return [json.loads(line) for line in prefix.with_suffix(".jsonl").read_text().splitlines()]


def plan(path, source, observed, flags, controls, amount=1, chroma=1.25, ptw=True, strength=.25, ceiling=1000, shadow=True, sky=True):
    cw,ch,cx,cy = source["crop"]
    height = round(ch*source["width"]/cw/2)*2
    header = ["SDRC1",source["source_sha256"],*observed[0]["time_base"],cx,cy,cw,ch,source["width"],height,
              observed[0]["pts"],len(observed)]
    values = [header,[amount,chroma,int(ptw),strength,ceiling,int(shadow),int(sky)]]
    values += [[row["pts"],*flag,*control] for row,flag,control in zip(observed,flags,controls)]
    path.write_text("\n".join(" ".join(map(str,row)) for row in values)+"\n")


def ceiling(plan):
    return float(Path(plan).read_text().splitlines()[1].split()[4])


def render(source,prefix,plan_path=None,dump_every=0,reference_delivery=False,timeout=180):
    command = [BIN/"state_aware_gpu.exe","--input",source["path"],"--output",prefix.with_suffix(".mkv"),
               "--width",source["width"],"--crop",":".join(map(str,source["crop"])),"--rc-observe",prefix,
               "--start",source["start"],"--seconds",source["seconds"]]
    if plan_path:
        command += ["--rc-plan",plan_path]
    if dump_every:
        command += ["--rc-dump-every",dump_every]
    if reference_delivery:
        command += ["--rc-reference-delivery"]
    result = run(command,prefix.with_suffix(".log"),timeout)
    native = next(json.loads(line) for line in reversed(result.stdout.splitlines()) if line.startswith("{"))
    return rows(prefix),native


def captures(path,width,height):
    count=width*height*3
    record=np.dtype([("pts","<i8"),("images","<f4",(3,3,height,width))])
    if path.stat().st_size%record.itemsize:
        raise ValueError("incomplete native stage capture")
    return np.memmap(path,dtype=record,mode="r")


def pq_decode(code):
    p=np.maximum(code,0)**(1/78.84375)
    return 10000*(np.maximum(p-0.8359375,0)/(18.8515625-18.6875*p))**(1/0.1593017578125)


def decoded_bounds(path,width,height,chroma_hpos=None,decoder=None,start_frame=0,frame_count=None):
    if start_frame < 0 or (frame_count is not None and frame_count <= 0):
        raise ValueError("invalid decoded frame range")
    position="" if chroma_hpos is None else f":in_h_chr_pos={int(chroma_hpos)}:in_v_chr_pos=128"
    trim = f"trim=start_frame={start_frame}" if start_frame or frame_count is not None else ""
    if frame_count is not None:trim += f":end_frame={start_frame+frame_count}"
    if trim:trim += ","
    command=[str(decoder or shutil.which("ffmpeg")),"-v","error","-nostdin","-threads","1","-i",str(path),"-map","0:v:0",
             "-vf",f"{trim}scale=in_color_matrix=bt2020:in_range=tv:out_range=pc{position}:flags=lanczos+accurate_rnd+full_chroma_int+bitexact,format=gbrp16le",
             "-fps_mode","passthrough","-threads","1"]
    if frame_count is not None:command += ["-frames:v",str(frame_count)]
    command += ["-f","rawvideo","-"]
    frame_bytes=width*height*6
    peak_rgb=peak_y=0.0
    frames=0
    pq_lut=pq_decode(np.minimum(np.arange(65536,dtype=np.float64)/65280,1))
    gbr_weights=W[[1,2,0]]
    with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE) as process:
        while True:
            payload=process.stdout.read(frame_bytes)
            if not payload:break
            if len(payload)!=frame_bytes:raise ValueError("partial decoded HDR frame")
            code=np.frombuffer(payload,"<u2").reshape(3,height,width)
            rgb=pq_lut[code]
            peak_rgb=max(peak_rgb,float(pq_lut[int(code.max())]))
            peak_y=max(peak_y,float(np.einsum("c,cyx->yx",gbr_weights,rgb).max()))
            frames+=1
        error=process.stderr.read().decode(errors="replace")
        if process.wait():raise RuntimeError(error)
    if frame_count is not None and frames != frame_count:
        raise ValueError("decoded frame-range coverage mismatch")
    return {"decoded_max_channel":peak_rgb,"decoded_max_y":peak_y,"decoded_frames":frames,
            "decode_convention":"swscale Lanczos GBR16 full-range /65280, ST2084", "chroma_hpos":chroma_hpos,
            "first_frame":start_frame}




def measure(source,prefix,observed,reference_prefix,reference_rows,amount,chroma_hpos=None,decoder=None):
    width=source["width"];cw,ch,_,_=source["crop"];height=round(ch*width/cw/2)*2
    current=captures(prefix.with_suffix(".stages"),width,height)
    reference=captures(reference_prefix.with_suffix(".stages"),width,height)
    if len(current)!=len(reference) or not len(current):raise ValueError("missing or mismatched stage samples")
    by_pts={row["pts"]:row for row in observed};ref_pts={row["pts"]:row for row in reference_rows}
    samples=[]
    for a,b in zip(current,reference):
        if a["pts"]!=b["pts"]:raise ValueError("stage reference PTS mismatch")
        pts=int(a["pts"]);src,dj,out=a["images"].astype(np.float64)
        ref_dj=b["images"][1].astype(np.float64)
        y0=np.einsum("c,cyx->yx",W,src);yj=np.einsum("c,cyx->yx",W,dj)
        yr=np.einsum("c,cyx->yx",W,ref_dj);yo=np.einsum("c,cyx->yx",W,out)
        er=ref_pts[pts]["amplitude"]*yr**5
        expansion=by_pts[pts]["amplitude"]*yj**5
        support=float(er.sum());error=np.abs(expansion-amount*er)
        sample={"pts":pts,"requested_amount":amount,"expansion_mean":float(expansion.mean()),
                "reference_expansion_mean":float(er.mean()),"relative_amount":float(expansion.sum()/support) if support else None,
                "target_error_relative":float(error.sum()/support) if support else None,
                "field_error_mean_nits":float(error.mean()),"field_error_max_nits":float(error.max()),
                "output_mean":float(yo.mean()),"output_p99":float(np.quantile(yo,.99)),
                "output_max_y":float(yo.max()),"area_above_203":float(np.mean(yo>203)),
                "source_mapping_drift_mean":float(np.mean(yo-203*y0))}
        sample["expansion_error_nits"] = P.stats(expansion-amount*er)
        sample["base_drift_nits"] = P.stats(203*(yj-y0))
        sample.update(measurement_schema=P.SCHEMA, colour=P.colour(src*203,src*203,out),
                      structure=P.structure(203*y0,203*y0,yo))
        v=y0**(1/2.4)
        for name,mask in (("shadow",v<.2),("midtone",(v>=.35)&(v<=.75)),("highlight",v>.85)):
            sample[name+"_pixels"]=int(mask.sum())
            sample[name+"_drift"]=float(np.mean((yo-203*y0)[mask])) if mask.any() else None
            sample[name+"_drift_nits"] = P.stats(yo-203*y0,mask)
        samples.append(sample)
    del current,reference
    return {"measurement_schema":P.SCHEMA,"measurement_sha256":sha(P.__file__),
            "samples":samples,"mean_output":float(np.mean([r["output_mean"] for r in observed])),
            "max_float_channel":max(r["output_max_channel"] for r in observed),
            "budget_limited_frames":sum(r["budget_limited"] for r in observed),
            "endpoint_limited_frames":sum(r["endpoint_limited"] for r in observed),
            **decoded_bounds(prefix.with_suffix(".mkv"),width,height,chroma_hpos,decoder)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--work",type=Path,default=ROOT/"cmake-build-director/rc-v1/phase2")
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--source")
    parser.add_argument("--matrix",choices=("amount","joint","interaction","ceiling"),default="amount")
    args=parser.parse_args();args.work.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(args.work).free<2*1024**3:raise RuntimeError("insufficient calibration disk headroom")
    manifest=make_manifest(args.work)
    if args.prepare:
        print(json.dumps({"manifest":str(args.work/"manifest.json"),"sources":len(manifest["sources"])}));return
    if sha(BIN/"state_aware_gpu.exe")!=manifest["renderer_sha256"]:raise RuntimeError("renderer changed after calibration freeze")
    for source in manifest["sources"]:
        if args.source and source["name"]!=args.source:continue
        if sha(source["path"])!=source["source_sha256"]:raise RuntimeError("calibration source changed")
        work=args.work/source["name"];work.mkdir(exist_ok=True)
        if (work/"analysis.jsonl").exists() and (work/"reference.stages").exists():
            observed=rows(work/"analysis");ref=rows(work/"reference")
            flags=np.loadtxt(work/"flags.txt",dtype=int,ndmin=2).tolist()
            identity={"renderer_sha256":manifest["renderer_sha256"],"reused_reference":True}
        else:
            observed,_=render(source,work/"analysis")
            np.array([r["histogram"] for r in observed],np.float32).tofile(work/"histograms.f32")
            run([BIN/"rc_timeline.exe",work/"histograms.f32",work/"flags.txt"],work/"timeline.log")
            flags=np.loadtxt(work/"flags.txt",dtype=int,ndmin=2).tolist()
            plan(work/"reference.plan",source,observed,flags,[[1,1]]*len(observed))
            ref,identity=render(source,work/"reference",work/"reference.plan",dump_every=6)
        if args.matrix=="amount":
            cases=[{"amount":u} for u in manifest["amounts"]]
        elif args.matrix=="joint":
            cases=[{"endpoint":n,"detail":g} for n in manifest["endpoint_grid"] for g in manifest["detail_grid"]]
        elif args.matrix=="ceiling":
            cases=[{"ceiling":h} for h in (500,1000,2000)]
        else:
            cases=[{"chroma":c,"ptw":enabled,"strength":strength} for c in (1,1.25,1.5)
                   for enabled,strength in ((False,.25),(True,0),(True,.25),(True,1))]
            cases += [{"chroma":1.5,"shadow":False},{"chroma":1.5,"sky":False}]
        records=[]
        result_path=work/f"{args.matrix}-results.json"
        completed=json.loads(result_path.read_text())["rows"] if result_path.exists() else []
        for index,case in enumerate(cases):
            if index<len(completed):
                if completed[index]["settings"]!=case:raise ValueError("cached calibration settings mismatch")
                records.append(completed[index])
                continue
            prefix=work/f"{args.matrix}-{index:02d}"
            amount=case.get("amount",1)
            if args.matrix=="amount":
                controls=[[(amount*r["amplitude"])/1297,1] for r in ref]
            else:
                controls=[[(case.get("endpoint",1500)-203)/1297,(case.get("detail",1.6)-1)/.6]]*len(ref)
            if not (prefix.with_suffix(".jsonl").exists() and prefix.with_suffix(".stages").exists() and prefix.with_suffix(".mkv").exists()):
                settings={k:v for k,v in case.items() if k not in ("endpoint","detail")}
                plan(prefix.with_suffix(".plan"),source,observed,flags,controls,**settings)
                got,_=render(source,prefix,prefix.with_suffix(".plan"),dump_every=6)
            else:got=rows(prefix)
            result={"settings":case,"measurement_schema":"rc-measure/2-source-chroma-support",
                    **measure(source,prefix,got,work/"reference",ref,amount)}
            records.append(result)
            temporary=result_path.with_suffix(".tmp")
            temporary.write_text(json.dumps({"source":source,"reference":identity,"rows":records},indent=2)+"\n")
            temporary.replace(result_path)
            prefix.with_suffix(".stages").unlink()
            print(source["name"],case,"relative errors",[s["target_error_relative"] for s in result["samples"]],
                  "decoded max",result["decoded_max_channel"],flush=True)


if __name__=="__main__":main()
