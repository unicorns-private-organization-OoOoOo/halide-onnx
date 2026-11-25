import argparse
import json
import shutil
from pathlib import Path

import numpy as np

import rc_calibrate as C
import rc_preservation as P
from rc_encoder_guard_experiment import roundtrip


def pq(rgb):
    p=(np.maximum(rgb,0)/10000)**.1593017578125
    return 1023*((.8359375+18.8515625*p)/(1+18.6875*p))**78.84375


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--work",type=Path,default=C.ROOT/"cmake-build-director/rc-v1/phase2")
    args=parser.parse_args();base=args.work/"minecraft";work=base/"native-guard-left-v2";work.mkdir(parents=True,exist_ok=True)
    if any(work.iterdir()):raise ValueError("retained experiment exists; use a fresh work root")
    manifest=json.loads((args.work/"manifest.json").read_text());source=next(s for s in manifest["sources"] if s["name"]=="minecraft")
    width=source["width"];cw,ch,_,_=source["crop"];height=round(ch*width/cw/2)*2
    recipe={"scope":"native reconstruction approximation and fixed GPU guard feasibility, not renderer integration",
            "source_capture_sha256":C.sha(base/"reference.stages"),"probe_sha256":C.sha(C.BIN/"rc_guard_probe.exe"),
            "pack_probe_sha256":C.sha(C.BIN/"rc_pack_probe.exe"),"ffmpeg_sha256":C.sha(shutil.which("ffmpeg")),
            "packing":"rc-left/2","output_siting":"left",
            "capture_index":0,"requested_ceiling":1000,"guard_target":800,"iterations":8,
            "horizontal_chroma_positions":[0],"vertical_chroma_position":128,
            "model_comparison_gate":{"mean_pq_codes":.1,"max_pq_codes":1},
            "decoded_bound":"actual single-frame codec channels/Y<=1000; no guaranteed runtime cap"}
    (work/"protocol.json").write_text(json.dumps(recipe,indent=2)+"\n")
    captures=C.captures(base/"reference.stages",width,height)
    original=captures[0]["images"][2].copy();original.tofile(work/"source.f32")
    C.run([C.BIN/"rc_pack_probe.exe",width,height,work/"source.f32",work/"source.p010"],work/"pack.log")
    reports=[]
    for hpos in recipe["horizontal_chroma_positions"]:
        prefix=work/f"hpos-{hpos}"
        run=C.run([C.BIN/"rc_guard_probe.exe",width,height,work/"source.f32",prefix,800,8,hpos],prefix.with_suffix(".log"))
        metrics=json.loads(run.stdout.strip())
        C.run([shutil.which("ffmpeg"),"-v","error","-nostdin","-y","-threads","1","-f","rawvideo","-pixel_format","p010le",
               "-video_size",f"{width}x{height}","-i",work/"source.p010","-vf",
               f"scale=in_color_matrix=bt2020:in_range=tv:out_range=pc:in_h_chr_pos={hpos}:in_v_chr_pos=128:flags=lanczos+accurate_rnd+full_chroma_int+bitexact,format=gbrp16le",
               "-frames:v","1","-f","rawvideo",prefix.with_suffix(".gbr16")],prefix.with_suffix(".decoder.log"))
        code=np.fromfile(prefix.with_suffix(".gbr16"),"<u2").reshape(3,height,width)[[2,0,1]].astype(np.float64)/65280
        model=np.fromfile(prefix.with_suffix(".reconstructed.f32"),"<f4").reshape(3,height,width)
        error=np.abs(pq(model)-1023*np.clip(code,0,1))
        guarded=np.fromfile(prefix.with_suffix(".guarded.f32"),"<f4").reshape(3,height,width)
        actual=roundtrip(guarded,work/f"guarded-hpos-{hpos}")
        y0=np.einsum("c,cyx->yx",C.W,original);yo=np.einsum("c,cyx->yx",C.W,guarded)
        gain=np.divide(yo,y0,out=np.ones_like(yo),where=y0>0)
        report={"chroma_hpos":hpos,"native":metrics,"mean_pq_error":float(error.mean()),"max_pq_error":float(error.max()),
                "p99_pq_error":float(np.quantile(error,.99)),"decoder_model_gate":bool(error.mean()<=.1 and error.max()<=1),
                "actual_decoded_max_channel":float(actual.max()),"actual_decoded_max_y":float(np.einsum("c,cyx->yx",C.W,actual).max()),
                "affected_fraction":float(np.mean(gain<.99999)),"mean_luminance_loss":float(np.mean(y0-yo)),
                "minimum_ray_scale":float(gain.min()),"measurement_schema":P.SCHEMA,
                "measurement_sha256":C.sha(P.__file__),"structure":P.structure(y0,y0,yo)}
        reports.append(report)
        (work/"results.json").write_text(json.dumps({"protocol":recipe,"rows":reports},indent=2)+"\n")
        print(json.dumps(report),flush=True)


if __name__=="__main__":main()
