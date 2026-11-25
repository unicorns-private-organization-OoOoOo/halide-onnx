import argparse
import json
import shutil
from pathlib import Path

import numpy as np

import rc_calibrate as C


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--work",type=Path,default=C.ROOT/"cmake-build-director/rc-v1/phase2/temporal")
    args=parser.parse_args();work=args.work;work.mkdir(parents=True,exist_ok=True)
    recipe={"frames":18,"width":320,"height":180,"fps":24,"base_linear":.16,
            "highlight_frames":[5,6,7,8],"highlight_rectangle":[160,40,300,150],"highlight_linear":.9,
            "flash_frame":9,"flash_linear":.9,"cut_frame":13,"post_cut_base_linear":.3,
            "background_rectangle":[16,32,96,144],"policies":["frame_reference","shot_min","causal_2percent"],
            "scope":"controlled temporal characterization, no selected RC policy"}
    (work/"recipe.json").write_text(json.dumps(recipe,indent=2)+"\n")
    if (work/"manifest.json").exists():
        saved=json.loads((work/"manifest.json").read_text());source=saved["source"]
        if saved["recipe"]!=recipe or saved["renderer_sha256"]!=C.sha(C.BIN/"state_aware_gpu.exe") or source["source_sha256"]!=C.sha(source["path"]):
            raise ValueError("temporal calibration identity mismatch")
    else:
        frames=np.full((18,180,320,3),.16,np.float32)
        frames[5:9,40:150,160:300]=.9;frames[9]=.9;frames[13:]=.3
        rgb=np.rint(frames**(1/2.4)*255).astype(np.uint8)
        rgb.tofile(work/"source.rgb")
        C.run([shutil.which("ffmpeg"),"-v","error","-nostdin","-y","-f","rawvideo","-pix_fmt","rgb24","-s","320x180",
               "-r","24","-i",work/"source.rgb","-threads","1","-c:v","libx264","-preset","veryfast","-crf","18",
               "-pix_fmt","yuv420p","-color_range","tv","-color_primaries","bt709","-color_trc","bt709","-colorspace","bt709",
               "-bsf:v","h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0",
               work/"source.mp4"],work/"source-encode.log")
        source={"name":"temporal_occupancy","title":"synthetic_temporal_occupancy","path":str(work/"source.mp4"),
                "source_sha256":C.sha(work/"source.mp4"),"start":0,"seconds":18/24,"requested_start":0,
                "crop":[320,180,0,0],"width":320}
        (work/"manifest.json").write_text(json.dumps({"recipe":recipe,"source":source,"renderer_sha256":C.sha(C.BIN/"state_aware_gpu.exe")},indent=2)+"\n")
    observed=C.rows(work/"analysis") if (work/"analysis.jsonl").exists() else C.render(source,work/"analysis")[0]
    flags=[[int(i in (0,13)),int(i==9)] for i in range(18)]
    C.plan(work/"reference.plan",source,observed,flags,[[1,1]]*18)
    reference=C.rows(work/"reference") if (work/"reference.stages").exists() else C.render(source,work/"reference",work/"reference.plan",dump_every=1)[0]
    amplitudes=np.array([row["amplitude"] for row in reference])
    shot_min=amplitudes.copy()
    for start,end in ((0,13),(13,18)):shot_min[start:end]=amplitudes[start:end].min()
    causal=amplitudes.copy()
    for i in range(1,len(causal)):
        if not flags[i][0]:causal[i]=min(amplitudes[i],causal[i-1]*1.02)
    reports=[]
    for name,values in (("frame_reference",amplitudes),("shot_min",shot_min),("causal_2percent",causal)):
        prefix=work/name
        C.plan(prefix.with_suffix(".plan"),source,observed,flags,[[float(a/1297),1] for a in values])
        output=C.rows(prefix) if prefix.with_suffix(".stages").exists() else C.render(source,prefix,prefix.with_suffix(".plan"),dump_every=1)[0]
        captures=C.captures(prefix.with_suffix(".stages"),320,180)
        background=[]
        for frame in captures:
            image=frame["images"][2,:,32:144,16:96].astype(np.float64)
            background.append(float(np.einsum("c,cyx->yx",C.W,image).mean()))
        del frame,captures
        valid=[i for i in range(1,18) if i not in (9,10,13)]
        delta=[abs(background[i]-background[i-1]) for i in valid]
        error=np.abs(np.array([r["amplitude"] for r in output])-amplitudes)
        reports.append({"policy":name,"background_nits":background,"max_nonflash_within_shot_step":max(delta),
                        "total_nonflash_within_shot_step":sum(delta),"mean_amplitude_shortfall":float(error.mean()),
                        "amplitudes":[r["amplitude"] for r in output],"white_flash_held":output[9]["white"]==output[8]["white"]})
        (work/"results.json").write_text(json.dumps({"scope":recipe["scope"],"rows":reports},indent=2)+"\n")
        prefix.with_suffix(".stages").unlink()
    (work/"results.json").write_text(json.dumps({"scope":recipe["scope"],"rows":reports},indent=2)+"\n")
    print(json.dumps(reports))


if __name__=="__main__":main()
