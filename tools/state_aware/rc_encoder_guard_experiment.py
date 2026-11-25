import argparse
import json
import shutil
from pathlib import Path

import numpy as np

import rc_calibrate as C
import rc_preservation as P


def neighbourhood_minimum(values,radius):
    height,width=values.shape
    padded=np.pad(values,((0,0),(radius,radius)),mode="edge")
    horizontal=values.copy()
    for offset in range(2*radius+1):np.minimum(horizontal,padded[:,offset:offset+width],out=horizontal)
    padded=np.pad(horizontal,((radius,radius),(0,0)),mode="edge")
    result=horizontal.copy()
    for offset in range(2*radius+1):np.minimum(result,padded[offset:offset+height],out=result)
    return result


def roundtrip(image,prefix):
    _,height,width=image.shape
    encoded=prefix.with_suffix(".mkv")
    if encoded.exists():
        raise ValueError("encoded evidence already exists; use a fresh prefix")
    np.ascontiguousarray(image,np.float32).tofile(prefix.with_suffix(".f32"))
    C.run([C.BIN/"rc_pack_probe.exe",width,height,prefix.with_suffix(".f32"),prefix.with_suffix(".p010")],prefix.with_suffix(".pack.log"))
    C.run([shutil.which("ffmpeg"),"-v","error","-nostdin","-y","-threads","1","-f","rawvideo","-pixel_format","p010le",
           "-video_size",f"{width}x{height}","-framerate","24","-color_primaries","bt2020","-color_trc","smpte2084",
           "-colorspace","bt2020nc","-color_range","tv","-chroma_sample_location","left",
           "-i",prefix.with_suffix(".p010"),"-frames:v","1",
           "-c:v","hevc_nvenc","-preset","p7","-profile:v","main10","-rc","vbr","-cq","16","-b:v","0","-bf","0",
           "-color_primaries","bt2020","-color_trc","smpte2084","-colorspace","bt2020nc","-color_range","tv",
           "-bsf:v","hevc_metadata=colour_primaries=9:transfer_characteristics=16:matrix_coefficients=9:video_full_range_flag=0:chroma_sample_loc_type=0",
           encoded],prefix.with_suffix(".encode.log"),timeout=60)
    command=[shutil.which("ffmpeg"),"-v","error","-nostdin","-y","-threads","1","-i",prefix.with_suffix(".mkv"),
             "-vf","scale=in_color_matrix=bt2020:in_range=tv:out_range=pc:in_h_chr_pos=0:in_v_chr_pos=128:flags=lanczos+accurate_rnd+full_chroma_int+bitexact,format=gbrp16le",
             "-frames:v","1","-f","rawvideo",prefix.with_suffix(".gbr16")]
    C.run(command,prefix.with_suffix(".decode.log"))
    code=np.fromfile(prefix.with_suffix(".gbr16"),"<u2").reshape(3,height,width)[[2,0,1]].astype(np.float64)/65280
    decoded=C.pq_decode(np.clip(code,0,1))
    for suffix in (".f32",".p010",".gbr16"):prefix.with_suffix(suffix).unlink(missing_ok=True)
    return decoded


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",default="minecraft")
    parser.add_argument("--work",type=Path,default=C.ROOT/"cmake-build-director/rc-v1/phase2")
    args=parser.parse_args();base=args.work/args.source;work=base/"encoder-guard-left-v2";work.mkdir(parents=True,exist_ok=True)
    if any(work.iterdir()):raise ValueError("retained experiment exists; use a fresh work root")
    manifest=json.loads((args.work/"manifest.json").read_text())
    source=next(s for s in manifest["sources"] if s["name"]==args.source)
    width=source["width"];cw,ch,_,_=source["crop"];height=round(ch*width/cw/2)*2
    recipe={"purpose":"bounded spatial ray-guard feasibility, not a runtime algorithm or teacher",
            "source":source,"capture_sha256":C.sha(base/"reference.stages"),"pack_probe_sha256":C.sha(C.BIN/"rc_pack_probe.exe"),
            "ceiling":1000,"max_iterations":8,"guard_target_fraction":.97,"neighbourhood_radius":12,
            "selected_capture_indices":[0],"encoding":"rc-left/2 pack; left decode; single-frame hevc_nvenc p7 main10 vbr cq16 b:v0 bf0",
            "ffmpeg_sha256":C.sha(shutil.which("ffmpeg")),
            "raw_input":"P010 limited BT.2020 NCL ST2084 left; declared before input",
            "limitation":"single-frame feasibility does not establish temporal quality, throughput or full-clip caps"}
    protocol=work/"protocol.json"
    if protocol.exists() and json.loads(protocol.read_text())!=recipe:raise ValueError("guard protocol identity mismatch")
    if not protocol.exists():protocol.write_text(json.dumps(recipe,indent=2)+"\n")
    captures=C.captures(base/"reference.stages",width,height)
    reports=[]
    for index in recipe["selected_capture_indices"]:
        original=captures[index]["images"][2].copy()
        output=original.copy();gain=np.ones((height,width),np.float32);steps=[]
        for iteration in range(recipe["max_iterations"]+1):
            decoded=roundtrip(output,work/f"sample-{index}-iteration-{iteration}")
            peak=decoded.max(axis=0);maximum=float(peak.max())
            ypeak=float(np.einsum("c,cyx->yx",C.W,decoded).max())
            steps.append({"iteration":iteration,"decoded_max_channel":maximum,"decoded_max_y":ypeak,
                          "over_ceiling_pixels":int(np.sum(peak>recipe["ceiling"]))})
            print(index,steps[-1],flush=True)
            (work/f"sample-{index}-steps.json").write_text(json.dumps(steps,indent=2)+"\n")
            if maximum<=recipe["ceiling"] and ypeak<=recipe["ceiling"]:break
            if iteration==recipe["max_iterations"]:break
            correction=np.minimum(1,recipe["ceiling"]*recipe["guard_target_fraction"]/np.maximum(peak,1e-20)).astype(np.float32)
            gain*=neighbourhood_minimum(correction,recipe["neighbourhood_radius"])
            output=original*gain
        y0=np.einsum("c,cyx->yx",C.W,original);yo=np.einsum("c,cyx->yx",C.W,output)
        report={"capture_index":index,"pts":int(captures[index]["pts"]),"steps":steps,
                "feasible":steps[-1]["decoded_max_channel"]<=recipe["ceiling"] and steps[-1]["decoded_max_y"]<=recipe["ceiling"],
                "affected_fraction":float(np.mean(gain<1)),"minimum_ray_scale":float(gain.min()),
                "mean_luminance_loss_nits":float(np.mean(y0-yo)),"p99_luminance_loss_nits":float(np.quantile(y0-yo,.99)),
                "measurement_schema":P.SCHEMA,"measurement_sha256":C.sha(P.__file__),
                "structure":P.structure(y0,y0,yo),"colour":P.colour(original,original,output)}
        reports.append(report)
        (work/"results.json").write_text(json.dumps({"protocol":recipe,"rows":reports},indent=2)+"\n")
        gain.tofile(work/f"sample-{index}-gain.f32")
    print(json.dumps(reports))


if __name__=="__main__":main()
