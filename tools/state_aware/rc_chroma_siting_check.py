import argparse
import json
import shutil
from pathlib import Path

import rc_calibrate as C


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--work",type=Path,default=C.ROOT/"cmake-build-director/rc-v1/phase2")
    args=parser.parse_args();work=args.work/"chroma-siting";work.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((args.work/"manifest.json").read_text())
    recipe={"scope":"correctly signal centered symmetric native downsample without re-encoding",
            "native_downsample_center":[.5,.5],"existing_signalling":"left","candidate_hevc_chroma_sample_loc_type":1,
            "sources":["face_fixture","minecraft"],"matrix":"amount-04 reference settings H1000"}
    (work/"protocol.json").write_text(json.dumps(recipe,indent=2)+"\n")
    reports=[]
    for name in recipe["sources"]:
        source=next(s for s in manifest["sources"] if s["name"]==name)
        cw,ch,_,_=source["crop"];width=source["width"];height=round(ch*width/cw/2)*2
        original=args.work/name/"amount-04.mkv";output=work/f"{name}-center.mkv"
        C.run([shutil.which("ffmpeg"),"-v","error","-nostdin","-y","-i",original,"-map","0:v:0","-c","copy",
               "-bsf:v","hevc_metadata=chroma_sample_loc_type=1",output],work/f"{name}.remux.log")
        metadata=json.loads(C.run([shutil.which("ffprobe"),"-v","error","-select_streams","v:0","-show_entries",
                                  "stream=chroma_location,color_space,color_transfer,color_primaries,color_range","-of","json",output],
                                 work/f"{name}.probe.json").stdout)
        if metadata["streams"][0]["chroma_location"]!="center":raise RuntimeError("center signalling not applied")
        reports.append({"source":name,"original_sha256":C.sha(original),"candidate_sha256":C.sha(output),
                        "metadata":metadata,"decoded":C.decoded_bounds(output,width,height)})
        (work/"results.json").write_text(json.dumps({"protocol":recipe,"rows":reports},indent=2)+"\n")
        print(json.dumps(reports[-1]),flush=True)


if __name__=="__main__":main()
