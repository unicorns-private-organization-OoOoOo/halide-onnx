import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

import rc_calibrate as C


def decode_p010(path,width,height,prefix):
    command=[shutil.which("ffmpeg"),"-v","error","-nostdin","-y","-threads","1","-f","rawvideo",
             "-pixel_format","p010le","-video_size",f"{width}x{height}","-i",str(path),"-vf",
             "scale=in_color_matrix=bt2020:in_range=tv:out_range=pc:in_h_chr_pos=0:in_v_chr_pos=128:flags=lanczos+accurate_rnd+full_chroma_int+bitexact,format=gbrp16le",
             "-frames:v","1","-f","rawvideo",str(prefix.with_suffix(".gbr16"))]
    C.run(command,prefix.with_suffix(".decode.log"),timeout=60)
    code=np.fromfile(prefix.with_suffix(".gbr16"),"<u2").reshape(3,height,width)[[2,0,1]].astype(np.float64)/65280
    prefix.with_suffix(".gbr16").unlink()
    return C.pq_decode(np.clip(code,0,1))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--work",type=Path,default=C.ROOT/"cmake-build-director/rc-v1/phase2")
    args=parser.parse_args();base=args.work/"minecraft";work=base/"packing-attribution-left-v2";work.mkdir(parents=True,exist_ok=True)
    if any(work.iterdir()):raise ValueError("retained experiment exists; use a fresh work root")
    manifest=json.loads((args.work/"manifest.json").read_text());source=next(s for s in manifest["sources"] if s["name"]=="minecraft")
    width=source["width"];cw,ch,_,_=source["crop"];height=round(ch*width/cw/2)*2
    capture=C.captures(base/"reference.stages",width,height)
    image=capture[0]["images"][2].copy();np.ascontiguousarray(image).tofile(work/"source.f32")
    C.run([C.BIN/"rc_pack_probe.exe",width,height,work/"source.f32",work/"source.p010"],work/"pack.log")
    decoded=decode_p010(work/"source.p010",width,height,work/"source")
    result={"scope":"isolated rc-left/2 pack/downsample/reconstruction, no compression", "decode_hpos":0,
            "pack_sha256":C.sha(C.BIN/"rc_pack_probe.exe"),"ffmpeg_sha256":C.sha(shutil.which("ffmpeg")),
            "source_capture_sha256":C.sha(base/"reference.stages"),"pts":int(capture[0]["pts"]),
            "float_max":float(image.max()),"uncompressed_max_channel":float(decoded.max()),
            "uncompressed_max_y":float(np.einsum("c,cyx->yx",C.W,decoded).max()),
            "uncompressed_over1000_pixels":int(np.sum(decoded.max(axis=0)>1000))}
    (work/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


if __name__=="__main__":main()
